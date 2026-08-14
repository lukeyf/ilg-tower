#!/usr/bin/env python3
"""Synthetic benchmark for exact pair-354 orbit-column sparse kernels.

This benchmark never reads BREC data.  It compares the current endpoint
NumPy strategy, SciPy integer CSR, and a temporary C++/NEON-friendly kernel on
deterministic synthetic predecessor graphs.  It also measures implicit
line-graph ball growth, which is the admission signal for a future exact
local-support path.

The native source is compiled into a temporary directory.  Nothing is
installed and no binary is written into the repository.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

MODULUS = (1 << 19) - 1
UINT32_MAX = int(np.iinfo(np.uint32).max)
SOURCE = Path(__file__).with_name("line_hom_sparse_kernel_native.cpp")
_VOID = ctypes.c_void_p


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


@dataclass(frozen=True)
class SparseCarrier:
    endpoints: np.ndarray
    offsets: np.ndarray
    neighbors: np.ndarray
    incident_edges: np.ndarray
    degrees: np.ndarray

    @property
    def vertices(self) -> int:
        return len(self.offsets) - 1

    @property
    def edges(self) -> int:
        return len(self.endpoints)

    @property
    def max_degree(self) -> int:
        return int(self.degrees.max(initial=0))


@dataclass(frozen=True)
class NativePlan:
    vertices: int
    edges: int
    batch_size: int
    workers: int
    max_degree: int
    retained_operator_bytes: int
    evaluator_vector_bytes: int
    conservative_payload_bytes: int
    observed_peak_rss_bytes: int
    estimated_launch_rss_bytes: int
    arithmetic_safe: bool
    memory_safe: bool
    admitted: bool
    reasons: tuple[str, ...]


class LocalDensityFallback(RuntimeError):
    """The exact sparse-support path crossed its declared density gate."""


def native_plan(
    *,
    vertices: int,
    edges: int,
    max_degree: int,
    batch_size: int,
    workers: int,
    memory_cap_bytes: int,
    observed_peak_rss_bytes: int | None = None,
) -> NativePlan:
    reasons: list[str] = []
    if vertices < 0 or edges < 0:
        reasons.append("negative carrier size")
    if vertices > UINT32_MAX or edges > UINT32_MAX:
        reasons.append("carrier indices do not fit uint32")
    if batch_size not in (1, 4, 8, 16):
        reasons.append("batch size is not one of 1/4/8/16")
    if workers not in (1, 2, 4, 8):
        reasons.append("worker count is not one of 1/2/4/8")
    arithmetic_safe = 2 * max_degree * (MODULUS - 1) <= UINT32_MAX
    if not arithmetic_safe:
        reasons.append("Q row accumulation can overflow uint32")

    # uint32 endpoint pairs, neighbor CSR, incident-edge CSR, and uint64 row
    # offsets.  A production context can release the original int64 endpoint
    # table after construction; retaining it is charged below as headroom.
    retained = 8 * edges + 8 * edges + 8 * edges + 8 * (vertices + 1)
    # Three edge-column planes and six vertex-column planes cover the two
    # shared-Horner stages.  Internal row-parallelism does not replicate them.
    evaluator_vectors = 4 * batch_size * (3 * edges + 6 * vertices)
    retained_int64_source = 16 * edges
    fixed_headroom = 64 * 1024**2
    payload = retained + evaluator_vectors + retained_int64_source + fixed_headroom
    observed_rss = _peak_rss_bytes() if observed_peak_rss_bytes is None else observed_peak_rss_bytes
    estimated_launch_rss = max(payload, observed_rss + evaluator_vectors + fixed_headroom)
    memory_safe = estimated_launch_rss <= memory_cap_bytes
    if not memory_safe:
        reasons.append(
            f"estimated launch RSS {estimated_launch_rss:,} exceeds memory cap {memory_cap_bytes:,}"
        )
    return NativePlan(
        vertices=vertices,
        edges=edges,
        batch_size=batch_size,
        workers=workers,
        max_degree=max_degree,
        retained_operator_bytes=retained,
        evaluator_vector_bytes=evaluator_vectors,
        conservative_payload_bytes=payload,
        observed_peak_rss_bytes=observed_rss,
        estimated_launch_rss_bytes=estimated_launch_rss,
        arithmetic_safe=arithmetic_safe,
        memory_safe=memory_safe,
        admitted=not reasons,
        reasons=tuple(reasons),
    )


def circulant_edges(vertices: int, degree: int) -> np.ndarray:
    if degree <= 0 or degree % 2 or degree >= vertices:
        raise ValueError("circulant degree must be positive, even, and below order")
    edges: set[tuple[int, int]] = set()
    for left in range(vertices):
        for delta in range(1, degree // 2 + 1):
            right = (left + delta) % vertices
            edges.add((left, right) if left < right else (right, left))
    result = np.asarray(sorted(edges), dtype=np.uint32)
    expected = vertices * degree // 2
    if result.shape != (expected, 2):
        raise AssertionError("unexpected circulant edge count")
    return result


def random_simple_edges(vertices: int, degree: int, seed: int) -> np.ndarray:
    """Generate a deterministic simple graph with the requested mean degree."""

    wanted = vertices * degree // 2
    generator = np.random.default_rng(seed)
    encoded: set[int] = set()
    while len(encoded) < wanted:
        count = max(1024, 2 * (wanted - len(encoded)))
        left = generator.integers(0, vertices, size=count, dtype=np.uint32)
        right = generator.integers(0, vertices, size=count, dtype=np.uint32)
        low = np.minimum(left, right)
        high = np.maximum(left, right)
        for first, second in zip(low, high, strict=True):
            if first != second:
                encoded.add(int(first) * vertices + int(second))
                if len(encoded) == wanted:
                    break
    values = np.fromiter(sorted(encoded), dtype=np.uint64, count=wanted)
    result = np.column_stack((values // vertices, values % vertices)).astype(np.uint32)
    return np.ascontiguousarray(result)


def build_carrier(endpoints: np.ndarray, vertices: int) -> SparseCarrier:
    endpoints = np.ascontiguousarray(endpoints, dtype=np.uint32)
    if endpoints.ndim != 2 or endpoints.shape[1] != 2:
        raise ValueError("endpoints must have shape (edges, 2)")
    if len(endpoints) and int(endpoints.max()) >= vertices:
        raise ValueError("endpoint outside carrier")
    rows = endpoints.ravel()
    opposite = endpoints[:, ::-1].ravel()
    edge_ids = np.repeat(np.arange(len(endpoints), dtype=np.uint32), 2)
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    degrees = np.bincount(sorted_rows, minlength=vertices).astype(np.uint32)
    offsets = np.empty(vertices + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(degrees, dtype=np.uint64, out=offsets[1:])
    neighbors = np.ascontiguousarray(opposite[order], dtype=np.uint32)
    incident_edges = np.ascontiguousarray(edge_ids[order], dtype=np.uint32)
    return SparseCarrier(endpoints, offsets, neighbors, incident_edges, degrees)


def compile_native(compiler: str) -> tuple[tempfile.TemporaryDirectory[str], ctypes.CDLL]:
    temporary = tempfile.TemporaryDirectory(prefix="ilg_sparse_kernel_")
    library = Path(temporary.name) / "libilg_sparse_kernel.dylib"
    command = [
        compiler,
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-shared",
        "-pthread",
        str(SOURCE),
        "-o",
        str(library),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    native = ctypes.CDLL(str(library))
    native.ilg_m19_modulus.restype = ctypes.c_uint32
    if native.ilg_m19_modulus() != MODULUS:
        raise RuntimeError("native modulus does not match benchmark")
    native.ilg_q_block_m19.argtypes = [
        _VOID,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    native.ilg_incidence_block_m19.argtypes = list(native.ilg_q_block_m19.argtypes)
    native.ilg_transpose_pair_m19.argtypes = [
        _VOID,
        ctypes.c_uint64,
        _VOID,
        _VOID,
        _VOID,
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    native.ilg_hadamard_u_m19.argtypes = [
        _VOID,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    native.ilg_weighted_sums_m19.argtypes = [
        _VOID,
        _VOID,
        _VOID,
        ctypes.c_uint64,
        _VOID,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    for name in (
        "ilg_q_block_m19",
        "ilg_incidence_block_m19",
        "ilg_transpose_pair_m19",
        "ilg_hadamard_u_m19",
        "ilg_weighted_sums_m19",
    ):
        getattr(native, name).restype = ctypes.c_int
    return temporary, native


def _pointer(array: np.ndarray) -> ctypes.c_void_p:
    if not array.flags.c_contiguous:
        raise ValueError("native arrays must be C contiguous")
    return array.ctypes.data_as(ctypes.c_void_p)


class NativeKernel:
    """Prototype integration API; all public arrays contain reduced uint32 residues."""

    def __init__(
        self,
        native: ctypes.CDLL,
        carrier: SparseCarrier,
        *,
        columns: int,
        workers: int,
        memory_cap_bytes: int,
    ) -> None:
        self.native = native
        self.carrier = carrier
        self.columns = columns
        self.workers = workers
        self.memory_cap_bytes = memory_cap_bytes
        self.plan = native_plan(
            vertices=carrier.vertices,
            edges=carrier.edges,
            max_degree=carrier.max_degree,
            batch_size=columns,
            workers=workers,
            memory_cap_bytes=memory_cap_bytes,
        )
        if not self.plan.admitted:
            raise RuntimeError("; ".join(self.plan.reasons))

    def _check_rss(self) -> None:
        if _peak_rss_bytes() > self.memory_cap_bytes:
            raise RuntimeError(f"live process RSS crossed hard cap {self.memory_cap_bytes:,} bytes")

    def _matrix(self, values: np.ndarray, rows: int) -> np.ndarray:
        result = np.ascontiguousarray(values, dtype=np.uint32)
        if result.shape != (rows, self.columns):
            raise ValueError(f"expected shape {(rows, self.columns)}, got {result.shape}")
        if result.size and int(result.max()) >= MODULUS:
            raise ValueError("native input is not reduced")
        return result

    def q(self, values: np.ndarray, output: np.ndarray | None = None) -> np.ndarray:
        values = self._matrix(values, self.carrier.vertices)
        output = (
            np.empty_like(values) if output is None else self._matrix(output, self.carrier.vertices)
        )
        status = self.native.ilg_q_block_m19(
            _pointer(self.carrier.offsets),
            _pointer(self.carrier.neighbors),
            self.carrier.vertices,
            _pointer(values),
            _pointer(output),
            self.columns,
            self.workers,
        )
        if status:
            raise RuntimeError(f"native Q kernel rejected batch size: {status}")
        self._check_rss()
        return output

    def incidence(self, values: np.ndarray, output: np.ndarray | None = None) -> np.ndarray:
        values = self._matrix(values, self.carrier.edges)
        output = (
            np.empty((self.carrier.vertices, self.columns), dtype=np.uint32)
            if output is None
            else self._matrix(output, self.carrier.vertices)
        )
        status = self.native.ilg_incidence_block_m19(
            _pointer(self.carrier.offsets),
            _pointer(self.carrier.incident_edges),
            self.carrier.vertices,
            _pointer(values),
            _pointer(output),
            self.columns,
            self.workers,
        )
        if status:
            raise RuntimeError(f"native incidence kernel rejected batch size: {status}")
        self._check_rss()
        return output

    def transpose_pair(
        self, first: np.ndarray, second: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        first = self._matrix(first, self.carrier.vertices)
        second = self._matrix(second, self.carrier.vertices)
        first_output = np.empty((self.carrier.edges, self.columns), dtype=np.uint32)
        second_output = np.empty_like(first_output)
        status = self.native.ilg_transpose_pair_m19(
            _pointer(self.carrier.endpoints),
            self.carrier.edges,
            _pointer(first),
            _pointer(second),
            _pointer(first_output),
            _pointer(second_output),
            self.columns,
            self.workers,
        )
        if status:
            raise RuntimeError(f"native transpose kernel rejected batch size: {status}")
        self._check_rss()
        return first_output, second_output

    def hadamard_u(self, power_two: np.ndarray, power_six: np.ndarray) -> np.ndarray:
        power_two = self._matrix(power_two, self.carrier.edges)
        power_six = self._matrix(power_six, self.carrier.edges)
        output = np.empty_like(power_two)
        status = self.native.ilg_hadamard_u_m19(
            _pointer(power_two),
            _pointer(power_six),
            self.carrier.edges,
            _pointer(output),
            self.columns,
            self.workers,
        )
        if status:
            raise RuntimeError(f"native Hadamard kernel rejected batch size: {status}")
        self._check_rss()
        return output

    def weighted_sums(
        self, factor_two: np.ndarray, factor_six: np.ndarray, diagonal: np.ndarray
    ) -> np.ndarray:
        factor_two = self._matrix(factor_two, self.carrier.edges)
        factor_six = self._matrix(factor_six, self.carrier.edges)
        diagonal = np.ascontiguousarray(diagonal, dtype=np.uint32)
        if diagonal.shape != (self.columns,) or int(diagonal.max(initial=0)) >= MODULUS:
            raise ValueError("invalid diagonal")
        output = np.empty(self.columns, dtype=np.uint32)
        status = self.native.ilg_weighted_sums_m19(
            _pointer(factor_two),
            _pointer(factor_six),
            _pointer(diagonal),
            self.carrier.edges,
            _pointer(output),
            self.columns,
            self.workers,
        )
        if status:
            raise RuntimeError(f"native reduction rejected batch size: {status}")
        self._check_rss()
        return output


def reference_q(carrier: SparseCarrier, values: np.ndarray) -> np.ndarray:
    output = carrier.degrees.astype(np.uint64)[:, None] * values.astype(np.uint64)
    left = carrier.endpoints[:, 0]
    right = carrier.endpoints[:, 1]
    np.add.at(output, left, values[right])
    np.add.at(output, right, values[left])
    return (output % np.uint64(MODULUS)).astype(np.uint32)


def reference_incidence(carrier: SparseCarrier, values: np.ndarray) -> np.ndarray:
    output = np.zeros((carrier.vertices, values.shape[1]), dtype=np.uint64)
    np.add.at(output, carrier.endpoints[:, 0], values)
    np.add.at(output, carrier.endpoints[:, 1], values)
    return (output % np.uint64(MODULUS)).astype(np.uint32)


def reference_transpose_pair(
    carrier: SparseCarrier, first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    left = carrier.endpoints[:, 0]
    right = carrier.endpoints[:, 1]
    return (
        ((first[left].astype(np.uint64) + first[right]) % MODULUS).astype(np.uint32),
        ((second[left].astype(np.uint64) + second[right]) % MODULUS).astype(np.uint32),
    )


def reference_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return ((left.astype(np.uint64) * right.astype(np.uint64)) % MODULUS).astype(np.uint32)


def scipy_operators(carrier: SparseCarrier) -> tuple[Any, Any]:
    try:
        from scipy.sparse import csr_matrix
    except ModuleNotFoundError as error:
        raise RuntimeError("SciPy is unavailable") from error
    adjacency = csr_matrix(
        (
            np.ones(len(carrier.neighbors), dtype=np.uint32),
            carrier.neighbors,
            carrier.offsets,
        ),
        shape=(carrier.vertices, carrier.vertices),
        dtype=np.uint32,
    )
    incidence = csr_matrix(
        (
            np.ones(len(carrier.incident_edges), dtype=np.uint32),
            carrier.incident_edges,
            carrier.offsets,
        ),
        shape=(carrier.vertices, carrier.edges),
        dtype=np.uint32,
    )
    return adjacency, incidence


def _median_seconds(function: Any, repeats: int) -> tuple[float, Any]:
    observations: list[float] = []
    result: Any = None
    function()  # warm cache and resolve lazy library paths
    for _ in range(repeats):
        started = perf_counter()
        result = function()
        observations.append(perf_counter() - started)
    return float(np.median(observations)), result


def implicit_line_ball_profile(
    carrier: SparseCarrier,
    seed_edges: tuple[int, ...],
    *,
    radius: int = 6,
    stop_fraction: float = 1.0,
) -> dict[str, Any]:
    """BFS in ``L(carrier)`` without materializing its adjacency."""

    seen = np.zeros(carrier.edges, dtype=np.bool_)
    frontier = np.asarray(sorted(set(seed_edges)), dtype=np.uint32)
    seen[frontier] = True
    counts = [len(frontier)]
    stopped = False
    for depth in range(1, radius + 1):
        if not len(frontier):
            counts.append(int(seen.sum()))
            continue
        endpoints = carrier.endpoints[frontier].ravel()
        touched_vertices = np.unique(endpoints)
        pieces = [
            carrier.incident_edges[int(carrier.offsets[vertex]) : int(carrier.offsets[vertex + 1])]
            for vertex in touched_vertices
        ]
        candidates = np.unique(np.concatenate(pieces)) if pieces else np.empty(0, np.uint32)
        next_frontier = candidates[~seen[candidates]]
        seen[next_frontier] = True
        frontier = next_frontier
        count = int(seen.sum())
        counts.append(count)
        if count >= math.ceil(stop_fraction * carrier.edges) and depth < radius:
            stopped = True
            break
    return {
        "counts_by_radius": counts,
        "final_fraction": counts[-1] / max(1, carrier.edges),
        "stopped_at_density_gate": stopped,
    }


def local_admission(profile: dict[str, Any], density_gate: float) -> dict[str, Any]:
    counts = profile["counts_by_radius"]
    edge_count = max(counts)
    # The benchmark supplies only counts, so normalize against the final graph
    # size separately at the call site.  This helper reports the first observed
    # radius crossing a caller-provided absolute fraction via ``fractions``.
    fractions = profile["fractions_by_radius"]
    crossing = next((index for index, value in enumerate(fractions) if value >= density_gate), None)
    return {
        "density_gate": density_gate,
        "admit_local": crossing is None,
        "first_crossing_radius": crossing,
        "observed_points": len(counts),
        "largest_observed_support": edge_count,
    }


def _sparse_line_x(
    carrier: SparseCarrier,
    values: dict[int, int],
    *,
    support_cap: int,
) -> dict[int, int]:
    """Apply ``A_L`` exactly to one sparse edge vector.

    The implementation uses ``A_L = B.T B - 2I`` and the predecessor's
    incident-edge CSR.  It is a deliberately transparent reference for a
    future native sparse-active-set kernel, not a production Python path.
    """

    vertex_sums: dict[int, int] = {}
    for edge, value in values.items():
        left, right = carrier.endpoints[edge]
        left = int(left)
        right = int(right)
        vertex_sums[left] = (vertex_sums.get(left, 0) + value) % MODULUS
        vertex_sums[right] = (vertex_sums.get(right, 0) + value) % MODULUS
    candidates: set[int] = set()
    for vertex in vertex_sums:
        start = int(carrier.offsets[vertex])
        stop = int(carrier.offsets[vertex + 1])
        candidates.update(int(edge) for edge in carrier.incident_edges[start:stop])
        if len(candidates) > support_cap:
            raise LocalDensityFallback(
                f"candidate support {len(candidates):,} crossed cap {support_cap:,}"
            )
    output: dict[int, int] = {}
    for edge in sorted(candidates):
        left, right = carrier.endpoints[edge]
        value = (
            vertex_sums.get(int(left), 0) + vertex_sums.get(int(right), 0) - 2 * values.get(edge, 0)
        ) % MODULUS
        if value:
            output[edge] = value
    return output


def local_q4_column(
    carrier: SparseCarrier,
    representative: int,
    *,
    density_gate: float,
) -> tuple[int, tuple[int, ...]]:
    """Exact active-support realization of one Q4 representative column."""

    support_cap = max(1, math.floor(density_gate * carrier.edges))
    values = {representative: 1}
    supports = [1]
    power_two: dict[int, int] | None = None
    for step in range(1, 7):
        values = _sparse_line_x(carrier, values, support_cap=support_cap)
        supports.append(len(values))
        if step == 2:
            power_two = dict(values)
    if power_two is None:
        raise AssertionError("missing second power")
    power_six = values
    kernel = {
        edge: int(value_two) * pow(power_six.get(edge, 0), 2, MODULUS) % MODULUS
        for edge, value_two in power_two.items()
    }
    kernel = {edge: value for edge, value in kernel.items() if value}
    values = kernel
    factor_two: dict[int, int] | None = None
    for step in range(1, 7):
        values = _sparse_line_x(carrier, values, support_cap=support_cap)
        supports.append(len(values))
        if step == 2:
            factor_two = dict(values)
    if factor_two is None:
        raise AssertionError("missing second factor")
    factor_six = values
    diagonal = power_six.get(representative, 0)
    total = 0
    for edge, value_two in factor_two.items():
        total += value_two * pow(factor_six.get(edge, 0), 2, MODULUS) * diagonal
        total %= MODULUS
    return total, tuple(supports)


def _dense_line_x(carrier: SparseCarrier, values: np.ndarray) -> np.ndarray:
    vertex_values = np.zeros(carrier.vertices, dtype=np.uint64)
    left = carrier.endpoints[:, 0]
    right = carrier.endpoints[:, 1]
    np.add.at(vertex_values, left, values)
    np.add.at(vertex_values, right, values)
    output = vertex_values[left] + vertex_values[right] + 2 * MODULUS - 2 * values
    return (output % np.uint64(MODULUS)).astype(np.uint64)


def global_q4_column(carrier: SparseCarrier, representative: int) -> int:
    """Independent dense direct-line realization for local-kernel controls."""

    values = np.zeros(carrier.edges, dtype=np.uint64)
    values[representative] = 1
    power_two: np.ndarray | None = None
    for step in range(1, 7):
        values = _dense_line_x(carrier, values)
        if step == 2:
            power_two = values.copy()
    if power_two is None:
        raise AssertionError("missing second power")
    power_six = values
    kernel = power_two * power_six % MODULUS
    kernel = kernel * power_six % MODULUS
    values = kernel
    factor_two: np.ndarray | None = None
    for step in range(1, 7):
        values = _dense_line_x(carrier, values)
        if step == 2:
            factor_two = values.copy()
    if factor_two is None:
        raise AssertionError("missing second factor")
    factor_six = values
    terms = factor_two * factor_six % MODULUS
    terms = terms * factor_six % MODULUS
    terms = terms * power_six[representative] % MODULUS
    return sum(int(value) for value in terms) % MODULUS


def local_microbenchmark(repeats: int) -> list[dict[str, Any]]:
    """Compare exact local support and global scans on two tiny controls."""

    records: list[dict[str, Any]] = []
    graphs = (
        ("circulant", circulant_edges(512, 8)),
        ("random-simple", random_simple_edges(512, 8, seed=20260815)),
    )
    for name, endpoints in graphs:
        carrier = build_carrier(endpoints, 512)
        global_seconds, global_value = _median_seconds(
            lambda current=carrier: global_q4_column(current, 0), repeats
        )
        started = perf_counter()
        fallback_reason: str | None = None
        supports: tuple[int, ...] = ()
        try:
            local_value, supports = local_q4_column(carrier, 0, density_gate=0.12)
            mode = "local"
            if local_value != global_value:
                raise AssertionError("local Q4 contribution disagrees with dense control")
        except LocalDensityFallback as error:
            local_value = global_q4_column(carrier, 0)
            mode = "global-fallback"
            fallback_reason = str(error)
        hybrid_seconds = perf_counter() - started
        records.append(
            {
                "name": name,
                "vertices": carrier.vertices,
                "edges": carrier.edges,
                "density_gate": 0.12,
                "selected_mode": mode,
                "fallback_reason": fallback_reason,
                "local_supports": list(supports),
                "global_seconds": global_seconds,
                "hybrid_seconds": hybrid_seconds,
                "exact_value": global_value,
            }
        )
    return records


def benchmark_graph(
    name: str,
    carrier: SparseCarrier,
    native: ctypes.CDLL,
    *,
    columns: int,
    workers: int,
    repeats: int,
    memory_cap_bytes: int,
    generator: np.random.Generator,
) -> dict[str, Any]:
    kernel = NativeKernel(
        native,
        carrier,
        columns=columns,
        workers=workers,
        memory_cap_bytes=memory_cap_bytes,
    )
    vertex_values = generator.integers(
        0, MODULUS, size=(carrier.vertices, columns), dtype=np.uint32
    )
    edge_values = generator.integers(0, MODULUS, size=(carrier.edges, columns), dtype=np.uint32)
    second_values = generator.integers(
        0, MODULUS, size=(carrier.vertices, columns), dtype=np.uint32
    )

    q_reference = reference_q(carrier, vertex_values)
    incidence_reference = reference_incidence(carrier, edge_values)
    transpose_reference = reference_transpose_pair(carrier, vertex_values, second_values)
    np.testing.assert_array_equal(kernel.q(vertex_values), q_reference)
    np.testing.assert_array_equal(kernel.incidence(edge_values), incidence_reference)
    observed_pair = kernel.transpose_pair(vertex_values, second_values)
    np.testing.assert_array_equal(observed_pair[0], transpose_reference[0])
    np.testing.assert_array_equal(observed_pair[1], transpose_reference[1])

    power_two = generator.integers(0, MODULUS, size=(carrier.edges, columns), dtype=np.uint32)
    power_six = generator.integers(0, MODULUS, size=(carrier.edges, columns), dtype=np.uint32)
    expected_u = reference_multiply(power_two, reference_multiply(power_six, power_six))
    np.testing.assert_array_equal(kernel.hadamard_u(power_two, power_six), expected_u)
    diagonal = generator.integers(0, MODULUS, size=columns, dtype=np.uint32)
    expected_terms = reference_multiply(power_two, reference_multiply(power_six, power_six))
    expected_terms = reference_multiply(expected_terms, diagonal[None, :])
    expected_sums = np.asarray(
        [
            sum(int(value) for value in expected_terms[:, column]) % MODULUS
            for column in range(columns)
        ],
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(
        kernel.weighted_sums(power_two, power_six, diagonal), expected_sums
    )

    adjacency, incidence = scipy_operators(carrier)

    def scipy_q() -> np.ndarray:
        return (
            (adjacency @ vertex_values + carrier.degrees[:, None].astype(np.uint32) * vertex_values)
            % np.uint32(MODULUS)
        ).astype(np.uint32)

    def scipy_b() -> np.ndarray:
        return ((incidence @ edge_values) % np.uint32(MODULUS)).astype(np.uint32)

    np.testing.assert_array_equal(scipy_q(), q_reference)
    np.testing.assert_array_equal(scipy_b(), incidence_reference)

    timings: dict[str, float] = {}
    timings["numpy_q_seconds"], _ = _median_seconds(
        lambda: reference_q(carrier, vertex_values), repeats
    )
    timings["scipy_q_seconds"], _ = _median_seconds(scipy_q, repeats)
    timings["native_q_seconds"], _ = _median_seconds(lambda: kernel.q(vertex_values), repeats)
    timings["numpy_incidence_seconds"], _ = _median_seconds(
        lambda: reference_incidence(carrier, edge_values), repeats
    )
    timings["scipy_incidence_seconds"], _ = _median_seconds(scipy_b, repeats)
    timings["native_incidence_seconds"], _ = _median_seconds(
        lambda: kernel.incidence(edge_values), repeats
    )
    timings["numpy_transpose_pair_seconds"], _ = _median_seconds(
        lambda: reference_transpose_pair(carrier, vertex_values, second_values), repeats
    )
    timings["native_transpose_pair_seconds"], _ = _median_seconds(
        lambda: kernel.transpose_pair(vertex_values, second_values), repeats
    )
    timings["numpy_hadamard_seconds"], _ = _median_seconds(
        lambda: reference_multiply(power_two, reference_multiply(power_six, power_six)),
        repeats,
    )
    timings["native_hadamard_seconds"], _ = _median_seconds(
        lambda: kernel.hadamard_u(power_two, power_six), repeats
    )
    timings["native_weighted_sum_seconds"], _ = _median_seconds(
        lambda: kernel.weighted_sums(power_two, power_six, diagonal), repeats
    )

    block_seconds = (
        10 * timings["native_q_seconds"]
        + timings["native_incidence_seconds"]
        + 2 * timings["native_transpose_pair_seconds"]
        + timings["native_hadamard_seconds"]
        + timings["native_weighted_sum_seconds"]
    )
    profile = implicit_line_ball_profile(carrier, (0,), radius=6, stop_fraction=0.25)
    profile["fractions_by_radius"] = [
        value / carrier.edges for value in profile["counts_by_radius"]
    ]
    return {
        "name": name,
        "vertices": carrier.vertices,
        "edges": carrier.edges,
        "mean_degree": 2 * carrier.edges / max(1, carrier.vertices),
        "max_degree": carrier.max_degree,
        "batch_size": columns,
        "workers": workers,
        "plan": asdict(kernel.plan),
        "timings": timings,
        "modeled_native_full_block_seconds": block_seconds,
        "modeled_native_scalar_columns_per_second": columns / block_seconds,
        "line_ball": profile,
        "local_density_gate": local_admission(profile, 0.08),
    }


def projected_pair354(
    benchmark: dict[str, Any], *, orbit_count: int, batch_size: int
) -> dict[str, Any]:
    batches = (orbit_count + batch_size - 1) // batch_size
    seconds_per_block = benchmark["modeled_native_full_block_seconds"]
    plan = native_plan(
        vertices=19_926,
        edges=400_110,
        max_degree=50,
        batch_size=batch_size,
        workers=int(benchmark["workers"]),
        memory_cap_bytes=512 * 1024**2,
    )
    scale = 400_110 / benchmark["edges"]
    return {
        "basis": "linear edge-count extrapolation from a synthetic predecessor; not a BREC run",
        "orbit_count": orbit_count,
        "column_batches": batches,
        "synthetic_edge_scale": scale,
        "seconds_per_side": seconds_per_block * scale * batches,
        "seconds_for_two_sides": 2 * seconds_per_block * scale * batches,
        "memory_plan": asdict(plan),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertices", type=int, default=4096)
    parser.add_argument("--degree", type=int, default=24)
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8, 16), default=16)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--memory-cap-mib", type=int, default=512)
    parser.add_argument("--orbit-count", type=int, default=25_470)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "clang++"))
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.vertices < 64 or args.degree <= 0 or args.degree >= args.vertices:
        raise SystemExit("invalid synthetic graph size")
    if args.repeats < 1 or args.repeats > 25:
        raise SystemExit("repeats must be in [1, 25]")
    memory_cap = args.memory_cap_mib * 1024**2
    preflight = native_plan(
        vertices=args.vertices,
        edges=args.vertices * args.degree // 2,
        max_degree=2 * args.degree,
        batch_size=args.batch_size,
        workers=args.workers,
        memory_cap_bytes=memory_cap,
    )
    if not preflight.admitted:
        raise SystemExit("synthetic preflight refused: " + "; ".join(preflight.reasons))

    temporary, native = compile_native(args.compiler)
    try:
        generator = np.random.default_rng(20260814)
        circulant = build_carrier(circulant_edges(args.vertices, args.degree), args.vertices)
        random_graph = build_carrier(
            random_simple_edges(args.vertices, args.degree, seed=20260814), args.vertices
        )
        records = [
            benchmark_graph(
                "circulant",
                circulant,
                native,
                columns=args.batch_size,
                workers=args.workers,
                repeats=args.repeats,
                memory_cap_bytes=memory_cap,
                generator=generator,
            ),
            benchmark_graph(
                "random-simple",
                random_graph,
                native,
                columns=args.batch_size,
                workers=args.workers,
                repeats=args.repeats,
                memory_cap_bytes=memory_cap,
                generator=generator,
            ),
        ]
        projection = projected_pair354(
            records[1], orbit_count=args.orbit_count, batch_size=args.batch_size
        )
        source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        result = {
            "schema": "ilg-line-hom-sparse-kernel-benchmark-v1",
            "synthetic_only": True,
            "native_source_sha256": source_sha,
            "host": {
                "machine": platform.machine(),
                "platform": platform.platform(),
                "logical_cpus": os.cpu_count(),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
            },
            "configuration": vars(args) | {"output": str(args.output) if args.output else None},
            "benchmarks": records,
            "local_microbenchmarks": local_microbenchmark(min(args.repeats, 3)),
            "pair354_projection": projection,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()
