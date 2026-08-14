#!/usr/bin/env python3
"""Synthetic exact benchmark for a native path--Hadamard bank backend.

The benchmark compiles :mod:`line_hom_bank_native.cpp` into a temporary
shared library.  It never reads BREC.  A small deterministic problem is
checked against :func:`ilg_tower.line_hom_bank.evaluate_line_hom_bank`; an
optional pair-shaped synthetic carrier exercises the same vertex/edge/orbit
dimensions as the audited pair-354 depth-four input without using its graph.

The native evaluator preserves the canonical circuit semantics.  It changes
only representation and scheduling: residues are uint32, sparse endpoint
kernels run in C++, independent columns are blocked, and ready candidates are
reduced eagerly so dead circuit planes can be released.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_bank import (
    LineHomBankLimits,
    PathHadamardBank,
    PathHadamardCandidate,
    PathHadamardNode,
    evaluate_line_hom_bank,
    path_hadamard_bank_sha256,
)
from ilg_tower.line_hom_column import UINT32_MAX, UINT64_MAX, _endpoint_digest
from ilg_tower.line_pair_round import LinePointOrbits

MODULUS = (1 << 19) - 1
SOURCE = Path(__file__).with_name("line_hom_bank_native.cpp")
_VOID = ctypes.c_void_p
PAIR_SHAPED_VERTICES = 19_926
PAIR_SHAPED_EDGES = 400_110
PAIR_SHAPED_ORBITS = 1_061
MAX_NATIVE_COLUMNS = 64
NATIVE_BUILD_SCHEMA = "ilg-line-hom-bank-native-build-v1"
NATIVE_COMPILE_FLAGS = (
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-fPIC",
    "-shared",
    "-pthread",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _sha256_bytes(payload.encode("ascii"))


def _validate_digest(name: str, value: str) -> None:
    if len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a SHA-256 digest") from error


def _checked_residue_array(values: object, *, name: str) -> np.ndarray:
    """Validate exact integer residues before any narrowing conversion."""

    array = np.asarray(values)
    if array.dtype.kind not in {"i", "u"}:
        raise ValueError(f"{name} must contain integer residues")
    if array.dtype.kind == "i" and array.size and int(array.min()) < 0:
        raise ValueError(f"{name} contains a negative residue")
    if array.size and int(array.max()) >= MODULUS:
        raise ValueError(f"{name} is not reduced modulo {MODULUS}")
    return array


def _checked_residue_scalar(value: object, *, name: str) -> int:
    """Validate one exact Python modular scalar before ctypes narrowing."""

    if type(value) is not int:
        raise ValueError(f"{name} must be an exact integer residue")
    if not 0 <= value < MODULUS:
        raise ValueError(f"{name} must lie in [0, {MODULUS})")
    return value


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


class NativeBankResourceError(RuntimeError):
    """A native arithmetic, work, payload, or live-RSS gate failed."""


@dataclass(frozen=True, slots=True)
class NativeBuildReceipt:
    """Content binding for one temporary native compilation."""

    schema: str
    source_name: str
    source_bytes: int
    source_sha256: str
    verified_source_sha256: str
    compiler_requested: str
    compiler_path: str
    compiler_sha256: str
    compiler_version: str
    flags: tuple[str, ...]
    binary_bytes: int
    binary_sha256: str
    binding_sha256: str

    def __post_init__(self) -> None:
        if self.schema != NATIVE_BUILD_SCHEMA:
            raise ValueError("native build receipt schema changed")
        for name in (
            "source_sha256",
            "verified_source_sha256",
            "compiler_sha256",
            "binary_sha256",
            "binding_sha256",
        ):
            _validate_digest(name, getattr(self, name))
        if self.source_sha256 != self.verified_source_sha256:
            raise ValueError("compiled source copy does not match the captured source")
        if self.source_bytes < 1 or self.binary_bytes < 1:
            raise ValueError("native source and binary must be nonempty")
        if (
            type(self.flags) is not tuple
            or not self.flags
            or any(not isinstance(flag, str) or not flag for flag in self.flags)
        ):
            raise ValueError("native compiler flags must be a nonempty string tuple")
        if not self.compiler_version:
            raise ValueError("native compiler version must be bound")
        if not Path(self.compiler_path).is_absolute():
            raise ValueError("native compiler path must be absolute")
        if self.binding_sha256 != _canonical_sha256(self._binding_record()):
            raise ValueError("native build binding digest is inconsistent")

    def _binding_record(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_name": self.source_name,
            "source_bytes": self.source_bytes,
            "source_sha256": self.source_sha256,
            "verified_source_sha256": self.verified_source_sha256,
            "compiler_requested": self.compiler_requested,
            "compiler_path": self.compiler_path,
            "compiler_sha256": self.compiler_sha256,
            "compiler_version": self.compiler_version,
            "flags": list(self.flags),
            "binary_bytes": self.binary_bytes,
            "binary_sha256": self.binary_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return self._binding_record() | {"binding_sha256": self.binding_sha256}


@dataclass(frozen=True, slots=True)
class NativeBankLimits:
    """Fail-closed limits for the isolated native evaluator."""

    series_group_size: int = 4
    max_series_recurrences: int = 32
    max_q_scalar_matvecs: int = 2_000_000
    max_edge_column_updates: int = 300_000_000_000
    max_candidate_row_updates: int = 50_000_000_000
    max_estimated_payload_bytes: int = 704 * 1024**2
    max_rss_bytes: int = 896 * 1024**2
    rss_headroom_bytes: int = 96 * 1024**2

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            minimum = 0 if name == "rss_headroom_bytes" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.series_group_size > self.max_series_recurrences:
            raise ValueError("series_group_size exceeds max_series_recurrences")


@dataclass(frozen=True, slots=True)
class NativeBankPlan:
    vertices: int
    edges: int
    max_degree: int
    point_orbits: int
    candidates: int
    circuit_nodes: int
    series_recurrences: int
    batch_size: int
    workers: int
    column_batches: int
    q_block_calls: int
    q_scalar_matvecs: int
    incidence_block_calls: int
    transpose_block_calls: int
    max_series_group_width: int
    max_native_columns: int
    edge_column_updates: int
    candidate_row_updates: int
    peak_live_edge_planes: int
    peak_live_vertex_planes: int
    source_payload_bytes: int
    carrier_retained_bytes: int
    carrier_build_peak_extra_bytes: int
    evaluator_vector_bytes: int
    contribution_payload_bytes: int
    estimated_payload_bytes: int
    observed_peak_rss_bytes: int
    estimated_launch_rss_bytes: int
    kernel_width_safe: bool
    arithmetic_safe: bool
    work_safe: bool
    memory_safe: bool
    admitted: bool
    rejection_reasons: tuple[str, ...]
    bank_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in (
                (field, getattr(self, field)) for field in self.__dataclass_fields__
            )
        }


@dataclass(frozen=True, slots=True)
class NativeBankResult:
    values: np.ndarray
    contributions: np.ndarray
    contribution_sha256: str
    elapsed_seconds: float
    peak_rss_bytes: int
    plan: NativeBankPlan
    native_build_sha256: str

    def __post_init__(self) -> None:
        values = _checked_residue_array(self.values, name="native totals")
        contributions = _checked_residue_array(self.contributions, name="native contributions")
        if values.shape != (self.plan.candidates,):
            raise ValueError("native totals have the wrong shape")
        if contributions.shape != (self.plan.candidates, self.plan.point_orbits):
            raise ValueError("native contributions have the wrong shape")
        normalized_values = np.asarray(values, dtype="<u4", order="C")
        normalized_contributions = np.asarray(contributions, dtype="<u4", order="C")
        _validate_digest("native_build_sha256", self.native_build_sha256)
        normalized_values.flags.writeable = False
        normalized_contributions.flags.writeable = False
        object.__setattr__(self, "values", normalized_values)
        object.__setattr__(self, "contributions", normalized_contributions)


@dataclass(frozen=True, slots=True)
class NativeCarrier:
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


def _levels(bank: PathHadamardBank) -> tuple[tuple[PathHadamardNode, ...], ...]:
    depth = {f"K{power}": 0 for power in bank.path_powers}
    levels: dict[int, list[PathHadamardNode]] = {}
    for node in bank.nodes:
        level = max(depth[child] for child in node.children) + 1
        depth[node.identifier] = level
        levels.setdefault(level, []).append(node)
    return tuple(tuple(levels[index]) for index in sorted(levels))


def _series_groups(
    level: tuple[PathHadamardNode, ...], group_size: int
) -> tuple[tuple[PathHadamardNode, ...], ...]:
    by_power: dict[int, list[PathHadamardNode]] = {}
    for node in level:
        if node.operation == "series":
            by_power.setdefault(int(node.power), []).append(node)
    return tuple(
        tuple(nodes[start : start + group_size])
        for power in sorted(by_power)
        for nodes in (by_power[power],)
        for start in range(0, len(nodes), group_size)
    )


def _liveness_profile(bank: PathHadamardBank, group_size: int) -> tuple[int, int]:
    """Simulate the evaluator's eager candidate/dead-value schedule."""

    node_uses = Counter(child for node in bank.nodes for child in node.children)
    candidate_uses = Counter(
        identifier
        for candidate in bank.candidates
        for identifier in (*candidate.factors, *(f"K{p}" for p in candidate.rooted_cycle_powers))
    )
    live = {f"K{power}" for power in bank.path_powers}
    created = set(live)
    evaluated: set[int] = set()
    peak = max(1, len(live) + 1)

    def release(identifier: str) -> None:
        if node_uses[identifier] == 0 and candidate_uses[identifier] == 0:
            live.discard(identifier)

    def evaluate_ready() -> None:
        nonlocal peak
        for index, candidate in enumerate(bank.candidates):
            if index in evaluated:
                continue
            requirements = (*candidate.factors, *(f"K{p}" for p in candidate.rooted_cycle_powers))
            if not all(identifier in created for identifier in requirements):
                continue
            peak = max(peak, len(live) + 1)  # one candidate-product plane
            evaluated.add(index)
            for identifier in requirements:
                candidate_uses[identifier] -= 1
                release(identifier)

    for level in _levels(bank):
        for node in level:
            if node.operation != "parallel":
                continue
            live.add(node.identifier)
            created.add(node.identifier)
            peak = max(peak, len(live))
            for child in node.children:
                node_uses[child] -= 1
                release(child)
            evaluate_ready()
        for group in _series_groups(level, group_size):
            width = len(group)
            # Stacked children, combined projected output, and contiguous
            # per-node copies coexist briefly with the retained live set.
            peak = max(peak, len(live) + 3 * width)
            for node in group:
                live.add(node.identifier)
                created.add(node.identifier)
            for node in group:
                child = node.children[0]
                node_uses[child] -= 1
                release(child)
            evaluate_ready()
    if len(evaluated) != len(bank.candidates):
        raise AssertionError("liveness simulation did not reach every candidate")
    peak_vertex = max(3, 3 * min(group_size, max(1, bank.series_recurrences)))
    return peak, peak_vertex


def _validate_binding(
    root: IndexedGraph, point_orbits: LinePointOrbits, bank: PathHadamardBank
) -> None:
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits")
    if not isinstance(bank, PathHadamardBank):
        raise TypeError("bank must be a PathHadamardBank")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point orbits are bound to another predecessor graph")


def preflight_native_bank(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    bank: PathHadamardBank,
    *,
    batch_size: int,
    workers: int,
    limits: NativeBankLimits | None = None,
    observed_peak_rss_bytes: int | None = None,
) -> NativeBankPlan:
    """Return exact work counts and a conservative native memory admission."""

    _validate_binding(root, point_orbits, bank)
    limits = limits or NativeBankLimits()
    if type(batch_size) is not int or batch_size not in (4, 8, 16):
        raise ValueError("batch_size must be one of 4, 8, or 16")
    if type(workers) is not int or workers not in (1, 2, 4):
        raise ValueError("workers must be one of 1, 2, or 4")
    if bank.series_recurrences > limits.max_series_recurrences:
        raise ValueError("bank exceeds the native series-recurrence cap")

    vertices = root.order
    edges = root.edge_count
    orbits = point_orbits.orbit_count
    maximum_power = max(bank.path_powers)
    column_batches = (orbits + batch_size - 1) // batch_size
    initial_steps = maximum_power - 1
    series_groups = tuple(
        group
        for level in _levels(bank)
        for group in _series_groups(level, limits.series_group_size)
    )
    max_series_group_width = max((len(group) for group in series_groups), default=1)
    max_native_columns = batch_size * max_series_group_width
    q_calls_per_batch = initial_steps + sum(int(group[0].power) - 1 for group in series_groups)
    q_scalar_per_orbit = initial_steps + sum(
        (int(node.power) - 1) for node in bank.nodes if node.operation == "series"
    )
    q_block_calls = q_calls_per_batch * column_batches
    q_scalar_matvecs = q_scalar_per_orbit * orbits
    incidence_block_calls = len(series_groups) * column_batches
    transpose_per_orbit = len(bank.path_powers) + bank.series_recurrences
    transpose_block_calls = (len(bank.path_powers) + len(series_groups)) * column_batches
    parallel_products = sum(
        len(node.children) - 1 for node in bank.nodes if node.operation == "parallel"
    )
    candidate_edge_sweeps = sum(
        1 if len(candidate.factors) <= 2 else len(candidate.factors)
        for candidate in bank.candidates
    )
    # Q and incidence visit the two endpoint incidences of every predecessor
    # edge.  The native B.T kernel visits each edge once (without the padded
    # paired projection used by the NumPy reference), and a two-factor
    # candidate is multiplied and reduced by one fused column-dot sweep.
    edge_column_updates = (
        edges
        * orbits
        * (
            2 * q_scalar_per_orbit
            + 2 * bank.series_recurrences
            + transpose_per_orbit
            + parallel_products
            + candidate_edge_sweeps
        )
    )
    candidate_row_updates = edges * orbits * len(bank.candidates)

    peak_edge_planes, peak_vertex_planes = _liveness_profile(bank, limits.series_group_size)
    source_payload = (
        int(root.endpoints.nbytes)
        + int(point_orbits.labels.nbytes)
        + int(point_orbits.representatives.nbytes)
        + int(point_orbits.sizes.nbytes)
    )
    carrier_retained = 24 * edges + 12 * vertices + 8
    # Stable sorting uses an int64 permutation alongside opposite endpoints,
    # edge ids, sorted rows, and temporary degree counts.
    carrier_build_extra = 40 * edges + 8 * vertices
    evaluator_vectors = 4 * batch_size * (peak_edge_planes * edges + peak_vertex_planes * vertices)
    contribution_payload = 4 * len(bank.candidates) * orbits
    estimated_payload = (
        source_payload
        + carrier_retained
        + max(
            carrier_build_extra,
            evaluator_vectors + contribution_payload,
        )
    )
    observed_rss = _peak_rss_bytes() if observed_peak_rss_bytes is None else observed_peak_rss_bytes
    incremental = carrier_retained + evaluator_vectors + contribution_payload
    estimated_launch_rss = max(
        estimated_payload + limits.rss_headroom_bytes,
        observed_rss + incremental + limits.rss_headroom_bytes,
    )

    reasons: list[str] = []
    kernel_width_safe = max_native_columns <= MAX_NATIVE_COLUMNS
    if not kernel_width_safe:
        reasons.append(
            f"batch_size={batch_size} times actual same-level/same-power group width "
            f"{max_series_group_width} gives {max_native_columns} native columns, "
            f"exceeding cap {MAX_NATIVE_COLUMNS}"
        )
    arithmetic_safe = True
    if vertices > UINT32_MAX or edges > UINT32_MAX:
        arithmetic_safe = False
        reasons.append("carrier vertices and edges must fit uint32 indices")
    if 2 * root.max_degree * (MODULUS - 1) > UINT32_MAX:
        arithmetic_safe = False
        reasons.append("one Q row can overflow the native uint32 accumulator")
    if edges * (MODULUS - 1) > UINT64_MAX:
        arithmetic_safe = False
        reasons.append("one column reduction can overflow uint64")

    work_reasons = 0
    if q_scalar_matvecs > limits.max_q_scalar_matvecs:
        work_reasons += 1
        reasons.append(
            f"{q_scalar_matvecs:,} scalar Q matvecs exceed cap {limits.max_q_scalar_matvecs:,}"
        )
    if edge_column_updates > limits.max_edge_column_updates:
        work_reasons += 1
        reasons.append(
            f"{edge_column_updates:,} edge-column updates exceed cap "
            f"{limits.max_edge_column_updates:,}"
        )
    if candidate_row_updates > limits.max_candidate_row_updates:
        work_reasons += 1
        reasons.append(
            f"{candidate_row_updates:,} candidate-row updates exceed cap "
            f"{limits.max_candidate_row_updates:,}"
        )
    memory_reasons = 0
    if estimated_payload > limits.max_estimated_payload_bytes:
        memory_reasons += 1
        reasons.append(
            f"estimated payload {estimated_payload:,} exceeds cap "
            f"{limits.max_estimated_payload_bytes:,}"
        )
    if estimated_launch_rss > limits.max_rss_bytes:
        memory_reasons += 1
        reasons.append(
            f"estimated launch RSS {estimated_launch_rss:,} exceeds cap {limits.max_rss_bytes:,}"
        )
    return NativeBankPlan(
        vertices=vertices,
        edges=edges,
        max_degree=root.max_degree,
        point_orbits=orbits,
        candidates=len(bank.candidates),
        circuit_nodes=len(bank.nodes),
        series_recurrences=bank.series_recurrences,
        batch_size=batch_size,
        workers=workers,
        column_batches=column_batches,
        q_block_calls=q_block_calls,
        q_scalar_matvecs=q_scalar_matvecs,
        incidence_block_calls=incidence_block_calls,
        transpose_block_calls=transpose_block_calls,
        max_series_group_width=max_series_group_width,
        max_native_columns=max_native_columns,
        edge_column_updates=edge_column_updates,
        candidate_row_updates=candidate_row_updates,
        peak_live_edge_planes=peak_edge_planes,
        peak_live_vertex_planes=peak_vertex_planes,
        source_payload_bytes=source_payload,
        carrier_retained_bytes=carrier_retained,
        carrier_build_peak_extra_bytes=carrier_build_extra,
        evaluator_vector_bytes=evaluator_vectors,
        contribution_payload_bytes=contribution_payload,
        estimated_payload_bytes=estimated_payload,
        observed_peak_rss_bytes=observed_rss,
        estimated_launch_rss_bytes=estimated_launch_rss,
        kernel_width_safe=kernel_width_safe,
        arithmetic_safe=arithmetic_safe,
        work_safe=work_reasons == 0,
        memory_safe=memory_reasons == 0,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
        bank_sha256=bank.bank_sha256,
    )


def build_native_carrier(root: IndexedGraph) -> NativeCarrier:
    """Build deterministic uint32 endpoint/neighbor/incidence arrays."""

    if root.order > UINT32_MAX or root.edge_count > UINT32_MAX:
        raise NativeBankResourceError("carrier does not fit uint32 native indices")
    endpoints = np.ascontiguousarray(root.endpoints, dtype=np.uint32)
    rows = endpoints.ravel()
    opposite = np.ascontiguousarray(endpoints[:, ::-1]).ravel()
    edge_ids = np.repeat(np.arange(root.edge_count, dtype=np.uint32), 2)
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    degrees64 = np.bincount(sorted_rows, minlength=root.order)
    if int(degrees64.max(initial=0)) > UINT32_MAX:
        raise NativeBankResourceError("a carrier degree does not fit uint32")
    degrees = np.asarray(degrees64, dtype=np.uint32)
    offsets = np.empty(root.order + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(degrees, dtype=np.uint64, out=offsets[1:])
    neighbors = np.ascontiguousarray(opposite[order], dtype=np.uint32)
    incident_edges = np.ascontiguousarray(edge_ids[order], dtype=np.uint32)
    return NativeCarrier(endpoints, offsets, neighbors, incident_edges, degrees)


class CompiledNativeBank:
    """A temporary native shared library with a configured C ABI."""

    def __init__(self, compiler: str = "clang++") -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="ilg_phc_bank_native_")
        try:
            (
                self.library,
                self.build_receipt,
                self.library_path,
            ) = self._compile_verified(compiler)
            self._configure()
        except BaseException:
            self._temporary.cleanup()
            raise

    def _compile_verified(self, compiler: str) -> tuple[ctypes.CDLL, NativeBuildReceipt, Path]:
        if not isinstance(compiler, str) or not compiler or "\0" in compiler:
            raise ValueError("compiler must be a nonempty executable name")
        resolved = shutil.which(compiler)
        if resolved is None:
            raise FileNotFoundError(f"compiler executable was not found: {compiler}")
        compiler_path = Path(resolved).resolve(strict=True)
        compiler_bytes = compiler_path.read_bytes()
        compiler_sha256 = _sha256_bytes(compiler_bytes)
        version_run = subprocess.run(
            [str(compiler_path), "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        compiler_version = (version_run.stdout + version_run.stderr).strip()
        if not compiler_version:
            raise RuntimeError("compiler returned an empty version descriptor")

        # Capture the repository source once, then compile only a private copy
        # reconstructed from those exact bytes.  The repository path is never
        # passed to the compiler, closing the read/hash/compile TOCTOU window.
        source_bytes = SOURCE.read_bytes()
        source_sha256 = _sha256_bytes(source_bytes)
        temporary = Path(self._temporary.name)
        verified_source = temporary / "verified_line_hom_bank_native.cpp"
        verified_source.write_bytes(source_bytes)
        verified_source_bytes = verified_source.read_bytes()
        verified_source_sha256 = _sha256_bytes(verified_source_bytes)
        if verified_source_bytes != source_bytes:
            raise RuntimeError("private native source copy failed byte verification")

        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        candidate_library = temporary / f"candidate_ilg_phc_bank{suffix}"
        verified_library = temporary / f"verified_ilg_phc_bank{suffix}"
        command = [
            str(compiler_path),
            *NATIVE_COMPILE_FLAGS,
            str(verified_source),
            "-o",
            str(candidate_library),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        if verified_source.read_bytes() != source_bytes:
            raise RuntimeError("verified native source changed during compilation")
        if _sha256_bytes(compiler_path.read_bytes()) != compiler_sha256:
            raise RuntimeError("compiler executable changed during compilation")

        binary_bytes = candidate_library.read_bytes()
        if not binary_bytes:
            raise RuntimeError("compiler produced an empty native library")
        binary_sha256 = _sha256_bytes(binary_bytes)
        verified_library.write_bytes(binary_bytes)
        if verified_library.read_bytes() != binary_bytes:
            raise RuntimeError("private native binary copy failed byte verification")

        binding_record: dict[str, Any] = {
            "schema": NATIVE_BUILD_SCHEMA,
            "source_name": SOURCE.name,
            "source_bytes": len(source_bytes),
            "source_sha256": source_sha256,
            "verified_source_sha256": verified_source_sha256,
            "compiler_requested": compiler,
            "compiler_path": str(compiler_path),
            "compiler_sha256": compiler_sha256,
            "compiler_version": compiler_version,
            "flags": NATIVE_COMPILE_FLAGS,
            "binary_bytes": len(binary_bytes),
            "binary_sha256": binary_sha256,
        }
        receipt = NativeBuildReceipt(
            **binding_record,
            binding_sha256=_canonical_sha256(binding_record),
        )
        library = ctypes.CDLL(str(verified_library))
        if _sha256_bytes(verified_library.read_bytes()) != receipt.binary_sha256:
            raise RuntimeError("loaded native library no longer matches its build receipt")
        return library, receipt, verified_library

    def _configure(self) -> None:
        native = self.library
        native.ilg_phc_modulus.restype = ctypes.c_uint32
        if native.ilg_phc_modulus() != MODULUS:
            raise RuntimeError("native library exposes an unexpected modulus")
        native.ilg_phc_q.argtypes = [
            _VOID,
            _VOID,
            ctypes.c_uint64,
            _VOID,
            _VOID,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        native.ilg_phc_q_recurrence.argtypes = [
            _VOID,
            _VOID,
            ctypes.c_uint64,
            _VOID,
            _VOID,
            ctypes.c_uint32,
            _VOID,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        native.ilg_phc_incidence.argtypes = list(native.ilg_phc_q.argtypes)
        native.ilg_phc_transpose_affine.argtypes = [
            _VOID,
            ctypes.c_uint64,
            _VOID,
            _VOID,
            ctypes.c_uint32,
            _VOID,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        native.ilg_phc_hadamard.argtypes = [
            _VOID,
            _VOID,
            ctypes.c_uint64,
            _VOID,
            ctypes.c_uint32,
        ]
        native.ilg_phc_column_sums.argtypes = [
            _VOID,
            ctypes.c_uint64,
            ctypes.c_uint32,
            _VOID,
            ctypes.c_uint32,
        ]
        native.ilg_phc_column_dot_sums.argtypes = [
            _VOID,
            _VOID,
            ctypes.c_uint64,
            ctypes.c_uint32,
            _VOID,
            ctypes.c_uint32,
        ]
        native.ilg_phc_multiply_columns.argtypes = [
            _VOID,
            _VOID,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        for name in (
            "ilg_phc_q",
            "ilg_phc_q_recurrence",
            "ilg_phc_incidence",
            "ilg_phc_transpose_affine",
            "ilg_phc_hadamard",
            "ilg_phc_column_sums",
            "ilg_phc_column_dot_sums",
            "ilg_phc_multiply_columns",
        ):
            getattr(native, name).restype = ctypes.c_int

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> CompiledNativeBank:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _pointer(array: np.ndarray) -> ctypes.c_void_p:
    if not array.flags.c_contiguous:
        raise ValueError("native arrays must be C contiguous")
    return array.ctypes.data_as(ctypes.c_void_p)


class NativeKernels:
    """Shape-checked exact wrappers around the temporary C ABI."""

    def __init__(
        self,
        compiled: CompiledNativeBank,
        carrier: NativeCarrier,
        *,
        workers: int,
        max_rss_bytes: int,
    ) -> None:
        if 2 * carrier.max_degree * (MODULUS - 1) > UINT32_MAX:
            raise NativeBankResourceError("one Q row can overflow the native uint32 accumulator")
        self.native = compiled.library
        self.carrier = carrier
        self.workers = workers
        self.max_rss_bytes = max_rss_bytes

    @staticmethod
    def _matrix(values: np.ndarray, rows: int) -> np.ndarray:
        checked = _checked_residue_array(values, name="native matrix input")
        if checked.ndim != 2 or checked.shape[0] != rows or checked.shape[1] == 0:
            raise ValueError(f"expected a nonempty ({rows}, columns) matrix")
        return np.ascontiguousarray(checked, dtype=np.uint32)

    @staticmethod
    def _output_matrix(values: np.ndarray, rows: int, columns: int) -> np.ndarray:
        output = np.asarray(values)
        if (
            output.dtype != np.dtype(np.uint32)
            or output.shape != (rows, columns)
            or not output.flags.c_contiguous
            or not output.flags.writeable
        ):
            raise ValueError("native output must be a writable C-contiguous uint32 matrix")
        return output

    def check_rss(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.max_rss_bytes:
            raise NativeBankResourceError(
                f"live RSS {observed:,} reached cap {self.max_rss_bytes:,}"
            )

    def q(self, values: np.ndarray, output: np.ndarray | None = None) -> np.ndarray:
        values = self._matrix(values, self.carrier.vertices)
        output = (
            np.empty_like(values)
            if output is None
            else self._output_matrix(output, self.carrier.vertices, values.shape[1])
        )
        if np.shares_memory(values, output):
            raise ValueError("Q output may not alias its input")
        status = self.native.ilg_phc_q(
            _pointer(self.carrier.offsets),
            _pointer(self.carrier.neighbors),
            self.carrier.vertices,
            _pointer(values),
            _pointer(output),
            values.shape[1],
            self.workers,
        )
        if status:
            raise RuntimeError(f"native Q kernel failed with status {status}")
        return output

    def q_recurrence(
        self,
        values: np.ndarray,
        seed: np.ndarray,
        coefficient: int,
        output: np.ndarray,
    ) -> np.ndarray:
        coefficient = _checked_residue_scalar(coefficient, name="Q recurrence coefficient")
        values = self._matrix(values, self.carrier.vertices)
        seed = self._matrix(seed, self.carrier.vertices)
        output = self._output_matrix(output, self.carrier.vertices, values.shape[1])
        if values.shape != seed.shape or output.shape != values.shape:
            raise ValueError("Q recurrence matrices have different shapes")
        if np.shares_memory(output, values) or np.shares_memory(output, seed):
            raise ValueError("Q recurrence output may not alias an input")
        status = self.native.ilg_phc_q_recurrence(
            _pointer(self.carrier.offsets),
            _pointer(self.carrier.neighbors),
            self.carrier.vertices,
            _pointer(values),
            _pointer(seed),
            coefficient,
            _pointer(output),
            values.shape[1],
            self.workers,
        )
        if status:
            raise RuntimeError(f"native Q recurrence failed with status {status}")
        return output

    def incidence(self, values: np.ndarray) -> np.ndarray:
        values = self._matrix(values, self.carrier.edges)
        output = np.empty((self.carrier.vertices, values.shape[1]), dtype=np.uint32)
        status = self.native.ilg_phc_incidence(
            _pointer(self.carrier.offsets),
            _pointer(self.carrier.incident_edges),
            self.carrier.vertices,
            _pointer(values),
            _pointer(output),
            values.shape[1],
            self.workers,
        )
        if status:
            raise RuntimeError(f"native incidence kernel failed with status {status}")
        return output

    def transpose_affine(
        self,
        vertex_values: np.ndarray,
        edge_values: np.ndarray | None,
        coefficient: int,
    ) -> np.ndarray:
        coefficient = _checked_residue_scalar(coefficient, name="B.T affine coefficient")
        vertex_values = self._matrix(vertex_values, self.carrier.vertices)
        checked_edges: np.ndarray | None = None
        if edge_values is not None:
            checked_edges = self._matrix(edge_values, self.carrier.edges)
            if checked_edges.shape[1] != vertex_values.shape[1]:
                raise ValueError("B.T affine operands have different column counts")
        output = np.empty((self.carrier.edges, vertex_values.shape[1]), dtype=np.uint32)
        status = self.native.ilg_phc_transpose_affine(
            _pointer(self.carrier.endpoints),
            self.carrier.edges,
            _pointer(vertex_values),
            None if checked_edges is None else _pointer(checked_edges),
            coefficient,
            _pointer(output),
            vertex_values.shape[1],
            self.workers,
        )
        if status:
            raise RuntimeError(f"native B.T projection failed with status {status}")
        return output

    def hadamard(
        self, left: np.ndarray, right: np.ndarray, output: np.ndarray | None = None
    ) -> np.ndarray:
        left = self._matrix(left, self.carrier.edges)
        right = self._matrix(right, self.carrier.edges)
        if left.shape != right.shape:
            raise ValueError("Hadamard operands have different shapes")
        output = (
            np.empty_like(left)
            if output is None
            else self._output_matrix(output, self.carrier.edges, left.shape[1])
        )
        if output.shape != left.shape:
            raise ValueError("Hadamard output has the wrong shape")
        status = self.native.ilg_phc_hadamard(
            _pointer(left),
            _pointer(right),
            left.size,
            _pointer(output),
            self.workers,
        )
        if status:
            raise RuntimeError(f"native Hadamard kernel failed with status {status}")
        return output

    def column_sums(self, values: np.ndarray) -> np.ndarray:
        values = self._matrix(values, self.carrier.edges)
        output = np.empty(values.shape[1], dtype=np.uint32)
        status = self.native.ilg_phc_column_sums(
            _pointer(values),
            self.carrier.edges,
            values.shape[1],
            _pointer(output),
            self.workers,
        )
        if status:
            raise RuntimeError(f"native column reduction failed with status {status}")
        return output

    def column_dot_sums(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return exact per-column sums of a Hadamard product in one edge sweep."""

        left = self._matrix(left, self.carrier.edges)
        right = self._matrix(right, self.carrier.edges)
        if left.shape != right.shape:
            raise ValueError("column-dot operands have different shapes")
        output = np.empty(left.shape[1], dtype=np.uint32)
        status = self.native.ilg_phc_column_dot_sums(
            _pointer(left),
            _pointer(right),
            self.carrier.edges,
            left.shape[1],
            _pointer(output),
            self.workers,
        )
        if status:
            raise RuntimeError(f"native fused column-dot reduction failed with status {status}")
        return output

    def multiply_columns(self, values: np.ndarray, factors: np.ndarray) -> None:
        values = np.asarray(values)
        checked_factors = _checked_residue_array(factors, name="column factors")
        factors = np.ascontiguousarray(checked_factors, dtype=np.uint32)
        if (
            values.dtype != np.dtype(np.uint32)
            or not values.flags.c_contiguous
            or not values.flags.writeable
            or values.ndim != 1
            or values.shape != factors.shape
            or not len(values)
        ):
            raise ValueError("column factors have the wrong shape")
        if int(values.max(initial=0)) >= MODULUS:
            raise ValueError("column factor is not reduced")
        status = self.native.ilg_phc_multiply_columns(
            _pointer(values), _pointer(factors), len(values), self.workers
        )
        if status:
            raise RuntimeError(f"native column product failed with status {status}")


def _line_power_family(
    kernels: NativeKernels,
    seed: np.ndarray,
    edge_values: np.ndarray | None,
    *,
    unit_edges: np.ndarray | None,
    powers: tuple[int, ...],
) -> dict[int, np.ndarray]:
    selected = set(powers)
    polynomial = np.array(seed, dtype=np.uint32, order="C", copy=True)
    scratch = np.empty_like(polynomial)
    output: dict[int, np.ndarray] = {}
    for power in range(1, max(powers) + 1):
        if power in selected:
            coefficient = pow(-2, power, MODULUS)
            projected = kernels.transpose_affine(polynomial, edge_values, coefficient)
            if edge_values is None:
                if unit_edges is None or len(unit_edges) != projected.shape[1]:
                    raise AssertionError("one-hot family needs one unit edge per column")
                columns = np.arange(projected.shape[1], dtype=np.int64)
                cells = projected[unit_edges, columns].astype(np.uint64) + coefficient
                projected[unit_edges, columns] = np.asarray(cells % MODULUS, dtype=np.uint32)
            output[power] = projected
        if power == max(powers):
            break
        kernels.q_recurrence(polynomial, seed, pow(-2, power, MODULUS), scratch)
        polynomial, scratch = scratch, polynomial
    return output


def _product(kernels: NativeKernels, factors: tuple[np.ndarray, ...]) -> np.ndarray:
    if len(factors) == 1:
        return np.array(factors[0], dtype=np.uint32, order="C", copy=True)
    output = kernels.hadamard(factors[0], factors[1])
    for factor in factors[2:]:
        kernels.hadamard(output, factor, output)
    return output


def _contribution_sha256(
    bank: PathHadamardBank, point_orbits: LinePointOrbits, values: np.ndarray
) -> str:
    digest = hashlib.sha256(b"ilg-tower/native-phc-contributions/v1\0")
    digest.update(bytes.fromhex(bank.bank_sha256))
    digest.update(np.asarray([MODULUS, *values.shape], dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.representatives, dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.sizes, dtype="<u8").tobytes())
    digest.update(np.asarray(values, dtype="<u4", order="C").tobytes())
    return digest.hexdigest()


def _evaluate_native_block(
    carrier: NativeCarrier,
    kernels: NativeKernels,
    representatives: np.ndarray,
    bank: PathHadamardBank,
    levels: tuple[tuple[PathHadamardNode, ...], ...],
    series_group_size: int,
) -> np.ndarray:
    """Evaluate one representative block with eager exact reductions."""

    width = len(representatives)
    columns = np.arange(width, dtype=np.int64)
    endpoints = carrier.endpoints[representatives]
    seed = np.zeros((carrier.vertices, width), dtype=np.uint32)
    seed[endpoints[:, 0], columns] = 1
    seed[endpoints[:, 1], columns] = 1
    values = {
        f"K{power}": value
        for power, value in _line_power_family(
            kernels,
            seed,
            None,
            unit_edges=representatives,
            powers=bank.path_powers,
        ).items()
    }
    del seed

    node_uses = Counter(child for node in bank.nodes for child in node.children)
    candidate_uses = Counter(
        identifier
        for candidate in bank.candidates
        for identifier in (
            *candidate.factors,
            *(f"K{power}" for power in candidate.rooted_cycle_powers),
        )
    )
    completed: set[int] = set()
    block = np.empty((len(bank.candidates), width), dtype=np.uint32)

    def release(identifier: str) -> None:
        if node_uses[identifier] == 0 and candidate_uses[identifier] == 0:
            values.pop(identifier, None)

    def evaluate_ready() -> None:
        for candidate_index, candidate in enumerate(bank.candidates):
            if candidate_index in completed:
                continue
            requirements = (
                *candidate.factors,
                *(f"K{power}" for power in candidate.rooted_cycle_powers),
            )
            if not all(identifier in values for identifier in requirements):
                continue
            factors = tuple(values[key] for key in candidate.factors)
            if len(factors) == 1:
                totals = kernels.column_sums(factors[0])
            elif len(factors) == 2:
                totals = kernels.column_dot_sums(*factors)
            else:
                product = _product(kernels, factors)
                totals = kernels.column_sums(product)
                del product
            for power in candidate.rooted_cycle_powers:
                diagonal = np.ascontiguousarray(
                    values[f"K{power}"][representatives, columns], dtype=np.uint32
                )
                kernels.multiply_columns(totals, diagonal)
            block[candidate_index] = totals
            completed.add(candidate_index)
            for identifier in requirements:
                candidate_uses[identifier] -= 1
                release(identifier)

    for level in levels:
        for node in level:
            if node.operation != "parallel":
                continue
            values[node.identifier] = _product(
                kernels, tuple(values[child] for child in node.children)
            )
            for child in node.children:
                node_uses[child] -= 1
                release(child)
            evaluate_ready()
        for group in _series_groups(level, series_group_size):
            children = tuple(values[node.children[0]] for node in group)
            stacked = np.ascontiguousarray(np.concatenate(children, axis=1), dtype=np.uint32)
            stacked_seed = kernels.incidence(stacked)
            requested = (int(group[0].power),)
            family = _line_power_family(
                kernels,
                stacked_seed,
                stacked,
                unit_edges=None,
                powers=requested,
            )
            combined = family[requested[0]]
            for index, node in enumerate(group):
                start = index * width
                values[node.identifier] = np.ascontiguousarray(
                    combined[:, start : start + width], dtype=np.uint32
                )
            del stacked, stacked_seed, family, combined
            for node in group:
                child = node.children[0]
                node_uses[child] -= 1
                release(child)
            evaluate_ready()
        kernels.check_rss()
    evaluate_ready()
    if len(completed) != len(bank.candidates):
        raise AssertionError("native schedule did not evaluate every candidate")
    return block


def evaluate_native_bank(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    bank: PathHadamardBank,
    *,
    compiled: CompiledNativeBank,
    batch_size: int,
    workers: int,
    limits: NativeBankLimits | None = None,
) -> NativeBankResult:
    """Evaluate the canonical bank exactly modulo 524287 with native kernels."""

    limits = limits or NativeBankLimits()
    plan = preflight_native_bank(
        root,
        point_orbits,
        bank,
        batch_size=batch_size,
        workers=workers,
        limits=limits,
    )
    if not plan.admitted:
        raise NativeBankResourceError("; ".join(plan.rejection_reasons))
    started = perf_counter()
    carrier = build_native_carrier(root)
    kernels = NativeKernels(
        compiled,
        carrier,
        workers=workers,
        max_rss_bytes=limits.max_rss_bytes,
    )
    kernels.check_rss()
    representatives = np.asarray(point_orbits.representatives, dtype=np.int64)
    contributions = np.empty((len(bank.candidates), point_orbits.orbit_count), dtype=np.uint32)
    levels = _levels(bank)

    for block_start in range(0, point_orbits.orbit_count, batch_size):
        block_stop = min(point_orbits.orbit_count, block_start + batch_size)
        block_representatives = representatives[block_start:block_stop]
        contributions[:, block_start:block_stop] = _evaluate_native_block(
            carrier,
            kernels,
            block_representatives,
            bank,
            levels,
            limits.series_group_size,
        )
        kernels.check_rss()

    totals = np.zeros(len(bank.candidates), dtype=np.uint64)
    for orbit_index, orbit_size in enumerate(point_orbits.sizes):
        scaled = contributions[:, orbit_index].astype(np.uint64) * (int(orbit_size) % MODULUS)
        totals += scaled % MODULUS
        totals %= MODULUS
    return NativeBankResult(
        values=np.asarray(totals, dtype=np.uint32),
        contributions=contributions,
        contribution_sha256=_contribution_sha256(bank, point_orbits, contributions),
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        plan=plan,
        native_build_sha256=compiled.build_receipt.binding_sha256,
    )


def synthetic_bank() -> PathHadamardBank:
    """Small canonical bank covering grouped series, nesting, and root cycles."""

    powers = (2, 3, 4)
    nodes = (
        PathHadamardNode("P23", "parallel", ("K2", "K3"), None, 1),
        PathHadamardNode("P24", "parallel", ("K2", "K4"), None, 1),
        PathHadamardNode("S3P23", "series", ("P23",), 3, 1),
        PathHadamardNode("S3P24", "series", ("P24",), 3, 1),
        PathHadamardNode("PN", "parallel", ("S3P23", "S3P24"), None, 3),
        PathHadamardNode("S2PN", "series", ("PN",), 2, 3),
    )

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    candidates = (
        PathHadamardCandidate(
            "synthetic-a",
            ("S3P23", "S3P24"),
            (4,),
            4,
            digest("synthetic-a-graph"),
            digest("synthetic-a-decomposition"),
            "synthetic",
            0,
        ),
        PathHadamardCandidate(
            "synthetic-b",
            ("S2PN",),
            (3,),
            4,
            digest("synthetic-b-graph"),
            digest("synthetic-b-decomposition"),
            "synthetic",
            1,
        ),
    )
    bank_digest = path_hadamard_bank_sha256(powers, nodes, candidates, 4)
    return PathHadamardBank(powers, nodes, candidates, bank_digest, 4)


def circulant_root(vertices: int, degree: int) -> IndexedGraph:
    if type(vertices) is not int or vertices < 5:
        raise ValueError("vertices must be an integer >= 5")
    if type(degree) is not int or degree <= 0 or degree % 2 or degree >= vertices:
        raise ValueError("degree must be positive, even, and below the order")
    vertex = np.arange(vertices, dtype=np.int64)
    blocks: list[np.ndarray] = []
    for delta in range(1, degree // 2 + 1):
        other = (vertex + delta) % vertices
        blocks.append(np.column_stack((np.minimum(vertex, other), np.maximum(vertex, other))))
    endpoints = np.concatenate(blocks, axis=0)
    return IndexedGraph(vertices, endpoints)


def pair_shaped_synthetic_root() -> IndexedGraph:
    """Return a simple deterministic graph with pair-354 carrier dimensions."""

    root = circulant_root(PAIR_SHAPED_VERTICES, 40)
    needed = PAIR_SHAPED_EDGES - root.edge_count
    if needed <= 0:
        raise AssertionError("pair-shaped augmentation is unexpectedly empty")
    vertex = np.arange(needed, dtype=np.int64)
    extras = np.column_stack((vertex, vertex + 21))
    array = np.concatenate((root.endpoints, extras), axis=0)
    output = IndexedGraph(PAIR_SHAPED_VERTICES, array)
    if output.edge_count != PAIR_SHAPED_EDGES:
        raise AssertionError("pair-shaped synthetic edge count changed")
    return output


def synthetic_orbits(root: IndexedGraph, orbit_count: int) -> LinePointOrbits:
    """Return a balanced synthetic representative partition.

    The labels are a deterministic workload generator, not an automorphism
    certificate.  Per-representative residues remain exact; weighted totals
    are performance checksums rather than asserted graph invariants.
    """

    if type(orbit_count) is not int or not 1 <= orbit_count <= root.edge_count:
        raise ValueError("orbit_count must lie in [1, edge_count]")
    labels = np.arange(root.edge_count, dtype=np.uint32) % np.uint32(orbit_count)
    representatives = np.arange(orbit_count, dtype=np.uint32)
    sizes = np.bincount(labels.astype(np.int64), minlength=orbit_count).astype(np.uint32)
    return LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )


def differential_benchmark(
    compiled: CompiledNativeBank,
    *,
    batch_size: int,
    workers: int,
) -> dict[str, Any]:
    root = circulant_root(768, 12)
    orbits = synthetic_orbits(root, 24)
    bank = synthetic_bank()
    reference_limits = LineHomBankLimits(
        series_group_size=4,
        max_series_recurrences=4,
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=10_000_000_000,
        max_candidate_row_updates=10_000_000_000,
        max_estimated_peak_payload_bytes=512 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=16 * 1024**2,
    )
    started = perf_counter()
    reference = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=MODULUS,
        backend="numpy",
        batch_size=8,
        limits=reference_limits,
    )
    reference_seconds = perf_counter() - started
    native = evaluate_native_bank(
        root,
        orbits,
        bank,
        compiled=compiled,
        batch_size=batch_size,
        workers=workers,
        limits=NativeBankLimits(
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_payload_bytes=512 * 1024**2,
            max_rss_bytes=896 * 1024**2,
            rss_headroom_bytes=16 * 1024**2,
        ),
    )
    np.testing.assert_array_equal(native.values.astype(np.uint64), reference.values)
    np.testing.assert_array_equal(
        native.contributions.astype(np.uint64), reference.orbit_contributions
    )
    return {
        "vertices": root.order,
        "edges": root.edge_count,
        "point_orbits": orbits.orbit_count,
        "candidates": len(bank.candidates),
        "reference_batch_size": 8,
        "native_batch_size": batch_size,
        "workers": workers,
        "reference_seconds": reference_seconds,
        "native_seconds": native.elapsed_seconds,
        "speedup": reference_seconds / native.elapsed_seconds,
        "exact_values": [int(value) for value in native.values],
        "contribution_sha256": native.contribution_sha256,
        "native_build_sha256": native.native_build_sha256,
        "exact_differential_match": True,
        "native_plan": native.plan.to_dict(),
    }


def pair_shaped_benchmark(
    compiled: CompiledNativeBank,
    *,
    batch_size: int,
    workers: int,
    measured_orbits: int,
    reference: dict[str, Any] | None = None,
    theta_completion: bool = False,
) -> dict[str, Any]:
    if theta_completion:
        from experiments.brec.audit_pair354_theta_completion_bank import (
            build_cycle_neighbor_core_bank,
        )

        bank = build_cycle_neighbor_core_bank()
        bank_kind = "theta-completion-beta-eight-cores"
    else:
        from experiments.brec.audit_pair354_phc_witness_bank import build_bank

        bank = build_bank()[0]
        bank_kind = "phc-witness"

    root = pair_shaped_synthetic_root()
    orbits = synthetic_orbits(root, measured_orbits)
    # At width sixteen, two series seeds per recurrence retain SIMD-width
    # blocks while keeping the fail-closed launch estimate below 896 MiB.
    tuned_group_size = 2 if batch_size == 16 else 4
    native_limits = NativeBankLimits(series_group_size=tuned_group_size)
    result = evaluate_native_bank(
        root,
        orbits,
        bank,
        compiled=compiled,
        batch_size=batch_size,
        workers=workers,
        limits=native_limits,
    )
    projected_batches = (PAIR_SHAPED_ORBITS + batch_size - 1) // batch_size
    seconds_per_batch = result.elapsed_seconds / result.plan.column_batches
    record: dict[str, Any] = {
        "synthetic_only": True,
        "basis": (
            "exact pair-354 carrier dimensions with deterministic synthetic endpoints; "
            "the balanced representative partition is not an automorphism certificate; "
            "no BREC graph or orbit artifact was read"
        ),
        "vertices": root.order,
        "edges": root.edge_count,
        "max_degree": root.max_degree,
        "measured_point_orbits": measured_orbits,
        "target_point_orbits": PAIR_SHAPED_ORBITS,
        "bank_kind": bank_kind,
        "candidates": len(bank.candidates),
        "batch_size": batch_size,
        "workers": workers,
        "series_group_size": tuned_group_size,
        "measured_seconds": result.elapsed_seconds,
        "projected_seconds_one_side": seconds_per_batch * projected_batches,
        "projection_note": "linear in measured block time; not a BREC runtime claim",
        "exact_values": [int(value) for value in result.values],
        "contribution_sha256": result.contribution_sha256,
        "native_build_sha256": result.native_build_sha256,
        "plan": result.plan.to_dict(),
        "peak_rss_bytes": result.peak_rss_bytes,
    }
    if reference is not None:
        reference_values = np.asarray(reference["values"], dtype=np.uint32)
        reference_contributions = np.asarray(reference["contributions"], dtype=np.uint64)
        values_match = np.array_equal(result.values, reference_values)
        contributions_match = np.array_equal(
            result.contributions.astype(np.uint64), reference_contributions
        )
        if not values_match or not contributions_match:
            raise AssertionError("pair-shaped native/reference differential failed")
        record["reference"] = {
            key: value for key, value in reference.items() if key != "contributions"
        }
        record["reference_batch_size"] = 2
        record["exact_differential_match"] = True
        record["measured_speedup"] = float(reference["elapsed_seconds"]) / float(
            result.elapsed_seconds
        )
    return record


def pair_shaped_reference_benchmark(
    measured_orbits: int,
    *,
    theta_completion: bool = False,
) -> dict[str, Any]:
    """Run the canonical NumPy bank on the pair-shaped synthetic carrier."""

    if theta_completion:
        from experiments.brec.audit_pair354_theta_completion_bank import (
            build_cycle_neighbor_core_bank,
        )

        bank = build_cycle_neighbor_core_bank()
    else:
        from experiments.brec.audit_pair354_phc_witness_bank import build_bank

        bank = build_bank()[0]

    root = pair_shaped_synthetic_root()
    orbits = synthetic_orbits(root, measured_orbits)
    limits = LineHomBankLimits(
        series_group_size=4,
        max_series_recurrences=32,
        max_q_scalar_matvecs=2_000_000,
        max_edge_column_updates=300_000_000_000,
        max_candidate_row_updates=50_000_000_000,
        max_estimated_peak_payload_bytes=704 * 1024**2,
        max_rss_bytes=896 * 1024**2,
        rss_headroom_bytes=64 * 1024**2,
    )
    result = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=MODULUS,
        backend="numpy",
        batch_size=2,
        limits=limits,
    )
    normalized = np.asarray(result.orbit_contributions, dtype="<u8", order="C")
    return {
        "elapsed_seconds": result.elapsed_seconds,
        "peak_rss_bytes": result.peak_rss_bytes,
        "values": [int(value) for value in result.values],
        "contributions": normalized.tolist(),
        "contributions_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "plan": result.preflight.to_dict(),
    }


def _reference_subprocess(
    measured_orbits: int,
    *,
    theta_completion: bool,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "experiments.benchmarks.benchmark_line_hom_bank_native",
        "--internal-pair-reference",
        str(measured_orbits),
    ]
    if theta_completion:
        command.append("--theta-completion")
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "clang++"))
    parser.add_argument("--pair-shaped", action="store_true")
    parser.add_argument("--theta-completion", action="store_true")
    parser.add_argument("--compare-pair-reference", action="store_true")
    parser.add_argument("--pair-measured-orbits", type=int, default=16)
    parser.add_argument("--internal-pair-reference", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.internal_pair_reference:
        print(
            json.dumps(
                pair_shaped_reference_benchmark(
                    args.internal_pair_reference,
                    theta_completion=args.theta_completion,
                )
            )
        )
        return
    if not 1 <= args.pair_measured_orbits <= PAIR_SHAPED_ORBITS:
        raise SystemExit("--pair-measured-orbits must lie in [1, 1061]")
    if args.compare_pair_reference and not args.pair_shaped:
        raise SystemExit("--compare-pair-reference requires --pair-shaped")
    if args.theta_completion and not args.pair_shaped:
        raise SystemExit("--theta-completion requires --pair-shaped")
    pair_reference = (
        _reference_subprocess(
            args.pair_measured_orbits,
            theta_completion=args.theta_completion,
        )
        if args.pair_shaped and args.compare_pair_reference
        else None
    )
    with CompiledNativeBank(args.compiler) as compiled:
        native_build = compiled.build_receipt.to_dict()
        differential = differential_benchmark(
            compiled, batch_size=args.batch_size, workers=args.workers
        )
        pair_record = (
            pair_shaped_benchmark(
                compiled,
                batch_size=args.batch_size,
                workers=args.workers,
                measured_orbits=args.pair_measured_orbits,
                reference=pair_reference,
                theta_completion=args.theta_completion,
            )
            if args.pair_shaped
            else None
        )
    report = {
        "schema": "ilg-line-hom-bank-native-synthetic-benchmark-v1",
        "synthetic_only": True,
        "modulus": MODULUS,
        "benchmark_source_sha256": _sha256_bytes(Path(__file__).read_bytes()),
        "native_source_sha256": native_build["source_sha256"],
        "native_build": native_build,
        "configuration": {
            "batch_size": args.batch_size,
            "workers": args.workers,
            "pair_shaped": args.pair_shaped,
            "theta_completion": args.theta_completion,
            "compare_pair_reference": args.compare_pair_reference,
            "pair_measured_orbits": args.pair_measured_orbits,
        },
        "host": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "differential": differential,
        "pair_shaped": pair_record,
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    report["content_sha256"] = _canonical_sha256(report)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
