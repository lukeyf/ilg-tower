"""Exact orbit-column evaluation of the pinned depth-four hom circuit.

Let ``H`` be a finite simple graph, let ``B`` be its unsigned vertex--edge
incidence matrix, and put ``X=A_{L(H)}=B.T B-2I`` and ``Q=B B.T``.  The
depth-four source candidate used by the BREC-354 audit has the circuit

``U = K2 * K6 * K6``, ``F2 = K2 U``, ``F6 = K6 U``,

``sum_(x,m) F2[x,m] F6[x,m]^2 K6[m,m]``,

where ``K2=X^2`` and ``K6=X^6`` and ``*`` denotes Hadamard product.  This
module evaluates one column ``m`` at a time and weights one representative
per validated subgroup point orbit.  It never constructs an ``|E(H)|^2``
matrix.

For an edge vector ``z``, both needed powers are obtained from one five-step
Krylov/Horner chain on the much smaller vertex carrier::

    s = B z
    K2 z = 4 z + B.T (Q - 4I) s
    K6 z = 64 z + B.T
        (Q^5 - 12Q^4 + 60Q^3 - 160Q^2 + 240Q - 192I) s.

Consequently every representative uses exactly five ``Q`` matvecs to form
the two kernel columns and five more to form ``F2`` and ``F6``.  Independent
representatives are batched as dense columns, so a batch still needs only ten
sparse-matrix/dense-block calls while doing the same ten matvecs per column.
Arithmetic is exact modulo a checked prime.  The optional SciPy backend is
imported only when explicitly requested and uses integer CSR products; NumPy
remains the dependency-free reference backend.
"""

from __future__ import annotations

import hashlib
import importlib.util
import resource
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from .graphs import IndexedGraph
from .line_pair_round import LinePointOrbits

UINT64_MAX = int(np.iinfo(np.uint64).max)
UINT32_MAX = int(np.iinfo(np.uint32).max)
FLOAT64_EXACT_INTEGER_LIMIT = 1 << 53
Q4_CIRCUIT_SPEC = (
    "K2=X^2",
    "K6=X^6",
    "U=K2 hadamard K6 hadamard K6",
    "F2=K2 U",
    "F6=K6 U",
    "sum_(x,m) F2[x,m] F6[x,m]^2 K6[m,m]",
    "X=A_line(H)=B.T B-2I",
    "P2(t)=t-4",
    "P6(t)=t^5-12t^4+60t^3-160t^2+240t-192",
)
Q4_CIRCUIT_SHA256 = hashlib.sha256("\n".join(Q4_CIRCUIT_SPEC).encode("ascii")).hexdigest()

ColumnBackend = Literal["numpy", "scipy"]


class LineHomColumnError(RuntimeError):
    """Base class for exact orbit-column failures."""


class LineHomColumnResourceError(LineHomColumnError):
    """A declared memory, work, dependency, or live-RSS gate failed."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _is_prime_32(value: int) -> bool:
    """Deterministically test primality for an unsigned 32-bit integer."""

    if value < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if value in small_primes:
        return True
    if any(value % prime == 0 for prime in small_primes):
        return False
    divisor = value - 1
    shift = 0
    while divisor % 2 == 0:
        divisor //= 2
        shift += 1
    # These bases are deterministic well beyond the uint32 range.
    for base in (2, 3, 5, 7, 11, 13):
        if base >= value:
            continue
        witness = pow(base, divisor, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shift - 1):
            witness = witness * witness % value
            if witness == value - 1:
                break
        else:
            return False
    return True


def _validate_modulus(value: object) -> int:
    modulus = _require_int("modulus", value, minimum=2)
    if modulus > UINT32_MAX:
        raise ValueError("modulus must fit in uint32 so uint64 products remain exact")
    if not _is_prime_32(modulus):
        raise ValueError("modulus must be prime")
    return modulus


def _endpoint_digest(graph: IndexedGraph) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([graph.order, graph.edge_count], dtype="<u8").tobytes())
    digest.update(np.asarray(graph.endpoints, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and the BSDs used in CI report KiB.
    return value if sys.platform == "darwin" else value * 1024


@dataclass(frozen=True, slots=True)
class LineHomColumnLimits:
    """Hard admission limits for the exact orbit-column evaluator.

    The payload estimate counts NumPy/SciPy buffers, not Python/interpreter
    allocation.  ``rss_headroom_bytes`` is therefore added before the launch
    RSS gate.  Evaluation also checks the observed process high-water mark
    after every bounded worker batch.

    The default arithmetic-work cap intentionally refuses a full pair-354
    run: its 25,470 cycle-subgroup point orbits imply roughly 143 billion
    edge-column updates even when batching reduces physical endpoint-table
    scans.  An audit can inspect that exact preflight and raise the cap only
    after choosing a suitable run envelope.
    """

    max_workers: int = 4
    edge_chunk_size: int = 262_144
    blocks_per_worker_wave: int = 1
    max_q_matvecs: int = 1_000_000
    max_scanned_edge_records: int = 10_000_000_000
    max_edge_column_updates: int = 10_000_000_000
    max_estimated_peak_payload_bytes: int = 512 * 1024 * 1024
    max_rss_bytes: int = 768 * 1024 * 1024
    rss_headroom_bytes: int = 128 * 1024 * 1024

    def __post_init__(self) -> None:
        for name, value in (
            ("max_workers", self.max_workers),
            ("edge_chunk_size", self.edge_chunk_size),
            ("blocks_per_worker_wave", self.blocks_per_worker_wave),
            ("max_q_matvecs", self.max_q_matvecs),
            ("max_scanned_edge_records", self.max_scanned_edge_records),
            ("max_edge_column_updates", self.max_edge_column_updates),
            ("max_estimated_peak_payload_bytes", self.max_estimated_peak_payload_bytes),
            ("max_rss_bytes", self.max_rss_bytes),
            ("rss_headroom_bytes", self.rss_headroom_bytes),
        ):
            _require_int(name, value, minimum=1 if name != "rss_headroom_bytes" else 0)


@dataclass(frozen=True, slots=True)
class LineHomColumnPreflight:
    """Exact work counts and conservative memory/RSS accounting."""

    root_vertices: int
    root_edges: int
    line_vertices: int
    point_orbits: int
    modulus: int
    backend: ColumnBackend
    workers: int
    batch_size: int
    column_batches: int
    q_block_matvecs_per_batch: int
    q_block_matvecs: int
    scalar_equivalent_q_matvecs: int
    full_edge_scans_per_batch: int
    full_edge_scans: int
    scanned_edge_records: int
    edge_column_updates: int
    input_payload_bytes: int
    sparse_operator_retained_bytes: int
    sparse_build_peak_extra_bytes: int
    worker_workspace_bytes: int
    contribution_payload_bytes: int
    estimated_additional_peak_payload_bytes: int
    estimated_peak_payload_bytes: int
    observed_process_peak_rss_bytes: int
    estimated_launch_rss_bytes: int
    admitted: bool
    rejection_reasons: tuple[str, ...]
    circuit_sha256: str = Q4_CIRCUIT_SHA256

    def to_dict(self) -> dict[str, object]:
        return {
            field: list(value) if field == "rejection_reasons" else value
            for field, value in ((name, getattr(self, name)) for name in self.__dataclass_fields__)
        }


@dataclass(frozen=True, slots=True)
class LineHomColumnResult:
    """One exact modular hom-count and its deterministic orbit audit."""

    value: int
    modulus: int
    backend: ColumnBackend
    workers: int
    batch_size: int
    column_batches: int
    point_orbits: int
    q_block_matvecs: int
    scalar_equivalent_q_matvecs: int
    representative_contributions: np.ndarray
    contribution_sha256: str
    elapsed_seconds: float
    peak_rss_bytes: int
    preflight: LineHomColumnPreflight
    circuit_sha256: str = Q4_CIRCUIT_SHA256

    def __post_init__(self) -> None:
        if self.circuit_sha256 != Q4_CIRCUIT_SHA256:
            raise ValueError("result circuit digest does not identify the pinned Q4 circuit")
        contributions = np.asarray(self.representative_contributions)
        if contributions.ndim != 1 or contributions.dtype.kind not in {"i", "u"}:
            raise ValueError("representative contributions must be a one-dimensional integer array")
        if contributions.dtype.kind == "i" and contributions.size and int(contributions.min()) < 0:
            raise ValueError("representative contributions must be nonnegative")
        normalized = np.array(contributions, dtype="<u8", order="C", copy=True)
        if len(normalized) != self.point_orbits:
            raise ValueError("one contribution is required per point orbit")
        if normalized.size and int(normalized.max()) >= self.modulus:
            raise ValueError("a representative contribution is not reduced modulo the prime")
        normalized.flags.writeable = False
        object.__setattr__(self, "representative_contributions", normalized)

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "modulus": self.modulus,
            "backend": self.backend,
            "workers": self.workers,
            "batch_size": self.batch_size,
            "column_batches": self.column_batches,
            "point_orbits": self.point_orbits,
            "q_block_matvecs": self.q_block_matvecs,
            "scalar_equivalent_q_matvecs": self.scalar_equivalent_q_matvecs,
            "contribution_sha256": self.contribution_sha256,
            "elapsed_seconds": self.elapsed_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "preflight": self.preflight.to_dict(),
            "circuit_sha256": self.circuit_sha256,
        }


def _validate_problem(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    modulus: object,
    backend: object,
    workers: object,
    batch_size: object,
) -> tuple[int, ColumnBackend, int, int]:
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits instance")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point orbits were constructed for a different predecessor graph")
    checked_modulus = _validate_modulus(modulus)
    if backend not in {"numpy", "scipy"}:
        raise ValueError("backend must be 'numpy' or 'scipy'")
    checked_workers = _require_int("workers", workers, minimum=1)
    if checked_workers not in (1, 2, 4):
        raise ValueError("workers must be one of 1, 2, or 4")
    checked_batch_size = _require_int("batch_size", batch_size, minimum=1)
    if checked_batch_size not in (1, 4, 8, 16):
        raise ValueError("batch_size must be one of 1, 4, 8, or 16")
    return checked_modulus, backend, checked_workers, checked_batch_size  # type: ignore[return-value]


def _index_bytes(maximum_index: int) -> int:
    return 4 if maximum_index <= np.iinfo(np.int32).max else 8


def _sparse_memory_estimate(root: IndexedGraph) -> tuple[int, int]:
    """Return conservative retained and build-extra bytes for SciPy CSR."""

    vertices = root.order
    edges = root.edge_count
    b_nnz = 2 * edges
    q_nnz = vertices + 2 * edges
    index_bytes = _index_bytes(max(vertices, edges))
    # B uses uint8 values; Q uses uint64 coefficients.  Account for a full
    # index-width indptr even where SciPy can choose int32.
    retained_b = b_nnz * (1 + index_bytes) + (vertices + 1) * index_bytes
    retained_q = q_nnz * (8 + index_bytes) + (vertices + 1) * index_bytes
    retained = retained_b + retained_q
    # COO-style construction arrays plus the already retained opposite
    # operator.  This intentionally exceeds the implementation's usual peak.
    b_build = b_nnz * (8 + 8 + 1) + retained_b
    q_build = retained_b + q_nnz * (8 + 8 + 8) + retained_q
    return retained, max(b_build, q_build)


def preflight_line_hom_columns(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    modulus: int,
    backend: ColumnBackend = "numpy",
    workers: int = 1,
    batch_size: int = 1,
    limits: LineHomColumnLimits | None = None,
) -> LineHomColumnPreflight:
    """Return the exact work plan without constructing sparse operators.

    Invalid arithmetic is rejected immediately.  User resource limits are
    reported through ``admitted`` and ``rejection_reasons`` so a large audit
    can record the refused plan without starting evaluation.
    """

    limits = limits or LineHomColumnLimits()
    modulus, backend, workers, batch_size = _validate_problem(
        root,
        point_orbits,
        modulus=modulus,
        backend=backend,
        workers=workers,
        batch_size=batch_size,
    )
    if workers > limits.max_workers:
        raise ValueError(f"workers={workers} exceeds max_workers={limits.max_workers}")
    maximum_degree = root.max_degree
    if 2 * maximum_degree * (modulus - 1) > UINT64_MAX:
        raise ValueError("one exact Q matvec can overflow uint64")

    orbit_count = point_orbits.orbit_count
    column_batches = (orbit_count + batch_size - 1) // batch_size
    q_block_matvecs = 10 * column_batches
    scalar_equivalent_q_matvecs = 10 * orbit_count
    # Per block: B once, Q five times, and one paired B.T projection.  The
    # first one-hot seed specializes B e_m but is still charged as a full pass
    # so the physical scan estimate remains conservative: 2*(1+5+1)=14.
    edge_scans_per_batch = 14
    edge_scans = edge_scans_per_batch * column_batches
    scanned_edge_records = edge_scans * root.edge_count
    edge_column_updates = edge_scans_per_batch * orbit_count * root.edge_count

    graph_payload = int(root.endpoints.nbytes)
    orbit_payload = sum(
        int(array.nbytes)
        for array in (point_orbits.labels, point_orbits.representatives, point_orbits.sizes)
    )
    degree_payload = root.order * np.dtype(np.uint64).itemsize
    input_payload = graph_payload + orbit_payload + degree_payload
    sparse_retained, sparse_build_extra = (0, 0)
    if backend == "scipy":
        sparse_retained, sparse_build_extra = _sparse_memory_estimate(root)

    # K2/K6 are fused into U before the second power application.  At the
    # high-water a worker therefore retains at most three edge-column planes
    # (U plus F2/F6), six vertex-column planes in the Krylov/Horner phase, and
    # bounded gather/scatter temporaries.  The same bound covers SciPy's
    # two-polynomial projection stack.
    vector_bytes = np.dtype(np.uint64).itemsize
    chunk = min(limits.edge_chunk_size, max(1, root.edge_count))
    worker_workspace = (
        vector_bytes * batch_size * (3 * root.edge_count + 6 * root.order + 4 * chunk)
    )
    contribution_payload = orbit_count * vector_bytes
    evaluate_extra = sparse_retained + workers * worker_workspace + contribution_payload
    additional_peak = max(sparse_build_extra, evaluate_extra)
    estimated_peak = input_payload + additional_peak
    observed_rss = _peak_rss_bytes()
    estimated_launch_rss = max(
        estimated_peak + limits.rss_headroom_bytes,
        observed_rss + additional_peak,
    )

    reasons: list[str] = []
    if backend == "scipy":
        try:
            scipy_available = importlib.util.find_spec("scipy.sparse") is not None
        except ModuleNotFoundError:  # pragma: no cover - absent optional parent package
            scipy_available = False
        if not scipy_available:
            reasons.append("backend='scipy' requires the optional scipy package")
    if scalar_equivalent_q_matvecs > limits.max_q_matvecs:
        reasons.append(
            f"{scalar_equivalent_q_matvecs:,} scalar-equivalent Q matvecs exceed the cap "
            f"{limits.max_q_matvecs:,}"
        )
    if scanned_edge_records > limits.max_scanned_edge_records:
        reasons.append(
            f"{scanned_edge_records:,} scanned edge records exceed the cap "
            f"{limits.max_scanned_edge_records:,}"
        )
    if edge_column_updates > limits.max_edge_column_updates:
        reasons.append(
            f"{edge_column_updates:,} edge-column updates exceed the cap "
            f"{limits.max_edge_column_updates:,}"
        )
    if estimated_peak > limits.max_estimated_peak_payload_bytes:
        reasons.append(
            f"estimated peak payload {estimated_peak:,} bytes exceeds the cap "
            f"{limits.max_estimated_peak_payload_bytes:,}"
        )
    if estimated_launch_rss > limits.max_rss_bytes:
        reasons.append(
            f"estimated launch RSS {estimated_launch_rss:,} bytes exceeds the cap "
            f"{limits.max_rss_bytes:,}"
        )

    return LineHomColumnPreflight(
        root_vertices=root.order,
        root_edges=root.edge_count,
        line_vertices=root.edge_count,
        point_orbits=orbit_count,
        modulus=modulus,
        backend=backend,
        workers=workers,
        batch_size=batch_size,
        column_batches=column_batches,
        q_block_matvecs_per_batch=10,
        q_block_matvecs=q_block_matvecs,
        scalar_equivalent_q_matvecs=scalar_equivalent_q_matvecs,
        full_edge_scans_per_batch=edge_scans_per_batch,
        full_edge_scans=edge_scans,
        scanned_edge_records=scanned_edge_records,
        edge_column_updates=edge_column_updates,
        input_payload_bytes=input_payload,
        sparse_operator_retained_bytes=sparse_retained,
        sparse_build_peak_extra_bytes=sparse_build_extra,
        worker_workspace_bytes=worker_workspace,
        contribution_payload_bytes=contribution_payload,
        estimated_additional_peak_payload_bytes=additional_peak,
        estimated_peak_payload_bytes=estimated_peak,
        observed_process_peak_rss_bytes=observed_rss,
        estimated_launch_rss_bytes=estimated_launch_rss,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
    )


def _mod_add_scaled(
    left: np.ndarray,
    seed: np.ndarray,
    coefficient: int,
    modulus: int,
) -> np.ndarray:
    scaled = (seed * np.uint64(coefficient % modulus)) % np.uint64(modulus)
    left += scaled
    left %= np.uint64(modulus)
    return left


class _NumpyOperators:
    def __init__(self, root: IndexedGraph, modulus: int, chunk_size: int) -> None:
        self.endpoints = root.endpoints
        self.vertices = root.order
        self.edges = root.edge_count
        self.modulus = np.uint64(modulus)
        self.degrees = root.degrees.astype(np.uint64, copy=False)
        self.chunk_size = chunk_size

    def incidence(self, edge_vector: np.ndarray) -> np.ndarray:
        columns = edge_vector.shape[1]
        output = np.zeros((self.vertices, columns), dtype=np.uint64)
        for start in range(0, self.edges, self.chunk_size):
            stop = min(self.edges, start + self.chunk_size)
            endpoints = self.endpoints[start:stop]
            values = edge_vector[start:stop]
            np.add.at(output, endpoints[:, 0], values)
            np.add.at(output, endpoints[:, 1], values)
        output %= self.modulus
        return output

    def q_matvec(self, vertex_vector: np.ndarray) -> np.ndarray:
        output = self.degrees[:, None] * vertex_vector
        for start in range(0, self.edges, self.chunk_size):
            stop = min(self.edges, start + self.chunk_size)
            endpoints = self.endpoints[start:stop]
            left = endpoints[:, 0]
            right = endpoints[:, 1]
            np.add.at(output, left, vertex_vector[right])
            np.add.at(output, right, vertex_vector[left])
        output %= self.modulus
        return output

    def transpose_pair(
        self,
        first: np.ndarray,
        second: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        columns = first.shape[1]
        first_output = np.empty((self.edges, columns), dtype=np.uint64)
        second_output = np.empty((self.edges, columns), dtype=np.uint64)
        for start in range(0, self.edges, self.chunk_size):
            stop = min(self.edges, start + self.chunk_size)
            endpoints = self.endpoints[start:stop]
            left = endpoints[:, 0]
            right = endpoints[:, 1]
            first_output[start:stop] = first[left] + first[right]
            second_output[start:stop] = second[left] + second[right]
        first_output %= self.modulus
        second_output %= self.modulus
        return first_output, second_output


class _ScipyOperators:
    def __init__(self, root: IndexedGraph, modulus: int, _chunk_size: int) -> None:
        try:
            from scipy.sparse import coo_matrix
        except ModuleNotFoundError as error:  # pragma: no cover - optional dependency guard
            raise LineHomColumnResourceError(
                "backend='scipy' requires the optional scipy package"
            ) from error

        vertices = root.order
        edges = root.edge_count
        endpoints = root.endpoints
        incidence_rows = endpoints.ravel()
        incidence_columns = np.repeat(np.arange(edges, dtype=np.int64), 2)
        incidence_data = np.ones(2 * edges, dtype=np.uint8)
        self.incidence_matrix = coo_matrix(
            (incidence_data, (incidence_rows, incidence_columns)),
            shape=(vertices, edges),
            dtype=np.uint8,
        ).tocsr()
        del incidence_columns, incidence_data

        diagonal = np.arange(vertices, dtype=np.int64)
        q_rows = np.concatenate((diagonal, endpoints[:, 0], endpoints[:, 1]))
        q_columns = np.concatenate((diagonal, endpoints[:, 1], endpoints[:, 0]))
        q_data = np.concatenate(
            (
                root.degrees.astype(np.uint64, copy=False),
                np.ones(2 * edges, dtype=np.uint64),
            )
        )
        self.q_matrix = coo_matrix(
            (q_data, (q_rows, q_columns)),
            shape=(vertices, vertices),
            dtype=np.uint64,
        ).tocsr()
        del q_rows, q_columns, q_data
        self.vertices = vertices
        self.edges = edges
        self.modulus = np.uint64(modulus)

    def incidence(self, edge_vector: np.ndarray) -> np.ndarray:
        output = np.asarray(self.incidence_matrix @ edge_vector, dtype=np.uint64)
        output %= self.modulus
        return output

    def q_matvec(self, vertex_vector: np.ndarray) -> np.ndarray:
        output = np.asarray(self.q_matrix @ vertex_vector, dtype=np.uint64)
        output %= self.modulus
        return output

    def transpose_pair(
        self,
        first: np.ndarray,
        second: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        stacked = np.column_stack((first, second))
        output = np.asarray(self.incidence_matrix.T @ stacked, dtype=np.uint64)
        output %= self.modulus
        columns = first.shape[1]
        return output[:, :columns], output[:, columns:]


OperatorFactory = Callable[[IndexedGraph, int, int], _NumpyOperators | _ScipyOperators]


def _operators(
    root: IndexedGraph,
    modulus: int,
    backend: ColumnBackend,
    chunk_size: int,
) -> _NumpyOperators | _ScipyOperators:
    factory: OperatorFactory = _NumpyOperators if backend == "numpy" else _ScipyOperators
    return factory(root, modulus, chunk_size)


def _line_power_pair_from_seed(
    operators: _NumpyOperators | _ScipyOperators,
    seed: np.ndarray,
    edge_vector: np.ndarray | None,
    *,
    unit_edges: np.ndarray | None,
    modulus: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply ``X^2`` and ``X^6`` with exactly five shared Q matvecs."""

    q_one = operators.q_matvec(seed)  # Q s: first shared Krylov vector.
    p_two = np.array(q_one, copy=True)
    _mod_add_scaled(p_two, seed, -4, modulus)

    # Horner evaluation of P6 uses q_one and four further Q matvecs.
    p_six = np.array(q_one, copy=True)
    _mod_add_scaled(p_six, seed, -12, modulus)
    for coefficient in (60, -160, 240, -192):
        p_six = operators.q_matvec(p_six)
        _mod_add_scaled(p_six, seed, coefficient, modulus)

    power_two, power_six = operators.transpose_pair(p_two, p_six)
    modulus_word = np.uint64(modulus)
    if edge_vector is None:
        if unit_edges is None or len(unit_edges) != seed.shape[1]:
            raise AssertionError("a one-hot seed block needs one unit edge per column")
        columns = np.arange(seed.shape[1], dtype=np.int64)
        power_two[unit_edges, columns] = (
            power_two[unit_edges, columns] + np.uint64(4)
        ) % modulus_word
        power_six[unit_edges, columns] = (
            power_six[unit_edges, columns] + np.uint64(64)
        ) % modulus_word
    else:
        power_two += np.uint64(4) * edge_vector
        power_two %= modulus_word
        power_six += np.uint64(64) * edge_vector
        power_six %= modulus_word
    return power_two, power_six


def _modular_column_sums(values: np.ndarray, modulus: int, chunk_size: int) -> np.ndarray:
    if values.ndim != 2:
        raise AssertionError("column sum input must be a matrix")
    totals = np.zeros(values.shape[1], dtype=np.uint64)
    if values.shape[0] == 0:
        return totals
    safe_chunk = max(1, UINT64_MAX // (modulus - 1))
    step = min(chunk_size, safe_chunk)
    modulus_word = np.uint64(modulus)
    for start in range(0, values.shape[0], step):
        stop = min(values.shape[0], start + step)
        subtotal = np.sum(values[start:stop], axis=0, dtype=np.uint64)
        subtotal %= modulus_word
        totals += subtotal
        totals %= modulus_word
    return totals


def _representative_block_contributions(
    representatives: np.ndarray,
    operators: _NumpyOperators | _ScipyOperators,
    root: IndexedGraph,
    modulus: int,
    chunk_size: int,
) -> np.ndarray:
    block_size = len(representatives)
    columns = np.arange(block_size, dtype=np.int64)
    endpoints = root.endpoints[representatives]
    seed = np.zeros((root.order, block_size), dtype=np.uint64)
    seed[endpoints[:, 0], columns] = 1
    seed[endpoints[:, 1], columns] = 1
    kernel_two, kernel_six = _line_power_pair_from_seed(
        operators,
        seed,
        None,
        unit_edges=representatives,
        modulus=modulus,
    )

    modulus_word = np.uint64(modulus)
    diagonal = np.array(kernel_six[representatives, columns], copy=True)
    kernel = np.empty((root.edge_count, block_size), dtype=np.uint64)
    for start in range(0, root.edge_count, chunk_size):
        stop = min(root.edge_count, start + chunk_size)
        np.multiply(
            kernel_six[start:stop],
            kernel_six[start:stop],
            out=kernel[start:stop],
        )
        kernel[start:stop] %= modulus_word
        np.multiply(kernel[start:stop], kernel_two[start:stop], out=kernel[start:stop])
        kernel[start:stop] %= modulus_word
    # K2 and K6 are no longer needed after U and diag(K6) are available.
    del kernel_two, kernel_six

    kernel_seed = operators.incidence(kernel)
    factor_two, factor_six = _line_power_pair_from_seed(
        operators,
        kernel_seed,
        kernel,
        unit_edges=None,
        modulus=modulus,
    )
    del kernel, kernel_seed
    for start in range(0, root.edge_count, chunk_size):
        stop = min(root.edge_count, start + chunk_size)
        np.multiply(
            factor_six[start:stop],
            factor_six[start:stop],
            out=factor_six[start:stop],
        )
        factor_six[start:stop] %= modulus_word
        np.multiply(
            factor_six[start:stop],
            factor_two[start:stop],
            out=factor_six[start:stop],
        )
        factor_six[start:stop] %= modulus_word
        np.multiply(factor_six[start:stop], diagonal[None, :], out=factor_six[start:stop])
        factor_six[start:stop] %= modulus_word
    del factor_two
    return _modular_column_sums(factor_six, modulus, chunk_size)


def _contribution_digest(
    point_orbits: LinePointOrbits,
    contributions: np.ndarray,
    modulus: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([modulus, len(contributions)], dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.representatives, dtype="<u8").tobytes())
    digest.update(np.asarray(point_orbits.sizes, dtype="<u8").tobytes())
    digest.update(np.asarray(contributions, dtype="<u8").tobytes())
    return digest.hexdigest()


def evaluate_line_hom_columns(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    *,
    modulus: int,
    backend: ColumnBackend = "numpy",
    workers: int = 1,
    batch_size: int = 1,
    limits: LineHomColumnLimits | None = None,
) -> LineHomColumnResult:
    """Evaluate the pinned Q4 circuit exactly modulo ``modulus``.

    The returned count is the full circuit value on ``L(root)``.  Worker
    parallelism is over independent column blocks.  At most
    ``workers * blocks_per_worker_wave`` tasks are live, and result slots are
    fixed by orbit index, so batch sizes 1/4/8/16 and 1/2/4-worker executions
    are bit-for-bit deterministic.
    """

    limits = limits or LineHomColumnLimits()
    plan = preflight_line_hom_columns(
        root,
        point_orbits,
        modulus=modulus,
        backend=backend,
        workers=workers,
        batch_size=batch_size,
        limits=limits,
    )
    if not plan.admitted:
        raise LineHomColumnResourceError("; ".join(plan.rejection_reasons))
    started = perf_counter()
    operators = _operators(root, modulus, backend, limits.edge_chunk_size)
    if _peak_rss_bytes() > limits.max_rss_bytes:
        raise LineHomColumnResourceError(
            "live process RSS exceeded the cap while building operators"
        )

    representatives = point_orbits.representatives.astype(np.int64, copy=False)
    contributions = np.empty(point_orbits.orbit_count, dtype=np.uint64)

    def evaluate_block(start: int) -> tuple[int, np.ndarray]:
        stop = min(point_orbits.orbit_count, start + batch_size)
        values = _representative_block_contributions(
            representatives[start:stop],
            operators,
            root,
            modulus,
            limits.edge_chunk_size,
        )
        return start, values

    block_starts = tuple(range(0, point_orbits.orbit_count, batch_size))
    wave_width = workers * limits.blocks_per_worker_wave
    if workers == 1:
        for wave_start in range(0, len(block_starts), wave_width):
            wave_stop = min(len(block_starts), wave_start + wave_width)
            for block_start in block_starts[wave_start:wave_stop]:
                start, values = evaluate_block(block_start)
                contributions[start : start + len(values)] = values
            if _peak_rss_bytes() > limits.max_rss_bytes:
                raise LineHomColumnResourceError(
                    "live process RSS exceeded the cap during evaluation"
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for wave_start in range(0, len(block_starts), wave_width):
                wave_stop = min(len(block_starts), wave_start + wave_width)
                for start, values in executor.map(
                    evaluate_block,
                    block_starts[wave_start:wave_stop],
                ):
                    contributions[start : start + len(values)] = values
                if _peak_rss_bytes() > limits.max_rss_bytes:
                    raise LineHomColumnResourceError(
                        "live process RSS exceeded the cap during evaluation"
                    )

    total = 0
    for contribution, size in zip(contributions, point_orbits.sizes, strict=True):
        total = (total + int(contribution) * int(size)) % modulus
    digest = _contribution_digest(point_orbits, contributions, modulus)
    return LineHomColumnResult(
        value=total,
        modulus=modulus,
        backend=backend,
        workers=workers,
        batch_size=batch_size,
        column_batches=plan.column_batches,
        point_orbits=point_orbits.orbit_count,
        q_block_matvecs=plan.q_block_matvecs,
        scalar_equivalent_q_matvecs=plan.scalar_equivalent_q_matvecs,
        representative_contributions=contributions,
        contribution_sha256=digest,
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        preflight=plan,
    )
