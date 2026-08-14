"""Exact sparse transport to a neighbor of an attached six-cycle.

Let ``h(m)`` be a rooted homomorphism count for a pattern core attached at
``m``.  After attaching a six-cycle at ``m`` and choosing a neighbor ``z`` of
``m`` on that cycle as the new root, the rooted count is

``g(z) = sum_m A[z,m] * A^5[z,m] * h(m)``.

Only neighbors of ``z`` contribute.  On a line-graph host those neighbors are
enumerated directly from the predecessor incidence carrier, while the needed
``A^5`` columns use the same exact native path recurrence as the frozen PHC
backend.  No dense host matrix or pair table is materialized.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MAX_NATIVE_COLUMNS,
    MODULUS,
    CompiledNativeBank,
    NativeBankResourceError,
    NativeKernels,
    _checked_residue_array,
    _line_power_family,
    _peak_rss_bytes,
    build_native_carrier,
)
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_column import UINT64_MAX, _endpoint_digest
from ilg_tower.line_pair_round import LinePointOrbits


@dataclass(frozen=True, slots=True)
class CycleNeighborLimits:
    max_support_updates: int = 100_000_000
    max_edge_column_updates: int = 10_000_000_000
    max_estimated_payload_bytes: int = 256 * 1024**2
    max_rss_bytes: int = 896 * 1024**2
    rss_headroom_bytes: int = 96 * 1024**2

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            minimum = 0 if name == "rss_headroom_bytes" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class CycleNeighborPlan:
    root_vertices: int
    host_vertices: int
    point_orbits: int
    candidates: int
    batch_size: int
    workers: int
    column_batches: int
    q_block_calls: int
    q_scalar_matvecs: int
    edge_column_updates: int
    adjacent_support_entries: int
    support_updates: int
    maximum_line_degree_at_representative: int
    source_payload_bytes: int
    carrier_retained_bytes: int
    evaluator_vector_bytes: int
    output_payload_bytes: int
    estimated_payload_bytes: int
    observed_peak_rss_bytes: int
    estimated_launch_rss_bytes: int
    admitted: bool
    rejection_reasons: tuple[str, ...]
    binding_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in (
                (field, getattr(self, field)) for field in self.__dataclass_fields__
            )
        }


@dataclass(frozen=True, slots=True)
class CycleNeighborResult:
    values: np.ndarray
    contributions: np.ndarray
    contribution_sha256: str
    elapsed_seconds: float
    peak_rss_bytes: int
    plan: CycleNeighborPlan
    native_build_sha256: str

    def __post_init__(self) -> None:
        values = _checked_residue_array(self.values, name="cycle-neighbor totals")
        contributions = _checked_residue_array(
            self.contributions, name="cycle-neighbor contributions"
        )
        if values.shape != (self.plan.candidates,):
            raise ValueError("cycle-neighbor totals have the wrong shape")
        if contributions.shape != (self.plan.candidates, self.plan.point_orbits):
            raise ValueError("cycle-neighbor contributions have the wrong shape")
        normalized_values = np.asarray(values, dtype="<u4", order="C")
        normalized_contributions = np.asarray(contributions, dtype="<u4", order="C")
        normalized_values.flags.writeable = False
        normalized_contributions.flags.writeable = False
        object.__setattr__(self, "values", normalized_values)
        object.__setattr__(self, "contributions", normalized_contributions)


@dataclass(frozen=True, slots=True)
class SixCycleRootsResult:
    """Attachment-rooted and adjacent-cycle-rooted rows from one path pass."""

    attachment_values: np.ndarray
    attachment_contributions: np.ndarray
    attachment_contribution_sha256: str
    neighbor_values: np.ndarray
    neighbor_contributions: np.ndarray
    neighbor_contribution_sha256: str
    elapsed_seconds: float
    peak_rss_bytes: int
    plan: CycleNeighborPlan
    native_build_sha256: str

    def __post_init__(self) -> None:
        for name in ("attachment_values", "neighbor_values"):
            value = _checked_residue_array(getattr(self, name), name=name)
            if value.shape != (self.plan.candidates,):
                raise ValueError(f"{name} has the wrong shape")
            normalized = np.asarray(value, dtype="<u4", order="C")
            normalized.flags.writeable = False
            object.__setattr__(self, name, normalized)
        for name in ("attachment_contributions", "neighbor_contributions"):
            value = _checked_residue_array(getattr(self, name), name=name)
            if value.shape != (self.plan.candidates, self.plan.point_orbits):
                raise ValueError(f"{name} has the wrong shape")
            normalized = np.asarray(value, dtype="<u4", order="C")
            normalized.flags.writeable = False
            object.__setattr__(self, name, normalized)


def _validate(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    core_contributions: object,
    *,
    binding_sha256: str,
    batch_size: int,
    workers: int,
) -> np.ndarray:
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if not isinstance(point_orbits, LinePointOrbits):
        raise TypeError("point_orbits must be a LinePointOrbits")
    if (
        point_orbits.root_order != root.order
        or point_orbits.line_order != root.edge_count
        or point_orbits.root_endpoints_sha256 != _endpoint_digest(root)
    ):
        raise ValueError("point orbits are bound to another predecessor graph")
    values = _checked_residue_array(core_contributions, name="theta-core contributions")
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != point_orbits.orbit_count:
        raise ValueError("theta-core contributions must have shape (candidates, point_orbits)")
    if type(batch_size) is not int or batch_size not in (4, 8, 16):
        raise ValueError("batch_size must be one of 4, 8, or 16")
    if type(workers) is not int or workers not in (1, 2, 4):
        raise ValueError("workers must be one of 1, 2, or 4")
    if batch_size > MAX_NATIVE_COLUMNS:
        raise ValueError("batch_size exceeds the native column cap")
    if not isinstance(binding_sha256, str) or len(binding_sha256) != 64:
        raise ValueError("binding_sha256 must be a SHA-256 digest")
    try:
        bytes.fromhex(binding_sha256)
    except ValueError as error:
        raise ValueError("binding_sha256 must be a SHA-256 digest") from error
    return np.ascontiguousarray(values, dtype=np.uint32)


def _line_degrees_at_representatives(
    root: IndexedGraph, point_orbits: LinePointOrbits
) -> np.ndarray:
    degrees = np.bincount(root.endpoints.ravel(), minlength=root.order).astype(np.uint64)
    endpoints = root.endpoints[point_orbits.representatives.astype(np.int64)]
    output = degrees[endpoints[:, 0]] + degrees[endpoints[:, 1]] - 2
    return np.asarray(output, dtype=np.uint64)


def preflight_cycle_neighbor_reroot(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    core_contributions: object,
    *,
    binding_sha256: str,
    batch_size: int,
    workers: int,
    limits: CycleNeighborLimits | None = None,
    observed_peak_rss_bytes: int | None = None,
) -> CycleNeighborPlan:
    """Return a fail-closed work and memory plan for the sparse reroot pass."""

    limits = limits or CycleNeighborLimits()
    core = _validate(
        root,
        point_orbits,
        core_contributions,
        binding_sha256=binding_sha256,
        batch_size=batch_size,
        workers=workers,
    )
    candidates = core.shape[0]
    orbits = point_orbits.orbit_count
    batches = (orbits + batch_size - 1) // batch_size
    line_degrees = _line_degrees_at_representatives(root, point_orbits)
    adjacent_entries = int(line_degrees.astype(object).sum())
    maximum_line_degree = int(line_degrees.max(initial=0))
    support_updates = candidates * adjacent_entries
    q_block_calls = 4 * batches
    q_scalar_matvecs = 4 * orbits
    # Four Q recurrences visit both endpoint incidences; the unpadded native
    # terminal A^5 transpose visits each predecessor edge once.
    edge_column_updates = root.edge_count * orbits * (2 * 4 + 1)

    source_payload = (
        int(root.endpoints.nbytes)
        + int(point_orbits.labels.nbytes)
        + int(point_orbits.representatives.nbytes)
        + int(point_orbits.sizes.nbytes)
        + int(core.nbytes)
    )
    carrier_retained = 24 * root.edge_count + 12 * root.order + 8
    # One A^5 edge plane, three vertex planes, and a bounded candidate-by-
    # neighbor gather for each representative in the current block.
    evaluator_vectors = 4 * batch_size * (root.edge_count + 3 * root.order) + 8 * candidates * max(
        1, maximum_line_degree
    )
    output_payload = 4 * candidates * orbits
    estimated_payload = source_payload + carrier_retained + evaluator_vectors + output_payload
    observed = _peak_rss_bytes() if observed_peak_rss_bytes is None else observed_peak_rss_bytes
    incremental = carrier_retained + evaluator_vectors + output_payload
    estimated_launch = max(
        estimated_payload + limits.rss_headroom_bytes,
        observed + incremental + limits.rss_headroom_bytes,
    )
    reasons: list[str] = []
    if maximum_line_degree * (MODULUS - 1) ** 2 > UINT64_MAX:
        reasons.append("one exact sparse transport dot product can overflow uint64")
    if support_updates > limits.max_support_updates:
        reasons.append(
            f"{support_updates:,} support updates exceed cap {limits.max_support_updates:,}"
        )
    if edge_column_updates > limits.max_edge_column_updates:
        reasons.append(
            f"{edge_column_updates:,} edge-column updates exceed cap "
            f"{limits.max_edge_column_updates:,}"
        )
    if estimated_payload > limits.max_estimated_payload_bytes:
        reasons.append(
            f"estimated payload {estimated_payload:,} exceeds cap "
            f"{limits.max_estimated_payload_bytes:,}"
        )
    if estimated_launch >= limits.max_rss_bytes:
        reasons.append(
            f"estimated launch RSS {estimated_launch:,} reaches or exceeds cap "
            f"{limits.max_rss_bytes:,}"
        )
    return CycleNeighborPlan(
        root_vertices=root.order,
        host_vertices=root.edge_count,
        point_orbits=orbits,
        candidates=candidates,
        batch_size=batch_size,
        workers=workers,
        column_batches=batches,
        q_block_calls=q_block_calls,
        q_scalar_matvecs=q_scalar_matvecs,
        edge_column_updates=edge_column_updates,
        adjacent_support_entries=adjacent_entries,
        support_updates=support_updates,
        maximum_line_degree_at_representative=maximum_line_degree,
        source_payload_bytes=source_payload,
        carrier_retained_bytes=carrier_retained,
        evaluator_vector_bytes=evaluator_vectors,
        output_payload_bytes=output_payload,
        estimated_payload_bytes=estimated_payload,
        observed_peak_rss_bytes=observed,
        estimated_launch_rss_bytes=estimated_launch,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
        binding_sha256=binding_sha256,
    )


def preflight_six_cycle_roots(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    core_contributions: object,
    *,
    binding_sha256: str,
    batch_size: int,
    workers: int,
    limits: CycleNeighborLimits | None = None,
    observed_peak_rss_bytes: int | None = None,
) -> CycleNeighborPlan:
    """Preflight the fused ``A^5`` neighbor and ``diag(A^6)`` attachment pass."""

    limits = limits or CycleNeighborLimits()
    base = preflight_cycle_neighbor_reroot(
        root,
        point_orbits,
        core_contributions,
        binding_sha256=binding_sha256,
        batch_size=batch_size,
        workers=workers,
        limits=limits,
        observed_peak_rss_bytes=observed_peak_rss_bytes,
    )
    q_block_calls = 5 * base.column_batches
    q_scalar_matvecs = 5 * base.point_orbits
    # Five Q recurrences visit both incidences, followed by one unpadded edge
    # sweep for each of the A^5 and A^6 projections.
    edge_column_updates = root.edge_count * base.point_orbits * (2 * 5 + 2)
    extra_edge_plane = 4 * batch_size * root.edge_count
    second_output = 4 * base.candidates * base.point_orbits
    transient_u32_gather = 4 * base.candidates * base.maximum_line_degree_at_representative
    fused_increment = extra_edge_plane + second_output + transient_u32_gather
    evaluator_vectors = base.evaluator_vector_bytes + extra_edge_plane + transient_u32_gather
    output_payload = base.output_payload_bytes + second_output
    estimated_payload = base.estimated_payload_bytes + fused_increment
    estimated_launch = base.estimated_launch_rss_bytes + fused_increment
    reasons = [
        reason
        for reason in base.rejection_reasons
        if "edge-column updates" not in reason
        and "estimated payload" not in reason
        and "estimated launch RSS" not in reason
    ]
    if edge_column_updates > limits.max_edge_column_updates:
        reasons.append(
            f"{edge_column_updates:,} edge-column updates exceed cap "
            f"{limits.max_edge_column_updates:,}"
        )
    if estimated_payload > limits.max_estimated_payload_bytes:
        reasons.append(
            f"estimated payload {estimated_payload:,} exceeds cap "
            f"{limits.max_estimated_payload_bytes:,}"
        )
    if estimated_launch >= limits.max_rss_bytes:
        reasons.append(
            f"estimated launch RSS {estimated_launch:,} reaches or exceeds cap "
            f"{limits.max_rss_bytes:,}"
        )
    return replace(
        base,
        q_block_calls=q_block_calls,
        q_scalar_matvecs=q_scalar_matvecs,
        edge_column_updates=edge_column_updates,
        evaluator_vector_bytes=evaluator_vectors,
        output_payload_bytes=output_payload,
        estimated_payload_bytes=estimated_payload,
        estimated_launch_rss_bytes=estimated_launch,
        admitted=not reasons,
        rejection_reasons=tuple(reasons),
    )


def _neighbors(carrier: object, edge: int) -> np.ndarray:
    endpoints = carrier.endpoints[edge]
    pieces = []
    for vertex in endpoints:
        start = int(carrier.offsets[int(vertex)])
        stop = int(carrier.offsets[int(vertex) + 1])
        pieces.append(carrier.incident_edges[start:stop])
    values = np.concatenate(pieces).astype(np.int64, copy=False)
    values = values[values != edge]
    if len(values) != len(np.unique(values)):
        raise AssertionError("a simple predecessor graph produced duplicate line neighbors")
    return values


def _contribution_sha256(
    binding_sha256: str,
    point_orbits: LinePointOrbits,
    contributions: np.ndarray,
) -> str:
    digest = hashlib.sha256(b"ilg-tower/cycle-neighbor-reroot/v1\0")
    digest.update(bytes.fromhex(binding_sha256))
    digest.update(np.asarray([MODULUS, *contributions.shape], dtype="<u8").tobytes())
    digest.update(bytes.fromhex(point_orbits.digest))
    digest.update(np.asarray(contributions, dtype="<u4", order="C").tobytes())
    return digest.hexdigest()


def evaluate_cycle_neighbor_reroot(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    core_contributions: object,
    *,
    binding_sha256: str,
    compiled: CompiledNativeBank,
    batch_size: int,
    workers: int,
    limits: CycleNeighborLimits | None = None,
) -> CycleNeighborResult:
    """Move all attachment-root rows one edge around an attached six-cycle."""

    limits = limits or CycleNeighborLimits()
    core = _validate(
        root,
        point_orbits,
        core_contributions,
        binding_sha256=binding_sha256,
        batch_size=batch_size,
        workers=workers,
    )
    plan = preflight_cycle_neighbor_reroot(
        root,
        point_orbits,
        core,
        binding_sha256=binding_sha256,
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
    representatives = point_orbits.representatives.astype(np.int64, copy=False)
    labels = point_orbits.labels.astype(np.int64, copy=False)
    contributions = np.empty((core.shape[0], point_orbits.orbit_count), dtype=np.uint32)
    for block_start in range(0, point_orbits.orbit_count, batch_size):
        block_stop = min(point_orbits.orbit_count, block_start + batch_size)
        block_representatives = representatives[block_start:block_stop]
        width = len(block_representatives)
        columns = np.arange(width, dtype=np.int64)
        endpoints = carrier.endpoints[block_representatives]
        seed = np.zeros((carrier.vertices, width), dtype=np.uint32)
        seed[endpoints[:, 0], columns] = 1
        seed[endpoints[:, 1], columns] = 1
        power_five = _line_power_family(
            kernels,
            seed,
            None,
            unit_edges=block_representatives,
            powers=(5,),
        )[5]
        del seed
        for local_column, representative in enumerate(block_representatives):
            neighbors = _neighbors(carrier, int(representative))
            weights = power_five[neighbors, local_column].astype(np.uint64)
            rooted_values = core[:, labels[neighbors]].astype(np.uint64)
            totals = rooted_values @ weights
            contributions[:, block_start + local_column] = np.asarray(
                totals % MODULUS, dtype=np.uint32
            )
        del power_five
        kernels.check_rss()

    totals = np.zeros(core.shape[0], dtype=np.uint64)
    for orbit_index, orbit_size in enumerate(point_orbits.sizes):
        scaled = contributions[:, orbit_index].astype(np.uint64) * (int(orbit_size) % MODULUS)
        totals += scaled % MODULUS
        totals %= MODULUS
    return CycleNeighborResult(
        values=np.asarray(totals, dtype=np.uint32),
        contributions=contributions,
        contribution_sha256=_contribution_sha256(binding_sha256, point_orbits, contributions),
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        plan=plan,
        native_build_sha256=compiled.build_receipt.binding_sha256,
    )


def evaluate_six_cycle_roots(
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    core_contributions: object,
    *,
    binding_sha256: str,
    compiled: CompiledNativeBank,
    batch_size: int,
    workers: int,
    limits: CycleNeighborLimits | None = None,
) -> SixCycleRootsResult:
    """Evaluate both useful roots of the same attached-six-cycle patterns.

    The attachment-rooted row is ``diag(A^6) * h``.  The genuinely new root
    one step around the cycle is ``(A hadamard A^5) * h``.  Computing powers
    five and six in one Krylov family shares every preceding recurrence.
    """

    limits = limits or CycleNeighborLimits()
    core = _validate(
        root,
        point_orbits,
        core_contributions,
        binding_sha256=binding_sha256,
        batch_size=batch_size,
        workers=workers,
    )
    plan = preflight_six_cycle_roots(
        root,
        point_orbits,
        core,
        binding_sha256=binding_sha256,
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
    representatives = point_orbits.representatives.astype(np.int64, copy=False)
    labels = point_orbits.labels.astype(np.int64, copy=False)
    shape = (core.shape[0], point_orbits.orbit_count)
    attachment = np.empty(shape, dtype=np.uint32)
    neighbor = np.empty(shape, dtype=np.uint32)
    for block_start in range(0, point_orbits.orbit_count, batch_size):
        block_stop = min(point_orbits.orbit_count, block_start + batch_size)
        block_representatives = representatives[block_start:block_stop]
        width = len(block_representatives)
        columns = np.arange(width, dtype=np.int64)
        endpoints = carrier.endpoints[block_representatives]
        seed = np.zeros((carrier.vertices, width), dtype=np.uint32)
        seed[endpoints[:, 0], columns] = 1
        seed[endpoints[:, 1], columns] = 1
        powers = _line_power_family(
            kernels,
            seed,
            None,
            unit_edges=block_representatives,
            powers=(5, 6),
        )
        del seed
        diagonal_six = powers[6][block_representatives, columns].astype(np.uint64)
        attachment[:, block_start:block_stop] = np.asarray(
            (core[:, block_start:block_stop].astype(np.uint64) * diagonal_six[None, :]) % MODULUS,
            dtype=np.uint32,
        )
        for local_column, representative in enumerate(block_representatives):
            neighbors = _neighbors(carrier, int(representative))
            weights = powers[5][neighbors, local_column].astype(np.uint64)
            rooted_values = core[:, labels[neighbors]].astype(np.uint64)
            totals = rooted_values @ weights
            neighbor[:, block_start + local_column] = np.asarray(totals % MODULUS, dtype=np.uint32)
        del powers
        kernels.check_rss()

    def totals(contributions: np.ndarray) -> np.ndarray:
        output = np.zeros(core.shape[0], dtype=np.uint64)
        for orbit_index, orbit_size in enumerate(point_orbits.sizes):
            scaled = contributions[:, orbit_index].astype(np.uint64) * (int(orbit_size) % MODULUS)
            output += scaled % MODULUS
            output %= MODULUS
        return np.asarray(output, dtype=np.uint32)

    attachment_binding = hashlib.sha256(
        b"attachment-root\0" + bytes.fromhex(binding_sha256)
    ).hexdigest()
    neighbor_binding = hashlib.sha256(
        b"cycle-neighbor-root\0" + bytes.fromhex(binding_sha256)
    ).hexdigest()
    return SixCycleRootsResult(
        attachment_values=totals(attachment),
        attachment_contributions=attachment,
        attachment_contribution_sha256=_contribution_sha256(
            attachment_binding, point_orbits, attachment
        ),
        neighbor_values=totals(neighbor),
        neighbor_contributions=neighbor,
        neighbor_contribution_sha256=_contribution_sha256(neighbor_binding, point_orbits, neighbor),
        elapsed_seconds=perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
        plan=plan,
        native_build_sha256=compiled.build_receipt.binding_sha256,
    )


def dense_cycle_neighbor_reference(
    adjacency: np.ndarray,
    core_values: np.ndarray,
    *,
    modulus: int = MODULUS,
) -> np.ndarray:
    """Small-host exact oracle: ``(A hadamard A^5) @ h`` for columnwise ``h``."""

    matrix = np.asarray(adjacency, dtype=object)
    values = np.asarray(core_values, dtype=object)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if values.ndim != 2 or values.shape[1] != matrix.shape[0]:
        raise ValueError("core_values must have one column per host vertex")
    fifth = np.linalg.matrix_power(matrix, 5)
    transported = values @ (matrix * fifth).T
    output = np.asarray(transported, dtype=np.int64) % modulus
    return np.asarray(output, dtype=np.uint32)
