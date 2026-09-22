"""Collision-safe exact paper-``k`` WL on iterated line graphs.

Conventions
-----------
The project follows the paper convention used throughout the ILG work:
paper ``k``-WL is implemented by folklore WL on ordered tuples of arity
``k - 1``.  In particular, paper 3-WL is the pair-state 2-FWL algorithm.

All comparisons refine the two graphs jointly, in one color namespace.  A
round signature is stored as exact bytes and used as a dictionary key.  Python
may hash that key to locate a bucket, but key equality is always checked, so a
hash collision can never identify unequal refinement signatures.
"""

from __future__ import annotations

import struct
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from hashlib import blake2b
from typing import Literal

import numpy as np

from .coherent import (
    PairKernelConfig,
    PairRoundResult,
    PairSignatureLimitError,
    estimate_pair_workspace_bytes,
    refine_joint_pair_round,
    select_pair_backend,
)
from .graphs import (
    Edge,
    GraphResourceError,
    GraphStats,
    IndexedGraph,
    LineGraphLimits,
    index_graph,
    iterated_line_graph,
    line_graph_once,
)
from .growth import FWLResourceEstimate, estimate_fwl_resources

UINT64_MAX = int(np.iinfo(np.uint64).max)
BACKEND = "joint-exact-adaptive-fwl"
RefinementBackend = Literal["production", "shared-multiset"]
_SHARED_TILE_BYTES = 1024 * 1024
EXACTNESS = (
    "exact joint count tables or exact sorted multisets with full byte-key "
    "equality; unequal signatures never merge on hash collision"
)


class ResourceLimitError(RuntimeError):
    """An exact refinement request exceeds an explicit hard resource limit."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _capped_power(base: int, exponent: int, cap: int) -> int:
    """Return ``base**exponent`` or ``cap + 1`` without huge intermediates."""

    if base == 0:
        return 0
    if base == 1 or exponent == 0:
        return 1
    result = 1
    factor = base
    remaining = exponent
    while remaining:
        if remaining & 1:
            if result > cap // factor:
                return cap + 1
            result *= factor
        remaining >>= 1
        if remaining:
            factor = cap + 1 if factor > cap // factor else factor * factor
    return result


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    """Construction and exact-refinement limits.

    Set an individual field to ``None`` to disable that guard.  The defaults
    are deliberately conservative for an exact Python reference backend.
    """

    max_vertices: int | None = 250_000
    max_edges: int | None = 8_000_000
    max_states: int | None = 5_000_000
    max_color_lookups_per_round: int | None = 500_000_000
    max_atomic_checks: int | None = 10_000_000
    max_signature_bytes: int | None = 512 * 1024 * 1024
    max_recorded_histogram_entries: int | None = 4_096
    memory_budget_mb: int | None = 2048

    def __post_init__(self) -> None:
        for name, value in (
            ("max_vertices", self.max_vertices),
            ("max_edges", self.max_edges),
            ("max_states", self.max_states),
            (
                "max_color_lookups_per_round",
                self.max_color_lookups_per_round,
            ),
            ("max_atomic_checks", self.max_atomic_checks),
            ("max_signature_bytes", self.max_signature_bytes),
            (
                "max_recorded_histogram_entries",
                self.max_recorded_histogram_entries,
            ),
            ("memory_budget_mb", self.memory_budget_mb),
        ):
            if value is not None:
                _require_int(name, value)

    @property
    def line_graph_limits(self) -> LineGraphLimits:
        return LineGraphLimits(
            max_vertices=self.max_vertices,
            max_edges=self.max_edges,
        )


Histogram = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class RoundRecord:
    round_index: int
    colors: int
    distinguished: bool
    left_histogram: Histogram
    right_histogram: Histogram
    left_histogram_classes: int
    right_histogram_classes: int
    left_state_count: int
    right_state_count: int
    left_histogram_digest: str
    right_histogram_digest: str
    incoming_colors: int | None = None
    pair_kernel: str = "atomic"
    count_accumulator: str | None = None
    pair_row_chunk_size: int | None = None
    estimated_pair_workspace_bytes: int = 0
    pair_route_reason: str = "atomic"
    unique_signature_bytes: int = 0

    @property
    def left_histogram_complete(self) -> bool:
        return len(self.left_histogram) == self.left_histogram_classes

    @property
    def right_histogram_complete(self) -> bool:
        return len(self.right_histogram) == self.right_histogram_classes

    @property
    def histograms_complete(self) -> bool:
        return self.left_histogram_complete and self.right_histogram_complete

    @property
    def round(self) -> int:
        """Compatibility alias used by earlier experiment records."""

        return self.round_index

    def to_dict(self) -> dict[str, object]:
        return {
            "round": self.round_index,
            "colors": self.colors,
            "distinguished": self.distinguished,
            "left_histogram": [list(item) for item in self.left_histogram],
            "right_histogram": [list(item) for item in self.right_histogram],
            "left_histogram_classes": self.left_histogram_classes,
            "right_histogram_classes": self.right_histogram_classes,
            "left_state_count": self.left_state_count,
            "right_state_count": self.right_state_count,
            "left_histogram_digest": self.left_histogram_digest,
            "right_histogram_digest": self.right_histogram_digest,
            "left_histogram_complete": self.left_histogram_complete,
            "right_histogram_complete": self.right_histogram_complete,
            "incoming_colors": self.incoming_colors,
            "pair_kernel": self.pair_kernel,
            "count_accumulator": self.count_accumulator,
            "pair_row_chunk_size": self.pair_row_chunk_size,
            "estimated_pair_workspace_bytes": self.estimated_pair_workspace_bytes,
            "pair_route_reason": self.pair_route_reason,
            "unique_signature_bytes": self.unique_signature_bytes,
        }


@dataclass(frozen=True, slots=True)
class WLComparisonResult:
    paper_k: int
    arity: int
    left_order: int
    right_order: int
    distinguished: bool
    stable: bool
    first_separating_round: int | None
    round_trace: tuple[RoundRecord, ...]
    stop_reason: str
    backend: str = BACKEND

    @property
    def rounds_executed(self) -> int:
        return self.round_trace[-1].round_index if self.round_trace else 0

    @property
    def left_signature(self) -> tuple[Histogram, ...]:
        """Bounded comparison-local diagnostic trace for the left graph."""

        return tuple(record.left_histogram for record in self.round_trace)

    @property
    def right_signature(self) -> tuple[Histogram, ...]:
        """Bounded comparison-local diagnostic trace for the right graph."""

        return tuple(record.right_histogram for record in self.round_trace)

    @property
    def recorded_signatures_complete(self) -> bool:
        """Whether every diagnostic histogram was retained in full."""

        return all(record.histograms_complete for record in self.round_trace)

    def to_dict(self) -> dict[str, object]:
        return {
            "paper_k": self.paper_k,
            "arity": self.arity,
            "left_order": self.left_order,
            "right_order": self.right_order,
            "distinguished": self.distinguished,
            "stable": self.stable,
            "first_separating_round": self.first_separating_round,
            "rounds_executed": self.rounds_executed,
            "round_trace": [record.to_dict() for record in self.round_trace],
            "recorded_signatures_complete": self.recorded_signatures_complete,
            "stop_reason": self.stop_reason,
            "backend": self.backend,
            "exact": True,
            "exactness": EXACTNESS,
        }


@dataclass(frozen=True, slots=True)
class ILGComparisonResult:
    paper_k: int
    line_depth: int
    comparison: WLComparisonResult
    left_levels: tuple[GraphStats, ...]
    right_levels: tuple[GraphStats, ...]

    @property
    def distinguished(self) -> bool:
        return self.comparison.distinguished

    @property
    def stable(self) -> bool:
        return self.comparison.stable

    @property
    def first_separating_round(self) -> int | None:
        return self.comparison.first_separating_round

    @property
    def round_trace(self) -> tuple[RoundRecord, ...]:
        return self.comparison.round_trace

    @property
    def stop_reason(self) -> str:
        return self.comparison.stop_reason

    def to_dict(self) -> dict[str, object]:
        payload = self.comparison.to_dict()
        payload.update(
            {
                "line_depth": self.line_depth,
                "left_levels": [level.to_dict() for level in self.left_levels],
                "right_levels": [level.to_dict() for level in self.right_levels],
            }
        )
        return payload


@dataclass(frozen=True, slots=True)
class TowerLevelResult:
    depth: int
    left_stats: GraphStats
    right_stats: GraphStats
    comparison: WLComparisonResult

    @property
    def distinguished(self) -> bool:
        return self.comparison.distinguished

    def to_dict(self) -> dict[str, object]:
        return {
            "depth": self.depth,
            "left_stats": self.left_stats.to_dict(),
            "right_stats": self.right_stats.to_dict(),
            "comparison": self.comparison.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class TowerComparisonResult:
    paper_k: int
    requested_depth: int
    distinguished: bool
    first_separating_depth: int | None
    levels: tuple[TowerLevelResult, ...]
    stop_reason: str

    @property
    def completed_depth(self) -> int:
        return self.levels[-1].depth if self.levels else -1

    @property
    def left_cumulative_signature(self) -> tuple[tuple[Histogram, ...], ...]:
        return tuple(level.comparison.left_signature for level in self.levels)

    @property
    def right_cumulative_signature(self) -> tuple[tuple[Histogram, ...], ...]:
        return tuple(level.comparison.right_signature for level in self.levels)

    def to_dict(self) -> dict[str, object]:
        return {
            "paper_k": self.paper_k,
            "requested_depth": self.requested_depth,
            "completed_depth": self.completed_depth,
            "distinguished": self.distinguished,
            "first_separating_depth": self.first_separating_depth,
            "levels": [level.to_dict() for level in self.levels],
            "stop_reason": self.stop_reason,
            "cumulative": True,
            "exact": True,
            "exactness": EXACTNESS,
        }


@dataclass(frozen=True, slots=True)
class RootLossLedger:
    """Root-side information that can disappear below one requested depth.

    ``path_component_multiplicities[m - 1]`` is the number of connected
    components isomorphic to ``P_m``.  Together with the claw-component
    count, these are exactly the losses in the all-graph backward criterion
    through positive ``depth``.  At depth zero the ledger is empty (and its
    claw count is zero), because the executor evaluates ``T_0`` directly.
    """

    depth: int
    claw_components: int
    path_component_multiplicities: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_int("depth", self.depth)
        _require_int("claw_components", self.claw_components)
        if len(self.path_component_multiplicities) != self.depth:
            raise ValueError("the path ledger must contain exactly P_1 through P_depth")
        for multiplicity in self.path_component_multiplicities:
            _require_int("path component multiplicity", multiplicity)

    def to_dict(self) -> dict[str, object]:
        return {
            "depth": self.depth,
            "claw_components": self.claw_components,
            "path_components": [
                {"order": order, "multiplicity": multiplicity}
                for order, multiplicity in enumerate(
                    self.path_component_multiplicities,
                    start=1,
                )
            ],
        }


@dataclass(frozen=True, slots=True)
class WLInvocation:
    """Observable record of one WL invocation made by an endpoint executor."""

    depth: int
    left_order: int
    right_order: int
    carrier_representation: str = "explicit_graph"

    def __post_init__(self) -> None:
        _require_int("depth", self.depth)
        _require_int("left_order", self.left_order)
        _require_int("right_order", self.right_order)
        if self.carrier_representation not in {"explicit_graph", "parent_endpoint_rows"}:
            raise ValueError("unsupported WL carrier representation")

    def to_dict(self) -> dict[str, int | str]:
        return {
            "purpose": "top_signature",
            "depth": self.depth,
            "left_order": self.left_order,
            "right_order": self.right_order,
            "carrier_representation": self.carrier_representation,
        }


@dataclass(frozen=True, slots=True)
class EndpointComparisonResult:
    """Decision certificate for the stable paper-3 invariant ``(D_R, T_R)``.

    The endpoint theorem identifies this pair invariant with the distinguishing
    partition of the full cumulative prefix ``T_0, ..., T_R``.  It does not
    identify the first depth at which a distinction occurs, so this result
    intentionally has no ``first_separating_depth`` field.  When the two
    ledgers already differ, the executor short-circuits without constructing
    the top carrier or evaluating ``T_R``.
    """

    paper_k: int
    requested_depth: int
    left_ledger: RootLossLedger
    right_ledger: RootLossLedger
    top_comparison: WLComparisonResult | None
    left_levels: tuple[GraphStats, ...]
    right_levels: tuple[GraphStats, ...]
    wl_invocations: tuple[WLInvocation, ...]

    def __post_init__(self) -> None:
        if self.paper_k != 3:
            raise ValueError("the endpoint reduction is proved only for stable paper-3 WL")
        _require_int("requested_depth", self.requested_depth)
        if self.left_ledger.depth != self.requested_depth:
            raise ValueError("left loss-ledger depth does not match the requested depth")
        if self.right_ledger.depth != self.requested_depth:
            raise ValueError("right loss-ledger depth does not match the requested depth")
        if not self.left_levels or self.left_levels[0].depth != 0:
            raise ValueError("left execution statistics must start at the root")
        if not self.right_levels or self.right_levels[0].depth != 0:
            raise ValueError("right execution statistics must start at the root")
        if self.ledger_distinguished:
            if self.top_comparison is not None or self.wl_invocations:
                raise ValueError("a ledger distinction must return before top-level WL")
            if len(self.left_levels) != 1 or len(self.right_levels) != 1:
                raise ValueError("a ledger distinction must return before line construction")
            return
        if self.top_comparison is None:
            raise ValueError("matching ledgers require a top-level WL comparison")
        if len(self.left_levels) != self.requested_depth + 1:
            raise ValueError("left level statistics do not span the requested tower")
        if len(self.right_levels) != self.requested_depth + 1:
            raise ValueError("right level statistics do not span the requested tower")
        if len(self.wl_invocations) != 1:
            raise ValueError("matching ledgers require exactly one WL invocation")
        invocation = self.wl_invocations[0]
        if invocation.depth != self.requested_depth:
            raise ValueError("the endpoint WL invocation must occur at the requested top depth")
        expected_representation = (
            "explicit_graph" if self.requested_depth == 0 else "parent_endpoint_rows"
        )
        if invocation.carrier_representation != expected_representation:
            raise ValueError("WL invocation uses the wrong endpoint carrier representation")
        if (
            invocation.left_order != self.top_comparison.left_order
            or invocation.right_order != self.top_comparison.right_order
        ):
            raise ValueError("WL invocation telemetry disagrees with the top comparison")
        if not (self.top_comparison.distinguished or self.top_comparison.stable):
            raise ValueError("the endpoint theorem requires a stable top-level WL decision")

    @property
    def ledger_distinguished(self) -> bool:
        return self.left_ledger != self.right_ledger

    @property
    def top_distinguished(self) -> bool:
        return bool(self.top_comparison and self.top_comparison.distinguished)

    @property
    def distinguished(self) -> bool:
        return self.ledger_distinguished or self.top_distinguished

    @property
    def decision_complete(self) -> bool:
        return self.ledger_distinguished or bool(
            self.top_comparison
            and (self.top_comparison.distinguished or self.top_comparison.stable)
        )

    @property
    def top_computed(self) -> bool:
        return self.top_comparison is not None

    @property
    def completed_carrier_depth(self) -> int:
        """Deepest conceptual carrier represented by the execution record."""

        return self.left_levels[-1].depth

    @property
    def wl_depths(self) -> tuple[int, ...]:
        return tuple(invocation.depth for invocation in self.wl_invocations)

    @property
    def stop_reason(self) -> str:
        if self.ledger_distinguished:
            return "ledger_distinguished"
        if self.top_distinguished:
            return "top_distinguished"
        return "equivalent_through_requested_depth"

    def to_dict(self) -> dict[str, object]:
        return {
            "algorithm": "root-loss-ledger-plus-top",
            "paper_k": self.paper_k,
            "requested_depth": self.requested_depth,
            "distinguished": self.distinguished,
            "decision_complete": self.decision_complete,
            "ledger_distinguished": self.ledger_distinguished,
            "top_distinguished": self.top_distinguished,
            "top_computed": self.top_computed,
            "left_ledger": self.left_ledger.to_dict(),
            "right_ledger": self.right_ledger.to_dict(),
            "top_comparison": (
                self.top_comparison.to_dict() if self.top_comparison is not None else None
            ),
            "left_levels": [level.to_dict() for level in self.left_levels],
            "right_levels": [level.to_dict() for level in self.right_levels],
            "completed_carrier_depth": self.completed_carrier_depth,
            "wl_invocation_count": len(self.wl_invocations),
            "wl_depths": list(self.wl_depths),
            "wl_invocations": [invocation.to_dict() for invocation in self.wl_invocations],
            "stop_reason": self.stop_reason,
            "cumulative_partition_equivalent": True,
            "exact": True,
            "exactness": EXACTNESS,
        }


GraphInput = Iterable[Edge] | IndexedGraph


@dataclass(frozen=True, slots=True)
class _HistogramSummary:
    counts: np.ndarray
    recorded: Histogram
    color_classes: int
    state_count: int
    digest: str


def _histogram_summary(
    colors: np.ndarray,
    color_count: int,
    *,
    max_recorded_entries: int | None,
) -> _HistogramSummary:
    """Compute an exact ephemeral count vector and a bounded trace summary."""

    if colors.size:
        flat = colors.reshape(-1).astype(np.int64, copy=False)
        counts = np.bincount(flat, minlength=color_count).astype(np.int64, copy=False)
    else:
        counts = np.zeros(color_count, dtype=np.int64)
    nonzero = np.flatnonzero(counts)
    retained = (
        len(nonzero) if max_recorded_entries is None else min(len(nonzero), max_recorded_entries)
    )
    recorded = tuple((int(color), int(counts[color])) for color in nonzero[:retained])
    digest = blake2b(counts.astype("<i8", copy=False).tobytes(), digest_size=16).hexdigest()
    return _HistogramSummary(
        counts=counts,
        recorded=recorded,
        color_classes=len(nonzero),
        state_count=int(colors.size),
        digest=digest,
    )


def _adjacency(graph: IndexedGraph) -> np.ndarray:
    adjacency = np.zeros((graph.order, graph.order), dtype=np.bool_)
    if graph.edge_count:
        left, right = graph.endpoints.T
        adjacency[left, right] = True
        adjacency[right, left] = True
    return adjacency


def _line_atomic_matrix(vertex_endpoints: np.ndarray) -> np.ndarray:
    """Return same/incident/disjoint codes without materializing line edges."""

    endpoints = np.asarray(vertex_endpoints)
    if endpoints.size == 0:
        endpoints = np.empty((0, 2), dtype=np.int64)
    if endpoints.ndim != 2 or endpoints.shape[1] != 2:
        raise ValueError("line-vertex endpoints must have shape (order, 2)")
    order = len(endpoints)
    atomic = np.full((order, order), 2, dtype=np.uint8)
    np.fill_diagonal(atomic, 0)
    incidence: dict[int, list[int]] = {}
    for edge_index, (left, right) in enumerate(endpoints):
        incidence.setdefault(int(left), []).append(edge_index)
        incidence.setdefault(int(right), []).append(edge_index)
    for bucket in incidence.values():
        for position, left_edge in enumerate(bucket[:-1]):
            right_edges = bucket[position + 1 :]
            atomic[left_edge, right_edges] = 1
            atomic[right_edges, left_edge] = 1
    return atomic


def _decode_row(state_index: int, order: int, arity: int) -> list[int]:
    row = [0] * arity
    remaining = state_index
    for coordinate in range(arity - 1, -1, -1):
        remaining, row[coordinate] = divmod(remaining, order)
    return row


def _atomic_key(row: Sequence[int], adjacency: np.ndarray) -> bytes:
    key = bytearray()
    for left in range(len(row)):
        for right in range(left + 1, len(row)):
            if row[left] == row[right]:
                key.append(0)
            elif adjacency[int(row[left]), int(row[right])]:
                key.append(1)
            else:
                key.append(2)
    return bytes(key)


def _initial_colors(
    graphs: Sequence[IndexedGraph],
    arity: int,
    *,
    pair_vertex_endpoints: Sequence[np.ndarray | None] | None = None,
) -> tuple[
    list[np.ndarray],
    int,
    list[tuple[int, ...] | None],
]:
    """Create canonical joint atomic-type colors.

    For paper-3 WL, a non-``None`` ``pair_vertex_endpoints[i]`` overrides the
    edge table of ``graphs[i]``: its rows are the carrier vertices, and two
    distinct rows are adjacent exactly when they share an endpoint.  This is
    the implicit top-line representation used by the endpoint executor.
    """

    if pair_vertex_endpoints is not None:
        if arity != 2:
            raise ValueError("line-vertex endpoints require paper-3 WL")
        if len(pair_vertex_endpoints) != len(graphs):
            raise ValueError("one line-vertex endpoint entry is required per graph")
    stride_tables: list[tuple[int, ...] | None] = []
    provisional_tables: list[np.ndarray] = []
    namespace: dict[bytes, int] = {}

    for graph_index, graph in enumerate(graphs):
        if arity == 2:
            # The hot path needs no O(n^2)-by-2 coordinate table.
            vertex_endpoints = (
                None if pair_vertex_endpoints is None else pair_vertex_endpoints[graph_index]
            )
            if vertex_endpoints is None:
                atomic = np.full((graph.order, graph.order), 2, dtype=np.uint8)
                np.fill_diagonal(atomic, 0)
                if graph.edge_count:
                    left, right = graph.endpoints.T
                    atomic[left, right] = 1
                    atomic[right, left] = 1
            else:
                atomic = _line_atomic_matrix(vertex_endpoints)
                if atomic.shape != (graph.order, graph.order):
                    raise ValueError("line-vertex endpoints have the wrong carrier order")
            code_map = np.zeros(3, dtype=np.uint64)
            for value in np.unique(atomic):
                key = bytes((int(value),))
                assigned = namespace.get(key)
                if assigned is None:
                    assigned = len(namespace) + 1
                    namespace[key] = assigned
                code_map[int(value)] = assigned
            provisional = code_map[atomic]
            stride_tables.append(None)
        else:
            adjacency = _adjacency(graph)
            state_count = graph.order**arity
            provisional = np.empty(state_count, dtype=np.uint64)
            for state_index in range(state_count):
                key = _atomic_key(_decode_row(state_index, graph.order, arity), adjacency)
                assigned = namespace.get(key)
                if assigned is None:
                    assigned = len(namespace) + 1
                    namespace[key] = assigned
                provisional[state_index] = assigned
            stride_tables.append(
                tuple(graph.order ** (arity - coordinate - 1) for coordinate in range(arity))
            )
        provisional_tables.append(provisional)

    canonical = {namespace[key]: color for color, key in enumerate(sorted(namespace))}
    remap = np.empty(len(namespace) + 1, dtype=np.uint64)
    remap[0] = 0
    for provisional, color in canonical.items():
        remap[provisional] = color
    matrices = [remap[table] for table in provisional_tables]
    return matrices, len(namespace), stride_tables


def _initial_colors_shared(
    graphs: Sequence[IndexedGraph],
    arity: int,
    *,
    pair_vertex_endpoints: Sequence[np.ndarray | None] | None = None,
) -> tuple[list[np.ndarray], int, list[tuple[int, ...]]]:
    """Initialize every tuple arity using the same blocked relation lookup.

    Atomic types are byte vectors of equality/adjacency/nonadjacency codes.
    Their complete bytes, rather than hashes, determine the joint colors.
    """

    if pair_vertex_endpoints is not None:
        if arity != 2:
            raise ValueError("line-vertex endpoints require paper-3 WL")
        if len(pair_vertex_endpoints) != len(graphs):
            raise ValueError("one line-vertex endpoint entry is required per graph")
    relation_count = arity * (arity - 1) // 2
    block_states = max(1, _SHARED_TILE_BYTES // (16 * arity + 2 * relation_count))
    namespace: dict[bytes, int] = {}
    tables: list[np.ndarray] = []
    stride_tables: list[tuple[int, ...]] = []
    for graph_index, graph in enumerate(graphs):
        order = graph.order
        strides = tuple(order ** (arity - coordinate - 1) for coordinate in range(arity))
        stride_tables.append(strides)
        endpoints = (
            None if pair_vertex_endpoints is None else pair_vertex_endpoints[graph_index]
        )
        if endpoints is None:
            relations = np.full((order, order), 2, dtype=np.uint8)
            np.fill_diagonal(relations, 0)
            if graph.edge_count:
                left, right = graph.endpoints.T
                relations[left, right] = 1
                relations[right, left] = 1
        else:
            relations = _line_atomic_matrix(endpoints)
            if relations.shape != (order, order):
                raise ValueError("line-vertex endpoints have the wrong carrier order")
        table = np.empty(order**arity, dtype=np.uint64)
        for start in range(0, table.size, block_states):
            stop = min(start + block_states, table.size)
            states = np.arange(start, stop, dtype=np.int64)
            coordinates = [(states // stride) % order for stride in strides]
            keys = np.empty((stop - start, relation_count), dtype=np.uint8)
            position = 0
            for left in range(arity):
                for right in range(left + 1, arity):
                    keys[:, position] = relations[coordinates[left], coordinates[right]]
                    position += 1
            unique, inverse = np.unique(
                keys.view(np.dtype(f"V{relation_count}")).reshape(-1),
                return_inverse=True,
            )
            local_colors = np.empty(unique.size, dtype=np.uint64)
            for index, key in enumerate(unique):
                encoded = key.tobytes()
                if encoded not in namespace:
                    namespace[encoded] = len(namespace)
                local_colors[index] = namespace[encoded]
            table[start:stop] = local_colors[inverse]
        tables.append(table.reshape(order, order) if arity == 2 else table)
    remap = np.empty(len(namespace), dtype=np.uint64)
    for color, key in enumerate(sorted(namespace)):
        remap[namespace[key]] = color
    return [remap[table] for table in tables], len(namespace), stride_tables


def _packed_round_signature_pair(
    colors: np.ndarray,
    state_index: int,
    color_count: int,
    packed: bool,
) -> bytes:
    order = colors.shape[0]
    left, right = divmod(state_index, order)
    old_color = int(colors[left, right])
    if packed:
        messages = colors[:, right] * np.uint64(color_count)
        messages = messages + colors[left, :]
        messages.sort()
        return struct.pack("<Q", old_color) + messages.astype("<u8", copy=False).tobytes()

    messages_python = sorted(
        (int(colors[replacement, right]), int(colors[left, replacement]))
        for replacement in range(order)
    )
    return repr((old_color, messages_python)).encode("ascii")


def _packed_round_signature_generic(
    colors: np.ndarray,
    row: Sequence[int],
    state_index: int,
    strides: tuple[int, ...],
    color_count: int,
    packed: bool,
) -> bytes:
    # Paper k >= 3 gives arity >= 2.  The penultimate C-order stride is exactly
    # the carrier order, so no floating root is involved.
    order = strides[-2]
    old_color = int(colors[state_index])
    if packed:
        messages = np.zeros(order, dtype=np.uint64)
        replacements = np.arange(order, dtype=np.int64)
        for coordinate, stride in enumerate(strides):
            base = state_index - int(row[coordinate]) * stride
            selector = base + replacements * stride
            messages *= np.uint64(color_count)
            messages += colors[selector]
        messages.sort()
        return struct.pack("<Q", old_color) + messages.astype("<u8", copy=False).tobytes()

    messages_python: list[tuple[int, ...]] = []
    for replacement in range(order):
        message: list[int] = []
        for coordinate, stride in enumerate(strides):
            selector = state_index + (replacement - int(row[coordinate])) * stride
            message.append(int(colors[selector]))
        messages_python.append(tuple(message))
    messages_python.sort()
    return repr((old_color, messages_python)).encode("ascii")


def _one_exact_round(
    matrices: Sequence[np.ndarray],
    stride_tables: Sequence[tuple[int, ...] | None],
    orders: Sequence[int],
    arity: int,
    color_count: int,
    *,
    max_signature_bytes: int | None,
) -> tuple[list[np.ndarray], int, int]:
    packed = _capped_power(color_count, arity, UINT64_MAX) <= UINT64_MAX
    namespace: dict[bytes, int] = {}
    outputs = [np.empty(matrix.size, dtype=np.uint64) for matrix in matrices]
    signature_bytes = 0

    for graph_index, (colors, output) in enumerate(zip(matrices, outputs, strict=True)):
        strides = stride_tables[graph_index]
        for state_index in range(output.size):
            if arity == 2:
                signature = _packed_round_signature_pair(colors, state_index, color_count, packed)
            else:
                assert strides is not None
                signature = _packed_round_signature_generic(
                    colors,
                    _decode_row(state_index, orders[graph_index], arity),
                    state_index,
                    strides,
                    color_count,
                    packed,
                )
            assigned = namespace.get(signature)
            if assigned is None:
                # Provisional IDs start at one so ``dict.get`` can use None
                # without treating color zero as absent.
                assigned = len(namespace) + 1
                namespace[signature] = assigned
                signature_bytes += len(signature)
                if max_signature_bytes is not None and signature_bytes > max_signature_bytes:
                    raise ResourceLimitError(
                        "unique round signatures need more than "
                        f"{max_signature_bytes / 2**20:.1f} MiB"
                    )
            output[state_index] = assigned

    # Canonicalize IDs by exact signature order.  This costs only one remap per
    # unique class and prevents vertex traversal order from selecting IDs.
    canonical = {namespace[signature]: color for color, signature in enumerate(sorted(namespace))}
    remap = np.empty(len(namespace) + 1, dtype=np.uint64)
    remap[0] = 0
    for provisional, color in canonical.items():
        remap[provisional] = color
    return (
        [
            remap[output].reshape(matrix.shape) if arity == 2 else remap[output]
            for output, matrix in zip(outputs, matrices, strict=True)
        ],
        len(namespace),
        signature_bytes,
    )


def _shared_block_states(order: int, arity: int) -> int:
    # Three [states, replacement] arrays cover messages, selectors, and a
    # gathered color plane. The remaining terms cover target-state vectors.
    return max(1, _SHARED_TILE_BYTES // (24 * order + 8 * (arity + 4)))


def _shared_workspace_bytes(orders: Sequence[int], arity: int) -> int:
    return max(
        (
            min(order**arity, _shared_block_states(order, arity))
            * (24 * order + 8 * (arity + 4))
            + 8 * order
            for order in orders
        ),
        default=0,
    )


def _one_shared_multiset_round(
    matrices: Sequence[np.ndarray],
    stride_tables: Sequence[tuple[int, ...] | None],
    orders: Sequence[int],
    arity: int,
    color_count: int,
    *,
    max_signature_bytes: int | None,
) -> tuple[list[np.ndarray], int, int]:
    """Exact FWL with one blocked sorted-multiset kernel for every arity.

    The same gathers, integer packing, sorting, and joint color assignment
    are used for pair and higher-dimensional states. Only the tuple arity
    and graph order change. Packing is used only when it is injective in
    uint64; the scalar exact implementation handles larger palettes.
    """

    if _capped_power(color_count, arity, UINT64_MAX) > UINT64_MAX:
        return _one_exact_round(
            matrices, stride_tables, orders, arity, color_count,
            max_signature_bytes=max_signature_bytes,
        )
    namespace: dict[bytes, int] = {}
    outputs = [np.empty(matrix.shape, dtype=np.uint64) for matrix in matrices]
    signature_bytes = 0
    for matrix, output, order in zip(matrices, outputs, orders, strict=True):
        colors, target = matrix.reshape(-1), output.reshape(-1)
        strides = tuple(order ** (arity - coordinate - 1) for coordinate in range(arity))
        replacements = np.arange(order, dtype=np.int64)
        block_states = _shared_block_states(order, arity)
        for start in range(0, colors.size, block_states):
            stop = min(start + block_states, colors.size)
            states = np.arange(start, stop, dtype=np.int64)
            messages = np.zeros((stop - start, order), dtype="<u8")
            for stride in strides:
                coordinates = (states // stride) % order
                selectors = replacements[None, :] - coordinates[:, None]
                selectors *= stride
                selectors += states[:, None]
                messages *= np.uint64(color_count)
                messages += colors[selectors]
            messages.sort(axis=1)
            for offset, row in enumerate(messages):
                state = start + offset
                signature = struct.pack("<Q", int(colors[state])) + row.tobytes()
                assigned = namespace.get(signature)
                if assigned is None:
                    assigned = len(namespace) + 1
                    namespace[signature] = assigned
                    signature_bytes += len(signature)
                    if (
                        max_signature_bytes is not None
                        and signature_bytes > max_signature_bytes
                    ):
                        raise ResourceLimitError(
                            "unique round signatures need more than "
                            f"{max_signature_bytes / 2**20:.1f} MiB"
                        )
                target[state] = assigned
    remap = np.empty(len(namespace) + 1, dtype=np.uint64)
    remap[0] = 0
    for color, signature in enumerate(sorted(namespace)):
        remap[namespace[signature]] = color
    return [remap[output] for output in outputs], len(namespace), signature_bytes


def _one_adaptive_pair_round(
    matrices: Sequence[np.ndarray],
    color_count: int,
    limits: ResourceLimits,
    pair_kernel: PairKernelConfig,
) -> PairRoundResult:
    """Run the exact adaptive pair kernel and preserve resource-limit errors."""

    config = replace(
        pair_kernel,
        max_signature_bytes=(
            limits.max_signature_bytes
            if pair_kernel.max_signature_bytes is None
            else min(
                pair_kernel.max_signature_bytes,
                limits.max_signature_bytes,
            )
            if limits.max_signature_bytes is not None
            else pair_kernel.max_signature_bytes
        ),
    )
    selected = select_pair_backend(color_count, config)
    route_reason = "palette" if config.backend == "adaptive" else "forced"
    estimates = [estimate_fwl_resources(matrix.shape[0], paper_k=3) for matrix in matrices]
    if limits.memory_budget_mb is not None:
        core_bytes = sum(estimate.estimated_core_bytes for estimate in estimates)
        memory_bytes = limits.memory_budget_mb * 1024 * 1024
        workspace_bytes = estimate_pair_workspace_bytes(
            tuple(matrix.shape[0] for matrix in matrices),
            color_count,
            backend=selected,
            row_chunk_size=config.row_chunk_size,
            accumulator=config.accumulator,
        )
        if core_bytes + workspace_bytes > memory_bytes:
            if config.backend == "adaptive" and selected == "count":
                selected = "multiset"
                route_reason = "memory_fallback"
                config = replace(config, backend="multiset")
                workspace_bytes = estimate_pair_workspace_bytes(
                    tuple(matrix.shape[0] for matrix in matrices),
                    color_count,
                    backend=selected,
                    row_chunk_size=config.row_chunk_size,
                    accumulator=config.accumulator,
                )
            if core_bytes + workspace_bytes > memory_bytes:
                raise ResourceLimitError(
                    f"estimated {selected} pair-round core/workspace needs "
                    f"{(core_bytes + workspace_bytes) / 2**20:.1f} MiB, above the limit "
                    f"{limits.memory_budget_mb} MiB"
                )
        remaining_signature_bytes = max(0, memory_bytes - core_bytes - workspace_bytes)
        config = replace(
            config,
            max_signature_bytes=(
                remaining_signature_bytes
                if config.max_signature_bytes is None
                else min(config.max_signature_bytes, remaining_signature_bytes)
            ),
        )
    if selected == "multiset":
        _enforce_color_lookup_limit(estimates, limits)
    try:
        result = refine_joint_pair_round(matrices, color_count, config=config)
        return replace(result, route_reason=route_reason)
    except PairSignatureLimitError as exc:
        raise ResourceLimitError(str(exc)) from exc


def _enforce_color_lookup_limit(
    estimates: Sequence[FWLResourceEstimate],
    limits: ResourceLimits,
) -> None:
    """Enforce the scalar-lookup budget for a route that performs them."""

    color_lookups = sum(estimate.color_lookups_per_round for estimate in estimates)
    if (
        limits.max_color_lookups_per_round is not None
        and color_lookups > limits.max_color_lookups_per_round
    ):
        raise ResourceLimitError(
            f"one multiset round needs {color_lookups:,} color lookups, above the limit "
            f"{limits.max_color_lookups_per_round:,}"
        )


def _validate_wl_request(
    graphs: Sequence[IndexedGraph],
    paper_k: int,
    rounds: int | None,
    limits: ResourceLimits,
    pair_kernel: PairKernelConfig,
) -> int:
    _require_int("paper_k", paper_k, minimum=3)
    if rounds is not None:
        _require_int("rounds", rounds)
    arity = paper_k - 1
    backend_state_cap = int(np.iinfo(np.intp).max)
    state_cap = (
        backend_state_cap
        if limits.max_states is None
        else min(backend_state_cap, limits.max_states)
    )
    for graph in graphs:
        bounded_states = _capped_power(graph.order, arity, state_cap)
        if bounded_states > state_cap:
            label = (
                f"the limit {limits.max_states:,}"
                if limits.max_states is not None
                else "the NumPy index-size backend limit"
            )
            raise ResourceLimitError(f"tuple state space for order {graph.order:,} exceeds {label}")
    estimates = [estimate_fwl_resources(graph.order, paper_k=paper_k) for graph in graphs]
    largest_states = max((estimate.tuple_states for estimate in estimates), default=0)
    if limits.max_states is not None and largest_states > limits.max_states:
        raise ResourceLimitError(
            f"tuple state space {largest_states:,} exceeds the limit {limits.max_states:,}"
        )
    # Generic folklore refinement and a forced pair-multiset request have a
    # known lookup route before initialization.  Adaptive/count pair rounds
    # are checked later, after palette selection and any memory fallback, so
    # count GEMM is not rejected for reference-multiset work it never performs.
    if arity != 2 or pair_kernel.backend == "multiset":
        _enforce_color_lookup_limit(estimates, limits)
    atomic_checks = sum(estimate.tuple_states * arity * (arity - 1) // 2 for estimate in estimates)
    if limits.max_atomic_checks is not None and atomic_checks > limits.max_atomic_checks:
        raise ResourceLimitError(
            f"atomic initialization needs {atomic_checks:,} pair checks, above the limit "
            f"{limits.max_atomic_checks:,}"
        )
    estimated_bytes = sum(estimate.estimated_core_bytes for estimate in estimates)
    if (
        limits.memory_budget_mb is not None
        and estimated_bytes > limits.memory_budget_mb * 1024 * 1024
    ):
        raise ResourceLimitError(
            "estimated core arrays need "
            f"{estimated_bytes / 2**20:.1f} MiB, above the limit "
            f"{limits.memory_budget_mb} MiB"
        )
    return arity


def _joint_fwl(
    graphs: Sequence[IndexedGraph],
    *,
    paper_k: int,
    rounds: int | None,
    limits: ResourceLimits,
    pair_kernel: PairKernelConfig | None = None,
    pair_vertex_endpoints: Sequence[np.ndarray | None] | None = None,
    refinement_backend: RefinementBackend = "production",
) -> WLComparisonResult:
    if len(graphs) != 2:
        raise ValueError("exact comparison requires exactly two graphs")
    if refinement_backend not in {"production", "shared-multiset"}:
        raise ValueError("refinement_backend must be 'production' or 'shared-multiset'")
    shared = refinement_backend == "shared-multiset"
    pair_kernel = pair_kernel or PairKernelConfig()
    arity = _validate_wl_request(
        graphs, paper_k, rounds, limits,
        PairKernelConfig(backend="multiset") if shared else pair_kernel,
    )
    backend_name = (
        "joint-exact-shared-multiset-fwl" if shared
        else BACKEND if arity == 2 else "joint-exact-generic-fwl"
    )
    orders = tuple(graph.order for graph in graphs)
    shared_signature_limit = limits.max_signature_bytes
    shared_workspace = _shared_workspace_bytes(orders, arity) if shared else 0
    if shared and limits.memory_budget_mb is not None:
        core_bytes = sum(
            estimate_fwl_resources(order, paper_k=paper_k).estimated_core_bytes
            for order in orders
        )
        available = limits.memory_budget_mb * 2**20 - core_bytes - shared_workspace
        if available < 0:
            raise ResourceLimitError("shared-multiset core/workspace exceeds the memory limit")
        shared_signature_limit = (
            available if shared_signature_limit is None
            else min(available, shared_signature_limit)
        )
    initializer = _initial_colors_shared if shared else _initial_colors
    matrices, color_count, strides = initializer(
        graphs,
        arity,
        pair_vertex_endpoints=pair_vertex_endpoints,
    )
    state_counts = [matrix.size for matrix in matrices]
    trace: list[RoundRecord] = []

    def append_record(
        round_index: int,
        *,
        incoming_colors: int | None = None,
        pair_kernel_name: str = "atomic",
        count_accumulator: str | None = None,
        pair_row_chunk_size: int | None = None,
        estimated_pair_workspace_bytes: int = 0,
        pair_route_reason: str = "atomic",
        unique_signature_bytes: int = 0,
    ) -> bool:
        left_histogram = _histogram_summary(
            matrices[0],
            color_count,
            max_recorded_entries=limits.max_recorded_histogram_entries,
        )
        right_histogram = _histogram_summary(
            matrices[1],
            color_count,
            max_recorded_entries=limits.max_recorded_histogram_entries,
        )
        # The bounded records and their digests are diagnostic only.  The
        # decision always compares the complete integer count vectors.
        distinguished = not np.array_equal(left_histogram.counts, right_histogram.counts)
        trace.append(
            RoundRecord(
                round_index=round_index,
                colors=color_count,
                distinguished=distinguished,
                left_histogram=left_histogram.recorded,
                right_histogram=right_histogram.recorded,
                left_histogram_classes=left_histogram.color_classes,
                right_histogram_classes=right_histogram.color_classes,
                left_state_count=left_histogram.state_count,
                right_state_count=right_histogram.state_count,
                left_histogram_digest=left_histogram.digest,
                right_histogram_digest=right_histogram.digest,
                incoming_colors=incoming_colors,
                pair_kernel=pair_kernel_name,
                count_accumulator=count_accumulator,
                pair_row_chunk_size=pair_row_chunk_size,
                estimated_pair_workspace_bytes=estimated_pair_workspace_bytes,
                pair_route_reason=pair_route_reason,
                unique_signature_bytes=unique_signature_bytes,
            )
        )
        return distinguished

    if append_record(0):
        first = 0
        return WLComparisonResult(
            paper_k,
            arity,
            graphs[0].order,
            graphs[1].order,
            True,
            False,
            first,
            tuple(trace),
            "distinguished",
            backend_name,
        )
    if not any(state_counts):
        return WLComparisonResult(
            paper_k,
            arity,
            graphs[0].order,
            graphs[1].order,
            False,
            True,
            None,
            tuple(trace),
            "stable",
            backend_name,
        )

    step = 0
    while rounds is None or step < rounds:
        previous_count = color_count
        incoming_colors = color_count
        if shared:
            matrices, color_count, unique_signature_bytes = _one_shared_multiset_round(
                matrices, strides, orders, arity, color_count,
                max_signature_bytes=shared_signature_limit,
            )
            pair_kernel_name = "shared-multiset"
            count_accumulator = None
            pair_row_chunk_size = None
            estimated_pair_workspace_bytes = shared_workspace
            pair_route_reason = "shared across tuple arities"
        elif arity == 2:
            pair_result = _one_adaptive_pair_round(
                matrices,
                color_count,
                limits,
                pair_kernel,
            )
            matrices = list(pair_result.colors)
            color_count = pair_result.color_count
            pair_kernel_name = pair_result.backend
            count_accumulator = pair_result.accumulator
            unique_signature_bytes = pair_result.unique_signature_bytes
            pair_row_chunk_size = pair_result.row_chunk_size
            estimated_pair_workspace_bytes = pair_result.estimated_workspace_bytes
            pair_route_reason = pair_result.route_reason
        else:
            matrices, color_count, unique_signature_bytes = _one_exact_round(
                matrices,
                strides,
                tuple(graph.order for graph in graphs),
                arity,
                color_count,
                max_signature_bytes=limits.max_signature_bytes,
            )
            pair_kernel_name = "generic-multiset"
            count_accumulator = None
            pair_row_chunk_size = None
            estimated_pair_workspace_bytes = 0
            pair_route_reason = "generic"
        step += 1
        if append_record(
            step,
            incoming_colors=incoming_colors,
            pair_kernel_name=pair_kernel_name,
            count_accumulator=count_accumulator,
            pair_row_chunk_size=pair_row_chunk_size,
            estimated_pair_workspace_bytes=estimated_pair_workspace_bytes,
            pair_route_reason=pair_route_reason,
            unique_signature_bytes=unique_signature_bytes,
        ):
            return WLComparisonResult(
                paper_k,
                arity,
                graphs[0].order,
                graphs[1].order,
                True,
                False,
                step,
                tuple(trace),
                "distinguished",
                backend_name,
            )
        # Every new signature contains the old color, hence refinement cannot
        # merge old classes.  Equal class counts therefore imply stability.
        if color_count == previous_count:
            return WLComparisonResult(
                paper_k,
                arity,
                graphs[0].order,
                graphs[1].order,
                False,
                True,
                None,
                tuple(trace),
                "stable",
                backend_name,
            )

    return WLComparisonResult(
        paper_k,
        arity,
        graphs[0].order,
        graphs[1].order,
        False,
        False,
        None,
        tuple(trace),
        "round_limit",
        backend_name,
    )


def _root_loss_ledger(graph: IndexedGraph, depth: int) -> RootLossLedger:
    """Compute ``D_depth`` in one connected-component traversal."""

    if depth == 0:
        return RootLossLedger(
            depth=0,
            claw_components=0,
            path_component_multiplicities=(),
        )

    incidence: list[list[int]] = [[] for _ in range(graph.order)]
    for left, right in graph.endpoints:
        left_vertex = int(left)
        right_vertex = int(right)
        incidence[left_vertex].append(right_vertex)
        incidence[right_vertex].append(left_vertex)

    seen = np.zeros(graph.order, dtype=np.bool_)
    path_multiplicities = [0] * depth
    claw_components = 0
    for start in range(graph.order):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        component_order = 0
        degree_sum = 0
        maximum_degree = 0
        degree_one = 0
        degree_three = 0
        while stack:
            vertex = stack.pop()
            degree = len(incidence[vertex])
            component_order += 1
            degree_sum += degree
            maximum_degree = max(maximum_degree, degree)
            degree_one += int(degree == 1)
            degree_three += int(degree == 3)
            for neighbor in incidence[vertex]:
                if not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)

        component_edges = degree_sum // 2
        if component_order <= depth and (
            component_order == 1 or (component_edges == component_order - 1 and maximum_degree <= 2)
        ):
            path_multiplicities[component_order - 1] += 1
        if component_order == 4 and component_edges == 3 and degree_one == 3 and degree_three == 1:
            claw_components += 1

    return RootLossLedger(
        depth=depth,
        claw_components=claw_components,
        path_component_multiplicities=tuple(path_multiplicities),
    )


def root_loss_ledger(
    graph: GraphInput,
    *,
    depth: int,
    nodes: Iterable[Hashable] | None = None,
) -> RootLossLedger:
    """Return ``(number of claws, number of P_1, ..., number of P_depth)``.

    Supplying ``nodes`` is necessary to include isolated vertices when
    ``graph`` is an edge iterable.  The computation performs no WL refinement.
    At depth zero it returns the empty ledger used by the endpoint executor.
    """

    _require_int("depth", depth)
    return _root_loss_ledger(index_graph(graph, nodes=nodes), depth)


def _graph_stats(graph: IndexedGraph, depth: int) -> GraphStats:
    return GraphStats(
        depth=depth,
        vertices=graph.order,
        edges=graph.edge_count,
        max_degree=graph.max_degree,
    )


def _stream_line_top(
    graph: IndexedGraph,
    depth: int,
    limits: ResourceLimits,
) -> tuple[IndexedGraph, np.ndarray | None, tuple[GraphStats, ...]]:
    """Build only the rows needed to initialize the requested top carrier."""

    # Reuse the graph module's root-size check without retaining a tower.
    root_level = iterated_line_graph(graph, 0, limits=limits.line_graph_limits)[0]
    statistics = [root_level.stats]
    if depth == 0:
        return graph, None, tuple(statistics)

    current = graph
    for current_depth in range(1, depth):
        current = line_graph_once(current, limits=limits.line_graph_limits)
        statistics.append(_graph_stats(current, current_depth))

    # Vertices of L^depth(G) are exactly these parent-edge rows.  Pair-WL only
    # needs their same/incident/disjoint relation, so do not allocate the edge
    # table of the top line graph (which would have one row per L^(depth+1)
    # vertex).  The max-edge guard therefore applies only to materialized
    # levels; the top order still obeys max_vertices and the WL state guards.
    top_order = current.edge_count
    if limits.max_vertices is not None and top_order > limits.max_vertices:
        raise GraphResourceError(
            f"line depth {depth} has {top_order:,} vertices, above the limit "
            f"{limits.max_vertices:,}"
        )
    parent_degrees = current.degrees
    top_edges = sum(int(degree) * (int(degree) - 1) // 2 for degree in parent_degrees)
    if current.edge_count:
        left, right = current.endpoints.T
        top_degrees = parent_degrees[left] + parent_degrees[right] - 2
        top_max_degree = int(top_degrees.max(initial=0))
    else:
        top_max_degree = 0
    statistics.append(
        GraphStats(
            depth=depth,
            vertices=top_order,
            edges=top_edges,
            max_degree=top_max_degree,
        )
    )
    order_only_top = IndexedGraph(top_order, np.empty((0, 2), dtype=np.int64))
    return order_only_top, current.endpoints, tuple(statistics)


def compare_ilg_endpoint(
    left: GraphInput,
    right: GraphInput,
    *,
    left_nodes: Iterable[Hashable] | None = None,
    right_nodes: Iterable[Hashable] | None = None,
    paper_k: int = 3,
    max_depth: int = 0,
    limits: ResourceLimits | None = None,
    pair_kernel: PairKernelConfig | None = None,
    refinement_backend: RefinementBackend = "production",
) -> EndpointComparisonResult:
    """Compare the theorem-equivalent endpoint invariant ``(D_R, T_R)``.

    This is the production finite-depth executor for stable paper-3 WL.  It
    scans each root once for the loss ledger.  Unequal ledgers certify a root
    distinction immediately, before line construction.  Otherwise it builds
    the requested top carrier sequentially and invokes WL exactly once at
    ``max_depth``.  It never refines an intermediate line level and never
    retains intermediate pair-color tensors.

    The reduction has only been proved for stable paper-3 signatures, so this
    API deliberately provides no finite-round option and rejects other paper
    dimensions.  Use :func:`compare_ilg_tower` as the history/diagnostic
    executor when per-depth decisions are required.
    """

    _require_int("paper_k", paper_k, minimum=3)
    if paper_k != 3:
        raise ValueError("the endpoint reduction is proved only for stable paper_k=3")
    _require_int("max_depth", max_depth)
    limits = limits or ResourceLimits()
    left_root = index_graph(left, nodes=left_nodes)
    right_root = index_graph(right, nodes=right_nodes)
    left_ledger = _root_loss_ledger(left_root, max_depth)
    right_ledger = _root_loss_ledger(right_root, max_depth)
    left_root_stats = (_graph_stats(left_root, 0),)
    right_root_stats = (_graph_stats(right_root, 0),)
    if left_ledger != right_ledger:
        return EndpointComparisonResult(
            paper_k=3,
            requested_depth=max_depth,
            left_ledger=left_ledger,
            right_ledger=right_ledger,
            top_comparison=None,
            left_levels=left_root_stats,
            right_levels=right_root_stats,
            wl_invocations=(),
        )

    left_top, left_top_vertex_endpoints, left_levels = _stream_line_top(
        left_root,
        max_depth,
        limits,
    )
    right_top, right_top_vertex_endpoints, right_levels = _stream_line_top(
        right_root,
        max_depth,
        limits,
    )

    invocation = WLInvocation(
        depth=max_depth,
        left_order=left_top.order,
        right_order=right_top.order,
        carrier_representation=("explicit_graph" if max_depth == 0 else "parent_endpoint_rows"),
    )
    top_comparison = _joint_fwl(
        (left_top, right_top),
        paper_k=3,
        rounds=None,
        limits=limits,
        pair_kernel=pair_kernel,
        pair_vertex_endpoints=(
            left_top_vertex_endpoints,
            right_top_vertex_endpoints,
        ),
        refinement_backend=refinement_backend,
    )
    return EndpointComparisonResult(
        paper_k=3,
        requested_depth=max_depth,
        left_ledger=left_ledger,
        right_ledger=right_ledger,
        top_comparison=top_comparison,
        left_levels=left_levels,
        right_levels=right_levels,
        wl_invocations=(invocation,),
    )


def compare_paper_wl(
    left: GraphInput,
    right: GraphInput,
    *,
    left_nodes: Iterable[Hashable] | None = None,
    right_nodes: Iterable[Hashable] | None = None,
    paper_k: int = 3,
    rounds: int | None = None,
    limits: ResourceLimits | None = None,
    pair_kernel: PairKernelConfig | None = None,
    refinement_backend: RefinementBackend = "production",
) -> WLComparisonResult:
    """Run exact joint paper-``k`` WL on two root graphs.

    ``refinement_backend='shared-multiset'`` uses the same blocked FWL
    implementation across tuple arities, including atomic initialization.
    The default production route uses ``pair_kernel`` for paper-3 WL and
    generic sorted multisets for higher dimensions. Every route is exact.
    """

    _require_int("paper_k", paper_k, minimum=3)
    if rounds is not None:
        _require_int("rounds", rounds)
    limits = limits or ResourceLimits()
    left_graph = index_graph(left, nodes=left_nodes)
    right_graph = index_graph(right, nodes=right_nodes)
    return _joint_fwl(
        (left_graph, right_graph),
        paper_k=paper_k,
        rounds=rounds,
        limits=limits,
        pair_kernel=pair_kernel,
        refinement_backend=refinement_backend,
    )


def compare_ilg_wl(
    left: GraphInput,
    right: GraphInput,
    *,
    left_nodes: Iterable[Hashable] | None = None,
    right_nodes: Iterable[Hashable] | None = None,
    paper_k: int = 3,
    line_depth: int = 0,
    rounds: int | None = None,
    limits: ResourceLimits | None = None,
    pair_kernel: PairKernelConfig | None = None,
    refinement_backend: RefinementBackend = "production",
) -> ILGComparisonResult:
    """Compare the exact level ``L^line_depth`` (not the cumulative tower)."""

    _require_int("paper_k", paper_k, minimum=3)
    _require_int("line_depth", line_depth)
    if rounds is not None:
        _require_int("rounds", rounds)
    limits = limits or ResourceLimits()
    left_root = index_graph(left, nodes=left_nodes)
    right_root = index_graph(right, nodes=right_nodes)
    left_levels = iterated_line_graph(left_root, line_depth, limits=limits.line_graph_limits)
    right_levels = iterated_line_graph(right_root, line_depth, limits=limits.line_graph_limits)
    comparison = _joint_fwl(
        (left_levels[-1].graph, right_levels[-1].graph),
        paper_k=paper_k,
        rounds=rounds,
        limits=limits,
        pair_kernel=pair_kernel,
        refinement_backend=refinement_backend,
    )
    return ILGComparisonResult(
        paper_k=paper_k,
        line_depth=line_depth,
        comparison=comparison,
        left_levels=tuple(level.stats for level in left_levels),
        right_levels=tuple(level.stats for level in right_levels),
    )


def compare_ilg_tower(
    left: GraphInput,
    right: GraphInput,
    *,
    left_nodes: Iterable[Hashable] | None = None,
    right_nodes: Iterable[Hashable] | None = None,
    paper_k: int = 3,
    max_depth: int = 0,
    rounds: int | None = None,
    early_stop: bool = True,
    limits: ResourceLimits | None = None,
    pair_kernel: PairKernelConfig | None = None,
    refinement_backend: RefinementBackend = "production",
) -> TowerComparisonResult:
    """Compare cumulative signatures at depths ``0, ..., max_depth``.

    The cumulative form is the safe general-simple-graph model: a distinction
    found at an earlier level is never discarded even when a line transform
    later forgets isolates or a Whitney exceptional root component.
    """

    _require_int("paper_k", paper_k, minimum=3)
    _require_int("max_depth", max_depth)
    if rounds is not None:
        _require_int("rounds", rounds)
    if type(early_stop) is not bool:
        raise ValueError("early_stop must be Boolean")
    limits = limits or ResourceLimits()
    left_graph = index_graph(left, nodes=left_nodes)
    right_graph = index_graph(right, nodes=right_nodes)
    level_results: list[TowerLevelResult] = []

    for depth in range(max_depth + 1):
        comparison = _joint_fwl(
            (left_graph, right_graph),
            paper_k=paper_k,
            rounds=rounds,
            limits=limits,
            pair_kernel=pair_kernel,
            refinement_backend=refinement_backend,
        )
        left_stats = GraphStats(
            depth,
            left_graph.order,
            left_graph.edge_count,
            left_graph.max_degree,
        )
        right_stats = GraphStats(
            depth,
            right_graph.order,
            right_graph.edge_count,
            right_graph.max_degree,
        )
        level_results.append(TowerLevelResult(depth, left_stats, right_stats, comparison))
        if comparison.distinguished and early_stop:
            return TowerComparisonResult(
                paper_k=paper_k,
                requested_depth=max_depth,
                distinguished=True,
                first_separating_depth=depth,
                levels=tuple(level_results),
                stop_reason="distinguished",
            )
        if depth < max_depth:
            left_graph = line_graph_once(left_graph, limits=limits.line_graph_limits)
            right_graph = line_graph_once(right_graph, limits=limits.line_graph_limits)

    first_depth = next((level.depth for level in level_results if level.distinguished), None)
    return TowerComparisonResult(
        paper_k=paper_k,
        requested_depth=max_depth,
        distinguished=first_depth is not None,
        first_separating_depth=first_depth,
        levels=tuple(level_results),
        stop_reason="distinguished" if first_depth is not None else "max_depth",
    )
