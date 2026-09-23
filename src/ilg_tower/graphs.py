"""Endpoint-native finite simple graphs and iterated line graphs.

The implementation deliberately avoids a dense adjacency matrix.  A graph is
stored as a sorted ``(edge_count, 2)`` endpoint table.  At line depth ``r > 0``
the vertex endpoint table is exactly the edge table from depth ``r - 1``.  This
small representation is useful both for exact refinement and for neural models
that need to recover the two parents of a line-graph vertex.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

Edge = tuple[Hashable, Hashable]


class GraphResourceError(RuntimeError):
    """A requested line-graph level exceeds an explicit resource limit."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    """Validate public integer parameters without accepting Boolean values."""

    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _endpoint_array(values: object, *, copy: bool = True) -> np.ndarray:
    """Return an owned, normalized, read-only ``int64`` endpoint array."""

    array = np.asarray(values)
    if array.size == 0:
        array = np.empty((0, 2), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("endpoints must have shape (edge_count, 2)")
    if array.dtype.kind not in "iu":
        raise ValueError("endpoints must contain integers; use index_graph for arbitrary labels")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError("endpoints must fit in int64")
    if copy or array.dtype != np.int64 or not array.flags.c_contiguous or array.flags.writeable:
        array = np.array(array, dtype=np.int64, order="C", copy=True)
        array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class IndexedGraph:
    """A loopless simple graph on the vertex set ``range(order)``.

    Direct construction is intentionally strict: endpoints must already be
    normalized with ``u < v`` and duplicate edges are rejected.  Use
    :func:`index_graph` to normalize arbitrary hashable vertex labels.
    """

    order: int
    endpoints: np.ndarray

    def __post_init__(self) -> None:
        _require_int("order", self.order)
        endpoints = _endpoint_array(self.endpoints)
        if endpoints.size:
            if np.any(endpoints[:, 0] >= endpoints[:, 1]):
                raise ValueError("endpoints must be normalized with u < v")
            if int(endpoints.min()) < 0 or int(endpoints.max()) >= self.order:
                raise ValueError("an endpoint lies outside range(order)")
            permutation = np.lexsort((endpoints[:, 1], endpoints[:, 0]))
            endpoints = np.array(endpoints[permutation], order="C", copy=True)
            if len(endpoints) > 1 and np.any(np.all(endpoints[1:] == endpoints[:-1], axis=1)):
                raise ValueError("duplicate edges are not allowed")
            endpoints.flags.writeable = False
        object.__setattr__(self, "endpoints", endpoints)

    @property
    def vertex_count(self) -> int:
        """Compatibility alias for :attr:`order`."""

        return self.order

    @property
    def edge_count(self) -> int:
        return int(self.endpoints.shape[0])

    @property
    def degrees(self) -> np.ndarray:
        if self.order == 0:
            return np.empty(0, dtype=np.int64)
        if self.edge_count == 0:
            return np.zeros(self.order, dtype=np.int64)
        return np.bincount(self.endpoints.ravel(), minlength=self.order)

    @property
    def max_degree(self) -> int:
        degrees = self.degrees
        return int(degrees.max(initial=0))

    def iter_edges(self) -> Iterator[tuple[int, int]]:
        for left, right in self.endpoints:
            yield int(left), int(right)


@dataclass(frozen=True, slots=True)
class CompactUpperGraph:
    """A compact simple graph stored by its sorted upper-triangle rows.

    ``upper_neighbors[row_offsets[u]:row_offsets[u + 1]]`` contains exactly
    the neighbors ``v > u``.  The representation needs one integer per
    undirected edge, rather than the two endpoint integers used by
    :class:`IndexedGraph` or the two directed entries used by ordinary CSR.

    This is particularly useful for the final carrier in a line tower: the
    graph can be inspected by sparse algorithms without paying for a dense
    adjacency matrix or Python graph objects.  It deliberately does not
    masquerade as :class:`IndexedGraph`; algorithms that require an endpoint
    table must opt into materializing one.
    """

    order: int
    row_offsets: np.ndarray
    upper_neighbors: np.ndarray

    def __post_init__(self) -> None:
        _require_int("order", self.order)
        offsets = np.asarray(self.row_offsets)
        neighbors = np.asarray(self.upper_neighbors)
        if offsets.dtype != np.dtype("<u8"):
            raise ValueError("row_offsets must have little-endian uint64 dtype")
        if neighbors.dtype not in (np.dtype("<u4"), np.dtype("<u8")):
            raise ValueError("upper_neighbors must have little-endian uint32 or uint64 dtype")
        if offsets.ndim != 1 or len(offsets) != self.order + 1:
            raise ValueError("row_offsets must have shape (order + 1,)")
        if neighbors.ndim != 1:
            raise ValueError("upper_neighbors must be one-dimensional")
        if not offsets.flags.c_contiguous or not neighbors.flags.c_contiguous:
            raise ValueError("compact graph arrays must be C-contiguous")
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(neighbors):
            raise ValueError("row_offsets do not span upper_neighbors")
        if len(offsets) > 1 and np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("row_offsets must be monotone")
        if neighbors.size and int(neighbors.max()) >= self.order:
            raise ValueError("an upper neighbor lies outside range(order)")
        for left in range(self.order):
            start = int(offsets[left])
            stop = int(offsets[left + 1])
            row = neighbors[start:stop]
            if row.size and int(row[0]) <= left:
                raise ValueError("upper-neighbor rows must contain only vertices v > u")
            if row.size > 1 and np.any(row[1:] <= row[:-1]):
                raise ValueError("upper-neighbor rows must be strictly sorted")
        if offsets.flags.writeable:
            offsets = np.array(offsets, copy=True)
            offsets.flags.writeable = False
        if neighbors.flags.writeable:
            neighbors = np.array(neighbors, copy=True)
            neighbors.flags.writeable = False
        object.__setattr__(self, "row_offsets", offsets)
        object.__setattr__(self, "upper_neighbors", neighbors)

    @property
    def edge_count(self) -> int:
        return int(self.upper_neighbors.size)

    @property
    def degrees(self) -> np.ndarray:
        upper = np.diff(self.row_offsets).astype(np.int64, copy=False)
        if not self.edge_count:
            return np.array(upper, copy=True)
        lower = np.bincount(
            self.upper_neighbors.astype(np.int64, copy=False),
            minlength=self.order,
        )
        return upper + lower

    @property
    def max_degree(self) -> int:
        return int(self.degrees.max(initial=0))

    @property
    def payload_bytes(self) -> int:
        return int(self.row_offsets.nbytes + self.upper_neighbors.nbytes)

    def iter_edges(self) -> Iterator[tuple[int, int]]:
        for left in range(self.order):
            start = int(self.row_offsets[left])
            stop = int(self.row_offsets[left + 1])
            for right in self.upper_neighbors[start:stop]:
                yield left, int(right)


@dataclass(frozen=True, slots=True)
class CompactLinePreflight:
    """Exact sizes and conservative NumPy payload for a compact line graph."""

    vertices: int
    edges: int
    index_bytes: int
    retained_bytes: int
    estimated_peak_payload_bytes: int


@dataclass(frozen=True, slots=True)
class LineGraphLimits:
    """Hard construction limits, checked before allocating a new level."""

    max_vertices: int | None = 250_000
    max_edges: int | None = 8_000_000

    def __post_init__(self) -> None:
        for name, value in (
            ("max_vertices", self.max_vertices),
            ("max_edges", self.max_edges),
        ):
            if value is not None:
                _require_int(name, value)


@dataclass(frozen=True, slots=True)
class GraphStats:
    depth: int
    vertices: int
    edges: int
    max_degree: int

    def __post_init__(self) -> None:
        _require_int("depth", self.depth)
        _require_int("vertices", self.vertices)
        _require_int("edges", self.edges)
        _require_int("max_degree", self.max_degree)

    def to_dict(self) -> dict[str, int]:
        return {
            "depth": self.depth,
            "vertices": self.vertices,
            "edges": self.edges,
            "max_degree": self.max_degree,
        }


@dataclass(frozen=True, slots=True)
class LineGraphLevel:
    """One level of a line tower.

    ``vertex_endpoints`` is ``None`` at the root.  At every positive depth it
    has one row per current vertex and records the two vertices in the previous
    level whose edge became that vertex.
    """

    depth: int
    graph: IndexedGraph
    vertex_endpoints: np.ndarray | None

    def __post_init__(self) -> None:
        _require_int("depth", self.depth)
        if self.depth == 0:
            if self.vertex_endpoints is not None:
                raise ValueError("the root has no parent endpoint table")
            return
        if self.vertex_endpoints is None:
            raise ValueError("positive line levels need parent endpoints")
        # Reuse an immutable parent graph endpoint table without copying it.
        endpoints = _endpoint_array(self.vertex_endpoints, copy=False)
        if len(endpoints) != self.graph.order:
            raise ValueError("one parent endpoint row is required per vertex")
        object.__setattr__(self, "vertex_endpoints", endpoints)

    @property
    def stats(self) -> GraphStats:
        return GraphStats(
            depth=self.depth,
            vertices=self.graph.order,
            edges=self.graph.edge_count,
            max_degree=self.graph.max_degree,
        )


def index_graph(
    edges: Iterable[Edge] | IndexedGraph,
    *,
    nodes: Iterable[Hashable] | None = None,
) -> IndexedGraph:
    """Normalize an arbitrary finite simple graph to integer endpoints.

    Duplicate input edges are harmless and are collapsed.  Supplying ``nodes``
    is necessary when isolated vertices matter.
    """

    if isinstance(edges, IndexedGraph):
        if nodes is not None:
            raise ValueError("nodes cannot accompany an IndexedGraph")
        return edges

    materialized = list(edges)
    ordered_nodes: dict[Hashable, None] = {}
    if nodes is not None:
        for node in nodes:
            ordered_nodes.setdefault(node, None)
    for left, right in materialized:
        ordered_nodes.setdefault(left, None)
        ordered_nodes.setdefault(right, None)

    indices = {node: position for position, node in enumerate(ordered_nodes)}
    normalized: set[tuple[int, int]] = set()
    for left, right in materialized:
        left_index = indices[left]
        right_index = indices[right]
        if left_index == right_index:
            raise ValueError("loops are not supported")
        if left_index > right_index:
            left_index, right_index = right_index, left_index
        normalized.add((left_index, right_index))

    endpoints = (
        np.asarray(sorted(normalized), dtype=np.int64)
        if normalized
        else np.empty((0, 2), dtype=np.int64)
    )
    return IndexedGraph(len(indices), endpoints)


def _predicted_line_edge_count(degrees: np.ndarray) -> int:
    # Python integers keep the preflight exact even when a pathological input
    # would overflow int64 before a resource guard rejects it.
    return sum(int(degree) * (int(degree) - 1) // 2 for degree in degrees)


def _check_size(
    *,
    vertices: int,
    edges: int,
    limits: LineGraphLimits,
    context: str,
) -> None:
    if limits.max_vertices is not None and vertices > limits.max_vertices:
        raise GraphResourceError(
            f"{context} has {vertices:,} vertices, above the limit {limits.max_vertices:,}"
        )
    if limits.max_edges is not None and edges > limits.max_edges:
        raise GraphResourceError(
            f"{context} has {edges:,} edges, above the limit {limits.max_edges:,}"
        )


def preflight_compact_line_graph(
    graph: IndexedGraph,
    *,
    limits: LineGraphLimits | None = None,
) -> CompactLinePreflight:
    """Return exact output sizes before allocating a compact line graph.

    The payload estimate counts the retained upper-triangle representation,
    the input endpoint table, and every large NumPy work array used by
    :func:`line_graph_once_compact`.  It is deliberately a payload estimate,
    not a process-RSS guarantee; callers launching large jobs should add a
    fixed interpreter headroom and an external RSS watchdog.
    """

    limits = limits or LineGraphLimits()
    degrees = graph.degrees
    line_vertices = graph.edge_count
    line_edges = _predicted_line_edge_count(degrees)
    _check_size(
        vertices=line_vertices,
        edges=line_edges,
        limits=limits,
        context="compact line graph",
    )
    index_bytes = 4 if line_vertices <= np.iinfo(np.uint32).max else 8
    retained = (line_vertices + 1) * 8 + line_edges * index_bytes

    # Large construction arrays, counted at their simultaneous worst case:
    # input endpoints; compact endpoint copy; stable-sort permutation;
    # repeated edge IDs and grouped incidence IDs; degree/offset/count/cursor
    # arrays; and the retained output itself.  Small Python-loop temporaries
    # are intentionally excluded and belong in caller headroom.
    endpoint_entries = 2 * graph.edge_count
    estimated_peak = graph.endpoints.nbytes
    estimated_peak += endpoint_entries * index_bytes
    estimated_peak += endpoint_entries * 8
    estimated_peak += 2 * endpoint_entries * index_bytes
    estimated_peak += graph.order * 8
    estimated_peak += (graph.order + 1) * 8
    estimated_peak += line_vertices * 8
    estimated_peak += (line_vertices + 1) * 8
    estimated_peak += line_vertices * 8
    estimated_peak += line_edges * index_bytes
    return CompactLinePreflight(
        vertices=line_vertices,
        edges=line_edges,
        index_bytes=index_bytes,
        retained_bytes=retained,
        estimated_peak_payload_bytes=int(estimated_peak),
    )


def line_graph_once_compact(
    graph: IndexedGraph,
    *,
    limits: LineGraphLimits | None = None,
    max_estimated_peak_payload_bytes: int | None = None,
) -> CompactUpperGraph:
    """Construct ``L(graph)`` in one-integer-per-edge upper-CSR form.

    Unlike :func:`line_graph_once`, this path never builds an ``(m, 2)``
    int64 output and never performs a global lexicographic sort.  It groups
    the input incidence relation once, counts output rows, fills each row
    directly, and sorts only within that row.  For the last level of a large
    tower this removes both the Python-object explosion of NetworkX and the
    full-output sorting copy of :class:`IndexedGraph`.
    """

    if max_estimated_peak_payload_bytes is not None:
        _require_int(
            "max_estimated_peak_payload_bytes",
            max_estimated_peak_payload_bytes,
            minimum=1,
        )
    preflight = preflight_compact_line_graph(graph, limits=limits)
    if (
        max_estimated_peak_payload_bytes is not None
        and preflight.estimated_peak_payload_bytes > max_estimated_peak_payload_bytes
    ):
        raise GraphResourceError(
            "compact line graph estimated peak payload "
            f"{preflight.estimated_peak_payload_bytes:,} bytes exceeds "
            f"{max_estimated_peak_payload_bytes:,}"
        )

    index_dtype = np.dtype("<u4") if preflight.index_bytes == 4 else np.dtype("<u8")
    endpoints = graph.endpoints.astype(index_dtype, copy=True)
    incident_vertices = endpoints.ravel()
    edge_ids = np.repeat(
        np.arange(graph.edge_count, dtype=index_dtype),
        2,
    )
    permutation = np.argsort(incident_vertices, kind="stable")
    incidence_edges = edge_ids[permutation]
    degrees = np.bincount(
        incident_vertices.astype(np.int64, copy=False),
        minlength=graph.order,
    ).astype(np.uint64, copy=False)
    incidence_offsets = np.empty(graph.order + 1, dtype=np.uint64)
    incidence_offsets[0] = 0
    np.cumsum(degrees, out=incidence_offsets[1:])

    row_counts = np.zeros(preflight.vertices, dtype=np.uint64)
    for vertex in range(graph.order):
        start = int(incidence_offsets[vertex])
        stop = int(incidence_offsets[vertex + 1])
        bucket = incidence_edges[start:stop]
        size = len(bucket)
        if size > 1:
            row_counts[bucket[:-1]] += np.arange(size - 1, 0, -1, dtype=np.uint64)

    row_offsets = np.empty(preflight.vertices + 1, dtype=np.uint64)
    row_offsets[0] = 0
    np.cumsum(row_counts, out=row_offsets[1:])
    if int(row_offsets[-1]) != preflight.edges:
        raise AssertionError("compact line row counts changed the exact edge total")

    upper_neighbors = np.empty(preflight.edges, dtype=index_dtype)
    cursors = row_offsets[:-1].copy()
    for vertex in range(graph.order):
        start = int(incidence_offsets[vertex])
        stop = int(incidence_offsets[vertex + 1])
        bucket = incidence_edges[start:stop]
        size = len(bucket)
        for position in range(size - 1):
            left = int(bucket[position])
            length = size - position - 1
            output_start = int(cursors[left])
            upper_neighbors[output_start : output_start + length] = bucket[position + 1 :]
            cursors[left] += length
    if not np.array_equal(cursors, row_offsets[1:]):
        raise AssertionError("compact line construction did not fill every row")

    # Each source edge has two endpoint buckets.  Their contributions to one
    # output row are individually sorted but may be interleaved, so finish
    # with cheap row-local sorts.  A simple input prevents duplicates.
    for left in range(preflight.vertices):
        start = int(row_offsets[left])
        stop = int(row_offsets[left + 1])
        if stop - start > 1:
            upper_neighbors[start:stop].sort()

    row_offsets.flags.writeable = False
    upper_neighbors.flags.writeable = False
    return CompactUpperGraph(
        order=preflight.vertices,
        row_offsets=row_offsets,
        upper_neighbors=upper_neighbors,
    )


def line_graph_once(
    graph: IndexedGraph,
    *,
    limits: LineGraphLimits | None = None,
) -> IndexedGraph:
    """Construct ``L(graph)`` from incidence buckets.

    The exact output sizes are computed and checked before the output endpoint
    array is allocated.
    """

    limits = limits or LineGraphLimits()
    degrees = graph.degrees
    line_vertices = graph.edge_count
    line_edges = _predicted_line_edge_count(degrees)
    _check_size(
        vertices=line_vertices,
        edges=line_edges,
        limits=limits,
        context="line graph",
    )

    incidence: list[list[int]] = [[] for _ in range(graph.order)]
    for edge_index, (left, right) in enumerate(graph.endpoints):
        incidence[int(left)].append(edge_index)
        incidence[int(right)].append(edge_index)

    output = np.empty((line_edges, 2), dtype=np.int64)
    cursor = 0
    for bucket in incidence:
        bucket_size = len(bucket)
        for left_position in range(bucket_size):
            left_edge = bucket[left_position]
            for right_position in range(left_position + 1, bucket_size):
                right_edge = bucket[right_position]
                if left_edge < right_edge:
                    output[cursor] = (left_edge, right_edge)
                else:
                    output[cursor] = (right_edge, left_edge)
                cursor += 1

    # In a simple graph two distinct edges meet at most once, so construction
    # cannot create duplicate line edges.  IndexedGraph sorts and validates.
    return IndexedGraph(line_vertices, output)


def iterated_line_graph(
    graph: IndexedGraph,
    depth: int,
    *,
    limits: LineGraphLimits | None = None,
) -> tuple[LineGraphLevel, ...]:
    """Return endpoint-native levels ``G, L(G), ..., L^depth(G)``."""

    _require_int("depth", depth)
    limits = limits or LineGraphLimits()
    _check_size(
        vertices=graph.order,
        edges=graph.edge_count,
        limits=limits,
        context="root graph",
    )

    levels = [LineGraphLevel(0, graph, None)]
    current = graph
    for current_depth in range(1, depth + 1):
        parent_endpoints = current.endpoints
        current = line_graph_once(current, limits=limits)
        levels.append(LineGraphLevel(current_depth, current, parent_endpoints))
    return tuple(levels)


# A descriptive compatibility alias used in a few research notes.
IndexedSimpleGraph = IndexedGraph
