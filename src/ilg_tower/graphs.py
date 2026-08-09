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

    array = np.asarray(values, dtype=np.int64)
    if array.size == 0:
        array = np.empty((0, 2), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("endpoints must have shape (edge_count, 2)")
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
