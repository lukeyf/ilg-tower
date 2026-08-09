"""Exact line-graph growth helpers used by audits and resource gates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GrowthCount:
    """One graph-size row and its pair-FWL state/work proxies."""

    depth: int
    vertices: int
    edges: int
    max_degree: int
    pair_states: int
    replacement_messages: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def next_line_counts(degrees: Iterable[int]) -> tuple[int, int]:
    """Return ``(|V(L(G))|, |E(L(G))|)`` from the degrees of simple ``G``."""

    degree_tuple = tuple(int(value) for value in degrees)
    if any(value < 0 for value in degree_tuple):
        raise ValueError("degrees must be nonnegative")
    degree_sum = sum(degree_tuple)
    if degree_sum % 2:
        raise ValueError("a graph degree sum must be even")
    return degree_sum // 2, sum(value * (value - 1) // 2 for value in degree_tuple)


def growth_row(graph: Any, depth: int) -> GrowthCount:
    """Build a backend-independent resource row for an indexed graph."""

    vertices = _integer_attribute(graph, "vertex_count", "num_vertices", "n")
    edges = _integer_attribute(graph, "edge_count", "num_edges", "m")
    degrees = _degrees(graph, vertices)
    return GrowthCount(
        depth=depth,
        vertices=vertices,
        edges=edges,
        max_degree=max(degrees, default=0),
        pair_states=vertices * vertices,
        replacement_messages=vertices * vertices * vertices,
    )


def materialized_growth(
    graph: Any, max_depth: int, *, limits: Any = None
) -> tuple[GrowthCount, ...]:
    """Materialize levels through the public line-graph API and count them."""

    if max_depth < 0:
        raise ValueError("max_depth must be nonnegative")
    from ilg_tower.graphs import iterated_line_graph

    kwargs = {} if limits is None else {"limits": limits}
    levels = iterated_line_graph(graph, max_depth, **kwargs)
    rows = []
    for depth, level in enumerate(levels):
        level_graph = getattr(level, "graph", level)
        rows.append(growth_row(level_graph, depth))
    return tuple(rows)


def _integer_attribute(instance: Any, *names: str) -> int:
    for name in names:
        if hasattr(instance, name):
            value = getattr(instance, name)
            value = value() if callable(value) else value
            return int(value)
    try:
        return len(instance)
    except TypeError as exc:
        raise TypeError(f"cannot find any of integer attributes {names}") from exc


def _degrees(graph: Any, vertex_count: int) -> tuple[int, ...]:
    for name in ("degrees", "degree"):
        if hasattr(graph, name):
            values = getattr(graph, name)
            values = values() if callable(values) else values
            if hasattr(values, "values"):
                values = values.values()
            result = tuple(int(value) for value in values)
            if len(result) == vertex_count:
                return result
    if hasattr(graph, "adjacency"):
        adjacency = graph.adjacency
        return tuple(len(neighbors) for neighbors in adjacency)
    if hasattr(graph, "adj"):
        adjacency = graph.adj
        return tuple(len(neighbors) for neighbors in adjacency)
    raise TypeError("indexed graph exposes no recognized degree representation")
