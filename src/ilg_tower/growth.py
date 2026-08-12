"""Exact line-tower growth forecasts and folklore-WL resource estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graphs import (
    IndexedGraph,
    LineGraphLevel,
    LineGraphLimits,
    iterated_line_graph,
)


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _capped_power(base: int, exponent: int, cap: int) -> int:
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
class GrowthLevel:
    """Exact structural statistics for one line-tower level."""

    depth: int
    vertices: int
    edges: int
    degree_sum: int
    degree_square_sum: int
    max_degree: int
    next_vertices: int
    next_edges: int

    def __post_init__(self) -> None:
        for name in (
            "depth",
            "vertices",
            "edges",
            "degree_sum",
            "degree_square_sum",
            "max_degree",
            "next_vertices",
            "next_edges",
        ):
            _require_int(name, getattr(self, name))

    @property
    def mean_degree(self) -> float:
        return self.degree_sum / self.vertices if self.vertices else 0.0

    @property
    def degree_variance(self) -> float:
        if not self.vertices:
            return 0.0
        mean = self.mean_degree
        return self.degree_square_sum / self.vertices - mean * mean

    @property
    def next_vertex_multiplier(self) -> float:
        return self.next_vertices / self.vertices if self.vertices else 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "depth": self.depth,
            "vertices": self.vertices,
            "edges": self.edges,
            "degree_sum": self.degree_sum,
            "degree_square_sum": self.degree_square_sum,
            "mean_degree": self.mean_degree,
            "degree_variance": self.degree_variance,
            "max_degree": self.max_degree,
            "next_vertices": self.next_vertices,
            "next_edges": self.next_edges,
            "next_vertex_multiplier": self.next_vertex_multiplier,
        }


@dataclass(frozen=True, slots=True)
class FWLResourceEstimate:
    """Materialized-state cost for one paper-``k`` folklore-WL level.

    Paper ``k`` uses folklore arity ``k - 1``.  ``replacement_messages``
    counts the length-``arity`` joint messages before multiplying by arity;
    ``color_lookups_per_round`` counts their scalar color entries.
    """

    paper_k: int
    arity: int
    vertices: int
    tuple_states: int
    replacement_messages_per_round: int
    color_lookups_per_round: int
    estimated_core_bytes: int
    reference_signature_bytes_upper_bound: int

    def __post_init__(self) -> None:
        _require_int("paper_k", self.paper_k, minimum=3)
        _require_int("arity", self.arity, minimum=2)
        for name in (
            "vertices",
            "tuple_states",
            "replacement_messages_per_round",
            "color_lookups_per_round",
            "estimated_core_bytes",
            "reference_signature_bytes_upper_bound",
        ):
            _require_int(name, getattr(self, name))

    def to_dict(self) -> dict[str, int]:
        return {
            "paper_k": self.paper_k,
            "arity": self.arity,
            "vertices": self.vertices,
            "tuple_states": self.tuple_states,
            "replacement_messages_per_round": (self.replacement_messages_per_round),
            "color_lookups_per_round": self.color_lookups_per_round,
            "estimated_core_bytes": self.estimated_core_bytes,
            "reference_signature_bytes_upper_bound": (self.reference_signature_bytes_upper_bound),
        }


@dataclass(frozen=True, slots=True)
class GrowthForecast:
    """An exact, constructible prefix of a line tower."""

    levels: tuple[GrowthLevel, ...]

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("a growth forecast must contain its root level")

    @property
    def max_depth(self) -> int:
        return len(self.levels) - 1

    @property
    def final(self) -> GrowthLevel:
        return self.levels[-1]

    def fwl_resources(self, paper_k: int = 3) -> tuple[FWLResourceEstimate, ...]:
        return tuple(
            estimate_fwl_resources(level.vertices, paper_k=paper_k) for level in self.levels
        )

    def to_dict(self, *, paper_k: int | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "max_depth": self.max_depth,
            "levels": [level.to_dict() for level in self.levels],
        }
        if paper_k is not None:
            payload["fwl_resources"] = [
                estimate.to_dict() for estimate in self.fwl_resources(paper_k=paper_k)
            ]
        return payload


def _growth_level(level: LineGraphLevel) -> GrowthLevel:
    graph = level.graph
    degrees = graph.degrees
    degree_sum = sum(map(int, degrees))
    degree_square_sum = sum(int(degree) ** 2 for degree in degrees)
    next_edges = sum(int(degree) * (int(degree) - 1) // 2 for degree in degrees)
    return GrowthLevel(
        depth=level.depth,
        vertices=graph.order,
        edges=graph.edge_count,
        degree_sum=degree_sum,
        degree_square_sum=degree_square_sum,
        max_degree=graph.max_degree,
        next_vertices=graph.edge_count,
        next_edges=next_edges,
    )


def forecast_growth(
    graph: IndexedGraph,
    max_depth: int,
    *,
    limits: LineGraphLimits | None = None,
) -> GrowthForecast:
    """Compute exact sizes through ``L^max_depth(graph)``.

    Forecasting deeper than one step necessarily tracks which endpoint pairs
    become adjacent; degree moments alone do not determine the next degree
    distribution.  This routine therefore uses the same compact endpoint
    construction as the model, with every next-level size checked before its
    endpoint array is allocated.
    """

    _require_int("max_depth", max_depth)
    levels = iterated_line_graph(graph, max_depth, limits=limits)
    return GrowthForecast(tuple(_growth_level(level) for level in levels))


def estimate_fwl_resources(
    vertices: int,
    *,
    paper_k: int = 3,
) -> FWLResourceEstimate:
    """Estimate materialized exact-FWL resources for one refinement round."""

    _require_int("vertices", vertices)
    _require_int("paper_k", paper_k, minimum=3)
    arity = paper_k - 1
    index_cap = int(np.iinfo(np.intp).max)
    tuple_states = _capped_power(vertices, arity, index_cap)
    if tuple_states > index_cap:
        raise ValueError(
            "materialized tuple state space exceeds the NumPy index-size backend limit"
        )
    replacement_messages = tuple_states * vertices
    color_lookups = replacement_messages * arity

    # Dense state/core arrays.  Exact unique-signature payloads remain data
    # dependent, so report the worst-case reference payload separately: every
    # state retaining an old uint64 plus every arity-wide uint64 message.
    estimated_bytes = tuple_states * 5 * 8 + vertices * vertices + (vertices + arity) * 8
    reference_signature_bytes = tuple_states * 8 * (1 + vertices * arity)
    return FWLResourceEstimate(
        paper_k=paper_k,
        arity=arity,
        vertices=vertices,
        tuple_states=tuple_states,
        replacement_messages_per_round=replacement_messages,
        color_lookups_per_round=color_lookups,
        estimated_core_bytes=estimated_bytes,
        reference_signature_bytes_upper_bound=reference_signature_bytes,
    )
