"""Build uncolored inputs for the optional cumulative neural baseline."""

from __future__ import annotations

import numpy as np
import torch

from ..graphs import (
    GraphResourceError,
    IndexedGraph,
    LineGraphLimits,
    line_graph_once,
)
from .model import LevelInput
from .relations import relation_codes_from_adjacency, relation_codes_from_endpoints


def uncolored_level_inputs(
    graph: IndexedGraph,
    max_depth: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    limits: LineGraphLimits | None = None,
    max_pair_states: int | None = 5_000_000,
) -> tuple[LevelInput, ...]:
    """Build cumulative baseline inputs without a final line adjacency.

    ``max_pair_states`` is checked before allocating any quadratic relation
    tensor.  Set it to ``None`` only when an external memory policy is already
    enforcing a safe carrier size.  This helper intentionally constructs every
    requested level for :class:`CumulativeILG3Model`; it is not used by the
    exact ledger-plus-top endpoint executor.
    """

    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be an integer >= 0")
    if max_pair_states is not None and (type(max_pair_states) is not int or max_pair_states < 0):
        raise ValueError("max_pair_states must be a nonnegative integer or None")
    limits = limits or LineGraphLimits()
    endpoint_levels = _neural_endpoint_levels(
        graph,
        max_depth,
        limits=limits,
        max_pair_states=max_pair_states,
    )
    outputs: list[LevelInput] = []
    for depth, parent_endpoints in enumerate(endpoint_levels):
        order = graph.order if depth == 0 else len(parent_endpoints)
        pair_states = order * order
        if max_pair_states is not None and pair_states > max_pair_states:
            raise GraphResourceError(
                f"line depth {depth} needs {pair_states:,} pair states, above the limit "
                f"{max_pair_states:,}"
            )
        features = torch.ones((order, 1), dtype=dtype, device=device)
        if depth == 0:
            adjacency = torch.zeros((order, order), dtype=torch.bool, device=device)
            if graph.edge_count:
                endpoints = torch.from_numpy(
                    np.array(graph.endpoints, dtype=np.int64, copy=True)
                ).to(device=device)
                adjacency[endpoints[:, 0], endpoints[:, 1]] = True
                adjacency[endpoints[:, 1], endpoints[:, 0]] = True
            relations = relation_codes_from_adjacency(adjacency)
        else:
            assert parent_endpoints is not None
            parents = torch.from_numpy(np.array(parent_endpoints, dtype=np.int64, copy=True)).to(
                device=device
            )
            relations = relation_codes_from_endpoints(parents)
        outputs.append(LevelInput(features, relations))
    return tuple(outputs)


def _neural_endpoint_levels(
    graph: IndexedGraph,
    max_depth: int,
    *,
    limits: LineGraphLimits,
    max_pair_states: int | None,
) -> tuple[np.ndarray | None, ...]:
    """Return only the endpoint tables needed for neural pair initialization."""

    if limits.max_vertices is not None and graph.order > limits.max_vertices:
        raise GraphResourceError(
            f"root graph has {graph.order:,} vertices, above the limit {limits.max_vertices:,}"
        )
    if limits.max_edges is not None and graph.edge_count > limits.max_edges:
        raise GraphResourceError(
            f"root graph has {graph.edge_count:,} edges, above the limit {limits.max_edges:,}"
        )
    _check_pair_state_count(0, graph.order, max_pair_states)

    endpoint_levels: list[np.ndarray | None] = [None]
    current = graph
    for depth in range(1, max_depth + 1):
        order = current.edge_count
        if limits.max_vertices is not None and order > limits.max_vertices:
            raise GraphResourceError(
                f"line depth {depth} has {order:,} vertices, above the limit "
                f"{limits.max_vertices:,}"
            )
        _check_pair_state_count(depth, order, max_pair_states)
        endpoint_levels.append(current.endpoints)
        if depth < max_depth:
            current = line_graph_once(current, limits=limits)
    return tuple(endpoint_levels)


def _check_pair_state_count(
    depth: int,
    order: int,
    max_pair_states: int | None,
) -> None:
    pair_states = order * order
    if max_pair_states is not None and pair_states > max_pair_states:
        raise GraphResourceError(
            f"line depth {depth} needs {pair_states:,} pair states, above the limit "
            f"{max_pair_states:,}"
        )


__all__ = ["uncolored_level_inputs"]
