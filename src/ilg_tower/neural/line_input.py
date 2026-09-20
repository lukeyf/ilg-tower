"""Atomic relation inputs for a prescribed iterated line graph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..exact import RootLossLedger, root_loss_ledger
from ..graphs import GraphResourceError, IndexedGraph, LineGraphLimits, line_graph_once
from .relations import relation_codes_from_endpoints


def _nonnegative(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class LineGraphInput:
    """Prepared input to one graph encoder, with exact non-neural metadata.

    ``relation_codes`` has shape ``[N,N]`` and codes 0 for equality, 1 for
    adjacency, and 2 otherwise. ``root_ledger`` keeps Python integer counts;
    its order is claw components followed by P_1, ..., P_depth components.
    At depth zero the appended ledger is empty. Optional parent endpoint rows
    refer to the immediately preceding graph and must not be used as numeric
    node features: their identifiers depend on labelling.
    """

    depth: int
    relation_codes: Tensor
    root_ledger: RootLossLedger
    parent_endpoints: Tensor | None = None

    def __post_init__(self) -> None:
        _nonnegative("depth", self.depth)
        relations = self.relation_codes
        if (
            relations.ndim != 2
            or relations.shape[0] != relations.shape[1]
            or relations.dtype != torch.long
        ):
            raise ValueError("relation_codes must be a square torch.long tensor")
        if self.root_ledger.depth != self.depth:
            raise ValueError("root ledger and line input depths differ")
        if self.parent_endpoints is not None:
            if self.depth == 0:
                raise ValueError("depth zero has no parent endpoint rows")
            if (
                self.parent_endpoints.shape != (self.order, 2)
                or self.parent_endpoints.dtype != torch.long
                or self.parent_endpoints.device != relations.device
            ):
                raise ValueError(
                    "parent_endpoints must be an [N,2] torch.long tensor on the input device"
                )

    @property
    def order(self) -> int:
        return int(self.relation_codes.shape[0])

    @property
    def ledger_values(self) -> tuple[int, ...]:
        if self.depth == 0:
            return ()
        return (
            self.root_ledger.claw_components,
            *self.root_ledger.path_component_multiplicities,
        )

    def to(self, device: torch.device | str) -> LineGraphInput:
        """Move neural input tensors; keep the exact integer ledger unchanged."""

        return LineGraphInput(
            self.depth,
            self.relation_codes.to(device),
            self.root_ledger,
            None if self.parent_endpoints is None else self.parent_endpoints.to(device),
        )


def prepare_line_input(
    graph: IndexedGraph,
    *,
    depth: int,
    max_order: int = 256,
    limits: LineGraphLimits | None = None,
    retain_parent_endpoints: bool = False,
) -> LineGraphInput:
    """Prepare the final atomic relations and exact root loss ledger on CPU.

    Only intermediate endpoint tables are constructed. At positive depth the
    final relation matrix is derived directly from its parent's edges; the
    final edge table and all intermediate pair matrices are absent. Pair
    storage is still quadratic, and iteration can still grow rapidly.

    ``max_order`` bounds the final pair carrier before allocation. ``limits``
    bounds vertices and edges at every level, including the root and implicit
    final level. Resource failures abort preparation; they are not isomorphism
    decisions. The input is an unlabelled finite simple ``IndexedGraph``.
    """

    _nonnegative("depth", depth)
    _nonnegative("max_order", max_order)
    if not isinstance(graph, IndexedGraph):
        raise TypeError("graph must be an IndexedGraph; use index_graph to normalize it")
    if type(retain_parent_endpoints) is not bool:
        raise ValueError("retain_parent_endpoints must be Boolean")
    limits = limits or LineGraphLimits()
    if limits.max_vertices is not None and graph.order > limits.max_vertices:
        raise GraphResourceError("root exceeds the vertex construction limit")
    if limits.max_edges is not None and graph.edge_count > limits.max_edges:
        raise GraphResourceError("root exceeds the edge construction limit")
    current = graph
    for _ in range(1, depth):
        current = line_graph_once(current, limits=limits)
    order = current.edge_count if depth else current.order
    if order > max_order:
        raise GraphResourceError(f"final carrier order {order} exceeds max_order {max_order}")
    if limits.max_vertices is not None and order > limits.max_vertices:
        raise GraphResourceError("final carrier exceeds the vertex construction limit")
    parents = None
    if depth:
        # Every adjacent edge pair shares exactly one vertex in a simple graph.
        final_edges = sum(int(degree) * (int(degree) - 1) // 2 for degree in current.degrees)
        if limits.max_edges is not None and final_edges > limits.max_edges:
            raise GraphResourceError("final carrier exceeds the edge construction limit")
        parents = torch.from_numpy(np.array(current.endpoints, copy=True))
        relations = relation_codes_from_endpoints(parents)
    else:
        relations = torch.full((order, order), 2, dtype=torch.long)
        if current.edge_count:
            left, right = torch.from_numpy(np.array(current.endpoints.T, copy=True))
            relations[left, right] = relations[right, left] = 1
        relations.fill_diagonal_(0)
    return LineGraphInput(
        depth,
        relations,
        root_loss_ledger(graph, depth=depth),
        parents if retain_parent_endpoints else None,
    )
