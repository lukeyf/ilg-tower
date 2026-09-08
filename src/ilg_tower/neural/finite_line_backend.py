"""Root-bound finite-round plans for unchanged universal line-adapter encoders.

The analytic routes cover exactly one interaction round at line depth three.
A bounded streaming route adds a second round for regular roots. Other
requests use the bounded literal CPU compiler.
No route changes the requested depth, layer count, model or learned inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from ..graphs import GraphResourceError, IndexedGraph, LineGraphLimits, line_graph_once
from .finite_round_plan import (
    FiniteRoundPlan,
    build_finite_round_plan,
    plan_from_irregular_r3_prefix,
    plan_from_regular_r3_prefix,
)
from .matrix_backend import root_graph_digest
from .regular_line_prefix import compile_regular_r3_prefix
from .relations import relation_codes_from_endpoints


def _integer(name: str, value: int, *, positive: bool = False) -> None:
    if type(value) is not int or value < int(positive):
        adjective = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a {adjective} integer")


def _execution_options(token_chunk_size: int, joint_execution: str) -> None:
    _integer("token_chunk_size", token_chunk_size, positive=True)
    if joint_execution not in ("auto", "tokens", "sine_products"):
        raise ValueError("joint_execution must be auto, tokens, or sine_products")


@dataclass(frozen=True)
class PreparedFiniteRoundBackend:
    """A prepared plan carrying the universal adapter's provenance contract.

    Provenance binds the labelled root and requested line depth. As with other
    prepared backends, it is not a certificate for externally modified tensors.
    ``to`` moves runtime plan metadata only; CPU audit matrices stay on CPU.
    No wrapper module is registered, so encoder parameter names stay unchanged.
    """

    plan: FiniteRoundPlan
    depth: int
    root_digest: str
    token_chunk_size: int = 65536
    joint_execution: str = "auto"
    final_source: object | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.plan, FiniteRoundPlan):
            raise TypeError("plan must be a FiniteRoundPlan")
        _integer("depth", self.depth)
        if not isinstance(self.root_digest, str) or not self.root_digest:
            raise ValueError("root_digest must be a nonempty string")
        _execution_options(self.token_chunk_size, self.joint_execution)
        if len(self.plan.partitions) != len(self.plan.transitions) + 1:
            raise ValueError("plan must contain a partition for every interaction round")
        if self.final_source is not None and self.final_source.order != self.plan.order:
            raise ValueError("final source and prefix must have the same carrier order")

    @property
    def order(self) -> int:
        return self.plan.order

    def to(self, device: torch.device | str) -> PreparedFiniteRoundBackend:
        return replace(self, plan=self.plan.to(device))


def _regular(root: IndexedGraph) -> bool:
    if not root.edge_count:
        return True
    # Avoid a degree vector proportional to an arbitrary number of isolates.
    if root.order > 2 * root.edge_count:
        return False
    degrees = root.degrees
    return bool(np.all(degrees == degrees[0]))


def _bounded_relations(
    root: IndexedGraph,
    depth: int,
    *,
    max_order: int,
    max_intermediate_order: int,
    max_intermediate_edges: int,
) -> Tensor:
    if root.order > max_intermediate_order:
        raise GraphResourceError("root order exceeds max_intermediate_order")
    if root.edge_count > max_intermediate_edges:
        raise GraphResourceError("root edges exceed max_intermediate_edges")
    limits = LineGraphLimits(max_intermediate_order, max_intermediate_edges)
    current = root
    for level in range(1, depth):
        if level == depth - 1:
            # These would become the final carrier's vertices. Refuse before
            # allocating its parent's potentially large endpoint table.
            predicted = sum(int(degree) * (int(degree) - 1) // 2 for degree in current.degrees)
            if predicted > max_order:
                raise GraphResourceError(
                    f"final carrier order {predicted} exceeds max_order {max_order}"
                )
        current = line_graph_once(current, limits=limits)
    order = current.edge_count if depth else current.order
    if order > max_order:
        raise GraphResourceError(f"final carrier order {order} exceeds max_order {max_order}")
    if depth:
        parents = torch.from_numpy(np.array(current.endpoints, copy=True))
        return relation_codes_from_endpoints(parents)
    relations = torch.full((order, order), 2, dtype=torch.long)
    if current.edge_count:
        left, right = torch.from_numpy(np.array(current.endpoints.T, copy=True))
        relations[left, right] = relations[right, left] = 1
    relations.fill_diagonal_(0)
    return relations


def build_finite_line_backend(
    root: IndexedGraph,
    depth: int,
    layers: int,
    *,
    max_order: int = 256,
    max_tokens: int = 2_000_000,
    max_signature_entries: int = 5_000_000,
    token_chunk_size: int = 65536,
    joint_execution: str = "auto",
    max_intermediate_order: int = 2048,
    max_intermediate_edges: int = 2_000_000,
    max_working_bytes: int = 256_000_000,
    max_histogram_entries: int = 2_000_000,
    max_group_operations: int = 50_000_000,
    max_target_pairs: int = 100_000,
    stream_final: bool = False,
    final_pair_chunk_size: int = 1024,
) -> PreparedFiniteRoundBackend:
    """Prepare the exact requested carrier and interaction rounds on CPU.

    At ``depth=3, layers=1`` the root uses an analytic prefix compiler,
    with no top-carrier pair enumeration. Regular roots use scalar pattern
    counts; other roots use degree-conditioned counts. ``max_intermediate_order`` then
    bounds ``|L(root)|`` and ``max_working_bytes`` bounds that compiler's NumPy
    payload. The dense-reference ``max_order`` limit does not block this route.

    At ``depth=3, layers=2`` regular roots use a streaming second-round query.
    ``max_target_pairs`` bounds the number of target queries before preparation.
    This avoids the top pair-color matrix but still visits every target pair.
    The irregular compiler's ``max_histogram_entries`` and
    ``max_group_operations`` separately bound cumulative histogram records
    and counting groups; they are not process memory/time measurements.

    Other requests construct bounded intermediate endpoint tables and the
    final atomic matrix. ``max_order`` bounds that final matrix's order;
    ``max_intermediate_order`` and ``max_intermediate_edges`` bound the root
    and each materialized intermediate. The last parent's edge count is also
    checked against ``max_order`` before allocation. The final edge table is
    never constructed. ``max_signature_entries`` applies to the dense exact
    histogram and streamed two-round compilers; ``max_tokens`` bounds retained
    runtime plan tokens on every route.

    These are representation guards, not measured process/GPU memory limits.
    Unsupported large multi-round cases raise ``GraphResourceError``. An
    analytic one-round prefix is never passed off as a multi-round plan.

    ``stream_final=True`` currently supports regular roots at depth three with
    two interactions: it retains the analytic first-round plan and queries all
    final targets in bounded batches, pooling and replaying the second layer.
    No complete second-round partition is prepared. ``max_target_pairs`` still
    bounds total quadratic query work; ``final_pair_chunk_size`` and the query
    workspace guard bound transient final-batch metadata separately.
    """

    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    if type(stream_final) is not bool:
        raise ValueError("stream_final must be Boolean")
    _integer("final_pair_chunk_size", final_pair_chunk_size, positive=True)
    for name, value in (
        ("depth", depth),
        ("layers", layers),
        ("max_order", max_order),
        ("max_tokens", max_tokens),
        ("max_signature_entries", max_signature_entries),
        ("max_intermediate_order", max_intermediate_order),
        ("max_intermediate_edges", max_intermediate_edges),
        ("max_working_bytes", max_working_bytes),
        ("max_histogram_entries", max_histogram_entries),
        ("max_group_operations", max_group_operations),
        ("max_target_pairs", max_target_pairs),
    ):
        _integer(name, value)
    _execution_options(token_chunk_size, joint_execution)
    if depth == 3 and layers in (1, 2):
        # Check before regularity detection allocates a degree vector. This
        # order bound concerns the analytic compiler's first line carrier.
        if root.edge_count > max_intermediate_order:
            raise GraphResourceError("first line-graph order exceeds max_intermediate_order")
        analytic = _regular(root)
    else:
        analytic = False
    if stream_final:
        if not (analytic and depth == 3 and layers == 2):
            raise ValueError(
                "analytic final streaming requires a regular root at depth=3, layers=2"
            )
        from .regular_second_plan import _regular_degree
        from .regular_second_stream import RegularSecondFinalSource
        from .regular_second_tiles import prepare_regular_second_tiles

        degree = _regular_degree(root, max_intermediate_order)
        line_degree = 2 * degree - 2 if root.edge_count else 0
        order = root.edge_count * line_degree * (line_degree - 1) // 2 if line_degree >= 2 else 0
        if order**2 > max_target_pairs:
            raise GraphResourceError("complete final target enumeration exceeds max_total_pairs")

        query = prepare_regular_second_tiles(
            root,
            max_intermediate_order=max_intermediate_order,
            max_working_bytes=max_working_bytes,
            max_tile_pairs=final_pair_chunk_size,
        )
        plan = plan_from_regular_r3_prefix(query.prefix)
        if sum(len(step.target) for step in plan.transitions) > max_tokens:
            raise GraphResourceError("retained prefix transitions exceed max_tokens")
        source = RegularSecondFinalSource(query, final_pair_chunk_size, max_target_pairs)
        return PreparedFiniteRoundBackend(
            plan, depth, root_graph_digest(root), token_chunk_size, joint_execution, source
        )
    if analytic and layers == 2:
        from .regular_second_plan import compile_regular_r3_two_rounds

        plan = compile_regular_r3_two_rounds(
            root,
            max_target_pairs=max_target_pairs,
            max_tokens=max_tokens,
            max_signature_entries=max_signature_entries,
            max_intermediate_order=max_intermediate_order,
            max_working_bytes=max_working_bytes,
        )
    elif analytic:
        prefix = compile_regular_r3_prefix(
            root,
            max_intermediate_order=max_intermediate_order,
            max_working_bytes=max_working_bytes,
        )
        tokens = sum(count > 0 for item in prefix.classes for count in item.replacement_counts)
        if tokens > max_tokens:
            raise GraphResourceError("cumulative transition tokens exceed planner limit")
        plan = plan_from_regular_r3_prefix(prefix)
    elif depth == 3 and layers == 1:
        from .irregular_line_prefix import compile_irregular_r3_prefix

        prefix = compile_irregular_r3_prefix(
            root,
            max_intermediate_order=max_intermediate_order,
            max_working_bytes=max_working_bytes,
            max_histogram_entries=max_histogram_entries,
            max_group_operations=max_group_operations,
        )
        tokens = sum(count > 0 for item in prefix.classes for count in item.replacement_counts)
        if tokens > max_tokens:
            raise GraphResourceError("cumulative transition tokens exceed planner limit")
        plan = plan_from_irregular_r3_prefix(prefix)
    else:
        relations = _bounded_relations(
            root,
            depth,
            max_order=max_order,
            max_intermediate_order=max_intermediate_order,
            max_intermediate_edges=max_intermediate_edges,
        )
        plan = build_finite_round_plan(
            relations,
            layers,
            max_order=max_order,
            max_tokens=max_tokens,
            max_signature_entries=max_signature_entries,
        )
    return PreparedFiniteRoundBackend(
        plan, depth, root_graph_digest(root), token_chunk_size, joint_execution
    )


__all__ = ["PreparedFiniteRoundBackend", "build_finite_line_backend"]
