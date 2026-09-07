"""Finite-round, lossless quotient execution of an endpoint pair GNN.

This research prototype prepares exact structural classes once, then evaluates
the existing bilinear pair layers on their weighted quotient. Refined color IDs
are indexing metadata only: learned states start from the three atomic relation
types. Dense and quotient execution use the same parameters and recurrence.

The planner still stores quadratic color matrices and performs exact cubic
refinement work. It is bounded to small carriers and does not solve line-graph
growth. Numerical parity is subject to floating summation order. Architecture
class expressivity requires sufficient layers, width, and injective readout;
arbitrary trained parameters are not asserted to realize stable 3-WL.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from ..exact import _one_exact_round, root_loss_ledger
from ..graphs import GraphResourceError, IndexedGraph, LineGraphLimits, line_graph_once
from .layers import MLP, BilinearPairLayer
from .relations import relation_codes_from_endpoints


def _nonnegative(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class QuotientTransition:
    """One predecessor and a weighted replacement multiset per next class."""

    predecessor: Tensor
    target: Tensor
    left: Tensor
    right: Tensor
    multiplicity: Tensor

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self.predecessor, self.target, self.left, self.right, self.multiplicity


@dataclass(frozen=True)
class EndpointQuotientPlan:
    """CPU structural plan, movable once to a model's device with ``to``.

    ``retained_tensor_bytes`` includes all audit color matrices, atomic input
    matrices, weighted tokens, ledgers and final histograms. It excludes Python
    overhead and preprocessing peak memory. The plan is independent of weights.
    """

    depth: int
    relations: tuple[Tensor, ...]
    ledgers: tuple[Tensor, ...]
    colors: tuple[tuple[Tensor, ...], ...]
    transitions: tuple[QuotientTransition, ...]
    final_multiplicities: tuple[Tensor, ...]
    preprocessing_seconds: float

    @property
    def orders(self) -> tuple[int, ...]:
        return tuple(int(relation.shape[0]) for relation in self.relations)

    @property
    def class_counts(self) -> tuple[int, ...]:
        return (3,) + tuple(int(step.predecessor.numel()) for step in self.transitions)

    @property
    def token_counts(self) -> tuple[int, ...]:
        return tuple(int(step.target.numel()) for step in self.transitions)

    @property
    def retained_tensor_bytes(self) -> int:
        tensors = [*self.relations, *self.ledgers, *self.final_multiplicities]
        tensors.extend(tensor for level in self.colors for tensor in level)
        tensors.extend(tensor for step in self.transitions for tensor in step.tensors)
        # Atomic colors and relations intentionally share storage.
        unique = {(tensor.device, tensor.data_ptr()): tensor for tensor in tensors}
        return sum(tensor.numel() * tensor.element_size() for tensor in unique.values())

    def to(self, device: torch.device | str) -> EndpointQuotientPlan:
        relations = tuple(value.to(device) for value in self.relations)
        return EndpointQuotientPlan(
            self.depth,
            relations,
            tuple(value.to(device) for value in self.ledgers),
            (relations,)
            + tuple(tuple(value.to(device) for value in row) for row in self.colors[1:]),
            tuple(
                QuotientTransition(*(value.to(device) for value in step.tensors))
                for step in self.transitions
            ),
            tuple(value.to(device) for value in self.final_multiplicities),
            self.preprocessing_seconds,
        )


def _top_relations(
    graph: IndexedGraph, depth: int, limits: LineGraphLimits, max_order: int
) -> Tensor:
    # Guard before any pair matrix. Intermediate levels contain endpoint tables
    # only; the final line adjacency and all intermediate pair matrices are absent.
    current = graph
    if limits.max_vertices is not None and current.order > limits.max_vertices:
        raise GraphResourceError("root exceeds the vertex construction limit")
    if limits.max_edges is not None and current.edge_count > limits.max_edges:
        raise GraphResourceError("root exceeds the edge construction limit")
    for _ in range(1, depth):
        current = line_graph_once(current, limits=limits)
    order = current.edge_count if depth else current.order
    if order > max_order:
        raise GraphResourceError(f"top carrier order {order} exceeds planner limit {max_order}")
    if limits.max_vertices is not None and order > limits.max_vertices:
        raise GraphResourceError("top carrier exceeds the vertex construction limit")
    if depth:
        parents = torch.from_numpy(np.array(current.endpoints, copy=True))
        return relation_codes_from_endpoints(parents)
    codes = torch.full((order, order), 2, dtype=torch.long)
    for left, right in current.iter_edges():
        codes[left, right] = codes[right, left] = 1
    codes.fill_diagonal_(0)
    return codes


def _tokens(colors: np.ndarray, row: int, column: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.stack((colors[row, :], colors[:, column]), axis=1)
    return np.unique(pairs, axis=0, return_counts=True)


def build_endpoint_quotient(
    graphs: tuple[IndexedGraph, ...] | list[IndexedGraph],
    *,
    depth: int,
    layers: int,
    max_order: int = 256,
    max_joint_pair_states: int = 200_000,
    max_tokens: int = 2_000_000,
    max_signature_bytes: int = 128 * 2**20,
    limits: LineGraphLimits | None = None,
) -> EndpointQuotientPlan:
    """Build an exact finite-round plan in a shared class namespace.

    At most ``max_tokens`` token entries are retained across all rounds. Guards
    are deterministic aborts, never graph-equivalence decisions. The existing
    collision-free sorted-signature kernel constructs each refinement round.
    """

    for name, value in (
        ("depth", depth),
        ("layers", layers),
        ("max_order", max_order),
        ("max_joint_pair_states", max_joint_pair_states),
        ("max_tokens", max_tokens),
        ("max_signature_bytes", max_signature_bytes),
    ):
        _nonnegative(name, value)
    if not graphs:
        raise ValueError("at least one root graph is required")
    started = perf_counter()
    limits = limits or LineGraphLimits()
    relations_list: list[Tensor] = []
    pair_count = 0
    for graph in graphs:
        relation = _top_relations(
            graph, depth, limits, min(max_order, isqrt(max_joint_pair_states - pair_count))
        )
        pair_count += relation.numel()
        if pair_count > max_joint_pair_states:
            raise GraphResourceError("joint pair matrices exceed planner limit")
        relations_list.append(relation)
    relations = tuple(relations_list)
    ledgers = []
    for graph in graphs:
        ledger = root_loss_ledger(graph, depth=depth)
        values = (ledger.claw_components, *ledger.path_component_multiplicities) if depth else ()
        ledgers.append(torch.tensor(values, dtype=torch.long))
    matrices = [value.numpy().astype(np.uint64) for value in relations]
    color_levels = [relations]
    transitions: list[QuotientTransition] = []
    color_count = 3
    retained_tokens = 0
    for _ in range(layers):
        refined, next_count, _ = _one_exact_round(
            matrices,
            [None] * len(matrices),
            [len(value) for value in matrices],
            2,
            color_count,
            max_signature_bytes=max_signature_bytes,
        )
        predecessor = np.empty(next_count, dtype=np.int64)
        seen: set[int] = set()
        targets, left_colors, right_colors, multiplicities = [], [], [], []
        for before, after in zip(matrices, refined, strict=True):
            unique, positions = np.unique(after, return_index=True)
            for class_id_raw, position in zip(unique, positions, strict=True):
                class_id = int(class_id_raw)
                if class_id in seen:
                    continue
                seen.add(class_id)
                row, column = divmod(int(position), len(before))
                predecessor[class_id] = int(before[row, column])
                pairs, counts = _tokens(before, row, column)
                retained_tokens += len(counts)
                if retained_tokens > max_tokens:
                    raise GraphResourceError("quotient tokens exceed planner limit")
                targets.extend([class_id] * len(counts))
                left_colors.extend(pairs[:, 0].tolist())
                right_colors.extend(pairs[:, 1].tolist())
                multiplicities.extend(counts.tolist())
        transitions.append(
            QuotientTransition(
                torch.from_numpy(predecessor),
                *(
                    torch.tensor(values, dtype=torch.long)
                    for values in (targets, left_colors, right_colors, multiplicities)
                ),
            )
        )
        matrices = refined
        color_count = next_count
        color_levels.append(tuple(torch.from_numpy(value.astype(np.int64)) for value in matrices))
    counts = tuple(
        torch.bincount(value.reshape(-1), minlength=color_count) for value in color_levels[-1]
    )
    return EndpointQuotientPlan(
        depth,
        relations,
        tuple(ledgers),
        tuple(color_levels),
        tuple(transitions),
        counts,
        perf_counter() - started,
    )


def validate_endpoint_quotient(plan: EndpointQuotientPlan) -> None:
    """Exhaustively certify stored class/token correspondence outside training.

    This deliberately revisits every target pair. It is a small-carrier audit,
    not a cheap online certificate. A modified plan must be validated again.
    """

    if len(plan.colors) != len(plan.transitions) + 1:
        raise ValueError("round count mismatch")
    if any(len(level) != len(plan.relations) for level in plan.colors):
        raise ValueError("graph count mismatch")
    for relations, colors in zip(plan.relations, plan.colors[0], strict=True):
        if (
            relations.ndim != 2
            or relations.shape[0] != relations.shape[1]
            or relations.dtype != torch.long
            or torch.any((relations < 0) | (relations > 2))
            or not torch.equal(relations, relations.T)
            or torch.any(torch.diagonal(relations) != 0)
        ):
            raise ValueError("invalid atomic relation matrix")
        if not torch.equal(relations, colors):
            raise ValueError("initial colors must be exactly the atomic relations")
    for level, step in enumerate(plan.transitions):
        if any(value.ndim != 1 or value.dtype != torch.long for value in step.tensors):
            raise ValueError("token arrays must be one-dimensional integer tensors")
        if any(value.numel() != step.target.numel() for value in step.tensors[2:]):
            raise ValueError("inconsistent token array lengths")
        previous_count = plan.class_counts[level]
        if (
            torch.any((step.predecessor < 0) | (step.predecessor >= previous_count))
            or torch.any((step.target < 0) | (step.target >= step.predecessor.numel()))
            or torch.any((step.left < 0) | (step.left >= previous_count))
            or torch.any((step.right < 0) | (step.right >= previous_count))
        ):
            raise ValueError("token class index is out of range")
        predecessors, targets, left, right, weights = [
            value.cpu().numpy() for value in step.tensors
        ]
        expected = []
        for class_id, predecessor in enumerate(predecessors):
            mask = targets == class_id
            token_list = sorted(
                zip(left[mask].tolist(), right[mask].tolist(), weights[mask].tolist(), strict=True)
            )
            if any(weight <= 0 for _, _, weight in token_list):
                raise ValueError("nonpositive token multiplicity")
            expected.append((int(predecessor), token_list))
        for before_tensor, after_tensor in zip(
            plan.colors[level], plan.colors[level + 1], strict=True
        ):
            if before_tensor.shape != after_tensor.shape or after_tensor.dtype != torch.long:
                raise ValueError("invalid next-round color matrix")
            before, after = before_tensor.cpu().numpy(), after_tensor.cpu().numpy()
            for row, column in np.ndindex(before.shape):
                pairs, counts = _tokens(before, row, column)
                actual = (
                    int(before[row, column]),
                    [
                        (int(a), int(b), int(count))
                        for (a, b), count in zip(pairs, counts, strict=True)
                    ],
                )
                class_id = int(after[row, column])
                if not 0 <= class_id < len(expected) or actual != expected[class_id]:
                    raise ValueError("class does not match its exact replacement signature")
    for colors, counts in zip(plan.colors[-1], plan.final_multiplicities, strict=True):
        if not torch.equal(torch.bincount(colors.reshape(-1), minlength=counts.numel()), counts):
            raise ValueError("incorrect final class multiplicities")


class EndpointQuotientGNN(nn.Module):
    """One top-carrier bilinear GNN with a separate root-loss representation.

    ``forward`` returns one graph embedding per supplied root, with the integer
    ledger appended after casting to model dtype. For counts beyond the exact
    integer range of that dtype, keep ``plan.ledgers`` separately. A downstream
    prediction head is external and may ignore distinctions in this embedding.
    """

    def __init__(self, hidden_dim: int = 16, *, layers: int = 3) -> None:
        super().__init__()
        _nonnegative("layers", layers)
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.atomic_embedding = nn.Embedding(3, hidden_dim)
        self.layers = nn.ModuleList(BilinearPairLayer(hidden_dim) for _ in range(layers))
        self.pair_readout = MLP(hidden_dim, hidden_dim, hidden_dim)

    def forward(
        self, plan: EndpointQuotientPlan, *, dense: bool = False, return_trace: bool = False
    ):
        if len(self.layers) != len(plan.transitions):
            raise ValueError("model layer count differs from the prepared plan")
        if any(value.device != self.atomic_embedding.weight.device for value in plan.relations):
            raise ValueError("move the plan to the model device once before execution")
        if dense:
            traces = [tuple(self.atomic_embedding(value) for value in plan.relations)]
            for layer in self.layers:
                traces.append(tuple(layer(states) for states in traces[-1]))
            pooled = tuple(self.pair_readout(states).sum(dim=(0, 1)) for states in traces[-1])
        else:
            states = self.atomic_embedding.weight
            traces = [states]
            for layer, step in zip(self.layers, plan.transitions, strict=True):
                left, right = layer.left(states), layer.right(states)
                messages = left[step.left] * right[step.right]
                messages = messages * step.multiplicity.to(states.dtype).unsqueeze(1)
                old = states[step.predecessor]
                aggregated = states.new_zeros((len(step.predecessor), layer.message_dim))
                aggregated.index_add_(0, step.target, messages)
                updated = layer.update(torch.cat((old, aggregated), dim=-1))
                states = old + updated if layer.residual else updated
                traces.append(states)
            values = self.pair_readout(states)
            pooled = tuple(
                (values * counts.to(values.dtype).unsqueeze(1)).sum(dim=0)
                for counts in plan.final_multiplicities
            )
        embeddings = tuple(
            torch.cat((value, ledger.to(value.dtype)))
            for value, ledger in zip(pooled, plan.ledgers, strict=True)
        )
        return (embeddings, tuple(traces)) if return_trace else embeddings
