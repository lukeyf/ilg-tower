"""Bounded CPU preparation of exact finite-round pair-refinement plans.

The compiler uses complete integer replacement histograms, not hashes as
certificates. It retains only runtime class metadata unless audit matrices are
requested. Preparation still visits every ordered pair and replacement vertex:
it uses quadratic color matrices and cubic replacement visits per round, plus
histogram sorting. This is a reference compiler for small carriers, not the
proposed implicit line-graph compiler.

Class identifiers are indexing metadata and must never become neural inputs.
Initialize learned states from ``PairPartition.atomic`` instead. Floating-point
execution may differ from dense execution through its summation order.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from ..graphs import GraphResourceError


@dataclass(frozen=True)
class PairPartition:
    """Occupied pair classes and their exact endpoint metadata at one round.

    ``diagonal`` indexes pair classes; ``source`` and ``target`` index the node
    classes listed by ``diagonal``. ``weights`` counts ordered pairs, so diagonal
    class weights also count vertices. There are no artificial empty classes.
    """

    atomic: Tensor
    transpose: Tensor
    diagonal: Tensor
    source: Tensor
    target: Tensor
    weights: Tensor

    @property
    def class_count(self) -> int:
        return self.atomic.numel()

    @property
    def node_count(self) -> int:
        return self.diagonal.numel()

    @property
    def node_weights(self) -> Tensor:
        return self.weights[self.diagonal]

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self.atomic, self.transpose, self.diagonal, self.source, self.target, self.weights

    def to(self, device: torch.device | str) -> PairPartition:
        return PairPartition(*(value.to(device) for value in self.tensors))


@dataclass(frozen=True)
class PairTransition:
    """Previous class and replacement histogram for each next-round class.

    Tokens are sorted by ``(target, left, right)``. ``target`` indexes the next
    partition; ``predecessor``, ``left`` and ``right`` index the previous one.
    """

    predecessor: Tensor
    target: Tensor
    left: Tensor
    right: Tensor
    multiplicity: Tensor

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self.predecessor, self.target, self.left, self.right, self.multiplicity

    def to(self, device: torch.device | str) -> PairTransition:
        return PairTransition(*(value.to(device) for value in self.tensors))


@dataclass(frozen=True)
class FiniteRoundPlan:
    """Weight-independent runtime metadata for one finite simple graph.

    ``runtime_tensor_bytes`` excludes audit matrices, Python overhead and
    preparation workspace. ``to`` moves only the runtime tensors: optional
    ``audit_colors`` remain on the CPU and are never required by an executor.
    """

    order: int
    partitions: tuple[PairPartition, ...]
    transitions: tuple[PairTransition, ...]
    metrics: dict
    audit_colors: tuple[Tensor, ...] | None = None

    @property
    def runtime_tensor_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for item in (*self.partitions, *self.transitions)
            for value in item.tensors
        )

    def to(self, device: torch.device | str) -> FiniteRoundPlan:
        return FiniteRoundPlan(
            self.order,
            tuple(partition.to(device) for partition in self.partitions),
            tuple(transition.to(device) for transition in self.transitions),
            dict(self.metrics),
            self.audit_colors,
        )


def _nonnegative(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _long(values) -> Tensor:
    return torch.tensor(values, dtype=torch.long)


def _partition(
    colors: np.ndarray, previous_colors: np.ndarray, previous_atomic: np.ndarray
) -> PairPartition:
    """Verify all maps on all pairs, rather than trusting representatives."""

    order = len(colors)
    class_count = int(colors.max()) + 1 if order else 0
    diagonal = np.unique(colors.diagonal())
    diagonal_nodes = np.full(class_count, -1, dtype=np.int64)
    diagonal_nodes[diagonal] = np.arange(len(diagonal))
    node_class = diagonal_nodes[colors.diagonal()]
    weights = np.bincount(colors.reshape(-1), minlength=class_count)
    atomic = np.full(class_count, -1, dtype=np.int64)
    transpose = np.full(class_count, -1, dtype=np.int64)
    source = np.full(class_count, -1, dtype=np.int64)
    target = np.full(class_count, -1, dtype=np.int64)
    for row in range(order):
        for column in range(order):
            color = colors[row, column]
            actual = (
                previous_atomic[previous_colors[row, column]],
                colors[column, row],
                node_class[row],
                node_class[column],
            )
            if atomic[color] < 0:
                atomic[color], transpose[color], source[color], target[color] = actual
            elif actual != (atomic[color], transpose[color], source[color], target[color]):
                raise RuntimeError("atomic/transpose/source/target maps are not class-constant")
    if np.any(weights == 0) or int(weights.sum()) != order * order:
        raise RuntimeError("partition must contain exactly its occupied pair classes")
    if int(weights[diagonal].sum()) != order:
        raise RuntimeError("diagonal class weights do not count the vertices")
    if not np.array_equal(transpose[transpose], np.arange(class_count)):
        raise RuntimeError("class transposition is not an involution")
    return PairPartition(
        *(
            torch.from_numpy(value)
            for value in (atomic, transpose, diagonal, source, target, weights)
        )
    )


def _refine(
    colors: np.ndarray,
    *,
    retained_tokens: int,
    max_tokens: int,
    max_signature_entries: int,
) -> tuple[np.ndarray, PairTransition, int, int]:
    """Intern collision-free tuples; bound live signature entries incrementally.

    An entry means one distinct ``(left, right, count)`` histogram entry. The
    signature guard includes both stored unique signatures and the current
    candidate histogram, even when that candidate will match a stored class.
    It is an entry-count limit, not a bound on Python process bytes.
    """

    order = len(colors)
    refined = np.empty_like(colors)
    signatures: dict[tuple[int, tuple[tuple[int, int, int], ...]], int] = {}
    unique_entries = 0
    peak_live_entries = 0
    for row in range(order):
        for column in range(order):
            histogram: dict[tuple[int, int], int] = {}
            for left, right in zip(colors[row, :], colors[:, column], strict=True):
                pair = (int(left), int(right))
                if pair not in histogram:
                    live_entries = unique_entries + len(histogram) + 1
                    if live_entries > max_signature_entries:
                        raise GraphResourceError(
                            "live exact signature entries exceed planner limit"
                        )
                    peak_live_entries = max(peak_live_entries, live_entries)
                    histogram[pair] = 1
                else:
                    histogram[pair] += 1
            signature = (
                int(colors[row, column]),
                tuple((left, right, count) for (left, right), count in sorted(histogram.items())),
            )
            # Dictionary hash collisions are resolved by full tuple equality.
            class_id = signatures.get(signature)
            if class_id is None:
                entries = len(histogram)
                if retained_tokens + unique_entries + entries > max_tokens:
                    raise GraphResourceError("cumulative transition tokens exceed planner limit")
                class_id = len(signatures)
                signatures[signature] = class_id
                unique_entries += entries
            refined[row, column] = class_id
            # Do not retain the previous candidate while constructing the next.
            del histogram, signature
    predecessor, target, left, right, multiplicity = [], [], [], [], []
    for class_id, (old_class, histogram) in enumerate(signatures):
        predecessor.append(old_class)
        for left_class, right_class, count in histogram:
            target.append(class_id)
            left.append(left_class)
            right.append(right_class)
            multiplicity.append(count)
    step = PairTransition(
        *(_long(value) for value in (predecessor, target, left, right, multiplicity))
    )
    return refined, step, unique_entries, peak_live_entries


def build_finite_round_plan(
    relations: Tensor,
    layers: int,
    *,
    max_order: int = 256,
    max_tokens: int = 2_000_000,
    max_signature_entries: int = 5_000_000,
    retain_audit_colors: bool = False,
) -> FiniteRoundPlan:
    """Prepare every requested round of an exact, bounded CPU reference plan.

    ``relations`` must be a square ``torch.long`` tensor with 0 exactly on the
    diagonal, symmetric 1 for edges and symmetric 2 for nonedges. Device input
    is copied to CPU only after checking ``max_order``. ``max_tokens`` limits
    retained transition entries cumulatively; ``max_signature_entries`` limits
    live unique signatures plus one candidate histogram in each round. Neither
    guard promises a particular process memory limit. Resource failures are
    exceptions, never graph-equivalence or separation conclusions.

    Initial classes include only occupied atomic relations. Past quadratic
    color matrices are discarded by default; audit retention explicitly opts
    into keeping every round. No early stabilization or separation stop occurs.
    """

    for name, value in (
        ("layers", layers),
        ("max_order", max_order),
        ("max_tokens", max_tokens),
        ("max_signature_entries", max_signature_entries),
    ):
        _nonnegative(name, value)
    if type(retain_audit_colors) is not bool:
        raise ValueError("retain_audit_colors must be a boolean")
    if not isinstance(relations, Tensor) or relations.dtype != torch.long:
        raise ValueError("relations must be a torch.long tensor")
    if relations.ndim != 2 or relations.shape[0] != relations.shape[1]:
        raise ValueError("relations must be a square matrix")
    if relations.layout != torch.strided:
        raise ValueError("relations must be a dense strided tensor")
    order = relations.shape[0]
    if order > max_order:
        raise GraphResourceError(f"carrier order {order} exceeds planner limit {max_order}")
    if relations.device.type == "meta":
        raise ValueError("relations must contain actual tensor data")
    started = perf_counter()
    atomic = relations.detach().to(device="cpu", copy=True).numpy()
    if (
        np.any((atomic < 0) | (atomic > 2))
        or not np.array_equal(atomic, atomic.T)
        or np.any(atomic.diagonal() != 0)
        or np.count_nonzero(atomic == 0) != order
    ):
        raise ValueError("relations must encode a finite simple symmetric graph with 0 diagonal")
    atomic_codes, inverse = np.unique(atomic, return_inverse=True)
    colors = inverse.reshape(order, order).astype(np.int64, copy=False)
    del atomic, inverse
    partitions = [_partition(colors, colors, atomic_codes)]
    audits = [torch.from_numpy(colors)] if retain_audit_colors else None
    transitions = []
    token_counts, signature_peaks = [], []
    retained_tokens = 0
    for _ in range(layers):
        previous_colors = colors
        colors, step, entries, peak = _refine(
            previous_colors,
            retained_tokens=retained_tokens,
            max_tokens=max_tokens,
            max_signature_entries=max_signature_entries,
        )
        retained_tokens += entries
        transitions.append(step)
        partitions.append(_partition(colors, previous_colors, partitions[-1].atomic.numpy()))
        del previous_colors
        token_counts.append(entries)
        signature_peaks.append(peak)
        if audits is not None:
            audits.append(torch.from_numpy(colors))
    metrics = {
        "compiler": "bounded_cpu_exact_tuple_histograms_v1",
        "layers": layers,
        "class_counts": [value.class_count for value in partitions],
        "node_counts": [value.node_count for value in partitions],
        "token_counts": token_counts,
        "retained_tokens": retained_tokens,
        "round_peak_live_signature_entries": signature_peaks,
        "peak_live_signature_entries": max(signature_peaks, default=0),
        "ordered_pair_states": order * order,
        "replacement_visits": layers * order**3,
        "audit_tensor_bytes": sum(value.numel() * value.element_size() for value in audits or ()),
        "preprocessing_seconds": perf_counter() - started,
    }
    plan = FiniteRoundPlan(
        order,
        tuple(partitions),
        tuple(transitions),
        metrics,
        tuple(audits) if audits is not None else None,
    )
    metrics["runtime_tensor_bytes"] = plan.runtime_tensor_bytes
    return plan


def plan_from_regular_r3_prefix(prefix) -> FiniteRoundPlan:
    """Convert the analytic regular-line prefix into a ONE-ROUND neural plan.

    No carrier vertices or pairs are enumerated. Absent initial relations are
    removed without changing their atomic IDs. This does not extend the prefix
    to another interaction round; a multi-layer encoder must still reject it.
    """
    from .regular_line_prefix import RegularLinePrefix

    if not isinstance(prefix, RegularLinePrefix):
        raise TypeError("prefix must be a compiled RegularLinePrefix")
    limit = torch.iinfo(torch.long).max
    integers = [prefix.order, *prefix.initial_weights]
    integers.extend(item.multiplicity for item in prefix.classes)
    integers.extend(value for item in prefix.classes for value in item.replacement_counts)
    if any(value < 0 or value > limit for value in integers):
        raise GraphResourceError("analytic prefix counts exceed runtime int64 metadata")
    occupied = [atomic for atomic, weight in enumerate(prefix.initial_weights) if weight]
    old_index = {atomic: index for index, atomic in enumerate(occupied)}
    initial = PairPartition(
        _long(occupied),
        _long(range(len(occupied))),
        _long([old_index[0]] if prefix.order else []),
        _long([0] * len(occupied)),
        _long([0] * len(occupied)),
        _long([prefix.initial_weights[atomic] for atomic in occupied]),
    )
    count = len(prefix.classes)
    after = PairPartition(
        _long([item.atomic_relation for item in prefix.classes]),
        _long(range(count)),
        _long([0] if prefix.order else []),
        _long([0] * count),
        _long([0] * count),
        _long([item.multiplicity for item in prefix.classes]),
    )
    target, left, right, multiplicity = [], [], [], []
    for row, item in enumerate(prefix.classes):
        for token, weight in enumerate(item.replacement_counts):
            if weight:
                a, b = divmod(token, 3)
                target.append(row)
                left.append(old_index[a])
                right.append(old_index[b])
                multiplicity.append(weight)
    transition = PairTransition(
        _long([old_index[item.atomic_relation] for item in prefix.classes]),
        *(_long(value) for value in (target, left, right, multiplicity)),
    )
    metrics = {
        "compiler": "analytic_regular_r3_first_round_v1",
        "layers": 1,
        "class_counts": [initial.class_count, after.class_count],
        "node_counts": [initial.node_count, after.node_count],
        "token_counts": [len(target)],
        "retained_tokens": len(target),
        "ordered_pair_states": prefix.order**2,
        "top_pairs_enumerated": 0,
        "audit_tensor_bytes": 0,
        "preprocessing_seconds": prefix.preparation_seconds,
        "estimated_peak_numpy_payload_bytes": prefix.estimated_peak_numpy_payload_bytes,
        "scope": "ONE interaction round; complete later-round plans remain required",
    }
    plan = FiniteRoundPlan(prefix.order, (initial, after), (transition,), metrics)
    metrics["runtime_tensor_bytes"] = plan.runtime_tensor_bytes
    return plan


def plan_from_irregular_r3_prefix(prefix) -> FiniteRoundPlan:
    """Convert degree-conditioned analytic counts into exactly one round.

    Degrees index structural classes and their endpoint maps; they are not
    supplied as new features to any encoder. Initialization retains only the
    original atomic relations and one constant node/object class.
    """
    from .irregular_line_prefix import IrregularLinePrefix

    if not isinstance(prefix, IrregularLinePrefix):
        raise TypeError("prefix must be a compiled IrregularLinePrefix")
    integers = [prefix.order, *prefix.initial_weights]
    integers.extend(item.multiplicity for item in prefix.classes)
    integers.extend(value for item in prefix.classes for value in item.replacement_counts)
    if any(value < 0 or value > torch.iinfo(torch.long).max for value in integers):
        raise GraphResourceError("analytic prefix counts exceed runtime int64 metadata")
    occupied = [atomic for atomic, weight in enumerate(prefix.initial_weights) if weight]
    old_index = {atomic: index for index, atomic in enumerate(occupied)}
    initial = PairPartition(
        _long(occupied),
        _long(range(len(occupied))),
        _long([old_index[0]] if prefix.order else []),
        _long([0] * len(occupied)),
        _long([0] * len(occupied)),
        _long([prefix.initial_weights[atomic] for atomic in occupied]),
    )
    keys = [
        (item.atomic_relation, item.source_degree, item.target_degree, item.common_neighbors)
        for item in prefix.classes
    ]
    indices = {key: index for index, key in enumerate(keys)}
    if len(indices) != len(keys):
        raise ValueError("analytic prefix contains duplicate classes")
    diagonal = [index for index, key in enumerate(keys) if key[0] == 0]
    node_index = {keys[index][1]: node for node, index in enumerate(diagonal)}
    try:
        transpose = [indices[(rho, beta, alpha, mu)] for rho, alpha, beta, mu in keys]
        source = [node_index[alpha] for _, alpha, _, _ in keys]
        endpoint = [node_index[beta] for _, _, beta, _ in keys]
    except KeyError as exc:
        raise ValueError("analytic prefix lacks a required transpose or endpoint class") from exc
    after = PairPartition(
        _long([key[0] for key in keys]),
        _long(transpose),
        _long(diagonal),
        _long(source),
        _long(endpoint),
        _long([item.multiplicity for item in prefix.classes]),
    )
    target, left, right, multiplicity = [], [], [], []
    for row, item in enumerate(prefix.classes):
        if len(item.replacement_counts) != 9 or sum(item.replacement_counts) != prefix.order:
            raise ValueError("analytic replacement rows must have nine entries summing to order")
        for token, weight in enumerate(item.replacement_counts):
            if weight:
                a, b = divmod(token, 3)
                target.append(row)
                left.append(old_index[a])
                right.append(old_index[b])
                multiplicity.append(weight)
    transition = PairTransition(
        _long([old_index[item.atomic_relation] for item in prefix.classes]),
        *(_long(value) for value in (target, left, right, multiplicity)),
    )
    metrics = {
        **prefix.metrics,
        "compiler": "analytic_degree_conditioned_r3_first_round_v1",
        "layers": 1,
        "class_counts": [initial.class_count, after.class_count],
        "node_counts": [initial.node_count, after.node_count],
        "token_counts": [len(target)],
        "retained_tokens": len(target),
        "ordered_pair_states": prefix.order**2,
        "top_pairs_enumerated": 0,
        "audit_tensor_bytes": 0,
        "scope": "ONE interaction round; complete later-round plans remain required",
    }
    plan = FiniteRoundPlan(prefix.order, (initial, after), (transition,), metrics)
    metrics["runtime_tensor_bytes"] = plan.runtime_tensor_bytes
    return plan
