"""Bounded exact two-round plans on L³(G) for regular, uncolored roots.

The second-round query counts at most 118 wedge categories using adjacency and
common-neighbor matrices on K=L(G). Target pairs are still enumerated, with a
guard before matrix preparation. No pair-color matrix on L³(G) is allocated.
The retained class/signature metadata can itself grow; this is not the missing
large-carrier all-target counting algorithm or a later-round closure result.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np
import torch

from ..graphs import GraphResourceError, IndexedGraph
from .finite_round_plan import (
    FiniteRoundPlan,
    PairPartition,
    PairTransition,
    plan_from_regular_r3_prefix,
)
from .regular_line_prefix import compile_regular_r3_prefix

_INT64_MAX = int(np.iinfo(np.int64).max)
Wedge = tuple[int, tuple[int, int]]


def _integer(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _regular_degree(root: IndexedGraph, max_intermediate_order: int) -> int:
    if not root.edge_count:
        return 0
    if root.edge_count > max_intermediate_order:
        raise GraphResourceError("first line-graph order exceeds max_intermediate_order")
    if root.order > 2 * root.edge_count:
        raise ValueError("root must be regular, including isolated vertices")
    degrees = [0] * root.order
    for left, right in root.iter_edges():
        degrees[left] += 1
        degrees[right] += 1
    if any(value != degrees[0] for value in degrees):
        raise ValueError("root must be regular, including isolated vertices")
    return degrees[0]


def _matrix_payload(order: int, root_order: int) -> int:
    # Two int64 matrices plus conservative linear-vector payload; Python
    # objects, target wedges, signatures, runtime tensors and RSS are separate.
    return 16 * order**2 + 512 * (order + root_order + 1) + 4096


def _first_line_matrices(root: IndexedGraph) -> tuple[np.ndarray, np.ndarray]:
    adjacency = np.zeros((root.edge_count, root.edge_count), dtype=np.int64)
    incident = [[] for _ in range(root.order)]
    for index, (left, right) in enumerate(root.iter_edges()):
        incident[left].append(index)
        incident[right].append(index)
    for edges in incident:
        adjacency[np.ix_(edges, edges)] = 1
    np.fill_diagonal(adjacency, 0)
    return adjacency, adjacency @ adjacency


def _wedges(adjacency: np.ndarray) -> list[Wedge]:
    return [
        (center, (int(left), int(right)))
        for center in range(len(adjacency))
        for left, right in combinations(np.flatnonzero(adjacency[center]), 2)
    ]


def _edge_pair(value: Wedge) -> frozenset[frozenset[int]]:
    center, (left, right) = value
    return frozenset((frozenset((center, left)), frozenset((center, right))))


def _first_color(first: Wedge, second: Wedge, degree: int) -> tuple[int, int]:
    left, right = _edge_pair(first), _edge_pair(second)
    if left == right:
        return 0, 4 * degree - 6
    shared = left & right
    if shared:
        a, b = next(iter(left - shared)), next(iter(right - shared))
        return 1, 2 * degree - 4 + int(bool(a & b))
    return 2, sum(bool(a & b) for a in left for b in right)


def _second_histogram(
    first: Wedge,
    second: Wedge,
    adjacency: np.ndarray,
    common: np.ndarray,
    degree: int,
    first_ids: dict[tuple[int, int], int],
    order: int,
    available_entries: int,
) -> tuple[tuple[int, int, int], ...]:
    """Count unordered replacement wedges; never enumerate their carrier."""
    n = len(adjacency)
    vertices = sorted({first[0], *first[1], second[0], *second[1]})
    s = len(vertices)
    local_a = adjacency[np.ix_(vertices, vertices)]
    outside_common = common[np.ix_(vertices, vertices)] - local_a.T @ local_a
    outside_degree = degree - local_a.sum(axis=1)
    one_named_arm = degree * outside_degree - outside_common.sum(axis=1)
    ordered_outside = (
        (n - s) * degree * (degree - 1)
        - 2 * (degree - 1) * int(outside_degree.sum())
        + int(outside_common.sum() - np.trace(outside_common))
    )
    if (
        not np.array_equal(outside_common.diagonal(), outside_degree)
        or np.any(outside_common < 0)
        or np.any(one_named_arm < 0)
        or ordered_outside < 0
        or ordered_outside % 2
    ):
        raise ArithmeticError("invalid outside-wedge multiplicities")
    histogram = Counter()

    def add(center: int, arms: tuple[int, int], count: int) -> None:
        count = int(count)
        if count < 0:
            raise ArithmeticError("negative replacement-wedge multiplicity")
        if count:
            replacement = (center, arms)
            left = first_ids[_first_color(first, replacement, degree)]
            right = first_ids[_first_color(replacement, second, degree)]
            if (left, right) not in histogram and len(histogram) >= available_entries:
                raise GraphResourceError(
                    "cumulative signature entries exceed max_signature_entries"
                )
            histogram[left, right] += count

    # n,n+1,n+2 are pairwise distinct symbols outside the named target set.
    for i, center in enumerate(vertices):
        arms = [j for j in range(s) if j != i]
        for j, k in combinations(arms, 2):
            add(center, (vertices[j], vertices[k]), local_a[i, j] * local_a[i, k])
        for j in arms:
            add(center, (vertices[j], n), local_a[i, j] * outside_degree[i])
        add(center, (n, n + 1), outside_degree[i] * (outside_degree[i] - 1) // 2)
    for j, k in combinations(range(s), 2):
        add(n, (vertices[j], vertices[k]), outside_common[j, k])
    for j in range(s):
        add(n, (vertices[j], n + 1), one_named_arm[j])
    add(n, (n + 1, n + 2), ordered_outside // 2)
    if sum(histogram.values()) != order:
        raise ArithmeticError("replacement histogram does not sum to carrier order")
    return tuple((left, right, count) for (left, right), count in sorted(histogram.items()))


def compile_regular_r3_two_rounds(
    root: IndexedGraph,
    *,
    max_target_pairs: int = 100_000,
    max_tokens: int = 2_000_000,
    max_signature_entries: int = 5_000_000,
    max_intermediate_order: int = 2048,
    max_working_bytes: int = 256_000_000,
) -> FiniteRoundPlan:
    """Prepare exactly two rounds with bounded, streamed target enumeration.

    ``max_target_pairs`` bounds N², including the diagonal queries performed
    first, before allocating either K matrix or the wedge list. ``max_tokens``
    counts both rounds' retained transition entries. ``max_signature_entries``
    counts first-round entries plus all unique second-round signatures and the
    current candidate histogram; it is not a Python-byte estimate. The working
    byte guard covers NumPy matrix/vector payload only, separately from Python
    signatures, input graphs and returned runtime metadata.

    Resource refusals are exceptions, never graph-equivalence conclusions.
    Large requests are not replaced with one-round prefixes. Compilation is
    CPU-only and never imports an evidence script or stores N-by-N audit colors.
    """
    if not isinstance(root, IndexedGraph):
        raise TypeError("root must be an IndexedGraph")
    for name, value in (
        ("max_target_pairs", max_target_pairs),
        ("max_tokens", max_tokens),
        ("max_signature_entries", max_signature_entries),
        ("max_intermediate_order", max_intermediate_order),
        ("max_working_bytes", max_working_bytes),
    ):
        _integer(name, value)
    started = perf_counter()
    root_degree = _regular_degree(root, max_intermediate_order)
    degree = 2 * root_degree - 2 if root.edge_count else 0
    order = root.edge_count * comb(degree, 2) if degree >= 2 else 0
    target_pairs = order**2
    if target_pairs > max_target_pairs:
        raise GraphResourceError(
            f"second-round target pairs {target_pairs} exceed max_target_pairs {max_target_pairs}"
        )
    if target_pairs > _INT64_MAX:
        raise GraphResourceError("target-pair multiplicities exceed runtime int64")
    payload = _matrix_payload(root.edge_count, root.order) if order else 0
    if order and root.edge_count**5 > _INT64_MAX:
        raise GraphResourceError("first-line arithmetic exceeds the int64 safety bound")
    if payload > max_working_bytes:
        raise GraphResourceError("second-round compiler exceeds max_working_bytes")
    prefix = compile_regular_r3_prefix(
        root,
        max_intermediate_order=max_intermediate_order,
        max_working_bytes=max_working_bytes,
    )
    initial_plan = plan_from_regular_r3_prefix(prefix)
    previous = initial_plan.partitions[1]
    first_tokens = initial_plan.transitions[0].target.numel()
    if first_tokens > max_tokens:
        raise GraphResourceError("cumulative transition tokens exceed max_tokens")
    if first_tokens > max_signature_entries:
        raise GraphResourceError("cumulative signature entries exceed max_signature_entries")
    first_ids = {
        (item.atomic_relation, item.common_neighbors): index
        for index, item in enumerate(prefix.classes)
    }
    previous_atomic = previous.atomic.tolist()
    signatures = {}
    weights, sources, targets = [], [], []
    unique_entries = 0
    peak_entries = first_tokens
    queries = 0
    if order:
        adjacency, common = _first_line_matrices(root)
        wedges = _wedges(adjacency)
        if len(wedges) != order:
            raise ArithmeticError("wedge carrier disagrees with the analytic prefix")
    else:
        adjacency = common = None
        wedges = []

    def intern(first, second):
        nonlocal unique_entries, peak_entries, queries
        histogram = _second_histogram(
            first,
            second,
            adjacency,
            common,
            degree,
            first_ids,
            order,
            max_signature_entries - first_tokens - unique_entries,
        )
        queries += 1
        live = first_tokens + unique_entries + len(histogram)
        if live > max_signature_entries:
            raise GraphResourceError("cumulative signature entries exceed max_signature_entries")
        peak_entries = max(peak_entries, live)
        signature = (first_ids[_first_color(first, second, degree)], histogram)
        class_id = signatures.get(signature)
        if class_id is None:
            if first_tokens + unique_entries + len(histogram) > max_tokens:
                raise GraphResourceError("cumulative transition tokens exceed max_tokens")
            class_id = len(signatures)
            signatures[signature] = class_id
            unique_entries += len(histogram)
            weights.append(0)
            sources.append(-1)
            targets.append(-1)
        weights[class_id] += 1
        return class_id

    diagonal_for_vertex = [intern(value, value) for value in wedges]
    diagonal = sorted(set(diagonal_for_vertex))
    diagonal_index = {color: index for index, color in enumerate(diagonal)}
    node_for_vertex = [diagonal_index[color] for color in diagonal_for_vertex]
    for color in diagonal:
        sources[color] = targets[color] = diagonal_index[color]
    for row, first in enumerate(wedges):
        for column, second in enumerate(wedges):
            if row == column:
                continue
            color = intern(first, second)
            actual = node_for_vertex[row], node_for_vertex[column]
            if sources[color] < 0:
                sources[color], targets[color] = actual
            elif actual != (sources[color], targets[color]):
                raise ArithmeticError("second-round source/target maps are not class-constant")
    if queries != target_pairs or sum(weights) != target_pairs:
        raise ArithmeticError("streamed queries or class weights do not cover all target pairs")
    if sum(weights[color] for color in diagonal) != order:
        raise ArithmeticError("diagonal class weights do not count vertices")

    predecessor, transposes, atomic = [], [], []
    token_target, token_left, token_right, multiplicities = [], [], [], []
    for color, (old, histogram) in enumerate(signatures):
        predecessor.append(old)
        relation = previous_atomic[old]
        atomic.append(relation)
        if (relation == 0) != (color in diagonal_index):
            raise ArithmeticError("second-round atomic and diagonal maps disagree")
        reverse = (int(previous.transpose[old]), tuple(sorted((b, a, n) for a, b, n in histogram)))
        if reverse not in signatures:
            raise ArithmeticError("second-round transpose signature is absent")
        transposes.append(signatures[reverse])
        for left, right, count in histogram:
            token_target.append(color)
            token_left.append(left)
            token_right.append(right)
            multiplicities.append(count)
    for color, reverse in enumerate(transposes):
        if (
            transposes[reverse] != color
            or weights[reverse] != weights[color]
            or sources[color] != targets[reverse]
            or targets[color] != sources[reverse]
            or atomic[color] != atomic[reverse]
        ):
            raise ArithmeticError("second-round transposition does not preserve class metadata")
    after = PairPartition(
        *(
            torch.tensor(value, dtype=torch.long)
            for value in (atomic, transposes, diagonal, sources, targets, weights)
        )
    )
    transition = PairTransition(
        *(
            torch.tensor(value, dtype=torch.long)
            for value in (predecessor, token_target, token_left, token_right, multiplicities)
        )
    )
    partitions = (*initial_plan.partitions, after)
    transitions = (*initial_plan.transitions, transition)
    metrics = {
        "compiler": "analytic_regular_r3_two_rounds_streamed_v1",
        "layers": 2,
        "class_counts": [part.class_count for part in partitions],
        "node_counts": [part.node_count for part in partitions],
        "token_counts": [step.target.numel() for step in transitions],
        "retained_tokens": first_tokens + unique_entries,
        "peak_live_signature_entries_including_prefix": peak_entries,
        "ordered_pair_states": target_pairs,
        "target_pair_queries": queries,
        "top_pair_positions_enumerated": target_pairs,
        "replacement_vertices_enumerated": 0,
        "pair_color_matrices_materialized": 0,
        "largest_dense_matrix_order": root.edge_count if order else 0,
        "estimated_peak_numpy_payload_bytes": payload,
        "numpy_payload_excludes": (
            "Python objects, root input, runtime tensors, and process overhead"
        ),
        "audit_tensor_bytes": 0,
        "prefix_preparation_seconds": prefix.preparation_seconds,
        "preprocessing_seconds": perf_counter() - started,
        "scope": "Exactly two rounds; quadratic target enumeration; no later-round closure",
    }
    plan = FiniteRoundPlan(order, partitions, transitions, metrics)
    metrics["runtime_tensor_bytes"] = plan.runtime_tensor_bytes
    return plan


__all__ = ["compile_regular_r3_two_rounds"]
