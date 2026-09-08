"""Exhaustive small-carrier checks for exact runtime metadata and its guards."""

# ruff: noqa: E402 -- torch is an optional dependency.

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError
from ilg_tower.neural.finite_round_plan import _partition, build_finite_round_plan


def _relations(order, edges=()):
    result = torch.full((order, order), 2, dtype=torch.long)
    result.fill_diagonal_(0)
    for left, right in edges:
        result[left, right] = result[right, left] = 1
    return result


def _path():
    return _relations(5, [(0, 1), (1, 2), (2, 3), (3, 4)])


def _oracle_round(before):
    """Independent literal recurrence, with lexicographically assigned IDs."""

    order = len(before)
    signatures = [
        (
            before[row][column],
            tuple(sorted((before[row][vertex], before[vertex][column]) for vertex in range(order))),
        )
        for row in range(order)
        for column in range(order)
    ]
    classes = {signature: color for color, signature in enumerate(sorted(set(signatures)))}
    return [
        [classes[signatures[row * order + column]] for column in range(order)]
        for row in range(order)
    ]


def _check_metadata(plan, relations):
    assert plan.audit_colors is not None
    assert len(plan.partitions) == len(plan.transitions) + 1 == len(plan.audit_colors)
    oracle = relations.tolist()
    for level, (part, colors) in enumerate(zip(plan.partitions, plan.audit_colors, strict=True)):
        expected_groups, actual_groups = {}, {}
        for row in range(plan.order):
            for column in range(plan.order):
                expected_groups.setdefault(oracle[row][column], set()).add((row, column))
                actual_groups.setdefault(int(colors[row, column]), set()).add((row, column))
        assert {frozenset(group) for group in actual_groups.values()} == {
            frozenset(group) for group in expected_groups.values()
        }
        assert set(actual_groups) == set(range(part.class_count))
        diagonal_to_node = {int(color): node for node, color in enumerate(part.diagonal)}
        assert set(diagonal_to_node) == set(colors.diagonal().tolist())
        assert part.weights.tolist() == [
            len(actual_groups[color]) for color in range(part.class_count)
        ]
        assert part.node_weights.sum().item() == plan.order
        assert part.weights.sum().item() == plan.order**2
        assert torch.equal(part.transpose[part.transpose], torch.arange(part.class_count))
        for row in range(plan.order):
            for column in range(plan.order):
                color = int(colors[row, column])
                assert part.atomic[color] == relations[row, column]
                assert part.transpose[color] == colors[column, row]
                assert part.source[color] == diagonal_to_node[int(colors[row, row])]
                assert part.target[color] == diagonal_to_node[int(colors[column, column])]
        if level == len(plan.transitions):
            continue
        step = plan.transitions[level]
        after = plan.audit_colors[level + 1]
        tokens = list(
            zip(step.target.tolist(), step.left.tolist(), step.right.tolist(), strict=True)
        )
        assert tokens == sorted(set(tokens))
        assert all(value > 0 for value in step.multiplicity.tolist())
        assert len(step.predecessor) == plan.partitions[level + 1].class_count
        stored = [Counter() for _ in range(len(step.predecessor))]
        for (target, left, right), count in zip(tokens, step.multiplicity.tolist(), strict=True):
            assert 0 <= left < part.class_count and 0 <= right < part.class_count
            stored[target][left, right] = count
        for row in range(plan.order):
            for column in range(plan.order):
                color = int(after[row, column])
                assert step.predecessor[color] == colors[row, column]
                expected = Counter(
                    (int(colors[row, vertex]), int(colors[vertex, column]))
                    for vertex in range(plan.order)
                )
                assert stored[color] == expected
                assert sum(stored[color].values()) == plan.order
        oracle = _oracle_round(oracle)


@pytest.mark.parametrize("layers", [0, 1, 3])
@pytest.mark.parametrize(
    "relations",
    [
        _relations(0),
        _relations(1),
        _relations(4),
        _relations(4, [(a, b) for a in range(4) for b in range(a + 1, 4)]),
        _path(),
        _relations(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
        _relations(6, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)]),
    ],
    ids=["empty", "singleton", "edgeless", "complete", "path", "cycle", "irregular_isolate"],
)
def test_every_pair_matches_literal_histograms_and_all_maps(relations, layers):
    plan = build_finite_round_plan(relations, layers, retain_audit_colors=True)
    _check_metadata(plan, relations)


def test_rounds_split_classes_and_keep_previous_and_current_namespaces_separate():
    plan = build_finite_round_plan(_path(), 4, retain_audit_colors=True)
    assert plan.metrics["class_counts"] == [3, 11, 13, 13, 13]
    assert plan.metrics["node_counts"] == [1, 2, 3, 3, 3]
    assert len(plan.transitions) == 4  # Stabilization must not skip neural layers.
    assert torch.any(plan.partitions[1].transpose != torch.arange(11))
    assert int(plan.transitions[0].target.max()) >= plan.partitions[0].class_count
    _check_metadata(plan, _path())


def test_initial_partition_uses_only_occupied_atomic_classes():
    plan = build_finite_round_plan(_relations(4), 0, retain_audit_colors=True)
    assert plan.partitions[0].atomic.tolist() == [0, 2]
    assert set(plan.audit_colors[0].reshape(-1).tolist()) == {0, 1}
    assert plan.partitions[0].weights.tolist() == [4, 12]


def test_relabeling_preserves_all_round_class_weights_and_transition_histograms():
    relation = _path()
    permutation = torch.tensor([2, 4, 0, 3, 1])
    reference = build_finite_round_plan(relation, 3, retain_audit_colors=True)
    relabeled = build_finite_round_plan(
        relation[permutation][:, permutation], 3, retain_audit_colors=True
    )
    for level, (before, after) in enumerate(
        zip(reference.audit_colors, relabeled.audit_colors, strict=True)
    ):
        expected = before[permutation][:, permutation]
        mapping = {}
        for old, new in zip(expected.reshape(-1).tolist(), after.reshape(-1).tolist(), strict=True):
            assert mapping.setdefault(old, new) == new
        assert len(set(mapping.values())) == len(mapping)
        for old, new in mapping.items():
            assert (
                reference.partitions[level].weights[old] == relabeled.partitions[level].weights[new]
            )
    _check_metadata(relabeled, relation[permutation][:, permutation])


def test_default_plan_contains_runtime_metadata_only_and_moves_no_audit_matrices():
    plain = build_finite_round_plan(_path(), 3)
    audit = build_finite_round_plan(_path(), 3, retain_audit_colors=True)
    assert plain.audit_colors is None
    assert plain.runtime_tensor_bytes == audit.runtime_tensor_bytes
    expected_bytes = 0
    for item in (*plain.partitions, *plain.transitions):
        for value in item.tensors:
            assert value.ndim == 1 and value.dtype == torch.long and value.device.type == "cpu"
            expected_bytes += value.numel() * value.element_size()
    assert plain.runtime_tensor_bytes == expected_bytes == plain.metrics["runtime_tensor_bytes"]
    assert plain.metrics["audit_tensor_bytes"] == 0
    assert audit.metrics["audit_tensor_bytes"] == 4 * 5 * 5 * 8
    moved = audit.to("meta")
    assert moved.audit_colors is audit.audit_colors
    assert all(value.device.type == "cpu" for value in moved.audit_colors)
    assert all(
        value.device.type == "meta"
        for item in (*moved.partitions, *moved.transitions)
        for value in item.tensors
    )
    assert moved.runtime_tensor_bytes == audit.runtime_tensor_bytes
    assert moved.metrics == audit.metrics and moved.metrics is not audit.metrics


def test_empty_plan_has_no_tokens_or_metadata_allocation_and_accepts_zero_budgets():
    plan = build_finite_round_plan(
        _relations(0),
        4,
        max_order=0,
        max_tokens=0,
        max_signature_entries=0,
        retain_audit_colors=True,
    )
    assert plan.order == plan.runtime_tensor_bytes == 0
    assert len(plan.partitions) == 5 and len(plan.transitions) == 4
    assert all(part.class_count == part.node_count == 0 for part in plan.partitions)
    assert plan.metrics["retained_tokens"] == plan.metrics["replacement_visits"] == 0
    assert plan.metrics["peak_live_signature_entries"] == 0
    _check_metadata(plan, _relations(0))


def test_compiler_does_not_mutate_or_alias_caller_relations():
    relation = _path()
    original = relation.clone()
    plan = build_finite_round_plan(relation, 2, retain_audit_colors=True)
    assert torch.equal(relation, original)
    before = tuple(value.clone() for value in plan.audit_colors)
    relation.fill_(0)
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(plan.audit_colors, before, strict=True)
    )
    assert plan.audit_colors[0].data_ptr() != relation.data_ptr()


def test_token_guard_is_cumulative_and_exact_boundary_is_accepted():
    plan = build_finite_round_plan(_path(), 3)
    total = plan.metrics["retained_tokens"]
    assert total > max(plan.metrics["token_counts"])
    assert build_finite_round_plan(_path(), 3, max_tokens=total).metrics["retained_tokens"] == total
    with pytest.raises(GraphResourceError, match="cumulative transition tokens"):
        build_finite_round_plan(_path(), 3, max_tokens=total - 1)
    with pytest.raises(GraphResourceError, match="cumulative transition tokens"):
        build_finite_round_plan(_path(), 1, max_tokens=0)
    assert build_finite_round_plan(_path(), 0, max_tokens=0).transitions == ()


def test_signature_guard_includes_live_candidate_and_accepts_exact_boundary():
    plan = build_finite_round_plan(_path(), 3)
    peak = plan.metrics["peak_live_signature_entries"]
    assert peak > max(plan.metrics["token_counts"])
    assert (
        build_finite_round_plan(_path(), 3, max_signature_entries=peak).metrics[
            "peak_live_signature_entries"
        ]
        == peak
    )
    with pytest.raises(GraphResourceError, match="live exact signature entries"):
        build_finite_round_plan(_path(), 3, max_signature_entries=peak - 1)
    with pytest.raises(GraphResourceError, match="live exact signature entries"):
        build_finite_round_plan(_path(), 1, max_signature_entries=0)


def test_order_guard_runs_before_device_data_copy():
    inaccessible = torch.empty((257, 257), device="meta", dtype=torch.long)
    with pytest.raises(GraphResourceError, match="carrier order 257"):
        build_finite_round_plan(inaccessible, 1)
    with pytest.raises(ValueError, match="actual tensor data"):
        build_finite_round_plan(torch.empty((2, 2), device="meta", dtype=torch.long), 1)


@pytest.mark.parametrize("name", ["layers", "max_order", "max_tokens", "max_signature_entries"])
@pytest.mark.parametrize("value", [-1, True, 1.0])
def test_invalid_numeric_configuration(name, value):
    arguments = {"layers": 1, name: value}
    with pytest.raises(ValueError, match=f"{name} must be a nonnegative integer"):
        build_finite_round_plan(_path(), **arguments)


@pytest.mark.parametrize(
    "value",
    [
        [[0]],
        torch.zeros((1, 1)),
        torch.zeros((1, 1), dtype=torch.bool),
        torch.zeros((2, 2), dtype=torch.long).to_sparse(),
        torch.zeros((1, 2), dtype=torch.long),
        torch.zeros((1,), dtype=torch.long),
        torch.tensor([[0, 1], [2, 0]]),
        torch.tensor([[1, 1], [1, 0]]),
        torch.tensor([[0, 0], [0, 0]]),
        torch.tensor([[0, 3], [3, 0]]),
        torch.tensor([[0, -1], [-1, 0]]),
    ],
)
def test_invalid_relations_are_rejected(value):
    with pytest.raises(ValueError, match="relations"):
        build_finite_round_plan(value, 1)


def test_invalid_audit_flag_is_rejected():
    with pytest.raises(ValueError, match="retain_audit_colors must be a boolean"):
        build_finite_round_plan(_path(), 1, retain_audit_colors=1)


def test_partition_verification_rejects_nonconstant_endpoint_maps():
    forged = np.array([[0, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=np.int64)
    atomic = _relations(3, [(0, 1), (1, 2), (0, 2)]).numpy()
    with pytest.raises(RuntimeError, match="not class-constant"):
        _partition(forged, atomic, np.array([0, 1, 2], dtype=np.int64))
