"""Two-round streamed plans checked against the literal finite-round compiler."""

# ruff: noqa: E402 -- torch is an optional dependency.

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural import regular_second_plan as implementation
from ilg_tower.neural.finite_round_plan import build_finite_round_plan
from ilg_tower.neural.line_adapter import prepare_line_input
from ilg_tower.neural.regular_second_plan import compile_regular_r3_two_rounds


def _complete(order):
    return IndexedGraph(order, [(a, b) for a in range(order) for b in range(a + 1, order)])


def _cycle(order):
    return IndexedGraph(order, sorted({tuple(sorted((a, (a + 1) % order))) for a in range(order)}))


def _two_cliques(bridge=False):
    edges = {
        (a, b) for start in (0, 4) for a in range(start, start + 4) for b in range(a + 1, start + 4)
    }
    if bridge:
        edges.difference_update({(0, 1), (4, 5)})
        edges.update({(0, 4), (1, 5)})
    return IndexedGraph(8, sorted(edges))


def _canonical_plan(plan):
    """Compare complete signatures and maps, independent of class/vertex IDs."""
    labels = tuple(plan.partitions[0].atomic.tolist())
    canonical = []
    for level, partition in enumerate(plan.partitions):
        diagonal = partition.diagonal.tolist()
        classes = {}
        for color, label in enumerate(labels):
            classes[label] = (
                int(partition.weights[color]),
                int(partition.atomic[color]),
                labels[int(partition.transpose[color])],
                labels[diagonal[int(partition.source[color])]],
                labels[diagonal[int(partition.target[color])]],
                color in diagonal,
            )
        assert len(classes) == partition.class_count
        canonical.append(classes)
        if level < len(plan.transitions):
            transition = plan.transitions[level]
            histograms = [[] for _ in range(len(transition.predecessor))]
            rows = zip(
                transition.target.tolist(),
                transition.left.tolist(),
                transition.right.tolist(),
                transition.multiplicity.tolist(),
                strict=True,
            )
            for target, left, right, count in rows:
                histograms[target].append((labels[left], labels[right], count))
            labels = tuple(
                (labels[old], tuple(sorted(histograms[color])))
                for color, old in enumerate(transition.predecessor.tolist())
            )
    return canonical


@pytest.mark.parametrize(
    "root",
    [
        IndexedGraph(0, []),
        IndexedGraph(5, []),
        IndexedGraph(6, [(0, 1), (2, 3), (4, 5)]),
        _cycle(3),
        _cycle(5),
        _complete(4),
        IndexedGraph(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]),
        _two_cliques(),
        _two_cliques(bridge=True),
        IndexedGraph(6, [(a, b) for a in range(3) for b in range(3, 6)]),
    ],
    ids=[
        "empty",
        "isolates",
        "matching",
        "triangle",
        "cycle5",
        "K4",
        "two_triangles",
        "two_K4",
        "bridged_K4",
        "K33",
    ],
)
def test_every_class_signature_weight_and_map_matches_literal_compiler(root):
    actual = compile_regular_r3_two_rounds(root)
    relations = prepare_line_input(root, depth=3).relation_codes
    literal = build_finite_round_plan(relations, 2)
    assert actual.order == literal.order
    assert len(actual.partitions) == 3 and len(actual.transitions) == 2
    assert _canonical_plan(actual) == _canonical_plan(literal)
    assert actual.metrics["target_pair_queries"] == actual.order**2
    assert actual.metrics["retained_tokens"] == sum(
        step.target.numel() for step in actual.transitions
    )
    for transition in actual.transitions:
        tuples = list(
            zip(
                transition.target.tolist(),
                transition.left.tolist(),
                transition.right.tolist(),
                strict=True,
            )
        )
        assert tuples == sorted(set(tuples))
        assert torch.all(transition.multiplicity > 0)


def test_node_classes_split_and_transpose_maps_keep_the_correct_round():
    plan = compile_regular_r3_two_rounds(_complete(4))
    assert plan.metrics["class_counts"] == [3, 8, 34]
    assert plan.metrics["node_counts"] == [1, 1, 2]
    after = plan.partitions[2]
    assert torch.equal(after.transpose[after.transpose], torch.arange(after.class_count))
    assert torch.equal(after.source, after.target[after.transpose])
    assert after.node_weights.sum().item() == plan.order


def test_plan_retains_only_runtime_vectors_and_moves_no_audit_pair_matrices():
    plan = compile_regular_r3_two_rounds(_complete(4))
    assert plan.audit_colors is None
    assert plan.metrics["pair_color_matrices_materialized"] == 0
    assert plan.metrics["replacement_vertices_enumerated"] == 0
    assert plan.metrics["largest_dense_matrix_order"] == 6 < plan.order
    assert plan.runtime_tensor_bytes == plan.metrics["runtime_tensor_bytes"]
    moved = plan.to("meta")
    assert moved.audit_colors is None
    for item in (*moved.partitions, *moved.transitions):
        for value in item.tensors:
            assert value.ndim == 1 and value.dtype == torch.long and value.device.type == "meta"


def test_pair_budget_refuses_before_prefix_matrices_or_queries(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("target-pair budget must be checked before preparation")

    monkeypatch.setattr(implementation, "compile_regular_r3_prefix", forbidden)
    monkeypatch.setattr(implementation, "_first_line_matrices", forbidden)
    monkeypatch.setattr(implementation, "_second_histogram", forbidden)
    with pytest.raises(GraphResourceError, match="176400 exceed max_target_pairs 100000"):
        compile_regular_r3_two_rounds(_complete(6))
    with pytest.raises(GraphResourceError, match="1296 exceed max_target_pairs 1295"):
        compile_regular_r3_two_rounds(_complete(4), max_target_pairs=1295)


def test_exact_pair_token_and_live_signature_budget_boundaries():
    root = _complete(4)
    baseline = compile_regular_r3_two_rounds(root)
    tokens = baseline.metrics["retained_tokens"]
    peak = baseline.metrics["peak_live_signature_entries_including_prefix"]
    assert peak > tokens > baseline.transitions[0].target.numel()
    exact = compile_regular_r3_two_rounds(
        root, max_target_pairs=1296, max_tokens=tokens, max_signature_entries=peak
    )
    assert _canonical_plan(exact) == _canonical_plan(baseline)
    with pytest.raises(GraphResourceError, match="transition tokens"):
        compile_regular_r3_two_rounds(root, max_tokens=tokens - 1)
    with pytest.raises(GraphResourceError, match="signature entries"):
        compile_regular_r3_two_rounds(root, max_signature_entries=peak - 1)
    with pytest.raises(GraphResourceError, match="transition tokens"):
        compile_regular_r3_two_rounds(root, max_tokens=0)
    with pytest.raises(GraphResourceError, match="signature entries"):
        compile_regular_r3_two_rounds(root, max_signature_entries=0)


def test_numpy_workspace_guard_precedes_matrix_preparation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("matrix payload must be checked before prefix preparation")

    monkeypatch.setattr(implementation, "compile_regular_r3_prefix", forbidden)
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        compile_regular_r3_two_rounds(_complete(4), max_working_bytes=0)


def test_empty_carriers_accept_zero_budgets_and_keep_both_rounds():
    plan = compile_regular_r3_two_rounds(
        IndexedGraph(1_000_000, []),
        max_target_pairs=0,
        max_tokens=0,
        max_signature_entries=0,
        max_intermediate_order=0,
        max_working_bytes=0,
    )
    assert plan.order == plan.runtime_tensor_bytes == plan.metrics["target_pair_queries"] == 0
    assert len(plan.partitions) == 3 and len(plan.transitions) == 2


def test_integer_safety_guards_precede_any_dense_matrix_allocation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("integer safety must be checked before prefix preparation")

    monkeypatch.setattr(implementation, "compile_regular_r3_prefix", forbidden)
    with pytest.raises(GraphResourceError, match="multiplicities exceed runtime int64"):
        compile_regular_r3_two_rounds(
            _complete(250), max_intermediate_order=40_000, max_target_pairs=10**30
        )
    with pytest.raises(GraphResourceError, match="arithmetic exceeds the int64"):
        compile_regular_r3_two_rounds(
            _complete(112), max_intermediate_order=10_000, max_target_pairs=10**30
        )


@pytest.mark.parametrize(
    "root",
    [
        IndexedGraph(3, [(0, 1)]),
        IndexedGraph(5, _complete(4).endpoints),
        IndexedGraph(1_000_000, [(0, 1)]),
    ],
)
def test_irregular_roots_are_rejected_including_isolates(root):
    with pytest.raises(ValueError, match="regular"):
        compile_regular_r3_two_rounds(root)


@pytest.mark.parametrize(
    "name",
    [
        "max_target_pairs",
        "max_tokens",
        "max_signature_entries",
        "max_intermediate_order",
        "max_working_bytes",
    ],
)
@pytest.mark.parametrize("value", [-1, True, 0.5])
def test_invalid_configuration(name, value):
    with pytest.raises(ValueError, match=name):
        compile_regular_r3_two_rounds(_complete(4), **{name: value})


def test_invalid_root_and_first_line_limit():
    with pytest.raises(TypeError, match="IndexedGraph"):
        compile_regular_r3_two_rounds(None)
    with pytest.raises(GraphResourceError, match="max_intermediate_order"):
        compile_regular_r3_two_rounds(_complete(4), max_intermediate_order=5)
