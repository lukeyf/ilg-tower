from __future__ import annotations

import pytest

from ilg_tower.coherent import PairKernelConfig
from ilg_tower.exact import (
    ResourceLimitError,
    ResourceLimits,
    compare_ilg_tower,
    compare_ilg_wl,
    compare_paper_wl,
)


def test_isomorphic_relabelings_are_not_distinguished() -> None:
    left = [
        ("a", "b"),
        ("b", "c"),
        ("c", "d"),
        ("d", "a"),
        ("a", "c"),
    ]
    # a->10, b->12, c->11, d->13
    right = [(10, 12), (12, 11), (11, 13), (13, 10), (10, 11)]

    result = compare_paper_wl(left, right, paper_k=4)

    assert not result.distinguished
    assert result.stable
    assert result.arity == 3
    assert result.left_signature == result.right_signature


def test_pair_fwl_sees_triangle_count_after_one_round() -> None:
    cycle_six = [(vertex, (vertex + 1) % 6) for vertex in range(6)]
    two_triangles = [
        (0, 1),
        (1, 2),
        (0, 2),
        (3, 4),
        (4, 5),
        (3, 5),
    ]

    result = compare_paper_wl(cycle_six, two_triangles, paper_k=3)

    assert result.distinguished
    assert result.first_separating_round == 1
    assert sum(count for _, count in result.round_trace[0].left_histogram) == 36


def test_public_pair_backends_make_the_same_exact_decision_and_report_route() -> None:
    cycle_six = [(vertex, (vertex + 1) % 6) for vertex in range(6)]
    two_triangles = [
        (0, 1),
        (1, 2),
        (0, 2),
        (3, 4),
        (4, 5),
        (3, 5),
    ]
    results = {
        backend: compare_paper_wl(
            cycle_six,
            two_triangles,
            pair_kernel=PairKernelConfig(backend=backend, row_chunk_size=2),
        )
        for backend in ("count", "multiset", "adaptive")
    }

    assert {
        (result.distinguished, result.first_separating_round) for result in results.values()
    } == {(True, 1)}
    assert results["count"].round_trace[1].pair_kernel == "count"
    assert results["count"].round_trace[1].incoming_colors == 3
    assert results["count"].round_trace[1].count_accumulator == "float64"
    assert results["multiset"].round_trace[1].pair_kernel == "multiset"
    assert results["multiset"].round_trace[1].count_accumulator is None
    assert results["adaptive"].round_trace[1].pair_kernel == "count"


def test_adaptive_pair_kernel_falls_back_before_count_workspace_exceeds_budget() -> None:
    common = {
        "left_nodes": range(110),
        "right_nodes": range(110),
        "rounds": 1,
        "limits": ResourceLimits(
            max_states=None,
            max_color_lookups_per_round=None,
            max_atomic_checks=None,
            max_signature_bytes=1024 * 1024,
            memory_budget_mb=1,
        ),
    }

    adaptive = compare_paper_wl([], [], **common)
    record = adaptive.round_trace[1]
    assert record.pair_kernel == "multiset"
    assert record.pair_route_reason == "memory_fallback"
    assert record.estimated_pair_workspace_bytes > 0

    with pytest.raises(ResourceLimitError, match="count pair-round core/workspace"):
        compare_paper_wl(
            [],
            [],
            **common,
            pair_kernel=PairKernelConfig(backend="count"),
        )


def test_paper_k_uses_arity_k_minus_one() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    result = compare_paper_wl(triangle, triangle, paper_k=4, rounds=0)

    assert result.arity == 3
    assert sum(count for _, count in result.round_trace[0].left_histogram) == 27
    assert result.stop_reason == "round_limit"
    assert result.backend == "joint-exact-generic-fwl"


def test_exact_depth_can_forget_while_cumulative_tower_retains() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    claw = [(0, 1), (0, 2), (0, 3)]

    exact_depth_one = compare_ilg_wl(triangle, claw, paper_k=3, line_depth=1)
    cumulative = compare_ilg_tower(triangle, claw, paper_k=3, max_depth=2)

    assert not exact_depth_one.distinguished
    assert exact_depth_one.stable
    assert cumulative.distinguished
    assert cumulative.first_separating_depth == 0
    assert cumulative.completed_depth == 0  # safe early exit


def test_cumulative_tower_can_run_all_requested_levels() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    claw = [(0, 1), (0, 2), (0, 3)]

    result = compare_ilg_tower(
        triangle,
        claw,
        max_depth=2,
        early_stop=False,
    )

    assert result.distinguished
    assert result.first_separating_depth == 0
    assert result.completed_depth == 2
    assert [level.distinguished for level in result.levels] == [True, False, False]


def test_isolated_vertex_counts_are_part_of_the_root_signature() -> None:
    result = compare_paper_wl(
        [],
        [],
        left_nodes=range(2),
        right_nodes=range(3),
    )
    assert result.distinguished
    assert result.first_separating_round == 0


def test_tuple_state_limit_fails_before_refinement() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    with pytest.raises(ResourceLimitError, match="state space"):
        compare_paper_wl(
            triangle,
            triangle,
            limits=ResourceLimits(max_states=8),
        )


def test_forced_multiset_color_lookup_limit_is_explicit() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    # Two graphs * 3^2 states * 3 replacements * arity 2 = 108.
    with pytest.raises(ResourceLimitError, match="color lookups"):
        compare_paper_wl(
            triangle,
            triangle,
            limits=ResourceLimits(max_color_lookups_per_round=107),
            pair_kernel=PairKernelConfig(backend="multiset"),
        )


def test_adaptive_palette_selection_enforces_multiset_lookup_limit() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    with pytest.raises(ResourceLimitError, match="multiset round.*color lookups"):
        compare_paper_wl(
            triangle,
            triangle,
            rounds=1,
            limits=ResourceLimits(max_color_lookups_per_round=107),
            pair_kernel=PairKernelConfig(backend="adaptive", count_color_limit=0),
        )


@pytest.mark.parametrize("backend", ["count", "adaptive"])
def test_count_route_does_not_spend_the_multiset_lookup_budget(backend: str) -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    result = compare_paper_wl(
        triangle,
        triangle,
        rounds=1,
        limits=ResourceLimits(max_color_lookups_per_round=1),
        pair_kernel=PairKernelConfig(backend=backend),  # type: ignore[arg-type]
    )
    assert result.round_trace[1].pair_kernel == "count"


def test_adaptive_memory_fallback_enforces_multiset_lookup_limit() -> None:
    order = 110
    reference_lookups = 2 * 2 * order**3
    with pytest.raises(ResourceLimitError, match="multiset round.*color lookups"):
        compare_paper_wl(
            [],
            [],
            left_nodes=range(order),
            right_nodes=range(order),
            rounds=1,
            limits=ResourceLimits(
                max_states=None,
                max_color_lookups_per_round=reference_lookups - 1,
                max_atomic_checks=None,
                max_signature_bytes=1024 * 1024,
                memory_budget_mb=1,
            ),
        )


def test_generic_round_retains_the_lookup_preflight() -> None:
    triangle = [(0, 1), (1, 2), (0, 2)]
    # Two graphs * 3^3 states * 3 replacements * arity 3 = 486.
    with pytest.raises(ResourceLimitError, match="color lookups"):
        compare_paper_wl(
            triangle,
            triangle,
            paper_k=4,
            limits=ResourceLimits(max_color_lookups_per_round=485),
        )


def test_json_payload_records_exact_backend() -> None:
    edge = [(0, 1)]
    payload = compare_paper_wl(edge, edge).to_dict()
    assert payload["exact"] is True
    assert "collision" in str(payload["exactness"])
    assert payload["arity"] == 2


@pytest.mark.parametrize("paper_k", [True, 3.0, 3.5])
def test_paper_k_requires_a_genuine_integer(paper_k: object) -> None:
    with pytest.raises(ValueError, match="paper_k must be an integer"):
        compare_paper_wl([], [], paper_k=paper_k)  # type: ignore[arg-type]


@pytest.mark.parametrize("rounds", [True, 0.5, 1.5])
def test_round_limit_requires_a_genuine_integer(rounds: object) -> None:
    with pytest.raises(ValueError, match="rounds must be an integer"):
        compare_paper_wl([], [], rounds=rounds)  # type: ignore[arg-type]


def test_line_depth_and_tower_depth_require_integers() -> None:
    with pytest.raises(ValueError, match="line_depth must be an integer"):
        compare_ilg_wl([], [], line_depth=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_depth must be an integer"):
        compare_ilg_tower([], [], max_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="early_stop must be Boolean"):
        compare_ilg_tower([], [], early_stop=1)  # type: ignore[arg-type]


def test_resource_limits_require_integers() -> None:
    with pytest.raises(ValueError, match="max_states must be an integer"):
        ResourceLimits(max_states=10.5)  # type: ignore[arg-type]


def test_flat_generic_backend_supports_arity_above_numpy_dimension_limit() -> None:
    result = compare_paper_wl(
        [],
        [],
        left_nodes=[0],
        right_nodes=[0],
        paper_k=70,
    )

    assert result.arity == 69
    assert result.stable
    assert not result.distinguished


def test_huge_dimension_fails_a_resource_guard_before_power_materialization() -> None:
    with pytest.raises(ResourceLimitError, match="state space"):
        compare_paper_wl(
            [],
            [],
            left_nodes=range(2),
            right_nodes=range(2),
            paper_k=1_000_000,
        )


def test_atomic_initialization_has_an_explicit_work_guard() -> None:
    with pytest.raises(ResourceLimitError, match="atomic initialization"):
        compare_paper_wl(
            [],
            [],
            left_nodes=[0],
            right_nodes=[0],
            paper_k=100,
            limits=ResourceLimits(max_atomic_checks=9_000),
        )


def test_histogram_records_are_bounded_without_changing_exact_decision() -> None:
    cycle_six = [(vertex, (vertex + 1) % 6) for vertex in range(6)]
    two_triangles = [
        (0, 1),
        (1, 2),
        (0, 2),
        (3, 4),
        (4, 5),
        (3, 5),
    ]
    result = compare_paper_wl(
        cycle_six,
        two_triangles,
        limits=ResourceLimits(max_recorded_histogram_entries=1),
    )

    assert result.distinguished
    assert result.first_separating_round == 1
    assert not result.recorded_signatures_complete
    assert all(len(record.left_histogram) <= 1 for record in result.round_trace)
    assert result.round_trace[0].left_state_count == 36
    assert result.round_trace[0].left_histogram_classes == 3
    assert not result.round_trace[0].left_histogram_complete
    payload = result.to_dict()
    assert payload["recorded_signatures_complete"] is False
    assert payload["round_trace"][0]["left_histogram_complete"] is False


def test_truncated_histograms_do_not_create_false_distinctions() -> None:
    cycle = [(vertex, (vertex + 1) % 8) for vertex in range(8)]
    result = compare_paper_wl(
        cycle,
        cycle,
        limits=ResourceLimits(max_recorded_histogram_entries=0),
    )

    assert result.stable
    assert not result.distinguished
    assert result.left_signature == result.right_signature
    assert not result.recorded_signatures_complete
