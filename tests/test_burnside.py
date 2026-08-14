from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ilg_tower.burnside import (
    BurnsideActionError,
    BurnsideLimits,
    BurnsideResourceError,
    line_action_burnside_moments,
    line_action_point_orbits,
    preflight_line_action_burnside,
)
from ilg_tower.graphs import (
    CompactUpperGraph,
    LineGraphLevel,
    LineGraphLimits,
    index_graph,
    iterated_line_graph,
    line_graph_once_compact,
)

UNBOUNDED_LINE_LIMITS = LineGraphLimits(max_vertices=None, max_edges=None)


def _target(levels: tuple[LineGraphLevel, ...]):
    return line_graph_once_compact(
        levels[-1].graph,
        limits=UNBOUNDED_LINE_LIMITS,
    )


def test_cyclic_triangle_action_has_exact_first_three_burnside_moments() -> None:
    triangle = index_graph([(0, 1), (0, 2), (1, 2)])
    levels = iterated_line_graph(triangle, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])

    result = line_action_burnside_moments(
        [rotation],
        levels,
        target_graph=_target(levels),
        expected_group_order=3,
    )

    assert result.target_depth == 1
    assert result.target_order == 3
    assert result.carrier_orders == (3, 3)
    assert result.group_order == result.conjugacy_classes == 3
    assert result.fixed_count_distribution == ((0, 2), (3, 1))
    assert (result.point_orbits, result.pair_orbits, result.triple_orbits) == (1, 3, 9)
    assert result.direct_point_orbits == result.point_orbits
    assert result.point_orbits_by_depth == result.direct_point_orbits_by_depth == (1, 1)
    assert result.cross_orbits == ((3, 3), (3, 3))
    assert all(
        record.fixed_points == record.fixed_points_by_depth[-1] for record in result.class_records
    )
    # This is a regular C3 action.  Its Fourier cubic work is three, whereas
    # Burnside's arity-three orbit count is |C3|^2 = 9; never conflate them.
    assert result.triple_orbits != 3
    assert sorted(record.class_size for record in result.class_records) == [1, 1, 1]
    assert len(result.coordinate_sha256) == 64
    assert result.target_graph_sha256 is not None
    assert len(result.target_graph_sha256) == 64


def test_symmetric_triangle_action_uses_conjugacy_classes_exactly() -> None:
    triangle = index_graph([(0, 1), (0, 2), (1, 2)])
    levels = iterated_line_graph(triangle, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])
    reflection = np.asarray([0, 2, 1])

    result = line_action_burnside_moments(
        [rotation, reflection],
        levels,
        expected_group_order=6,
    )

    assert result.group_order == 6
    assert result.conjugacy_classes == 3
    assert result.fixed_count_distribution == ((0, 2), (1, 3), (3, 1))
    assert (result.point_orbits, result.pair_orbits, result.triple_orbits) == (1, 2, 5)
    assert result.cross_orbits == ((2, 2), (2, 2))
    assert sorted(record.class_size for record in result.class_records) == [1, 2, 3]


def test_generator_words_lift_exactly_through_two_line_levels() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    levels = iterated_line_graph(path, 1, limits=UNBOUNDED_LINE_LIMITS)
    reflection = np.asarray([3, 2, 1, 0])

    result = line_action_burnside_moments(
        [reflection],
        levels,
        target_graph=_target(levels),
        expected_group_order=2,
    )

    assert result.target_depth == 2
    assert result.target_order == 2
    assert result.carrier_orders == (4, 3, 2)
    assert result.fixed_count_distribution == ((0, 1), (2, 1))
    assert (result.point_orbits, result.pair_orbits, result.triple_orbits) == (1, 2, 4)
    assert result.point_orbits_by_depth == result.direct_point_orbits_by_depth == (2, 2, 1)
    assert result.cross_orbits == ((8, 6, 4), (6, 5, 3), (4, 3, 2))


def test_point_orbit_export_is_canonical_and_retains_selected_actions() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    levels = iterated_line_graph(path, 0, limits=UNBOUNDED_LINE_LIMITS)
    reflection = np.asarray([3, 2, 1, 0])

    first = line_action_point_orbits(
        [reflection],
        levels,
        target_graph=_target(levels),
        expected_group_order=2,
        action_depths=(1, 0, 1),
    )
    second = line_action_point_orbits(
        [reflection, reflection],
        levels,
        target_graph=_target(levels),
        expected_group_order=2,
        action_depths=(0, 1),
    )

    np.testing.assert_array_equal(first.labels, [0, 1, 0])
    np.testing.assert_array_equal(first.representatives, [0, 1])
    np.testing.assert_array_equal(first.sizes, [2, 1])
    assert first.orbit_count == 2
    assert first.partition_sha256 == second.partition_sha256
    assert first.coordinate_sha256 == second.coordinate_sha256
    assert [record.depth for record in first.generator_actions] == [0, 1]
    np.testing.assert_array_equal(first.generator_actions[0].actions, [[3, 2, 1, 0]])
    np.testing.assert_array_equal(first.generator_actions[1].actions, [[2, 1, 0]])
    first_record = first.to_dict()
    second_record = second.to_dict()
    first_record.pop("estimated_peak_payload_bytes")
    second_record.pop("estimated_peak_payload_bytes")
    assert first_record == second_record
    assert not first.labels.flags.writeable
    assert all(not record.actions.flags.writeable for record in first.generator_actions)


def test_point_orbit_export_resource_and_action_depth_gates_fail_closed() -> None:
    triangle = index_graph([(0, 1), (0, 2), (1, 2)])
    levels = iterated_line_graph(triangle, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])

    with pytest.raises(ValueError, match="action depth"):
        line_action_point_orbits([rotation], levels, action_depths=(2,))
    with pytest.raises(BurnsideResourceError, match="lifted action entries"):
        line_action_point_orbits(
            [rotation],
            levels,
            expected_group_order=3,
            limits=BurnsideLimits(
                max_group_order=3,
                max_lifted_action_entries=11,
            ),
        )


def test_trivial_action_and_optional_compact_binding() -> None:
    path = index_graph([(0, 1), (1, 2), (2, 3)])
    levels = iterated_line_graph(path, 0, limits=UNBOUNDED_LINE_LIMITS)
    identity = np.arange(path.order)

    unbound = line_action_burnside_moments(
        [identity],
        levels,
        expected_group_order=1,
    )
    bound = line_action_burnside_moments(
        [],
        levels,
        target_graph=_target(levels),
        expected_group_order=1,
    )

    assert unbound.normalized_generators == bound.normalized_generators == 0
    assert unbound.fixed_count_distribution == bound.fixed_count_distribution == ((3, 1),)
    assert (bound.point_orbits, bound.pair_orbits, bound.triple_orbits) == (3, 9, 27)
    assert unbound.coordinate_sha256 == bound.coordinate_sha256
    assert unbound.target_graph_sha256 is None
    assert bound.target_graph_sha256 is not None


def test_empty_line_carrier_has_zero_moments_and_a_stable_digest() -> None:
    edgeless = index_graph([], nodes=range(3))
    levels = iterated_line_graph(edgeless, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])

    result = line_action_burnside_moments(
        [rotation],
        levels,
        target_graph=_target(levels),
        expected_group_order=3,
    )

    assert result.target_order == 0
    assert result.fixed_count_distribution == ((0, 3),)
    assert (result.point_orbits, result.pair_orbits, result.triple_orbits) == (0, 0, 0)
    assert len(result.coordinate_sha256) == 64


def test_invalid_root_automorphism_fails_during_exact_lift() -> None:
    path = index_graph([(0, 1), (1, 2)], nodes=range(3))
    levels = iterated_line_graph(path, 0, limits=UNBOUNDED_LINE_LIMITS)
    nonautomorphism = np.asarray([1, 0, 2])

    with pytest.raises(BurnsideActionError, match="does not preserve|outside"):
        line_action_burnside_moments(
            [nonautomorphism],
            levels,
            expected_group_order=2,
        )


def test_group_order_and_expected_order_gates_fail_closed() -> None:
    cycle_five = index_graph((vertex, (vertex + 1) % 5) for vertex in range(5))
    levels = iterated_line_graph(cycle_five, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 3, 4, 0])

    with pytest.raises(BurnsideResourceError, match="reserved limit 4"):
        line_action_burnside_moments(
            [rotation],
            levels,
            expected_group_order=4,
        )
    with pytest.raises(BurnsideActionError, match="does not match"):
        line_action_burnside_moments(
            [rotation],
            levels,
            expected_group_order=6,
        )


def test_memory_preflight_and_action_work_gate_fail_before_target_evaluation() -> None:
    triangle = index_graph([(0, 1), (0, 2), (1, 2)])
    levels = iterated_line_graph(triangle, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])
    generous = BurnsideLimits(max_group_order=3)
    preflight = preflight_line_action_burnside(
        [rotation],
        levels,
        expected_group_order=3,
        limits=generous,
    )
    assert preflight.target_order == 3

    with pytest.raises(BurnsideResourceError, match="estimated peak"):
        preflight_line_action_burnside(
            [rotation],
            levels,
            expected_group_order=3,
            limits=replace(
                generous,
                max_estimated_peak_payload_bytes=preflight.estimated_peak_payload_bytes - 1,
            ),
        )
    with pytest.raises(BurnsideResourceError, match="lifted action entries"):
        line_action_burnside_moments(
            [rotation],
            levels,
            expected_group_order=3,
            limits=replace(generous, max_lifted_action_entries=11),
        )


def test_generator_and_compact_target_validation_is_strict() -> None:
    path = index_graph([(0, 1), (1, 2)])
    levels = iterated_line_graph(path, 0, limits=UNBOUNDED_LINE_LIMITS)
    wrong_target = line_graph_once_compact(
        index_graph([(0, 1), (1, 2), (2, 3)]),
        limits=UNBOUNDED_LINE_LIMITS,
    )

    with pytest.raises(ValueError, match="integer indices"):
        preflight_line_action_burnside([[0.0, 1.0, 2.0]], levels)
    with pytest.raises(ValueError, match="not a permutation"):
        preflight_line_action_burnside([[0, 0, 2]], levels)
    with pytest.raises(ValueError, match="compact target order"):
        preflight_line_action_burnside([], levels, target_graph=wrong_target)

    path_four = index_graph([(0, 1), (1, 2), (2, 3)])
    path_four_levels = iterated_line_graph(path_four, 0, limits=UNBOUNDED_LINE_LIMITS)
    same_size_but_not_line = CompactUpperGraph(
        order=3,
        row_offsets=np.asarray([0, 1, 2, 2], dtype="<u8"),
        upper_neighbors=np.asarray([2, 2], dtype="<u4"),
    )
    with pytest.raises(ValueError, match="non-line edge"):
        preflight_line_action_burnside(
            [],
            path_four_levels,
            target_graph=same_size_but_not_line,
        )

    identity = np.arange(path.order)
    with pytest.raises(BurnsideResourceError, match="more than 1 input generators"):
        preflight_line_action_burnside(
            (identity for _ in range(2)),
            levels,
            limits=BurnsideLimits(max_generators=1),
        )


def test_output_is_deterministic_under_generator_reordering_and_inversion() -> None:
    triangle = index_graph([(0, 1), (0, 2), (1, 2)])
    levels = iterated_line_graph(triangle, 0, limits=UNBOUNDED_LINE_LIMITS)
    rotation = np.asarray([1, 2, 0])
    inverse_rotation = np.asarray([2, 0, 1])
    reflection = np.asarray([0, 2, 1])

    first = line_action_burnside_moments(
        [rotation, reflection],
        levels,
        expected_group_order=6,
    )
    second = line_action_burnside_moments(
        [reflection, inverse_rotation, rotation],
        levels,
        expected_group_order=6,
    )

    assert first.coordinate_sha256 == second.coordinate_sha256
    assert first.fixed_count_distribution == second.fixed_count_distribution
    assert first.class_records == second.class_records
    assert first.to_dict()["triple_orbits"] == second.to_dict()["triple_orbits"] == 5
