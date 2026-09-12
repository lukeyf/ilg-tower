from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from ilg_tower.line_pair_third_screen import (
    ContractedThirdScreenLimits,
    ThirdScreenConclusion,
    contracted_third_screen_from_full_matrix,
    contracted_third_screen_from_orbit_blocks,
    contracted_third_screen_from_representative_rows,
    pair354_contracted_third_screen_plan,
    preflight_contracted_third_screen,
    public_third_screen_tokens,
)


def test_pair354_contracted_screen_preflight_is_exact_and_bounded() -> None:
    plan = pair354_contracted_third_screen_plan()

    assert plan.orbit_pair_cells == 1_125_721
    assert plan.lanes == 12
    assert plan.line_degree_classes == 27
    assert plan.touched_replacement_cap == 69_240_429
    assert plan.joint_token_evaluation_upper == 211_098_450
    assert plan.baseline_lane_initializations == 13_508_652
    assert plan.touched_signed_lane_replacement_upper == 830_885_148
    assert plan.touched_modular_accumulator_update_upper == 1_661_770_296
    assert plan.total_modular_accumulator_update_upper == 1_675_278_948
    assert plan.orbit_block_evidence_values == 13_508_652
    assert plan.orbit_block_evidence_bytes == 54_034_608
    assert plan.incoming_values == 12_732
    assert plan.per_worker_incoming_bytes == 178_272
    assert plan.all_worker_incoming_bytes == 713_088
    assert plan.native_result_bytes == 0
    assert plan.caller_output_bytes == 54_034_608
    assert plan.contraction_output_bytes == 192
    assert plan.completion_counter_bytes == 32
    assert plan.joint_histogram_sketch_values == 3
    assert plan.joint_histogram_sketch_bytes == 48
    assert plan.base_v2_payload_bytes == 317_798_076
    assert plan.added_numeric_payload_bytes == 54_747_968
    assert plan.estimated_peak_numeric_bytes == 372_546_044
    assert plan.full_dense_second_color_bytes == 1_280_704_096_800
    assert plan.representative_state_output_bytes == 5_094_200_520
    assert plan.pair_orbital_color_bytes == 805_349_000
    assert plan.pair_orbital_plus_v2_bytes == 1_123_147_076
    assert plan.direct_round3_correction_update_upper == 31_173_747_960_654
    assert plan.orbit_factored_cross_update_upper == 6_993_075_607_713
    assert plan.orbit_factored_lane_update_upper == 83_916_907_292_556
    assert plan.triple_orbits == 17_952_289_299_350
    assert plan.cache_reducible_from_orbit_blocks is True
    assert plan.within_memory_cap is True
    aggregate_only = pair354_contracted_third_screen_plan(
        limits=ContractedThirdScreenLimits(persist_orbit_block_evidence=False)
    )
    assert aggregate_only.added_numeric_payload_bytes == 764_288
    assert aggregate_only.estimated_peak_numeric_bytes == 318_562_364
    assert aggregate_only.cache_reducible_from_orbit_blocks is False

    eight_workers = pair354_contracted_third_screen_plan(
        limits=ContractedThirdScreenLimits(workers=8)
    )
    assert eight_workers.base_v2_payload_bytes == 388_936_524
    assert eight_workers.estimated_peak_numeric_bytes == 444_397_612
    sixty_four_workers = pair354_contracted_third_screen_plan(
        limits=ContractedThirdScreenLimits(workers=64)
    )
    assert sixty_four_workers.base_v2_payload_bytes == 1_384_874_796
    assert sixty_four_workers.within_memory_cap is False


def test_public_third_tokens_bind_the_complete_joint_fingerprint() -> None:
    fingerprint = (417_019, 99_003, 52_117)
    observed = public_third_screen_tokens(fingerprint)
    assert observed == (360_050, 28_808, 29_546)
    assert all(
        0 <= value < modulus
        for value, modulus in zip(observed, (524_287, 131_071, 65_521), strict=True)
    )
    with pytest.raises(ValueError, match="outside"):
        public_third_screen_tokens((524_287, 0, 0))


def test_preflight_fails_closed_on_shapes_and_memory() -> None:
    with pytest.raises(ValueError, match="state count"):
        preflight_contracted_third_screen(
            line_vertices=10,
            point_orbits=3,
            line_degree_classes=2,
            representative_states=29,
            touched_replacement_cap=5,
            weighted_touched_replacement_cap=7,
            maximum_touched_row=4,
            pair_orbitals=8,
            triple_orbits=9,
        )
    limited = pair354_contracted_third_screen_plan(
        limits=ContractedThirdScreenLimits(memory_cap_bytes=298_800_000)
    )
    assert limited.within_memory_cap is False
    with pytest.raises(ValueError, match="below 1 GiB"):
        ContractedThirdScreenLimits(memory_cap_bytes=1024**3)


def _invariant_two_orbit_fingerprints() -> np.ndarray:
    permutation = (1, 0, 3, 2)
    moduli = (17, 19)
    result = np.empty((4, 4, 2), dtype=np.int64)
    identifiers: dict[tuple[int, int], int] = {}
    next_identifier = 1
    for left in range(4):
        for right in range(4):
            mate = (permutation[left], permutation[right])
            key = min((left, right), mate)
            if key not in identifiers:
                identifiers[key] = next_identifier
                next_identifier += 1
            identifier = identifiers[key]
            result[left, right, 0] = (3 * identifier + 1) % moduli[0]
            result[left, right, 1] = (7 * identifier + 2) % moduli[1]
    return result


def test_point_orbit_contraction_matches_full_matrix_exactly() -> None:
    matrix = _invariant_two_orbit_fingerprints()
    moduli = (17, 19)
    orders = (1, 2, 3)
    full = contracted_third_screen_from_full_matrix(
        matrix,
        moduli=moduli,
        orders=orders,
    )
    orbit = contracted_third_screen_from_representative_rows(
        matrix[[0, 2], :, :],
        orbit_labels=np.asarray([0, 0, 1, 1], dtype=np.uint32),
        representatives=np.asarray([0, 2], dtype=np.uint32),
        orbit_weights=np.asarray([2, 2], dtype=np.uint64),
        moduli=moduli,
        orders=orders,
    )
    assert orbit == full

    blocks = np.zeros((2, 2, 2, 3), dtype=np.uint32)
    labels = np.asarray([0, 0, 1, 1])
    for outer, representative in enumerate((0, 2)):
        for target, target_orbit in enumerate(labels):
            for channel, modulus in enumerate(moduli):
                value = int(matrix[representative, target, channel])
                for order_index, order in enumerate(orders):
                    blocks[outer, target_orbit, channel, order_index] = (
                        int(blocks[outer, target_orbit, channel, order_index])
                        + pow(value, order, modulus)
                    ) % modulus
    reduced = contracted_third_screen_from_orbit_blocks(
        blocks,
        orbit_weights=[2, 2],
        line_vertices=4,
        moduli=moduli,
        orders=orders,
    )
    assert reduced == full
    with pytest.raises(ValueError, match="sum"):
        contracted_third_screen_from_orbit_blocks(
            blocks,
            orbit_weights=[1, 2],
            line_vertices=4,
            moduli=moduli,
            orders=orders,
        )


def test_orbit_block_reducer_never_mutates_uint64_evidence() -> None:
    blocks = np.arange(2 * 2 * 3 * 4, dtype="<u8").reshape(2, 2, 3, 4)
    before = blocks.copy()
    blocks.flags.writeable = False
    result = contracted_third_screen_from_orbit_blocks(
        blocks,
        orbit_weights=np.asarray([2, 1], dtype=np.int64),
        line_vertices=3,
    )
    assert result.moduli == (524_287, 131_071, 65_521)
    assert np.array_equal(blocks, before)


def test_unequal_orbit_weights_are_applied_on_the_outer_row() -> None:
    permutation = (1, 2, 0, 3, 4)
    moduli = (17, 19)
    orders = (1, 2)
    matrix = np.empty((5, 5, 2), dtype=np.int64)
    identifiers: dict[tuple[int, int], int] = {}
    next_identifier = 1
    for left in range(5):
        for right in range(5):
            orbit = []
            current = (left, right)
            while current not in orbit:
                orbit.append(current)
                current = (permutation[current[0]], permutation[current[1]])
            key = min(orbit)
            if key not in identifiers:
                identifiers[key] = next_identifier
                next_identifier += 1
            identifier = identifiers[key]
            matrix[left, right, 0] = (5 * identifier + 1) % moduli[0]
            matrix[left, right, 1] = (7 * identifier + 3) % moduli[1]

    labels = np.asarray([0, 0, 0, 1, 2])
    representatives = (0, 3, 4)
    weights = (3, 1, 1)
    full = contracted_third_screen_from_full_matrix(
        matrix,
        moduli=moduli,
        orders=orders,
    )
    representative_result = contracted_third_screen_from_representative_rows(
        matrix[list(representatives)],
        orbit_labels=labels,
        representatives=representatives,
        orbit_weights=weights,
        moduli=moduli,
        orders=orders,
    )
    assert representative_result == full

    blocks = np.zeros((3, 3, 2, 2), dtype=np.uint32)
    for outer, representative in enumerate(representatives):
        for target, target_orbit in enumerate(labels):
            for channel, modulus in enumerate(moduli):
                value = int(matrix[representative, target, channel])
                for order_index, order in enumerate(orders):
                    blocks[outer, target_orbit, channel, order_index] = (
                        int(blocks[outer, target_orbit, channel, order_index])
                        + pow(value, order, modulus)
                    ) % modulus
    block_result = contracted_third_screen_from_orbit_blocks(
        blocks,
        orbit_weights=weights,
        line_vertices=5,
        moduli=moduli,
        orders=orders,
    )
    assert block_result == full


def test_contraction_equals_explicit_sum_over_third_replacement_messages() -> None:
    matrix = np.asarray(
        [
            [[1], [2], [4]],
            [[3], [5], [7]],
            [[6], [8], [9]],
        ],
        dtype=np.int64,
    )
    modulus = 17
    orders = (1, 2)
    observed = contracted_third_screen_from_full_matrix(
        matrix,
        moduli=(modulus,),
        orders=orders,
    )

    expected = []
    for left_order in orders:
        row = []
        for right_order in orders:
            value = (
                sum(
                    pow(int(matrix[middle, right, 0]), left_order, modulus)
                    * pow(int(matrix[left, middle, 0]), right_order, modulus)
                    for left in range(3)
                    for right in range(3)
                    for middle in range(3)
                )
                % modulus
            )
            row.append(value)
        expected.append(tuple(row))
    assert observed.values == (tuple(expected),)


def _third_signature_histogram(matrix: np.ndarray) -> Counter[object]:
    order = matrix.shape[0]
    histogram: Counter[object] = Counter()
    for left in range(order):
        for right in range(order):
            messages = Counter(
                (int(matrix[middle, right]), int(matrix[left, middle])) for middle in range(order)
            )
            signature = (
                int(matrix[left, right]),
                tuple(sorted(messages.items())),
            )
            histogram[signature] += 1
    return histogram


def test_contracted_value_is_a_function_of_third_signature_histogram() -> None:
    matrix = np.asarray(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        dtype=np.int64,
    )
    modulus = 17
    orders = (1, 2)
    histogram = _third_signature_histogram(matrix)
    from_histogram = []
    for left_order in orders:
        row = []
        for right_order in orders:
            value = 0
            for (_, messages), signature_multiplicity in histogram.items():
                message_sum = sum(
                    multiplicity
                    * pow(left_value, left_order, modulus)
                    * pow(right_value, right_order, modulus)
                    for (left_value, right_value), multiplicity in messages
                )
                value += signature_multiplicity * message_sum
            row.append(value % modulus)
        from_histogram.append(tuple(row))

    observed = contracted_third_screen_from_full_matrix(
        matrix[:, :, None],
        moduli=(modulus,),
        orders=orders,
    )
    assert observed.values == (tuple(from_histogram),)


def test_permutation_invariance_and_one_way_conclusion() -> None:
    matrix = _invariant_two_orbit_fingerprints()
    permutation = np.asarray([2, 0, 3, 1])
    permuted = matrix[permutation][:, permutation]
    left = contracted_third_screen_from_full_matrix(
        matrix,
        moduli=(17, 19),
        orders=(1, 2),
    )
    right = contracted_third_screen_from_full_matrix(
        permuted,
        moduli=(17, 19),
        orders=(1, 2),
    )
    assert left == right
    assert left.conclusion_from(right) is ThirdScreenConclusion.EQUAL_INCONCLUSIVE

    changed = matrix.copy()
    changed[0, 0, 0] = (changed[0, 0, 0] + 1) % 17
    different = contracted_third_screen_from_full_matrix(
        changed,
        moduli=(17, 19),
        orders=(1, 2),
    )
    assert left.conclusion_from(different) is ThirdScreenConclusion.DISTINGUISHED


def test_fingerprint_collision_remains_inconclusive() -> None:
    left_literal = np.asarray([[0, 1], [1, 0]])
    right_literal = np.asarray([[0, 2], [2, 0]])
    assert _third_signature_histogram(left_literal) != _third_signature_histogram(right_literal)

    collapsed = np.zeros((2, 2, 1), dtype=np.int64)
    left = contracted_third_screen_from_full_matrix(
        collapsed,
        moduli=(17,),
        orders=(1, 2),
    )
    right = contracted_third_screen_from_full_matrix(
        collapsed.copy(),
        moduli=(17,),
        orders=(1, 2),
    )
    assert left.conclusion_from(right) is ThirdScreenConclusion.EQUAL_INCONCLUSIVE


def test_reference_controls_reject_bad_orbit_evidence_and_large_inputs() -> None:
    matrix = _invariant_two_orbit_fingerprints()
    with pytest.raises(ValueError, match="weights"):
        contracted_third_screen_from_representative_rows(
            matrix[[0, 2]],
            orbit_labels=[0, 0, 1, 1],
            representatives=[0, 2],
            orbit_weights=[1, 3],
            moduli=(17, 19),
            orders=(1,),
        )
    with pytest.raises(ValueError, match="state cap"):
        contracted_third_screen_from_full_matrix(
            matrix,
            moduli=(17, 19),
            orders=(1,),
            maximum_states=15,
        )
