from __future__ import annotations

from collections import Counter

import pytest

from ilg_tower.graphs import index_graph
from ilg_tower.line_pair_second_exact import (
    ExactLiteralRoutingLimits,
    ExactRoutingConclusion,
    canonical_literal_second_key,
    fingerprint_conclusion,
    literal_conclusion,
    pack_joint_fingerprint,
    pack_state_reference,
    pair354_paired_literal_cancellation_plan,
    pair354_worst_case_routing_plan,
    preflight_exact_literal_routing,
    unpack_joint_fingerprint,
    unpack_state_reference,
    weighted_fingerprint_histogram_delta,
    weighted_literal_histogram_delta,
)
from ilg_tower.line_pair_second_round import sparse_second_round_signature


def test_pair354_worst_case_routing_inventory_is_exact_and_bounded() -> None:
    plan = pair354_worst_case_routing_plan()

    assert plan.aligned_states_per_side == 424_516_710
    assert plan.weighted_ordered_states_per_side == 160_088_012_100
    assert plan.packed_state_id_bits == 29
    assert plan.dense_histogram_bytes == 4_194_296
    assert plan.radix_buckets == 4_096
    assert plan.joint_hash_bits == 52
    assert plan.maximum_joint_radix_passes == 5
    assert plan.candidate_reference_bytes == 3_396_133_680
    assert plan.full_reference_level_bytes == 3_396_133_680
    assert plan.atomic_peak_reference_disk_bytes == 6_792_267_360
    assert plan.maximum_changed_middle_indices == 5_206
    assert plan.maximum_literal_delta_entries == 10_412
    assert plan.maximum_literal_key_bytes == 124_952
    assert plan.first_color_palette_upper_bound == 7_237_642
    assert plan.dense_phase_payload_bytes == 292_188_444
    assert plan.radix_phase_payload_bytes == 316_319_516
    assert plan.literal_phase_payload_bytes == 548_114_716
    assert plan.estimated_peak_memory_bytes == 548_114_716
    assert plan.joint_route_write_upper_bytes == 16_980_668_400
    assert plan.literal_fiber_route_write_upper_bytes == 16_980_668_400
    assert plan.exact_trie_write_upper_bytes == 424_357_091_717_040
    assert plan.complete_literal_fallback_write_upper_bytes == 424_374_072_385_440
    assert plan.within_memory_cap is True
    assert plan.within_disk_cap is True


def test_pair354_physical_overlap_does_not_hide_literal_scan_work() -> None:
    plan = pair354_paired_literal_cancellation_plan()

    assert plan.aligned_states_per_side == 424_516_710
    assert plan.shared_target_states == 420_714_086
    assert plan.unshared_target_states == 3_802_624
    assert plan.unique_middle_vertices_per_side == 3_584
    assert plan.unmatched_middle_evaluations_per_shared_state == 7_168
    assert plan.unmatched_middle_evaluations_for_shared_states == 3_015_678_568_448
    assert plan.maximum_two_side_correction_updates_per_state == 20_824
    assert plan.paired_literal_scan_update_upper == 8_840_135_969_040
    assert plan.retained_reference_level_bytes == 3_396_133_680
    assert plan.atomic_peak_reference_disk_bytes == 6_792_267_360
    assert plan.exact_trie_write_upper_bytes == 424_357_091_717_040
    assert plan.within_disk_cap is True

    localized = pair354_paired_literal_cancellation_plan(aligned_literal_disagreements=123)
    assert localized.retained_reference_level_bytes == 984
    assert localized.atomic_peak_reference_disk_bytes == 1_968
    assert localized.exact_trie_write_upper_bytes == 122_953_752


def test_preflight_fails_closed_on_state_disk_and_memory_caps() -> None:
    with pytest.raises(ValueError, match="uint32"):
        preflight_exact_literal_routing(
            line_vertices=2**31,
            point_orbits=3,
            aligned_joint_fingerprint_disagreements=0,
            maximum_deviation_support=1,
        )
    disk_limited = pair354_worst_case_routing_plan(
        limits=ExactLiteralRoutingLimits(disk_cap_bytes=6_000_000_000)
    )
    assert disk_limited.within_disk_cap is False
    memory_limited = pair354_worst_case_routing_plan(
        limits=ExactLiteralRoutingLimits(memory_cap_bytes=400_000_000)
    )
    assert memory_limited.within_memory_cap is False
    with pytest.raises(ValueError, match="palette"):
        ExactLiteralRoutingLimits(first_color_palette_upper_bound=2**32)

    sparse_candidates = preflight_exact_literal_routing(
        line_vertices=17,
        point_orbits=3,
        aligned_joint_fingerprint_disagreements=2,
        maximum_deviation_support=5,
    )
    assert sparse_candidates.candidate_reference_bytes == 16
    assert sparse_candidates.joint_route_write_upper_bytes == 80
    assert sparse_candidates.full_reference_level_bytes == 408
    assert sparse_candidates.literal_fiber_route_write_upper_bytes == 2_040


def test_uint32_state_reference_round_trip() -> None:
    cases = ((0, 0), (0, 400_109), (1_060, 400_109), (417, 99_003))
    for orbit, target in cases:
        reference = pack_state_reference(
            orbit,
            target,
            line_vertices=400_110,
            point_orbits=1_061,
        )
        assert 0 <= reference < 2**32
        assert unpack_state_reference(
            reference,
            line_vertices=400_110,
            point_orbits=1_061,
        ) == (orbit, target)

    with pytest.raises(ValueError, match="outside"):
        pack_state_reference(1_061, 0, line_vertices=400_110, point_orbits=1_061)
    with pytest.raises(ValueError, match="outside"):
        unpack_state_reference(
            424_516_710,
            line_vertices=400_110,
            point_orbits=1_061,
        )


def test_joint_fingerprint_mixed_radix_is_injective_and_52_bit() -> None:
    moduli = (524_287, 131_071, 65_521)
    cases = (
        (0, 0, 0),
        (1, 2, 3),
        (524_286, 131_070, 65_520),
        (417_019, 99_003, 52_117),
    )
    keys = {pack_joint_fingerprint(case) for case in cases}
    assert len(keys) == len(cases)
    for case in cases:
        assert unpack_joint_fingerprint(pack_joint_fingerprint(case)) == case

    maximum = pack_joint_fingerprint(tuple(modulus - 1 for modulus in moduli))
    assert maximum == 4_502_525_895_442_416
    assert maximum.bit_length() == 52
    with pytest.raises(ValueError, match="outside"):
        pack_joint_fingerprint((524_287, 0, 0))
    with pytest.raises(ValueError, match="outside"):
        unpack_joint_fingerprint(maximum + 1)


def _naive_delta(
    left: list[list[int]],
    right: list[list[int]],
    weights: list[int],
) -> tuple[tuple[int, int], ...]:
    delta: Counter[int] = Counter()
    for left_row, right_row, weight in zip(left, right, weights, strict=True):
        for value in left_row:
            delta[value] += weight
        for value in right_row:
            delta[value] -= weight
    return tuple(sorted((key, value) for key, value in delta.items() if value))


def test_aligned_fingerprint_cancellation_preserves_exact_histogram_delta() -> None:
    left = [[1, 2, 3, 4], [5, 6, 7, 8]]
    right = [[1, 3, 2, 4], [5, 6, 9, 8]]
    weights = [11, 17]
    observed = weighted_fingerprint_histogram_delta(
        left,
        right,
        weights,
        key_space=32,
    )
    assert observed == _naive_delta(left, right, weights)
    assert fingerprint_conclusion(observed) is ExactRoutingConclusion.FINGERPRINT_DISTINGUISHED

    permutation = weighted_fingerprint_histogram_delta(
        [[1, 2]],
        [[2, 1]],
        [7],
        key_space=3,
    )
    assert permutation == ()
    assert (
        fingerprint_conclusion(permutation) is ExactRoutingConclusion.FINGERPRINT_EQUAL_INCONCLUSIVE
    )


def test_hash_collision_is_inconclusive_but_literal_fallback_is_decisive() -> None:
    left_literal = [[("A",), ("B",)]]
    right_literal = [[("A",), ("C",)]]
    weights = [1]

    # A deliberate constant-map collision cannot create a false certificate.
    routed = weighted_fingerprint_histogram_delta(
        [[0, 0]],
        [[0, 0]],
        weights,
        key_space=1,
    )
    assert routed == ()
    assert fingerprint_conclusion(routed) is ExactRoutingConclusion.FINGERPRINT_EQUAL_INCONCLUSIVE

    literal = weighted_literal_histogram_delta(left_literal, right_literal, weights)
    assert literal
    assert literal_conclusion(literal) is ExactRoutingConclusion.LITERAL_DISTINGUISHED


def test_literal_histogram_comparison_is_coordinate_independent() -> None:
    left = [[("A",), ("B",), ("A",)]]
    right = [[("B",), ("A",), ("A",)]]
    delta = weighted_literal_histogram_delta(left, right, [19])
    assert delta == ()
    assert literal_conclusion(delta) is ExactRoutingConclusion.LITERAL_EQUAL


def test_canonical_literal_control_is_the_full_second_round_signature() -> None:
    root = index_graph(
        [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 0)],
        nodes=range(5),
    )
    keys = []
    for left in range(root.edge_count):
        row = []
        for right in range(root.edge_count):
            key = canonical_literal_second_key(root, left, right)
            assert key == sparse_second_round_signature(root, left, right)
            row.append(key)
        keys.append(row)
    assert weighted_literal_histogram_delta(keys, keys, [1] * root.edge_count) == ()
