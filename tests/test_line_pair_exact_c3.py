from __future__ import annotations

from pathlib import Path

import pytest

from ilg_tower.line_pair_exact_c3 import (
    ExactC3ReuseLimits,
    audit_pair354_aligned_transport_actions,
    pair354_exact_c3_reuse_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_AUT_ARTIFACTS = REPO_ROOT / "results/brec_pair354_full_aut_burnside/artifacts"


def test_pair354_exact_c3_reuse_inventory_is_exact_and_fail_closed() -> None:
    plan = pair354_exact_c3_reuse_inventory()

    assert plan.routed_reference_bytes == 1_497_584
    assert plan.routed_color_ids_one_side_bytes == 1_497_584
    assert plan.routed_color_ids_both_sides_bytes == 2_995_168
    assert plan.retained_routed_bundle_bytes == 4_492_752
    assert plan.streamed_literal_key_bytes_both_sides == 431_385_428
    assert plan.full_representative_ids_one_side_bytes == 1_698_066_840
    assert plan.full_representative_ids_both_sides_bytes == 3_396_133_680
    assert plan.pair_orbital_ids_one_side_bytes == 402_674_500
    assert plan.pair_orbital_ids_both_sides_bytes == 805_349_000
    assert plan.point_pair_baseline_ids_bytes == 4_502_884
    assert plan.optimistic_touched_records_one_side_bytes == 553_923_432
    assert plan.representative_row_offsets_bytes == 8_496
    assert plan.optimistic_implicit_table_one_side_bytes == 558_434_812
    assert plan.optimistic_shared_table_plus_routed_bundle_bytes == 562_927_564
    assert plan.lifted_actions_both_sides_bytes == 38_410_560
    assert plan.point_labels_both_sides_bytes == 3_200_880
    assert plan.packed_transporters_both_sides_bytes == 6_401_760
    assert plan.optimistic_query_numeric_bytes == 610_940_764
    assert plan.optimistic_query_plus_literal_evaluator_bytes == 1_067_430_660
    assert plan.touched_literal_correction_update_upper_one_side == 180_232_836_687
    assert plan.c2_delta_outgoing_fanout_upper == 149_799_583_560
    assert plan.c2_delta_incoming_fanout_upper == 149_674_743_744
    assert plan.c2_delta_total_fanout_upper_before_overlap == 299_474_327_304
    assert plan.direct_round3_correction_update_upper == 31_173_747_960_654
    assert plan.orbit_factored_cross_update_upper == 6_993_075_607_713
    assert plan.triple_orbits == 17_952_289_299_350
    assert plan.lifted_action_cells == 4_801_320
    assert plan.lifted_action_mismatches == 241_350
    assert plan.point_label_mismatches == 6_106
    assert plan.routed_id_retention_within_cap is True
    assert plan.dense_representative_ids_within_cap is False
    assert plan.paired_orbital_ids_plus_evaluator_within_cap is False
    assert plan.optimistic_shared_query_within_cap is True
    assert plan.optimistic_shared_build_within_cap is False
    assert plan.aligned_transport_actions_identical is False
    assert plan.routed_ids_sufficient_for_exact_c3 is False
    assert plan.complete_exact_c3_admitted is False


def test_pinned_transport_diagnostic_recomputes_observed_counts() -> None:
    left = (
        FULL_AUT_ARTIFACTS
        / "d31198c29d9c85026e69ad8b0ac4e71bdabf1147af36f6ec65f90d3d6ec5d2a5.npz"
    )
    right = (
        FULL_AUT_ARTIFACTS
        / "14ea703486598207cdd1da74cfcfe8611d390372b07782a936bed2099a99a374.npz"
    )
    if not left.is_file() or not right.is_file():
        pytest.skip("pinned pair-354 full-automorphism artifacts are unavailable")

    diagnostic = audit_pair354_aligned_transport_actions(left, right)
    assert diagnostic.generators == 12
    assert diagnostic.l3_action_cells == 239_112
    assert diagnostic.l3_action_mismatches == 9_366
    assert diagnostic.lifted_action_cells == 4_801_320
    assert diagnostic.lifted_action_mismatches == 241_350
    assert diagnostic.identical_lifted_generator_rows == 1
    assert diagnostic.point_label_cells == 400_110
    assert diagnostic.point_label_mismatches == 6_106
    assert diagnostic.representatives_equal is True
    assert diagnostic.orbit_weights_equal is True


def test_exact_c3_reuse_limits_are_strict() -> None:
    with pytest.raises(ValueError, match="below 1 GiB"):
        ExactC3ReuseLimits(memory_cap_bytes=1024**3)
    with pytest.raises(ValueError, match="uint32"):
        ExactC3ReuseLimits(color_id_bytes=8)
    with pytest.raises(ValueError, match="five bytes"):
        ExactC3ReuseLimits(transporter_record_bytes=4)

    tiny = pair354_exact_c3_reuse_inventory(
        limits=ExactC3ReuseLimits(memory_cap_bytes=600_000_000)
    )
    assert tiny.routed_id_retention_within_cap is True
    assert tiny.optimistic_shared_query_within_cap is False
    assert tiny.complete_exact_c3_admitted is False
