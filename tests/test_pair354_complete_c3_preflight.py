from __future__ import annotations

from experiments.brec.preflight_pair354_complete_c3_screen import (
    COARSENING_MODULI,
    REPRESENTATIVE_STATES,
    pair354_resource_plan,
    run_source_oracle,
)


def test_source_oracle_rejects_sparse_support_and_cross_side_transport() -> None:
    result = run_source_oracle()
    assert result["status"] == "passed"
    assert result["side_action_mismatches"] > 0
    assert result["wrong_cross_side_transporter_lane_mismatches"] > 0
    assert result["omitted_full_support_states_if_D_only_left"] > 0
    assert result["omitted_full_support_states_if_D_only_right"] > 0
    assert result["raw_residue_exceeds_uint16"] is True
    assert result["stored_coarsening_dtype"] == "<u2"
    assert result["stored_coarsening_moduli"] == list(COARSENING_MODULI)
    assert result["screened_keys"] > 0


def test_pair354_external_plan_is_exact_and_conditional() -> None:
    plan = pair354_resource_plan()
    assert REPRESENTATIVE_STATES == 424_516_710
    assert plan.raw_residue_bytes_per_side == 5_094_200_520
    assert plan.coarsened_table_bytes_per_side == 2_547_100_260
    assert plan.coarsened_tables_both_sides_bytes == 5_094_200_520
    assert plan.full_fingerprint_triples_both_sides == 849_033_420
    assert plan.dense_lane_row_lookups == 320_088_000
    assert plan.exact_signed_histogram_records == 24_006_600
    assert plan.exact_signed_histogram_scratch_bytes == 384_105_600
    assert plan.in_core_admitted is False
    assert plan.external_sequential_admitted is True
    assert 0 < plan.numeric_headroom_bytes < plan.rss_cap_bytes
