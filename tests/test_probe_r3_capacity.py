"""Capacity exclusions must not be confused with measured or guaranteed fits."""

import copy

import pytest

from experiments.neural.probe_r3_capacity import (
    GROWTH_PATH,
    ORBITAL_PATH,
    prepare_rows,
    read_checked,
    run_audit,
    summarize_configuration,
)


def test_exact_budget_boundary_and_unknown_orbital_interval():
    rows = [
        {
            "pair_index": 0,
            "sides": [
                {"dense_pair_states": 100, "orbital_pair_states_lower_bound": 50},
                {"dense_pair_states": 80, "orbital_pair_states_lower_bound": 40},
            ],
        }
    ]
    at = summarize_configuration(rows, budget_bytes=200, width=1, dtype="float32")
    assert at["dense_single_activation_excluded_count"] == 1
    assert at["orbital_single_activation_excluded_count"] == 0
    assert at["orbital_single_activation_undetermined_pairs"] == [0]
    below = summarize_configuration(rows, budget_bytes=199, width=1, dtype="float32")
    assert below["orbital_single_activation_excluded_pairs"] == [0]
    assert below["orbital_single_activation_undetermined_count"] == 0
    bf16 = summarize_configuration(rows, budget_bytes=200, width=1, dtype="bfloat16")
    assert bf16["single_activation_upper_bound_within_budget_count"] == 1
    assert bf16["training_fit_status"].startswith("unmeasured")


def test_retained_all_pair_audit_preserves_known_exclusions_and_units():
    record = run_audit()
    assert record["pair_count"] == 400
    assert record["certified_full_group_graphs"] == 118
    assert record["unmeasured_training_pairs"] == 400
    by_config = {(r["dtype"], r["width"]): r for r in record["configurations"]}
    assert by_config["float32", 1]["orbital_single_activation_excluded_count"] == 26
    assert by_config["bfloat16", 1]["orbital_single_activation_excluded_count"] == 16
    assert by_config["float32", 32]["dense_single_activation_excluded_count"] == 88
    assert by_config["float32", 32]["orbital_single_activation_excluded_count"] == 55
    for row in record["configurations"]:
        assert (
            sum(
                row[key]
                for key in (
                    "orbital_single_activation_excluded_count",
                    "orbital_single_activation_undetermined_count",
                    "single_activation_upper_bound_within_budget_count",
                )
            )
            == 400
        )
    worst = record["rows"][363]["sides"][0]
    assert worst["orbital_pair_states_lower_bound"] * 4 == 1_220_054_773_616
    assert record["separation_caveats"]["line_depth_three_score_prediction"] is None


@pytest.mark.parametrize("corruption", ["duplicate_pair", "bad_order", "no_lifting", "bad_bound"])
def test_cross_certificate_corruption_is_rejected(corruption):
    growth, orbital = read_checked(GROWTH_PATH), read_checked(ORBITAL_PATH)
    if corruption == "duplicate_pair":
        growth["results"][-1] = copy.deepcopy(growth["results"][0])
    elif corruption == "bad_order":
        orbital["rows"][0]["orders_depth_0_to_3"][3] += 1
    elif corruption == "no_lifting":
        orbital["rows"][0]["full_line_automorphism_lifting_applicable"] = False
    else:
        orbital["rows"][0]["pair_orbit_lower_bound"] += 1
    with pytest.raises(ValueError):
        prepare_rows(growth, orbital)


def test_modified_receipt_requires_valid_digest(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"content_sha256": "invalid", "rows": []}')
    with pytest.raises(ValueError, match="digest"):
        read_checked(path)


def test_width_one_layernorm_erases_input_and_its_gradient():
    torch = pytest.importorskip("torch")
    norm = torch.nn.LayerNorm(1, dtype=torch.float64)
    with torch.no_grad():
        norm.weight.fill_(3.0)
        norm.bias.fill_(2.0)
    values = torch.tensor([[-9.0], [0.0], [4.0]], dtype=torch.float64, requires_grad=True)
    output = norm(values)
    torch.testing.assert_close(output, torch.full_like(output, 2.0), rtol=0, atol=0)
    output.sum().backward()
    torch.testing.assert_close(values.grad, torch.zeros_like(values), rtol=0, atol=0)
