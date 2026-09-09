"""Synthetic learned outcomes exercise reporting; none are benchmark results."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from experiments._provenance import canonical_sha256, content_sha256
from experiments.brec.common import BREC_ARTIFACT_SHA256
from experiments.neural.min_depth_protocol import (
    DEFAULT_SCHEDULE,
    PINNED_LEDGER_CONTENT_SHA256,
    PINNED_SCHEDULE_CONTENT_SHA256,
    assignments,
    load_minimum_schedule,
    render_assigned_markdown,
    summarize_assigned,
)


def make_plan(
    indices=(0, 110, 263, 333, 354, 380),
    backbones=("ppgnpp",),
    seeds=(100,),
    *,
    experiment="assigned-depth",
):
    schedule = load_minimum_schedule()
    baseline = experiment == "baseline"
    if baseline:
        eligible, excluded = [schedule["pairs"][index] for index in indices], []
    else:
        eligible, excluded = assignments(schedule, indices, 3)
    cells = []
    for model in backbones:
        for seed in seeds:
            for row in eligible:
                config = {
                    "backbone": model,
                    "seed": seed,
                    "depth": 0 if baseline else row["minimum_depth"],
                    "layers": 5,
                    "hidden_dim": 16,
                    "dtype": "float64",
                    "loss_dtype": "float64",
                    "relabelings": 32,
                    "output_dim": 16,
                    "epochs": 20,
                    "batch_graphs": 32,
                    "learning_rate": 1e-4,
                    "weight_decay": 1e-4,
                    "early_stop_loss": 0.2,
                    "activation_name": "sine",
                    "activation_frequency": 5.0,
                    "adapter": "root" if baseline else "general",
                    "backend": "dense" if baseline else "fourier",
                    "normalization": "layernorm",
                    "execution": "streaming",
                }
                cells.append(
                    {
                        "pair_index": row["index"],
                        "backbone": model,
                        "seed": seed,
                        "depth": config["depth"],
                        "config": config,
                    }
                )
    return {
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "schedule_content_sha256": schedule["content_sha256"],
        "pair_indices": list(indices),
        "backbones": list(backbones),
        "seeds": list(seeds),
        "max_depth": 0 if baseline else 3,
        "experiment": experiment,
        "excluded_pairs": excluded,
        "cells": cells,
    }


def measurement(cell, *, status="completed", separated=True, reliable=True):
    return {
        "pair_index": cell["pair_index"],
        "config": deepcopy(cell["config"]),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "status": status,
        "raw_rpc": {
            "passed": separated and reliable,
            "separated": separated,
            "reliable": reliable,
        },
        "ridge_diagnostic": {"status": "completed", "passed": True},
    }


def test_actual_portable_schedule_has_exact_400_profile_and_six_round_five_roots():
    schedule = load_minimum_schedule()
    assert schedule["content_sha256"] == PINNED_SCHEDULE_CONTENT_SHA256
    assert schedule["ledger_content_sha256"] == PINNED_LEDGER_CONTENT_SHA256
    assert Counter(r["minimum_depth"] for r in schedule["pairs"]) == {
        0: 270,
        1: 89,
        2: 1,
        3: 39,
        6: 1,
    }
    rows = schedule["pairs"]
    assert all(rows[index]["minimum_depth"] == 1 for index in [*range(110, 160), *range(360, 380)])
    assert rows[380]["minimum_depth"] == 2
    assert rows[354]["minimum_depth"] == 6
    assert rows[354]["round_upper_bound"] is None
    assert rows[354]["round_semantics"] == "not_certified_for_finite_layers"
    assert [r["index"] for r in rows if r["round_upper_bound"] == 5] == [
        263,
        275,
        280,
        282,
        290,
        298,
    ]
    assert all(rows[index]["minimum_depth"] == 0 for index in (263, 275, 280, 282, 290, 298))
    depth_three = [r for r in rows if r["minimum_depth"] == 3]
    assert {r["round_upper_bound"] for r in depth_three} == {4}
    assert {r["round_semantics"] for r in depth_three} == {"exact_separating_round_upper_bound"}
    assert Counter(r["round_upper_bound"] for r in rows if r["index"] != 354) == {
        1: 226,
        2: 73,
        3: 8,
        4: 86,
        5: 6,
    }


def test_schedule_load_needs_no_dataset_or_historical_results(tmp_path, monkeypatch):
    path = tmp_path / "portable.json"
    path.write_bytes(DEFAULT_SCHEDULE.read_bytes())
    original = Path.read_text

    def read_only_schedule(self, *args, **kwargs):
        assert self == path, "runtime opened an unportable historical dependency"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_only_schedule)
    assert len(load_minimum_schedule(path)["pairs"]) == 400


@pytest.mark.parametrize("change", ["content", "dataset", "index", "round", "evidence", "pin"])
def test_schedule_tampering_is_rejected(tmp_path, change):
    value = load_minimum_schedule()
    if change == "content":
        value["scope"] = "modified without a digest update"
    elif change == "dataset":
        value["dataset_sha256"] = "0" * 64
    elif change == "index":
        value["pairs"][0]["index"] = 1
    elif change == "round":
        value["pairs"][354]["round_upper_bound"] = 3
    elif change == "evidence":
        value["pairs"][0]["source_evidence_hashes"]["upper"] = "bad"
    else:
        value["pairs"][263]["round_upper_bound"] = 4
    if change != "content":
        value["content_sha256"] = content_sha256(value)
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_minimum_schedule(path)


def test_assignments_full_400_and_cap_exclusions_are_once_per_pair():
    schedule = load_minimum_schedule()
    eligible, excluded = assignments(schedule, range(400), 3)
    assert len(eligible) == 399
    assert len(excluded) == 1
    assert excluded[0]["index"] == 354
    assert excluded[0]["reason"] == "minimum_depth_exceeds_cap"
    assert excluded[0]["minimum_depth"] == 6
    assert len(assignments(schedule, range(400), 1)[0]) == 359
    assert len(assignments(schedule, range(400), 2)[0]) == 360
    assert len(assignments(schedule, range(400), 6)[0]) == 400
    eligible[0]["minimum_depth"] = 99
    assert schedule["pairs"][0]["minimum_depth"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        assignments(schedule, [0, 0], 3)
    with pytest.raises(ValueError, match="integers"):
        assignments(schedule, [True], 3)


def test_summary_counts_only_assigned_depth_without_missing_other_depths():
    plan = make_plan()
    report = summarize_assigned(plan, [measurement(cell) for cell in plan["cells"]])
    assert report["total"]["required_cells"] == 5
    assert report["total"]["completed_cells"] == report["total"]["raw_passed_count"] == 5
    assert report["total"]["missing_cells"] == 0
    assert report["total"]["all_assigned_cells_completed"]
    assert report["requested_pair_count"] == 6
    assert report["assigned_pair_count"] == 5
    assert len(report["excluded_pairs"]) == 1
    assert {r["depth"]: r["required_cells"] for r in report["by_depth"]} == {
        0: 2,
        1: 1,
        2: 1,
        3: 1,
    }
    families = {r["subcategory"]: r["raw_passed_count"] for r in report["by_family"]}
    assert families["CFI_1WL"] == 1 and families["CFI_3WL"] == 1
    assert report["content_sha256"] == content_sha256(report)
    assert "not a fixed-depth or cumulative" in render_assigned_markdown(report)


def test_all_400_multimodel_multiseed_missing_cells_get_no_oracle_credit():
    plan = make_plan(range(400), ("ppgnpp", "g2n2", "jointilg3"), (100, 200))
    report = summarize_assigned(plan, [])
    assert report["total"]["required_cells"] == report["total"]["missing_cells"] == 399 * 6
    assert report["total"]["raw_passed_count"] == 0
    assert len(report["excluded_pairs"]) == 1
    assert len(report["by_model_seed"]) == 6
    assert all(row["required_cells"] == 399 for row in report["by_model_seed"])
    assert all(row["required_cells"] == 798 for row in report["by_model"])
    assert report["total"]["score_status"] == "incomplete_observations_only"


def test_failures_unreliable_missing_and_ridge_successes_are_not_raw_successes():
    plan = make_plan()
    cells = plan["cells"]
    records = [
        measurement(cells[0], status="failed"),
        measurement(cells[1], status="resource_limited"),
        measurement(cells[2], reliable=False),
        measurement(cells[3], separated=False),
    ]
    totals = summarize_assigned(plan, records)["total"]
    assert totals["raw_passed_count"] == 0
    assert totals["completed_cells"] == 2
    assert totals["missing_cells"] == 1
    assert totals["failed_cells"] == totals["resource_limited_cells"] == 1
    assert totals["raw_reliability_failed_cells"] == 1
    assert not totals["all_assigned_cells_completed"]


@pytest.mark.parametrize("experiment", ["assigned-depth", "baseline"])
def test_duplicate_and_wrong_depth_records_rejected(experiment):
    plan = make_plan(experiment=experiment)
    record = measurement(plan["cells"][0])
    with pytest.raises(ValueError, match="duplicate measured"):
        summarize_assigned(plan, [record, deepcopy(record)])
    record["config"]["depth"] += 1
    with pytest.raises(ValueError, match="wrong assigned depth"):
        summarize_assigned(plan, [record])


def test_wrong_configuration_and_excluded_pair_record_rejected():
    plan = make_plan()
    record = measurement(plan["cells"][0])
    record["config"]["layers"] = 4
    with pytest.raises(ValueError, match="configuration mismatch"):
        summarize_assigned(plan, [record])
    record = measurement(plan["cells"][0])
    record["pair_index"] = 354
    record["config"]["depth"] = 6
    with pytest.raises(ValueError, match="not an assigned cell"):
        summarize_assigned(plan, [record])


@pytest.mark.parametrize("change", ["duplicate", "missing", "depth", "excluded", "binding"])
def test_invalid_plans_rejected(change):
    plan = make_plan()
    if change == "duplicate":
        plan["cells"].append(deepcopy(plan["cells"][0]))
    elif change == "missing":
        plan["cells"].pop()
    elif change == "depth":
        plan["cells"][0]["depth"] = plan["cells"][0]["config"]["depth"] = 1
    elif change == "excluded":
        plan["excluded_pairs"] *= 2
    else:
        plan["schedule_content_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        summarize_assigned(plan, [])


@pytest.mark.parametrize("change", ["dataset", "decision", "content", "source"])
@pytest.mark.parametrize("experiment", ["assigned-depth", "baseline"])
def test_inconsistent_or_unbound_records_rejected(change, experiment):
    plan = make_plan(experiment=experiment)
    record = measurement(plan["cells"][0])
    if change == "dataset":
        record["dataset_sha256"] = "0" * 64
    elif change == "decision":
        record["raw_rpc"]["passed"] = False
    elif change == "content":
        record["content_sha256"] = "0" * 64
    else:
        files = {"historical.py": "a" * 64}
        plan["source_manifest"] = {"files": files, "sha256": canonical_sha256(files)}
        files = {"historical.py": "b" * 64}
        record["source_manifest"] = {"files": files, "sha256": canonical_sha256(files)}
    with pytest.raises(ValueError):
        summarize_assigned(plan, [record])


def test_only_excluded_pair_produces_no_assigned_cells():
    report = summarize_assigned(make_plan((354,)), [])
    assert report["total"]["required_cells"] == report["total"]["raw_passed_count"] == 0
    assert report["total"]["score_status"] == "no_assigned_cells"
    assert len(report["excluded_pairs"]) == 1


def test_markdown_has_three_model_rows_disjoint_depths_and_complete_seed_statistics():
    plan = make_plan(range(400), ("ppgnpp", "g2n2", "jointilg3"), (100, 200))
    records = [
        measurement(
            cell,
            separated=cell["seed"] == 100 or cell["depth"] == 0,
        )
        for cell in plan["cells"]
    ]
    report = summarize_assigned(plan, records)
    before = deepcopy(report)
    rendered = render_assigned_markdown(report)
    assert report == before  # Rendering does not replace detailed JSON observations.
    lines = rendered.splitlines()
    for label in ("PPGN++", "G²N²", "Joint ILG³-3-GNN"):
        row = next(line for line in lines if line.startswith(f"| {label} |"))
        assert "270.00 ± 0.00" in row
        assert "44.50 ± 62.93" in row
        assert "0.50 ± 0.71" in row
        assert "19.50 ± 27.58" in row
        assert "334.50 ± 91.22" in row
    assert "Assigned r=3 (n=39)" in rendered
    assert "Assigned-depth total /400" in rendered
    assert "| Seed |" not in rendered
    assert "sample SD" in rendered
    assert "excluded: 1" in rendered
    assert "not measured failures" in rendered
    assert "| Regular | 95.00 ± 63.64 |" in rendered
    assert sum(line.startswith("| Regular |") for line in lines) == 1
    assert all(f"| {family} |" in rendered for family in ("Basic", "Regular", "Extension", "CFI"))
    assert "| 4-Vertex_Condition |" not in rendered


def test_markdown_incomplete_cohort_has_no_partial_seed_mean():
    plan = make_plan((0, 110), seeds=(100, 200))
    records = [
        measurement(cell)
        for cell in plan["cells"]
        if not (cell["pair_index"] == 110 and cell["seed"] == 200)
    ]
    rendered = render_assigned_markdown(summarize_assigned(plan, records))
    row = next(line for line in rendered.splitlines() if line.startswith("| PPGN++ |"))
    assert "1.00 ± 0.00" in row  # The root cohort is fully measured.
    assert "pending: 1 passes; 1/2 complete" in row
    assert "pending: 3 passes; 3/4 complete" in row
    assert "0.50 ±" not in rendered
    assert "1.50 ±" not in rendered
    assert "This subset does not establish a /400 score." in rendered


def test_markdown_depth_three_subset_uses_dashes_and_explicit_subset_total():
    plan = make_plan((333,), seeds=(100, 200))
    rendered = render_assigned_markdown(
        summarize_assigned(plan, [measurement(cell) for cell in plan["cells"]])
    )
    row = next(line for line in rendered.splitlines() if line.startswith("| PPGN++ |"))
    assert "| — | — | — | 1.00 ± 0.00 | subset only: 1.00 ± 0.00 |" in row
    assert "Assigned r=0 (n=0)" in rendered
    assert "| Basic | — |" in rendered
    assert "| Regular | — |" in rendered
    assert "| Extension | — |" in rendered
    assert "| CFI | 1.00 ± 0.00 |" in rendered


def test_markdown_failed_seed_keeps_cohort_pending_and_single_seed_has_no_sd():
    plan = make_plan((333,), seeds=(100, 200))
    records = [measurement(plan["cells"][0]), measurement(plan["cells"][1], status="failed")]
    rendered = render_assigned_markdown(summarize_assigned(plan, records))
    assert "pending: 1 passes; 1/2 complete" in rendered
    assert "0.50 ±" not in rendered
    plan = make_plan((333,))
    rendered = render_assigned_markdown(summarize_assigned(plan, [measurement(plan["cells"][0])]))
    assert "| 1 (one seed) | subset only: 1 (one seed) |" in rendered


def test_report_discloses_uniform_neural_profile_and_full_protocol():
    plan = make_plan((333,), seeds=tuple(range(100, 1001, 100)))
    summary = summarize_assigned(plan, [])
    protocol = summary["protocol_settings"]
    assert protocol["canonical_schedule"] and protocol["canonical_rpc_shape"]
    assert protocol["canonical_seed_set"]
    text = render_assigned_markdown(summary)
    assert "Noncanonical" not in text
    assert "width 16; 5 layers; model/state float64, loss float64" in text
    assert "activation sine (frequency 5.0); layernorm; general adapter; streaming" in text
    assert "32 relabelings per main/reliability side" in text
    assert "at most 20 epochs; batch 32 graphs" in text
    assert "This subset does not establish a /400 score." in text


@pytest.mark.parametrize("field,value", [("epochs", 1), ("relabelings", 2), ("batch_graphs", 2)])
def test_full_pair_smoke_schedule_is_prominently_noncanonical(field, value):
    plan = make_plan(range(400))
    for cell in plan["cells"]:
        cell["config"][field] = value
    summary = summarize_assigned(plan, [])
    protocol = summary["protocol_settings"]
    assert not protocol["canonical_schedule"]
    assert protocol["canonical_rpc_shape"] == (field != "relabelings")
    assert protocol["configuration_values"][field] == [value]
    text = render_assigned_markdown(summary)
    assert text.index("**Noncanonical training/RPC configuration.**") < text.index("| Model |")
    assert "not standard-schedule BREC results" in text
    assert "standard ten seeds" in text


def test_mixed_or_missing_configuration_is_disclosed_without_invented_defaults():
    plan = make_plan((0, 333))
    plan["cells"][1]["config"]["hidden_dim"] = 32
    del plan["cells"][1]["config"]["epochs"]
    summary = summarize_assigned(plan, [])
    protocol = summary["protocol_settings"]
    assert protocol["configuration_values"]["hidden_dim"] == [16, 32]
    assert protocol["configuration_values"]["epochs"] == [20, None]
    assert not protocol["canonical_schedule"]
    text = render_assigned_markdown(summary)
    assert "width 16/32" in text
    assert "20/unspecified epochs" in text


def test_baseline_full_400_all_models_has_only_root_cells_and_no_oracle_credit():
    plan = make_plan(range(400), ("ppgnpp", "g2n2", "jointilg3"), (100, 200), experiment="baseline")
    summary = summarize_assigned(plan, [])
    assert summary["experiment"] == "baseline"
    assert summary["mode"] == "root_baseline"
    assert summary["assigned_pair_count"] == summary["requested_pair_count"] == 400
    assert summary["excluded_pairs"] == []
    assert summary["total"]["required_cells"] == summary["total"]["missing_cells"] == 2400
    assert summary["total"]["raw_passed_count"] == 0
    assert all(row["depth"] == 0 and row["required_cells"] == 400 for row in summary["by_depth"])
    assert "neither excludes pairs nor supplies learned outcomes" in summary["reporting_note"]
    rendered = render_assigned_markdown(summary)
    assert "| Model | r=0 baseline /400 |" in rendered
    assert "Assigned r=" not in rendered
    assert "assigned depth" not in rendered
    assert "pending: 0 passes; 0/800 complete" in rendered


def test_baseline_report_complete_seed_scores_and_categories_include_pair354():
    plan = make_plan(range(400), seeds=(100, 200), experiment="baseline")
    records = [
        measurement(cell, separated=cell["pair_index"] != 354 or cell["seed"] == 100)
        for cell in plan["cells"]
    ]
    summary = summarize_assigned(plan, records)
    rendered = render_assigned_markdown(summary)
    assert summary["total"]["raw_passed_count"] == 799
    assert "| PPGN++ | 399.50 ± 0.71 |" in rendered
    assert "| CFI | 99.50 ± 0.71 |" in rendered
    assert "excluded: 0" in rendered
    assert "By BREC paper section, all at r=0:" in rendered


def test_baseline_missing_failed_unreliable_measurements_do_not_receive_credit():
    plan = make_plan((0, 110, 333, 354, 380), experiment="baseline")
    records = [
        measurement(plan["cells"][0]),
        measurement(plan["cells"][1], status="failed"),
        measurement(plan["cells"][2], reliable=False),
        measurement(plan["cells"][3], status="resource_limited"),
    ]
    summary = summarize_assigned(plan, records)
    totals = summary["total"]
    assert totals["raw_passed_count"] == 1
    assert totals["completed_cells"] == 2
    assert (
        totals["missing_cells"] == totals["failed_cells"] == totals["resource_limited_cells"] == 1
    )
    assert totals["score_status"] == "incomplete_observations_only"
    rendered = render_assigned_markdown(summary)
    assert "subset only: pending: 1 passes; 2/5 complete" in rendered
    assert "This subset does not establish a /400 score." in rendered


def test_baseline_ignores_minimum_depth_and_oracle_layer_bound_for_eligibility():
    plan = make_plan((263, 354), experiment="baseline")
    for cell in plan["cells"]:
        cell["config"]["layers"] = 1
    summary = summarize_assigned(plan, [])
    assert summary["assigned_pair_count"] == 2
    assert summary["excluded_pairs"] == []
    assert summary["by_depth"][0]["depth"] == 0
    assert summary["total"]["raw_passed_count"] == 0


@pytest.mark.parametrize("change", ["depth", "adapter", "backend", "missing", "excluded", "mode"])
def test_invalid_baseline_plan_rejected(change):
    plan = make_plan(experiment="baseline")
    if change == "depth":
        plan["cells"][1]["config"]["depth"] = plan["cells"][1]["depth"] = 1
    elif change == "adapter":
        plan["cells"][0]["config"]["adapter"] = "general"
    elif change == "backend":
        plan["cells"][0]["config"]["backend"] = "fourier"
    elif change == "missing":
        plan["cells"].pop()
    elif change == "excluded":
        plan["excluded_pairs"] = [{"index": 354, "minimum_depth": 6}]
    else:
        plan["experiment"] = "unknown"
    with pytest.raises(ValueError):
        summarize_assigned(plan, [])


def test_baseline_and_assigned_observations_cannot_be_mixed_even_at_r0():
    baseline = make_plan((0,), experiment="baseline")
    assigned = make_plan((0,))
    with pytest.raises(ValueError, match="configuration mismatch"):
        summarize_assigned(baseline, [measurement(assigned["cells"][0])])
    with pytest.raises(ValueError, match="configuration mismatch"):
        summarize_assigned(assigned, [measurement(baseline["cells"][0])])
    record = measurement(baseline["cells"][0])
    record["experiment"] = "assigned-depth"
    with pytest.raises(ValueError, match="experiment mismatch"):
        summarize_assigned(baseline, [record])
    assigned["cells"][0]["config"]["adapter"] = "root"
    with pytest.raises(ValueError, match="cannot be mixed"):
        summarize_assigned(assigned, [])


def test_missing_experiment_field_preserves_original_assigned_depth_behavior():
    plan = make_plan()
    del plan["experiment"]
    summary = summarize_assigned(plan, [])
    assert summary["mode"] == "oracle_assigned_minimum_depth"
    assert summary["assigned_pair_count"] == 5
    assert summary["excluded_pairs"][0]["index"] == 354
