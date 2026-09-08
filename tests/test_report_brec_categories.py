"""Synthetic receipts test reporting policy, not benchmark performance."""

import json

import pytest

from experiments._provenance import atomic_write_json, canonical_sha256
from experiments.brec.common import BREC_ARTIFACT_SHA256
from experiments.neural.report_brec_categories import (
    PAPER_CATEGORIES,
    SUBCATEGORIES,
    main,
    paper_category_for_index,
    render_appendix_latex,
    render_compact_main_latex,
    render_main_latex,
    summarize_categories,
)
from experiments.neural.summarize_brec import CELL_SCHEMA

CONFIG = {"backbone": "ppgnpp", "adapter": "general", "layers": 4, "hidden_dim": 32}


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "cells"
    directory.mkdir()
    ledger = tmp_path / "ledger.json"
    atomic_write_json(
        ledger,
        {
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "pairs": [
                {"index": index, "status": "exact_minimum", "minimum_depth": index % 7}
                for index in range(400)
            ],
        },
    )
    return directory, ledger


def cell(
    inputs,
    pair,
    *,
    depth=0,
    seed=100,
    status="completed",
    passed=True,
    reliable=True,
    canonical=True,
    source="a",
    backbone="ppgnpp",
):
    directory, _ = inputs
    files = {"experiments/neural/train_brec.py": source * 64}
    path = directory / f"{backbone}-{source}-{pair}-{depth}-{seed}.json"
    atomic_write_json(
        path,
        {
            "schema": CELL_SCHEMA,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "config": {**CONFIG, "backbone": backbone, "seed": seed, "depth": depth},
            "pair_index": pair,
            "status": status,
            "limits": {"hard_device_bytes": 80_000_000_000},
            "source_manifest": {"files": files, "sha256": canonical_sha256(files)},
            "torch_version": "synthetic-test",
            "cuda_runtime_version": None,
            "canonical_schedule": canonical,
            "canonical_rpc_shape": canonical,
            "raw_rpc": {"passed": passed and reliable, "separated": passed, "reliable": reliable},
            "ridge_diagnostic": {"status": "completed", "passed": True},
        },
    )
    return path


def report(inputs, **kwargs):
    directory, ledger = inputs
    return summarize_categories(directory, ledger_path=ledger, seeds=[100], depths=[0, 1], **kwargs)


def row(value, category="Basic", depth=0, *, partition="paper_categories"):
    return next(
        item
        for item in value["groups"][0][partition]["rows"]
        if item["category"] == category and item["depth"] == depth
    )


def stats(value, category="Basic", depth=0):
    return next(
        item
        for item in value["groups"][0]["paper_categories"]["seed_statistics"]
        if item["category"] == category and item["depth"] == depth
    )


def test_four_paper_groups_and_twelve_subgroups_partition_all_main_pairs():
    assert {name: len(pairs) for name, pairs in PAPER_CATEGORIES.items()} == {
        "Basic": 60,
        "Regular": 140,
        "Extension": 100,
        "CFI": 100,
    }
    assert len(SUBCATEGORIES) == 12
    assert {name: (pairs[0], pairs[-1] + 1) for name, pairs in SUBCATEGORIES.items()} == {
        "Basic": (0, 60),
        "Simple_Regular": (60, 110),
        "Strongly_Regular": (110, 160),
        "Extension_S3": (160, 220),
        "Extension_N1": (220, 240),
        "Extension_S4": (240, 250),
        "Extension_Virtual": (250, 260),
        "CFI_1WL": (260, 320),
        "CFI_3WL": (320, 340),
        "CFI_4WL": (340, 360),
        "4-Vertex_Condition": (360, 380),
        "Distance_Regular": (380, 400),
    }
    for partition in (PAPER_CATEGORIES, SUBCATEGORIES):
        assert sorted(pair for pairs in partition.values() for pair in pairs) == list(range(400))
    for index, name in [
        (0, "Basic"),
        (59, "Basic"),
        (60, "Regular"),
        (159, "Regular"),
        (160, "Extension"),
        (259, "Extension"),
        (260, "CFI"),
        (359, "CFI"),
        (360, "Regular"),
        (379, "Regular"),
        (380, "Regular"),
        (399, "Regular"),
    ]:
        assert paper_category_for_index(index) == name
    for name, pairs in SUBCATEGORIES.items():
        assert [n for n, ps in SUBCATEGORIES.items() if pairs[0] in ps] == [name]
        assert [n for n, ps in SUBCATEGORIES.items() if pairs[-1] in ps] == [name]
    for invalid in (-1, 400, True, 1.0):
        with pytest.raises(ValueError):
            paper_category_for_index(invalid)


def test_missing_resource_failed_running_and_measured_nonpass_are_distinct(inputs):
    cell(inputs, 0)
    cell(inputs, 1, passed=False)
    for pair, status in [(2, "resource_limited"), (3, "failed"), (4, "running")]:
        cell(inputs, pair, status=status)
    value = report(inputs, pair_indices=range(6))
    basic = row(value)
    assert basic["status_counts"] == {
        "completed": 2,
        "missing": 1,
        "running": 1,
        "resource_limited": 1,
        "failed": 1,
        "not_scheduled": 54,
    }
    assert basic["observed_raw_passed_count"] == basic["observed_raw_not_passed_count"] == 1
    assert basic["raw_score_count"] is None
    assert stats(value)["raw_mean_count"] is None
    assert stats(value, "Total")["raw_mean_count"] is None
    assert r"\textemdash" in render_main_latex(value)


def test_paired_gains_and_losses_use_only_same_seed_jointly_completed_pairs(inputs):
    for pair, old, new in [(0, False, True), (1, True, False), (2, True, True), (3, False, False)]:
        cell(inputs, pair, passed=old)
        cell(inputs, pair, depth=1, passed=new)
    cell(inputs, 4, depth=1)  # Missing baseline is not a gain.
    cell(inputs, 5, status="resource_limited")
    cell(inputs, 5, depth=1)
    value = report(inputs)
    paired = row(value, depth=1)["paired_previous_depth"]
    assert paired["paired_completed_count"] == 4
    assert paired["observed_gained_pairs"] == [0]
    assert paired["observed_lost_pairs"] == [1]
    assert paired["observed_retained_count"] == paired["observed_neither_count"] == 1
    assert paired["observed_net_gain"] == 0
    assert paired["gained_score_count"] is None
    assert paired["unpaired_count"] == 56


def test_complete_category_can_score_without_claiming_complete_400(inputs):
    for pair in range(60):
        cell(inputs, pair, passed=pair != 0)
        cell(inputs, pair, depth=1, passed=pair != 1)
    value = report(inputs)
    assert row(value)["raw_score_count"] == 59
    assert stats(value)["raw_mean_count"] == 59
    paired = row(value, depth=1)["paired_previous_depth"]
    assert paired["gained_score_count"] == paired["lost_score_count"] == 1
    assert stats(value, depth=1)["paired_gained_mean_count"] == 1
    assert stats(value, "Total")["raw_mean_count"] is None
    assert not row(value, "Total")["complete"]
    compact = render_compact_main_latex(value)
    assert "PPGN++ & 0 & 59 & " + " & ".join([r"\textemdash"] * 4) in compact


@pytest.mark.parametrize("problem", ["reliability", "protocol"])
def test_complete_but_unreliable_or_noncanonical_category_is_diagnostic_only(inputs, problem):
    for pair in range(60):
        cell(
            inputs,
            pair,
            reliable=problem != "reliability" or pair != 0,
            canonical=problem != "protocol" or pair != 0,
        )
    value = report(inputs)
    assert row(value)["complete"]
    assert row(value)["score_status"] == (
        "reliability_failed" if problem == "reliability" else "noncanonical_protocol"
    )
    assert row(value)["raw_score_count"] is None
    assert stats(value)["raw_mean_count"] is None
    assert "PPGN++ & 0 & " + " & ".join([r"\textemdash"] * 5) in render_compact_main_latex(value)


def test_full_score_and_seed_statistics_require_every_pair_of_every_seed(inputs):
    directory, ledger = inputs
    for pair in range(400):
        cell(inputs, pair, passed=pair < 300)
    for pair in range(399):
        cell(inputs, pair, seed=200, passed=pair < 200)
    value = summarize_categories(directory, ledger_path=ledger, seeds=[100, 200], depths=[0])
    total = stats(value, "Total")
    assert total["completed_seeds"] == total["eligible_seeds"] == 1
    assert total["raw_mean_count"] is None
    compact = render_compact_main_latex(value)
    learned = next(line for line in compact.splitlines() if line.startswith("PPGN++ & 0 & "))
    assert learned.endswith(r" & \textemdash \\")
    cell(inputs, 399, seed=200, passed=False)
    value = summarize_categories(directory, ledger_path=ledger, seeds=[100, 200], depths=[0])
    total = stats(value, "Total")
    assert total["raw_mean_count"] == 250
    assert total["raw_sample_std_count"] == pytest.approx(50 * 2**0.5)
    assert r"$250\,\pm\,70.71$" in render_compact_main_latex(value)


def test_unscheduled_previous_depth_does_not_jump_back_to_last_requested_depth(inputs):
    directory, ledger = inputs
    for pair in range(60):
        cell(inputs, pair, passed=False)
        cell(inputs, pair, depth=3)
    value = summarize_categories(directory, ledger_path=ledger, seeds=[100], depths=[0, 3])
    paired = row(value, depth=3)["paired_previous_depth"]
    assert paired["previous_depth"] == 2
    assert paired["paired_completed_count"] == 0
    assert paired["previous_status_counts"]["not_scheduled"] == 60
    assert stats(value, depth=3)["raw_mean_count"] == 60
    assert stats(value, depth=3)["paired_gained_mean_count"] is None


def test_protocol_sources_and_backbones_are_not_pooled(inputs):
    cell(inputs, 0)
    cell(inputs, 0, depth=1, source="b")
    cell(inputs, 0, depth=1, backbone="g2n2")
    value = report(inputs)
    assert len(value["groups"]) == 3
    for group in value["groups"]:
        assert all(
            item["paired_previous_depth"]["paired_completed_count"] == 0
            for item in group["paper_categories"]["rows"]
            if item["depth"] == 1
        )


def test_exact_available_and_newly_accessible_bounds_remain_distinct(inputs):
    _, ledger = inputs
    atomic_write_json(
        ledger,
        {
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "pairs": [
                {"index": 0, "status": "exact_minimum", "minimum_depth": 0},
                {"index": 1, "status": "exact_minimum", "minimum_depth": 1},
                {"index": 2, "status": "interval", "lower_bound": 1, "upper_bound": 3},
                {"index": 3, "status": "lower_bound", "lower_bound": 4},
            ],
        },
    )
    value = report(inputs)
    exact = next(
        item
        for item in value["exact_profile"]["paper_categories"]
        if item["category"] == "Basic" and item["depth"] == 3
    )
    assert exact["certified_available_count"] == 3
    assert exact["certified_unavailable_count"] == 1
    assert exact["unknown_count"] == 56
    assert exact["exact_newly_accessible_count"] == 0
    assert not exact["newly_accessible_count_complete"]
    assert not exact["classification_complete"]
    assert value["groups"] == []  # Exact evidence never manufactures a learned group.
    assert r"\geq" in render_appendix_latex(value)


def test_inconsistent_exact_ledger_bounds_are_rejected(inputs):
    _, ledger = inputs
    record = json.loads(ledger.read_text())
    record["pairs"][0]["upper_bound"] = 1
    atomic_write_json(ledger, record)
    with pytest.raises(ValueError, match="inconsistent exact minimum"):
        report(inputs)


@pytest.mark.parametrize("problem", ["duplicate_ledger_pair", "unknown_cell_status"])
def test_existing_receipt_identity_and_status_checks_are_preserved(inputs, problem):
    if problem == "duplicate_ledger_pair":
        path = inputs[1]
        record = json.loads(path.read_text())
        record["pairs"].append(record["pairs"][0])
    else:
        path = cell(inputs, 0)
        record = json.loads(path.read_text())
        record["status"] = "imaginary"
    atomic_write_json(path, record)
    with pytest.raises(ValueError, match="duplicate ledger pair|unknown cell status"):
        report(inputs)


def test_main_layout_has_exact_depth_six_but_only_pending_learned_cells(inputs):
    cell(inputs, 0)
    rendered = render_main_latex(report(inputs))
    assert r"\multicolumn{4}{c}{Regular}" in rendered
    assert r"\multicolumn{3}{c}{CFI}" in rendered
    assert "6 & " in rendered
    learned = rendered.split(r"\multicolumn{12}{l}{PPGN++}")[1]
    measured_rows = [line for line in learned.splitlines() if line.startswith(("0 &", "1 &"))]
    assert len(measured_rows) == 2
    assert all(line.count(r"\textemdash") == 11 for line in measured_rows)


def test_compact_main_has_four_depth_rows_per_model_and_no_exact_or_section_rows(inputs):
    directory, ledger = inputs
    for backbone in ("ppgnpp", "g2n2", "cospppgnpp", "jointilg3"):
        cell(inputs, 0, backbone=backbone)
    value = summarize_categories(directory, ledger_path=ledger)
    compact = render_compact_main_latex(value)
    data_rows = [
        line for line in compact.splitlines()
        if " & " in line and not line.startswith(("Model &", " & &"))
    ]
    assert len(data_rows) == 16
    assert all(line.count(" & ") == 6 for line in data_rows)
    assert all(line.count(r"\textemdash") == 5 for line in data_rows)
    assert sum(line.startswith(" & ") for line in data_rows) == 12
    for label in ("PPGN++", r"G$^2$N$^2$", "CoSp-PPGN++", r"ILG$^r$-$3$-GNN"):
        assert sum(line.startswith(label + " & 0 & ") for line in data_rows) == 1
    assert "multicolumn" not in compact and "Gained/Lost" not in compact
    assert not any(line.split(" & ")[1] == "6" for line in data_rows)
    for group in value["groups"]:
        assert group["group_id"] in compact
        assert group["source_manifest"]["sha256"] in compact
        assert json.dumps(group["config"], sort_keys=True) in compact
    assert '"hard_device_bytes": 80000000000' in compact
    assert '"torch_version": "synthetic-test"' in compact


@pytest.mark.parametrize("compact", [False, True])
def test_cli_outputs_reingest_safely_and_cannot_overwrite_inputs(inputs, tmp_path, compact):
    directory, ledger = inputs
    receipt = cell(inputs, 0)
    output = directory / "categories.json"
    args = [
        str(directory),
        "--ledger",
        str(ledger),
        "--output",
        str(output),
        "--seeds",
        "100",
        "--depths",
        "0",
        "1",
    ]
    if compact:
        args.append("--compact-main")
    assert main(args) == 0
    assert main(args) == 0
    value = json.loads(output.read_text())
    assert len(value["input_receipts"]) == 1
    assert output.with_suffix(".tex").exists()
    appendix = output.with_name("categories_appendix.tex").read_text()
    assert "$r=6$" in appendix and "Strongly\\_Regular" in appendix
    assert "Ridge" not in output.with_suffix(".tex").read_text()
    assert ("Model & $r$" in output.with_suffix(".tex").read_text()) == compact
    args[args.index("--output") + 1] = str(receipt)
    with pytest.raises(ValueError, match="overwrite"):
        main(args)
