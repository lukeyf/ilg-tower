"""Reporting tests use synthetic receipts, never invented benchmark measurements."""

import json
from copy import deepcopy

import pytest

from experiments._provenance import atomic_write_json, canonical_sha256
from experiments.brec.common import BREC_ARTIFACT_SHA256
from experiments.neural.summarize_brec import (
    CELL_SCHEMA,
    main,
    render_markdown,
    summarize_results,
)

CONFIG = {
    "backbone": "ppgnpp",
    "adapter": "general",
    "backend": "orbital",
    "hidden_dim": 32,
    "layers": 4,
    "normalization": "none",
    "dtype": "float32",
    "relabelings": 32,
    "output_dim": 16,
    "epochs": 20,
}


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
                {"index": 0, "status": "exact_minimum", "minimum_depth": 0},
                {"index": 1, "status": "exact_minimum", "minimum_depth": 3},
            ],
        },
    )
    return directory, ledger


def cell(
    directory,
    *,
    pair=0,
    depth=0,
    seed=100,
    status="completed",
    raw=True,
    ridge=False,
    reliable=True,
    config=None,
    filename=None,
    source="a",
):
    files = {"experiments/neural/train_brec.py": source * 64}
    record = {
        "schema": CELL_SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "config": {**CONFIG, **(config or {}), "depth": depth, "seed": seed},
        "pair_index": pair,
        "status": status,
        "limits": {"hard_device_bytes": 80_000_000_000},
        "source_manifest": {"files": files, "sha256": canonical_sha256(files)},
        "torch_version": "fixture",
        "cuda_runtime_version": None,
        "canonical_schedule": True,
        "canonical_rpc_shape": True,
        "raw_rpc": {"passed": raw and reliable, "separated": raw, "reliable": reliable},
        "ridge_diagnostic": {"status": "completed", "passed": ridge},
    }
    path = directory / (filename or f"p{pair}-r{depth}-s{seed}.json")
    atomic_write_json(path, record)
    return path


def report(inputs, **kwargs):
    directory, ledger = inputs
    return summarize_results(
        directory, ledger_path=ledger, pair_indices=[0, 1], seeds=[100], depths=[0, 3], **kwargs
    )


def test_fixed_and_cumulative_observations_keep_missing_prefix_explicit(inputs):
    directory, _ = inputs
    cell(directory, pair=0, depth=0, raw=True)
    cell(directory, pair=1, depth=3, raw=True, ridge=True)
    value = report(inputs)
    rows = value["groups"][0]["rows"]
    fixed = next(r for r in rows if r["depth"] == 3 and r["mode"] == "fixed")
    prefix = next(r for r in rows if r["depth"] == 3 and r["mode"] == "cumulative")
    assert fixed["observed_raw_passed_count"] == 1
    assert fixed["observed_raw_root_hard_gains"] == 1
    assert fixed["observed_raw_first_depth_three_passes"] == 1
    assert prefix["observed_raw_passed_count"] == 2
    assert prefix["unscheduled_required_depths"] == [1, 2]
    assert prefix["pending_cells"] == 6 and prefix["required_cells"] == 8
    assert not prefix["complete"]
    assert all(r["raw_mean_count"] is None for r in value["groups"][0]["seed_statistics"])
    assert "pending" in render_markdown(value)


def test_failed_resource_and_ridge_results_are_not_pooled_as_raw_success(inputs):
    directory, _ = inputs
    cell(directory, pair=0, depth=0, raw=False, ridge=True)
    cell(directory, pair=1, depth=0, status="resource_limited")
    cell(directory, pair=0, depth=3, status="failed")
    cell(directory, pair=1, depth=3, raw=True, reliable=False)
    rows = report(inputs)["groups"][0]["rows"]
    root = rows[0]
    assert root["observed_raw_passed_count"] == 0
    assert root["observed_ridge_passed_count"] == 1
    assert root["resource_limited_cells"] == 1 and not root["complete"]
    top = next(r for r in rows if r["depth"] == 3 and r["mode"] == "fixed")
    assert top["failed_cells"] == 1 and top["raw_reliability_failed_cells"] == 1
    assert top["observed_raw_passed_count"] == 0


def test_complete_seed_statistics_require_every_declared_seed(inputs):
    directory, ledger = inputs
    for seed in (100, 200):
        for pair in (0, 1):
            cell(directory, seed=seed, pair=pair, raw=seed == 100)
    value = summarize_results(
        directory, ledger_path=ledger, pair_indices=[0, 1], seeds=[100, 200], depths=[0]
    )
    stats = value["groups"][0]["seed_statistics"][0]
    assert stats["raw_mean_count"] == 1
    assert stats["raw_sample_std_count"] == pytest.approx(2**0.5)
    incomplete = summarize_results(
        directory, ledger_path=ledger, pair_indices=[0, 1], seeds=[100, 200, 300], depths=[0]
    )
    assert incomplete["groups"][0]["seed_statistics"][0]["raw_mean_count"] is None


@pytest.mark.parametrize("change", ["normalization", "capacity", "source", "torch"])
def test_incompatible_configuration_capacity_source_and_torch_stay_separate(inputs, change):
    directory, _ = inputs
    first = cell(directory)
    record = json.loads(first.read_text())
    if change == "normalization":
        record["config"]["normalization"] = "layernorm"
    elif change == "capacity":
        record["limits"]["hard_device_bytes"] //= 2
    elif change == "source":
        record["source_manifest"]["files"]["experiments/neural/train_brec.py"] = "b" * 64
        record["source_manifest"]["sha256"] = canonical_sha256(record["source_manifest"]["files"])
    else:
        record["torch_version"] = "another fixture"
    atomic_write_json(directory / "other.json", record)
    assert len(report(inputs)["groups"]) == 2


def test_duplicate_cells_are_rejected_even_when_filenames_differ(inputs):
    directory, _ = inputs
    first = cell(directory)
    (directory / "copied.json").write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="duplicate cell"):
        report(inputs)


@pytest.mark.parametrize("corruption", ["content", "source", "dataset", "decision"])
def test_invalid_receipts_rejected(inputs, corruption):
    directory, _ = inputs
    path = cell(directory)
    record = json.loads(path.read_text())
    if corruption == "content":
        record["pair_index"] = 1
        path.write_text(json.dumps(record))
    else:
        if corruption == "source":
            record["source_manifest"]["sha256"] = "0" * 64
        elif corruption == "dataset":
            record["dataset_sha256"] = "0" * 64
        else:
            record["raw_rpc"]["reliable"] = False
        atomic_write_json(path, record)
    with pytest.raises(ValueError):
        report(inputs)


def test_declared_source_and_configuration_are_enforced(inputs):
    directory, _ = inputs
    cell(directory)
    with pytest.raises(ValueError, match="declared source"):
        report(inputs, expected_source_sha256="0" * 64)
    altered = deepcopy(CONFIG)
    altered["layers"] = 5
    with pytest.raises(ValueError, match="declared configuration"):
        report(inputs, expected_config=altered)


def test_empty_declared_study_is_pending_with_full_brec_denominator(inputs):
    directory, ledger = inputs
    value = summarize_results(directory, ledger_path=ledger, expected_config=CONFIG)
    assert value["full_400_pair_study"]
    assert value["planned_cells_per_configuration"] == 16_000
    assert value["groups"][0]["rows"][0]["pending_cells"] == 400
    assert value["groups"][0]["rows"][0]["observed_raw_passed_count"] == 0
    assert value["groups"][0]["seed_statistics"][0]["raw_mean_count"] is None


def test_cli_outputs_are_not_reingested_and_cannot_overwrite_cells(inputs, tmp_path):
    directory, ledger = inputs
    path = cell(directory)
    output = directory / "report.json"
    args = [
        str(directory),
        "--ledger",
        str(ledger),
        "--output",
        str(output),
        "--pair-indices",
        "0",
        "1",
        "--seeds",
        "100",
        "--depths",
        "0",
    ]
    assert main(args) == 0
    assert output.with_suffix(".md").exists()
    assert main(args) == 0
    assert len(json.loads(output.read_text())["input_receipts"]) == 1
    args[args.index("--output") + 1] = str(path)
    with pytest.raises(ValueError, match="overwrite"):
        main(args)
