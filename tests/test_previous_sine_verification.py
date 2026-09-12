"""The historical-oracle bridge must not modify the neural protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.neural import run_previous_sine_verification as bridge


class FakeOracle(dict):
    def __init__(self, outcomes, *, oracle_sha256, source_files):
        super().__init__(outcomes)
        self.oracle_sha256 = oracle_sha256
        self.source_files = source_files


@pytest.fixture
def historical_fixture(tmp_path, monkeypatch):
    historical = tmp_path / "historical"
    sources = {}
    for relative in bridge.HISTORICAL_SOURCE_FILES:
        path = historical / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# authentic test source {relative}\n")
        sources[relative] = bridge.file_sha256(path)
    monkeypatch.setattr(bridge, "HISTORICAL_SOURCE_FILES", sources)
    outcomes = {index: index not in bridge.EXPECTED_NEGATIVES for index in range(400)}
    payload = {
        "oracle_sha256": bridge.EXPECTED_ORACLE_SHA256,
        "provenance": {
            "source_files_sha256": sources,
            "source_sha256": bridge.canonical_sha256(sources),
        },
        "outcomes": {str(index): flag for index, flag in outcomes.items()},
    }
    payload["content_sha256"] = bridge.content_sha256(payload)
    oracle_path = tmp_path / "oracle.json"
    oracle_path.write_text(json.dumps(payload))
    calls = []

    def validator(record, *, require_complete, repo_root):
        assert require_complete is True
        assert repo_root == historical.resolve()
        calls.append(record)
        return {int(k): v for k, v in record["outcomes"].items()}, record["oracle_sha256"]

    return SimpleNamespace(
        historical=historical,
        oracle_path=oracle_path,
        payload=payload,
        validator=validator,
        calls=calls,
        outcomes=outcomes,
    )


def test_loader_validates_original_sources_and_keeps_all_400(historical_fixture):
    f = historical_fixture
    oracle, binding = bridge.load_pinned_historical_oracle(
        f.oracle_path, f.historical, f.validator, FakeOracle
    )
    assert dict(oracle) == f.outcomes
    assert len(oracle) == 400 and sum(oracle.values()) == 359
    assert binding["freshly_recomputed_by_this_launcher"] is False
    assert binding["file_sha256"] == bridge.file_sha256(f.oracle_path)
    assert len(f.calls) == 1


def test_loader_rejects_changed_historical_source(historical_fixture):
    f = historical_fixture
    path = f.historical / next(iter(bridge.HISTORICAL_SOURCE_FILES))
    path.write_text("# modified\n")
    with pytest.raises(ValueError, match="historical oracle source mismatch"):
        bridge.load_pinned_historical_oracle(f.oracle_path, f.historical, f.validator, FakeOracle)
    assert not f.calls


@pytest.mark.parametrize("rehash", [False, True])
def test_loader_rejects_tampered_or_incomplete_outcomes(historical_fixture, rehash):
    f = historical_fixture
    payload = json.loads(f.oracle_path.read_text())
    del payload["outcomes"]["399"]
    if rehash:
        payload["content_sha256"] = bridge.content_sha256(payload)
    f.oracle_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="content digest|all 400"):
        bridge.load_pinned_historical_oracle(f.oracle_path, f.historical, f.validator, FakeOracle)


def test_loader_cannot_substitute_another_oracle_or_skip_completeness(historical_fixture):
    f = historical_fixture
    loader = bridge.bound_loader(f.oracle_path, f.historical, f.validator, FakeOracle)
    with pytest.raises(ValueError, match="one complete pinned oracle"):
        loader([f.oracle_path], require_complete=False)
    with pytest.raises(ValueError, match="one complete pinned oracle"):
        loader([f.oracle_path, f.oracle_path])
    with pytest.raises(ValueError, match="one complete pinned oracle"):
        loader([f.oracle_path.with_name("another.json")])


def test_bootstrap_declares_intervention_without_claiming_a_score(
    historical_fixture, tmp_path, monkeypatch
):
    f = historical_fixture
    old_root = tmp_path / "old"
    old_root.mkdir()
    files = {"runner.py": "a" * 64}
    source = {"files_sha256": files, "source_sha256": bridge.canonical_sha256(files)}
    monkeypatch.setattr(bridge, "EXPECTED_NEURAL_SOURCE_SHA256", source["source_sha256"])
    runner = SimpleNamespace(
        _source_payload=lambda root: source,
        EXPECTED_ORACLE_SHA256=bridge.EXPECTED_ORACLE_SHA256,
        BrecILG3Oracle=FakeOracle,
    )
    args = ["--phase", "run", "--threads", "4", "--resume"]
    receipt_path, loader = bridge.prepare_bridge(
        runner,
        f.validator,
        old_root=old_root,
        historical_root=f.historical,
        oracle_path=f.oracle_path,
        runner_args=args,
        bootstrap_dir=tmp_path / "boot",
    )
    receipt = json.loads(receipt_path.read_text())
    assert receipt["content_sha256"] == bridge.content_sha256(receipt)
    assert receipt["neural_source"] == source
    assert receipt["launcher_file_sha256"] == bridge.file_sha256(bridge.__file__)
    assert receipt["runner_arguments_unchanged"] == args
    assert receipt["status"] == "validated-bootstrap-only"
    assert receipt["intervention"]["neural_computation_changed"] is False
    assert receipt["intervention"]["oracle_used_for_selection"] is False
    assert len(loader([f.oracle_path])) == 400
    source["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="current neural source differs"):
        bridge.prepare_bridge(
            runner,
            f.validator,
            old_root=old_root,
            historical_root=f.historical,
            oracle_path=f.oracle_path,
            runner_args=args,
            bootstrap_dir=tmp_path / "boot",
        )


@pytest.mark.parametrize("phase", ["plan", "run", "summarize"])
def test_main_forwards_arguments_and_only_replaces_report_loader(phase):
    original = object()
    loader = object()
    computation = object()
    arguments = ["--phase", phase, "--threads", "4", "--shard-count", "2"]
    runner = SimpleNamespace(
        __file__=Path("old/runner.py"),
        load_brec_ilg3_oracle=original,
        run_cell=computation,
    )
    saved_argv = sys.argv

    def main():
        assert runner.load_brec_ilg3_oracle is loader
        assert runner.run_cell is computation
        assert sys.argv[1:] == arguments
        raise RuntimeError("stop test before any computation")

    runner.main = main
    with pytest.raises(RuntimeError, match="stop test"):
        bridge.invoke_unchanged_main(runner, loader, arguments)
    assert sys.argv is saved_argv
    assert runner.load_brec_ilg3_oracle is original
    assert runner.run_cell is computation
