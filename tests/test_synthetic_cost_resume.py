"""Cost measurements resume completed cells without retaining failed attempts."""

import json
import sys

import pytest

from experiments.complexity_tradeoff import benchmark_synthetic_cost as benchmark


@pytest.fixture
def small_run(monkeypatch, tmp_path):
    output = tmp_path / "cost.json"
    monkeypatch.setattr(benchmark, "settings", lambda: [
        dict(sweep="size", family="random_regular", n=8, d=2, delta=None)
    ])
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--output", str(output), "--seeds", "1",
        "--methods", "root3", "root4",
    ])
    return output


def result(method, status="completed"):
    return dict(method=method, status=status, process_elapsed_seconds=0.0)


def test_resume_retries_failure_and_preserves_completed_measurement(monkeypatch, small_run):
    def interrupted(case, method):
        if "setting_index" in case and method == "root4":
            return result(method, "error")
        return result(method)

    monkeypatch.setattr(benchmark, "run_cell", interrupted)
    with pytest.raises(RuntimeError, match="Benchmark error"):
        benchmark.main()
    completed = json.loads(small_run.read_text())["records"][0]
    calls = []

    def resumed(case, method):
        if "setting_index" in case:
            calls.append(method)
        return result(method)

    monkeypatch.setattr(benchmark, "run_cell", resumed)
    benchmark.main()
    saved = json.loads(small_run.read_text())
    assert calls == ["root4"]
    assert saved["records"][0] == completed
    assert saved["status_counts"] == {"completed": 2}
    assert len(saved["records"]) == 2
    assert not small_run.with_suffix(".jsonl").exists()


def test_resume_rejects_duplicate_completed_cells(monkeypatch, small_run, capsys):
    monkeypatch.setattr(benchmark, "run_cell", lambda case, method: result(method))
    benchmark.main()
    saved = json.loads(small_run.read_text())
    saved["records"].append(saved["records"][0].copy())
    small_run.write_text(json.dumps(saved))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert "duplicate completed cells" in capsys.readouterr().err


def test_completion_requires_every_expected_cell(monkeypatch, small_run):
    monkeypatch.setattr(benchmark, "run_cell", lambda case, method: result(
        method, "cancelled" if "setting_index" in case and method == "root4" else "completed"
    ))
    with pytest.raises(RuntimeError, match="exactly one completed result per cell"):
        benchmark.main()
    assert small_run.with_suffix(".jsonl").exists()
