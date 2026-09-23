"""Cost measurements resume completed cells without retaining failed attempts."""

import json
import random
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
        "--repetitions", "2", "--methods", "root3", "root4",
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
            calls.append((case["repetition"], method))
        return result(method)

    monkeypatch.setattr(benchmark, "run_cell", resumed)
    benchmark.main()
    saved = json.loads(small_run.read_text())
    assert calls == [(0, "root4"), (1, "root4"), (1, "root3")]
    assert saved["records"][0] == completed
    assert saved["status_counts"] == {"completed": 4}
    assert len(saved["records"]) == 4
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


def test_repetitions_shuffle_cases_and_rotate_methods(monkeypatch, small_run):
    grid = [dict(sweep="size", family="random_regular", n=n, d=2, delta=None)
            for n in (8, 12, 16)]
    monkeypatch.setattr(benchmark, "settings", lambda: grid)
    sys.argv[sys.argv.index("--seeds") + 1] = "2"
    calls = []

    def measured(case, method):
        if "setting_index" in case:
            calls.append((case["repetition"], case["setting_index"], case["seed"], method))
        return result(method)

    monkeypatch.setattr(benchmark, "run_cell", measured)
    benchmark.main()
    expected = []
    methods = ["root3", "root4"]
    for repetition in range(2):
        cases = [(index, seed) for index in range(3) for seed in range(2)]
        random.Random(benchmark.CASE_ORDER_SEED + repetition).shuffle(cases)
        for index, seed in cases:
            offset = (index + seed + repetition) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                expected.append((repetition, index, seed, method))
    assert calls == expected
    saved = json.loads(small_run.read_text())
    assert saved["protocol"]["version"] == 5
    assert saved["protocol"]["repetitions"] == 2
    assert saved["protocol"]["python_hash_seed"] == 0
    assert len(saved["records"]) == 24
    assert {row["repetition"] for row in saved["records"]} == {0, 1}


def test_resume_rejects_different_repetition_protocol(monkeypatch, small_run, capsys):
    monkeypatch.setattr(benchmark, "run_cell", lambda case, method: result(method))
    benchmark.main()
    sys.argv[sys.argv.index("--repetitions") + 1] = "3"
    with pytest.raises(SystemExit):
        benchmark.main()
    assert "different experimental protocol" in capsys.readouterr().err


@pytest.mark.parametrize("field,value", [
    ("graph6", "G?????"),
    ("setting", dict(sweep="size", family="random_regular", n=8, d=4, delta=None)),
    ("graph_stats", dict(edges=16)),
])
def test_resume_rejects_changed_graph_identity(monkeypatch, small_run, capsys, field, value):
    monkeypatch.setattr(benchmark, "run_cell", lambda case, method: result(method))
    benchmark.main()
    saved = json.loads(small_run.read_text())
    saved["records"][0][field] = value
    small_run.write_text(json.dumps(saved))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert "graph identity" in capsys.readouterr().err


def test_host_snapshot_allows_unavailable_counters(monkeypatch):
    import psutil

    def unavailable():
        raise NotImplementedError

    for name in ("cpu_times", "virtual_memory", "swap_memory"):
        monkeypatch.setattr(psutil, name, unavailable)
    snapshot = benchmark.host_snapshot()
    assert snapshot["cpu_times"] is None
    assert snapshot["available_memory_bytes"] is None
    assert snapshot["swap"] is None
    assert snapshot["sampled_at_monotonic_seconds"] > 0
