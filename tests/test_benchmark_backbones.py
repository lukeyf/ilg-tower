# ruff: noqa: E402 -- optional torch is checked before neural imports.

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural.benchmark_backbones import benchmark_cell
from experiments.neural.train_brec import BrecTrainingConfig
from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


def graphs():
    return (
        IndexedGraph(4, np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)),
        IndexedGraph(4, np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)),
    )


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2"])
def test_cost_executes_real_training_and_same_initial_weights(tmp_path, backbone):
    pytest.importorskip("pynauty")
    cfg = BrecTrainingConfig(
        backbone=backbone,
        depth=1,
        hidden_dim=3,
        layers=1,
        device="cpu",
        dtype="float64",
        checkpoint_layers=True,
    )
    results = [
        benchmark_cell(
            *graphs(), config=replace(cfg, backend=backend), cache_dir=tmp_path, warmup=0, repeats=1
        )
        for backend in ("dense", "orbital")
    ]
    assert all(r["status"] == "completed" for r in results), results
    torch.testing.assert_close(
        torch.tensor(results[0]["initial_outputs"]), torch.tensor(results[1]["initial_outputs"])
    )
    for r in results:
        assert r["cuda_peak_allocated_bytes"] is None
        assert all(value >= 0 for value in r["median_seconds"].values())
        assert r["preparation_seconds"] >= 0
        assert len(r["samples"]) == 1


def test_cost_resource_failure_retains_outcome(tmp_path):
    cfg = BrecTrainingConfig(device="cpu", backend="dense", hidden_dim=3, layers=1)
    r = benchmark_cell(
        *graphs(),
        config=cfg,
        cache_dir=tmp_path,
        limits=MatrixBackendLimits(preferred_device_bytes=1, hard_device_bytes=2),
    )
    assert r["status"] == "resource_limited"
    assert "median_seconds" not in r


def test_invalid_repetition_count(tmp_path):
    with pytest.raises(ValueError):
        benchmark_cell(
            *graphs(), config=BrecTrainingConfig(device="cpu"), cache_dir=tmp_path, repeats=0
        )


def test_invalid_cuda_device_returns_failed_record(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def unavailable(*args, **kwargs):
        raise RuntimeError("invalid device ordinal")

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", unavailable)
    cfg = BrecTrainingConfig(device="cuda:99", hidden_dim=3, layers=1)
    result = benchmark_cell(*graphs(), config=cfg, cache_dir=tmp_path)
    assert result["status"] == "failed"
    assert result["cuda_peak_allocated_bytes"] is None


@pytest.mark.parametrize("fails", (False, True))
def test_generator_factory_time_is_charged_and_failures_are_recorded(tmp_path, monkeypatch, fails):
    from experiments.neural import benchmark_backbones

    clock = [0.0]
    monkeypatch.setattr(benchmark_backbones, "perf_counter", lambda: clock[0])
    calls = []

    def prepare_generators():
        calls.append("prepare")
        clock[0] += 2.5
        if fails:
            raise ValueError("unsupported generator binding")
        return ([np.arange(4)], [np.arange(4)])

    config = BrecTrainingConfig(
        device="cpu", backend="dense", hidden_dim=3, layers=1, dtype="float64"
    )
    result = benchmark_cell(
        *graphs(),
        config=config,
        cache_dir=tmp_path,
        warmup=0,
        repeats=1,
        root_generator_factory=prepare_generators,
    )
    assert calls == ["prepare"]
    assert result["generator_preparation_seconds"] == 2.5
    assert result["preparation_seconds"] == 2.5
    assert result["elapsed_seconds"] == 2.5
    assert result["status"] == ("failed" if fails else "completed")
    if fails:
        assert result["error"] == "unsupported generator binding"
        assert "samples" not in result
