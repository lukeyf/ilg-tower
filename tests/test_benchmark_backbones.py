# ruff: noqa: E402 -- optional torch is checked before neural imports.

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural.benchmark_backbones import _cost_preflight_pair, benchmark_cell
from experiments.neural.train_brec import BrecTrainingConfig
from ilg_tower.graphs import GraphResourceError, IndexedGraph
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


@pytest.mark.parametrize("replay", [False, True])
def test_cost_promotes_only_the_loss_to_fp64(replay, tmp_path, monkeypatch):
    from experiments.neural import benchmark_backbones

    original = benchmark_backbones.training_loss
    observed = []

    def loss(left, right, **kwargs):
        assert left.dtype == right.dtype == torch.float32
        result = original(left, right, **kwargs)
        observed.append(result.dtype)
        return result

    monkeypatch.setattr(benchmark_backbones, "training_loss", loss)
    config = BrecTrainingConfig(
        device="cpu",
        backend="dense",
        hidden_dim=3,
        layers=1,
        loss_dtype="float64",
        pair_gradient_replay=replay,
    )
    record = benchmark_cell(*graphs(), config=config, cache_dir=tmp_path, warmup=0, repeats=1)
    assert record["status"] == "completed", record
    assert observed == [torch.float64]
    assert record["config"]["dtype"] == "float32"
    assert record["loss_compute_dtype"] == "float64"


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
def test_pair_replay_cost_uses_same_outputs_and_records_recomputation(backbone, tmp_path):
    config = BrecTrainingConfig(
        backbone=backbone,
        depth=1,
        hidden_dim=3,
        layers=1,
        device="cpu",
        dtype="float64",
        backend="dense",
    )
    results = [
        benchmark_cell(
            *graphs(),
            config=replace(config, pair_gradient_replay=replay),
            cache_dir=tmp_path,
            warmup=0,
            repeats=2,
        )
        for replay in (False, True)
    ]
    assert all(result["status"] == "completed" for result in results), results
    assert results[0]["initial_outputs"] == results[1]["initial_outputs"]
    assert (
        results[1]["preflight"]["estimated_device_bytes"]
        < results[0]["preflight"]["estimated_device_bytes"]
    )
    assert "recomputed forwards to backward time" in results[1]["measurement_note"]


def _estimate_store(*, device="cuda", cpu_bytes=10):
    limits = MatrixBackendLimits(
        preferred_device_bytes=100, hard_device_bytes=200, max_cpu_plan_bytes=100
    )
    backend = SimpleNamespace(
        limits=limits,
        cpu_plan_bytes=cpu_bytes,
        memory_estimate=lambda *args, **kwargs: {
            "checkpoint_input_estimate_bytes": 100,
            "readout_mask_estimate_bytes": 20,
            "live_layer_reserve_bytes": 200,
            "product_workspace_estimate_bytes": 100,
        },
    )
    return SimpleNamespace(
        config=BrecTrainingConfig(device=device, depth=0),
        limits=limits,
        load=lambda *args: backend,
    )


def test_measurement_override_changes_only_the_aggregate_device_gate():
    store = _estimate_store()
    with pytest.raises(GraphResourceError, match="hard device budget"):
        _cost_preflight_pair(
            store, *graphs(), 4, measure_over_estimate=False, cuda_allocator_cap_active=True
        )
    result = _cost_preflight_pair(
        store, *graphs(), 4, measure_over_estimate=True, cuda_allocator_cap_active=True
    )
    assert result["estimated_device_bytes"] == 556
    assert store.limits.hard_device_bytes == 200
    assert store.load(None, 0).limits.hard_device_bytes == 200
    with pytest.raises(GraphResourceError, match="CPU plan budget"):
        _cost_preflight_pair(
            _estimate_store(cpu_bytes=60),
            *graphs(),
            4,
            measure_over_estimate=True,
            cuda_allocator_cap_active=True,
        )


@pytest.mark.parametrize("device,cap", [("cpu", True), ("cuda", False)])
def test_measurement_override_requires_cuda_and_an_active_allocator_cap(device, cap):
    with pytest.raises(ValueError, match="active allocator cap"):
        _cost_preflight_pair(
            _estimate_store(device=device),
            *graphs(),
            4,
            measure_over_estimate=True,
            cuda_allocator_cap_active=cap,
        )


def test_cpu_cost_rejects_measurement_override(tmp_path):
    result = benchmark_cell(
        *graphs(),
        config=BrecTrainingConfig(device="cpu", backend="dense", hidden_dim=3, layers=1),
        cache_dir=tmp_path,
        measure_over_estimate=True,
    )
    assert result["status"] == "failed"
    assert result["measure_over_estimate_requested"]
    assert not result["gpu_estimate_override_applied"]
    assert result["cuda_peak_allocated_bytes"] is None


def test_cuda_oom_after_estimate_override_is_resource_limited_and_restores_cap(
    tmp_path, monkeypatch
):
    from experiments.neural import benchmark_backbones

    fractions = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 0.9)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda value, device: fractions.append(value)
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=10_000)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "mock CUDA")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 500)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 600)
    for name in ("empty_cache", "reset_peak_memory_stats", "manual_seed_all", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, **kwargs: None)

    class OOMModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, *args):
            raise torch.cuda.OutOfMemoryError("bounded allocator refusal")

    monkeypatch.setattr(benchmark_backbones, "make_model", lambda config: OOMModel())
    result = benchmark_cell(
        *graphs(),
        config=BrecTrainingConfig(device="cuda", backend="dense", hidden_dim=3, layers=1),
        limits=MatrixBackendLimits(preferred_device_bytes=500, hard_device_bytes=1_000),
        cache_dir=tmp_path,
        measure_over_estimate=True,
    )
    assert result["status"] == "resource_limited"
    assert result["gpu_estimate_override_applied"]
    assert result["preflight"]["estimated_device_bytes"] > 1_000
    assert result["cuda_allocator_cap_bytes"] == 1_000
    assert result["cuda_peak_reserved_bytes"] == 600
    assert "median_seconds" not in result
    assert fractions == [0.1, 0.9]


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
