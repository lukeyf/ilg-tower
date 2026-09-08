"""CPU checks for the isolated CUDA probe's precision and receipt contracts."""

# ruff: noqa: E402 -- optional torch is checked before neural imports.

import json
import weakref
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural import probe_training_choices as probe
from experiments.neural.train_brec import BrecTrainingConfig, make_model
from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.gradient_replay import PairGradientReplay
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


@pytest.mark.parametrize("precision", ["fp32", "amp-bf16"])
def test_precision_wrapper_keeps_fp32_parameters_and_outputs(precision):
    original = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    wrapped = probe.PrecisionProbe(original, precision)
    expected_dtype = "torch.float32" if precision == "fp32" else "torch.bfloat16"
    output = wrapped(torch.ones(3))
    assert output.dtype == torch.float32
    output.square().sum().backward()
    assert all(parameter.dtype == torch.float32 for parameter in wrapped.parameters())
    assert all(parameter.grad.dtype == torch.float32 for parameter in wrapped.parameters())
    assert dict(wrapped.linear_output_dtypes) == {expected_dtype: 2}
    assert set(wrapped.state_dict()) == set(original.state_dict())
    wrapped.close()
    assert all(not module._forward_hooks for module in original.modules())
    wrapped.close()


def test_precision_hooks_do_not_retain_wrapper_or_model_cycle():
    original = torch.nn.Linear(3, 4)
    wrapped = probe.PrecisionProbe(original, "fp32")
    reference = weakref.ref(wrapped)
    del wrapped
    assert reference() is None
    # Even without close(), the instrumentation owns only its tiny counter.
    assert len(original._forward_hooks) == 1


def test_bf16_replay_opens_fresh_autocast_contexts_and_keeps_weight_gradients():
    torch.manual_seed(7)
    wrapped = probe.PrecisionProbe(torch.nn.Linear(3, 4), "amp-bf16")
    replay = PairGradientReplay(
        lambda: wrapped(torch.ones(3)), lambda: wrapped(torch.tensor([0.0, 1.0, 2.0]))
    )
    first, second = replay.forward()
    replay.backward(first.square().sum() + second.square().sum())
    assert all(parameter.grad is not None for parameter in wrapped.parameters())
    assert wrapped.linear_output_dtypes["torch.bfloat16"] == 4


def _args(tmp_path, *extra):
    return [
        "--pair",
        "333",
        "--backbone",
        "ppgnpp",
        "--backend",
        "dense",
        "--output",
        str(tmp_path / "receipt.json"),
        *extra,
    ]


@pytest.mark.parametrize(
    "extra",
    [
        ["--mode", "train", "--measure-over-estimate"],
        ["--audit-weights"],
        ["--budget-gb", "nan"],
        ["--cpu-gb", "0"],
        ["--width", "1"],
    ],
)
def test_invalid_probe_requests_are_rejected_before_dataset_load(tmp_path, extra, monkeypatch):
    monkeypatch.setattr(probe, "load_brec_artifact", lambda: pytest.fail("must validate first"))
    with pytest.raises(SystemExit):
        probe.main(_args(tmp_path, *extra))


def test_existing_checkpoint_is_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "receipt.pt").write_bytes(b"existing")
    monkeypatch.setattr(probe, "load_brec_artifact", lambda: pytest.fail("must validate first"))
    with pytest.raises(SystemExit):
        probe.main(_args(tmp_path, "--mode", "train"))
    assert (tmp_path / "receipt.pt").read_bytes() == b"existing"


@pytest.mark.parametrize("fails", [False, True])
def test_probe_restores_factories_and_records_precision_policy(tmp_path, monkeypatch, fails):
    graph = IndexedGraph(2, np.array([[0, 1]]))
    monkeypatch.setattr(probe, "load_brec_artifact", lambda: {333: (graph, graph)})
    monkeypatch.setattr(probe, "to_indexed_graph", lambda graph: graph)

    def original_factory(cfg):
        return torch.nn.Linear(3, 4)

    def original_cost_factory(cfg):
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(probe.training, "make_model", original_factory)
    monkeypatch.setattr(probe.cost, "make_model", original_cost_factory)
    models = []

    def cost_cell(*args, config, **kwargs):
        assert config.dtype == "float32"
        assert config.loss_dtype == "float64"
        assert config.pair_gradient_replay
        model = probe.cost.make_model(config)
        models.append(model.model)
        model(torch.ones(3))
        if fails:
            raise RuntimeError("intentional cost failure")
        return {"status": "completed", "config": {"dtype": "float32"}}

    monkeypatch.setattr(probe.cost, "benchmark_cell", cost_cell)
    args = _args(tmp_path, "--precision", "amp-bf16", "--replay", "--loss-dtype", "float64")
    if fails:
        with pytest.raises(RuntimeError, match="intentional cost failure"):
            probe.main(args)
    else:
        assert probe.main(args) == 0
        result = json.loads((tmp_path / "receipt.json").read_text())
        assert result["precision_policy"]["master_parameter_dtype"] == "float32"
        assert result["precision_policy"]["autocast_dtype"] == "bfloat16"
        assert result["precision_policy"]["loss_compute_dtype"] == "float64"
        assert result["loss_input_dtype"] == "float32"
        assert not result["standard_fp32_execution"]
        assert result["observed_linear_output_dtypes"] == {"torch.bfloat16": 1}
        assert result["probe_source_manifest"]["files"]["experiments/neural/audit_trained_pair.py"]
    assert probe.training.make_model is original_factory
    assert probe.cost.make_model is original_cost_factory
    assert all(not module._forward_hooks for model in models for module in model.modules())


def test_same_weight_audit_uses_fp64_and_records_control_scope(tmp_path):
    config = BrecTrainingConfig(
        device="cpu", backend="dense", hidden_dim=3, layers=1, depth=1, loss_dtype="float64"
    )
    torch.manual_seed(13)
    original = make_model(config)
    checkpoint = tmp_path / "weights.pt"
    torch.save({"state_dict": original.state_dict()}, checkpoint)
    graphs = (
        IndexedGraph(4, np.array([[0, 1], [1, 2], [2, 3]])),
        IndexedGraph(4, np.array([[0, 1], [0, 2], [0, 3]])),
    )
    dtypes = []

    def factory(cfg):
        assert cfg == replace(config, dtype="float64", checkpoint_layers=False)
        model = make_model(cfg)
        dtypes.extend(parameter.dtype for parameter in model.parameters())
        return model

    result = probe.audit_weights(checkpoint, graphs, config, factory, MatrixBackendLimits())
    assert result["status"] == "completed"
    assert result["dtype"] == "float64"
    assert result["device"] == "cpu"
    assert result["below_exact_minimum"]
    assert result["permutations"] == 4
    assert set(dtypes) == {torch.float64}
