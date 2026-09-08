"""Joint tiling changes execution geometry, while preserving the model equation."""

# ruff: noqa: E402 -- optional Torch is checked before neural imports.

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural import benchmark_backbones, probe_training_choices, train_brec
from experiments.neural.train_brec import BrecTrainingConfig, _PlanStore, make_model
from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


def config(**kwargs):
    return BrecTrainingConfig(
        backbone="jointilg3",
        backend="dense",
        device="cpu",
        dtype="float64",
        hidden_dim=3,
        layers=2,
        depth=1,
        output_dim=4,
        **kwargs,
    )


@pytest.mark.parametrize("normalization", ["none", "layernorm"])
def test_ragged_and_whole_graph_chunks_match_full_adapter_outputs_and_gradients(
    tmp_path, normalization
):
    graph = IndexedGraph(4, np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64))
    small = config(
        joint_pair_chunk_size=3, joint_replacement_chunk_size=2, normalization=normalization
    )
    large = replace(small, joint_pair_chunk_size=16384, joint_replacement_chunk_size=2048)
    torch.manual_seed(74)
    original, retiled = make_model(small), make_model(large)
    retiled.load_state_dict(original.state_dict(), strict=True)
    values, gradients = [], []
    for cfg, model in ((small, original), (large, retiled)):
        store = _PlanStore(cfg, MatrixBackendLimits(), tmp_path)
        top, root = store.branches(graph)
        output = model(graph, top, root_backend=root)
        values.append(output)
        gradients.append(torch.autograd.grad(output.square().sum(), tuple(model.parameters())))
    torch.testing.assert_close(*values, atol=1e-10, rtol=1e-10)
    for first, second in zip(*gradients, strict=True):
        torch.testing.assert_close(first, second, atol=1e-9, rtol=1e-9)


def test_joint_preflight_and_encoder_use_the_same_configured_tile_geometry(tmp_path):
    graph = IndexedGraph(4, np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64))
    small = config(joint_pair_chunk_size=3, joint_replacement_chunk_size=2)
    large = replace(small, joint_pair_chunk_size=16384, joint_replacement_chunk_size=2048)
    estimates = []
    for cfg in (small, large):
        model = make_model(cfg)
        backend = _PlanStore(cfg, MatrixBackendLimits(), tmp_path).load(graph, cfg.depth)
        assert backend.pair_chunk_size == model.encoder.pair_chunk_size == cfg.joint_pair_chunk_size
        assert (
            backend.replacement_chunk_size
            == model.encoder.replacement_chunk_size
            == cfg.joint_replacement_chunk_size
        )
        estimate = backend.memory_estimate(
            cfg.hidden_dim, cfg.layers, dtype=torch.float64, checkpoint_layers=cfg.checkpoint_layers
        )
        expected_tile = (
            min(backend.order**2, cfg.joint_pair_chunk_size)
            * min(backend.order, cfg.joint_replacement_chunk_size)
            * cfg.hidden_dim
            * 8
        )
        assert estimate["joint_tile_estimate_bytes"] == expected_tile
        estimates.append(estimate)
    assert estimates[1]["joint_tiles_per_layer"] < estimates[0]["joint_tiles_per_layer"]
    assert estimates[1]["estimated_device_bytes"] - estimates[0]["estimated_device_bytes"] == 10 * (
        estimates[1]["joint_tile_estimate_bytes"] - estimates[0]["joint_tile_estimate_bytes"]
    )


@pytest.mark.parametrize("field", ["joint_pair_chunk_size", "joint_replacement_chunk_size"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_chunk_sizes_fail_configuration_validation(field, value):
    with pytest.raises(ValueError, match=field):
        config(**{field: value})


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2"])
def test_joint_only_knobs_are_not_forwarded_to_other_encoders(backbone):
    cfg = BrecTrainingConfig(
        backbone=backbone,
        device="cpu",
        backend="dense",
        hidden_dim=3,
        layers=1,
        joint_pair_chunk_size=3,
        joint_replacement_chunk_size=2,
    )
    assert make_model(cfg).encoder.hidden_dim == 3


@pytest.mark.parametrize("runner", ["train", "cost", "probe"])
def test_all_three_clis_forward_joint_chunk_choices_to_configuration(runner, tmp_path, monkeypatch):
    captured = []

    class StopAfterConfig(Exception):
        pass

    class CaptureConfig(BrecTrainingConfig):
        def __post_init__(self):
            super().__post_init__()
            captured.append((self.joint_pair_chunk_size, self.joint_replacement_chunk_size))
            raise StopAfterConfig

    extra = ["--joint-pair-chunk-size", "16384", "--joint-replacement-chunk-size", "2048"]
    if runner == "train":
        module = train_brec
        args = [
            "--output-dir",
            str(tmp_path),
            "--pair-indices",
            "0",
            "--depths",
            "0",
            "--seeds",
            "0",
            "--backbones",
            "jointilg3",
            "--backend",
            "dense",
        ]
        monkeypatch.setattr(module, "BrecTrainingConfig", CaptureConfig)
    elif runner == "cost":
        module = benchmark_backbones
        args = ["--output", str(tmp_path / "cost.json")]
        monkeypatch.setattr(module, "BrecTrainingConfig", CaptureConfig)
    else:
        module = probe_training_choices
        args = [
            "--output",
            str(tmp_path / "probe.json"),
            "--pair",
            "343",
            "--backbone",
            "jointilg3",
            "--backend",
            "dense",
        ]
        monkeypatch.setattr(module.training, "BrecTrainingConfig", CaptureConfig)
    monkeypatch.setattr(module, "load_brec_artifact", lambda *args: {})
    with pytest.raises(StopAfterConfig):
        module.main([*args, *extra])
    assert captured == [(16384, 2048)]
