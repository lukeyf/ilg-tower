"""Run the ordinary optimizer/RPC pipeline with streamed encoders."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.neural.train_brec import BrecTrainingConfig, make_model, train_cell
from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.streaming_executor import StreamingEncoder


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
@pytest.mark.parametrize("replay", [False, True])
def test_fourier_streaming_complete_optimizer_and_checkpoint(backbone, replay, tmp_path):
    cycle = IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3), (0, 3)]))
    complete = IndexedGraph(4, np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]))
    generators = [np.arange(4) ^ 1, np.arange(4) ^ 2]
    config = BrecTrainingConfig(
        backbone=backbone,
        execution="streaming",
        activation_name="sine",
        activation_frequency=5,
        backend="fourier",
        depth=1,
        dtype="float64",
        loss_dtype="float64",
        device="cpu",
        hidden_dim=3,
        layers=2,
        epochs=1,
        relabelings=2,
        pair_gradient_replay=replay,
        streaming_row_chunk_size=3,
        streaming_channel_chunk_size=1,
    )
    checkpoint = tmp_path / "weights.pt"
    result = train_cell(
        cycle,
        complete,
        pair_index=0,
        config=config,
        root_generators=(generators, generators),
        cache_dir=tmp_path / "plans",
        checkpoint_path=checkpoint,
    )
    assert result["status"] == "completed", result.get("error")
    assert result["optimizer_steps"] == 1
    assert result["raw_rpc"] is not None
    saved = torch.load(checkpoint, weights_only=True)
    restored = make_model(BrecTrainingConfig(**saved["config"]))
    restored.load_state_dict(saved["state_dict"], strict=True)
    assert isinstance(restored.encoder, StreamingEncoder)
    assert any(isinstance(module, Sine) for module in restored.modules())


def test_invalid_streaming_model_profile_is_explicit():
    with pytest.raises(ValueError, match="sine product identity"):
        BrecTrainingConfig(backbone="jointilg3", execution="streaming", backend="fourier")
    for changes in (
        {"execution": "other"},
        {"activation_name": "dropout"},
        {"activation_frequency": float("nan")},
        {"streaming_row_chunk_size": 0},
    ):
        with pytest.raises(ValueError):
            BrecTrainingConfig(**changes)


def test_sine_activation_does_not_change_initial_weights():
    config = BrecTrainingConfig(device="cpu", backend="dense", dtype="float64")
    torch.manual_seed(72)
    relu = make_model(config)
    torch.manual_seed(72)
    sine = make_model(replace(config, activation_name="sine", activation_frequency=5))
    for (name, p), (other, q) in zip(relu.named_parameters(), sine.named_parameters(), strict=True):
        assert name == other
        assert torch.equal(p, q)
