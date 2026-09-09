"""Verify that the precision comparison controls parameters and model semantics."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural import local_precision_grid as grid  # noqa: E402
from experiments.neural.train_brec import BrecTrainingConfig, training_loss  # noqa: E402
from ilg_tower.graphs import IndexedGraph  # noqa: E402
from ilg_tower.neural.layers import Sine  # noqa: E402
from ilg_tower.neural.matrix_backend import build_line_backend  # noqa: E402


def test_matched_initial_values_do_not_depend_on_precision_or_global_default():
    config = BrecTrainingConfig(device="cpu", backend="dense", hidden_dim=16, layers=4)
    torch.manual_seed(71)
    fp32 = grid.make_sine_model(config)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(71)
        fp64 = grid.make_sine_model(replace(config, dtype="float64"))
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous)
    assert grid.parameter_value_digest(fp32) == grid.parameter_value_digest(fp64)
    assert {p.dtype for p in fp32.parameters()} == {torch.float32}
    assert {p.dtype for p in fp64.parameters()} == {torch.float64}
    assert len([module for module in fp64.modules() if isinstance(module, Sine)]) == 25
    assert all(module.frequency == 5.0 for module in fp64.modules() if isinstance(module, Sine))
    assert not any(isinstance(module, torch.nn.ReLU) for module in fp64.modules())


def test_fp64_reaches_model_states_and_gradients_not_only_small_output_loss():
    config = BrecTrainingConfig(
        device="cpu",
        backend="dense",
        hidden_dim=16,
        layers=2,
        depth=1,
        dtype="float64",
        loss_dtype="float64",
        checkpoint_layers=False,
    )
    model = grid.make_sine_model(config)
    graph = IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3), (0, 3)]))
    top = build_line_backend(graph, depth=1, kind="dense")
    root = build_line_backend(graph, depth=0, kind="dense")
    observed = []
    handles = [
        module.register_forward_hook(lambda module, args, output: observed.append(output.dtype))
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    output = model(graph, top, root)
    loss = training_loss(output, output.flip(0), dtype=torch.float64)
    # Include a non-flat scalar to verify gradients even when the margin-zero
    # cosine hinge happens to be inactive for this random initialization.
    (loss + output.square().sum()).backward()
    for handle in handles:
        handle.remove()
    assert observed and set(observed) == {torch.float64}
    assert output.dtype == torch.float64 and loss.dtype == torch.float64
    assert all(
        p.grad is None or (p.grad.dtype == torch.float64 and torch.isfinite(p.grad).all())
        for p in model.parameters()
    )
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters())


def test_wrong_backbone_or_accelerator_is_rejected():
    for config in (
        BrecTrainingConfig(device="cuda"),
        BrecTrainingConfig(device="cpu", backbone="g2n2"),
    ):
        with pytest.raises(ValueError, match="CPU PPGN"):
            grid.make_sine_model(config)
