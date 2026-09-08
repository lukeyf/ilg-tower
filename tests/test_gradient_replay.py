"""Chain-rule, schedule and real-backbone parity for graph-pair gradient replay."""

# ruff: noqa: E402 -- optional torch is checked before neural imports.

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.neural.train_brec import BrecTrainingConfig, _PlanStore, make_model, training_loss
from ilg_tower.graphs import IndexedGraph
from ilg_tower.neural.gradient_replay import PairGradientReplay
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


def _graphs():
    return (
        IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3)])),
        IndexedGraph(4, np.array([(0, 1), (0, 2), (0, 3)])),
    )


@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2", "jointilg3"])
@pytest.mark.parametrize("adapter,depth", [("general", 0), ("general", 1), ("connected", 1)])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_real_backbone_parameter_gradients_match(
    backbone, adapter, depth, checkpoint, dtype, tmp_path
):
    torch.manual_seed(1)
    config = BrecTrainingConfig(
        backbone=backbone,
        adapter=adapter,
        depth=depth,
        hidden_dim=4,
        layers=2,
        device="cpu",
        dtype=dtype,
        backend="dense",
        checkpoint_layers=checkpoint,
    )
    standard = make_model(config)
    replayed = deepcopy(standard)
    store = _PlanStore(config, MatrixBackendLimits(), tmp_path)
    left, right = _graphs()
    plans = [store.branches(graph) for graph in (left, right)]
    ordinary_outputs = standard(left, *plans[0]), standard(right, *plans[1])
    loss = training_loss(*ordinary_outputs, omit_root_order=(adapter == "connected"))
    assert loss.item() > 0.1
    (loss / 3).backward()
    replay = PairGradientReplay(
        lambda: replayed(left, *plans[0]), lambda: replayed(right, *plans[1])
    )
    replay_outputs = replay.forward()
    for expected, observed in zip(ordinary_outputs, replay_outputs, strict=True):
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    replay.backward(training_loss(*replay_outputs, omit_root_order=(adapter == "connected")) / 3)
    assert (
        max(p.grad.abs().max().item() for p in standard.parameters() if p.grad is not None) > 1e-8
    )
    for (name, expected), (_, observed) in zip(
        standard.named_parameters(), replayed.named_parameters(), strict=True
    ):
        assert (expected.grad is None) == (observed.grad is None), name
        if expected.grad is not None:
            torch.testing.assert_close(
                expected.grad,
                observed.grad,
                rtol=2e-4 if dtype == "float32" else 2e-10,
                atol=2e-6 if dtype == "float32" else 2e-12,
                msg=name,
            )


@pytest.mark.parametrize("backend", ["orbital", "fourier"])
@pytest.mark.parametrize("backbone", ["ppgnpp", "g2n2"])
def test_compressed_backbone_gradient_replay(backbone, backend, tmp_path):
    if backend == "orbital":
        pytest.importorskip("pynauty")
    torch.manual_seed(57)
    config = BrecTrainingConfig(
        backbone=backbone,
        depth=1,
        hidden_dim=4,
        layers=2,
        device="cpu",
        dtype="float64",
        backend=backend,
    )
    standard = make_model(config)
    replayed = deepcopy(standard)
    store = _PlanStore(config, MatrixBackendLimits(), tmp_path)
    graphs = (
        IndexedGraph(4, np.array([(0, 1), (1, 2), (2, 3), (0, 3)])),
        IndexedGraph(4, np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])),
    )
    if backend == "fourier":
        for graph in graphs:
            store.register_generators(graph, [np.arange(4) ^ 1, np.arange(4) ^ 2])
    plans = [store.branches(graph) for graph in graphs]
    training_loss(standard(graphs[0], *plans[0]), standard(graphs[1], *plans[1])).backward()
    replay = PairGradientReplay(
        lambda: replayed(graphs[0], *plans[0]), lambda: replayed(graphs[1], *plans[1])
    )
    replay.backward(training_loss(*replay.forward()))
    for expected, observed in zip(standard.parameters(), replayed.parameters(), strict=True):
        if expected.grad is not None:
            torch.testing.assert_close(expected.grad, observed.grad, rtol=2e-10, atol=2e-12)


def test_replay_retains_only_one_graph_tape_and_accumulates_existing_gradients():
    torch.manual_seed(12)
    ordinary = torch.nn.Linear(3, 4).double()
    replayed = deepcopy(ordinary)
    inputs = torch.randn(4, 3, dtype=torch.float64)
    events = []

    def forward(side, values):
        tracked = torch.is_grad_enabled()
        events.append((side, "forward", tracked))
        output = replayed(values)
        if tracked:
            output.register_hook(lambda _: events.append((side, "backward", True)))
        return output

    for index in (0, 2):
        (training_loss(ordinary(inputs[index]), ordinary(inputs[index + 1])) / 2).backward()
        replay = PairGradientReplay(
            lambda index=index: forward("left", inputs[index]),
            lambda index=index: forward("right", inputs[index + 1]),
        )
        replay.backward(training_loss(*replay.forward()) / 2)
    assert (
        events
        == [
            ("left", "forward", False),
            ("right", "forward", False),
            ("left", "forward", True),
            ("left", "backward", True),
            ("right", "forward", True),
            ("right", "backward", True),
        ]
        * 2
    )
    for expected, observed in zip(ordinary.parameters(), replayed.parameters(), strict=True):
        torch.testing.assert_close(expected.grad, observed.grad, rtol=1e-12, atol=1e-14)


def test_replay_rejects_changed_outputs_and_reuse():
    weight = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    replay = PairGradientReplay(lambda: weight * 2, lambda: weight * 3)
    with pytest.raises(RuntimeError, match="forward once"):
        replay.backward(weight.sum())
    outputs = replay.forward()
    with pytest.raises(RuntimeError, match="only be used once"):
        replay.forward()
    with torch.no_grad():
        weight.add_(1)
    with pytest.raises(RuntimeError, match="embedding changed"):
        replay.backward(training_loss(*outputs))
