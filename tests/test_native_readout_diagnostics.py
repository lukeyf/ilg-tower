"""Readout-only diagnostics preserve recurrence and weighted graph invariance."""

import numpy as np
import pytest
import torch

from experiments.brec.audit_cfi_cycle_wht import spatial_orbital_indices
from experiments.neural.native_readout_diagnostics import diagonal_summary, readout_diagnostics
from ilg_tower.graphs import index_graph
from ilg_tower.neural import streaming_executor
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder
from ilg_tower.neural.streaming_ops import PairStructure


def fixture(depth=2):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    base = build_fourier_backend(graph, [np.array([1, 0, 2, 3, 4])], depth=depth)
    family = FourierRelabelFamily(base, graph)
    permutation = np.array([4, 2, 1, 0, 3])
    mapped = index_graph(permutation[graph.endpoints].tolist(), nodes=range(5))
    return base, family.relabel(graph, np.arange(5)), family.relabel(mapped, permutation), graph


def encoder():
    torch.manual_seed(731)
    return JointILG3Encoder(
        hidden_dim=4,
        output_dim=16,
        layers=2,
        relation_dim=2,
        message_dim=3,
        activation_name="sine",
        activation_frequency=5,
    ).double()


@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_diagonal_multiplicities_equal_expanded_dense_nonlinear_sum(depth):
    base, _, _, graph = fixture(depth)
    model = encoder()
    pairs = torch.randn(base.pair_state_count, model.hidden_dim, dtype=torch.float64)
    i, j = np.indices((base.order, base.order))
    labels = torch.from_numpy(spatial_orbital_indices(base.orbitals, i, j).astype(np.int64))
    dense = build_line_backend(graph, depth=depth)
    actual = diagonal_summary(model.pair_readouts[0], pairs, PairStructure(base))
    expanded = pairs[labels]
    expected = model.pair_readouts[0](
        expanded[torch.arange(base.order), torch.arange(base.order)]
    ).sum(0)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        diagonal_summary(model.pair_readouts[0], expanded.flatten(0, 1), PairStructure(dense)),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_array_equal(base.weights[base.diagonal_indices], base.point_sizes)
    assert set(base.point_sizes) == {1, 2}


@pytest.mark.parametrize("atomic", [False, True])
def test_baseline_exact_weights_rng_and_all_readout_controls(atomic):
    _, view, _, _ = fixture()
    model = encoder()
    apply_cell_scale(model, carrier_order=4096)
    runner = StreamingEncoder(
        model, row_chunk_size=7, atomic_first_layer=atomic, cache_joint_operands=True
    )
    state = {key: value.clone() for key, value in model.state_dict().items()}
    versions = tuple(value._version for value in model.parameters())
    rng = torch.get_rng_state().clone()
    with torch.no_grad():
        expected = runner(view)
        result = readout_diagnostics(model, view, lambda: runner(view))
    assert torch.equal(result["outputs"]["baseline"], expected)
    assert torch.equal(torch.get_rng_state(), rng)
    assert versions == tuple(value._version for value in model.parameters())
    assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
    summaries = result["summaries"]
    assert summaries["diagonal"].shape == (3, 4)
    assert all(value.shape == (16,) for value in result["outputs"].values())
    assert result["head"]["scale"] == 1 / 16
    assert result["head"]["diagonal_weight"].abs().max() <= 1 / (16 * 4)
    torch.testing.assert_close(summaries["diagonal"] + summaries["off_diagonal"], summaries["pair"])
    torch.testing.assert_close(
        summaries["object"], model.object_readout(torch.ones(1, 1).double())[0] * view.order
    )
    with torch.no_grad():
        torch.testing.assert_close(
            result["outputs"]["diagonal_only"],
            model.graph_readout(torch.cat((summaries["diagonal"].flatten(), summaries["object"]))),
            rtol=0,
            atol=0,
        )
        # Independent concatenated-input MLP: both branches enter sine(5x).
        first, sine, last = model.graph_readout.net
        inputs = torch.cat(
            (
                summaries["off_diagonal"].flatten(),
                summaries["diagonal"].flatten(),
                summaries["object"],
            )
        )
        weights = torch.cat(
            (
                first.weight[:, : -model.hidden_dim],
                result["head"]["diagonal_weight"],
                first.weight[:, -model.hidden_dim :],
            ),
            dim=1,
        )
        split = last(sine(torch.nn.functional.linear(inputs, weights, first.bias)))
        torch.testing.assert_close(result["outputs"]["split"], split, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("atomic", [False, True])
def test_independent_own_relabel_and_dense_recurrence_diagnostics_agree(atomic):
    _, own, relabelled, graph = fixture()
    model = encoder()
    runner = StreamingEncoder(model, row_chunk_size=7, atomic_first_layer=atomic)
    dense = build_line_backend(graph, depth=2)
    dense_runner = StreamingEncoder(model, row_chunk_size=7)
    first = readout_diagnostics(model, own, lambda: runner(own))
    second = readout_diagnostics(model, relabelled, lambda: runner(relabelled))
    explicit = readout_diagnostics(model, dense, lambda: dense_runner(dense))
    assert np.any(relabelled.gauges)
    for group in ("outputs", "summaries"):
        for key, value in first[group].items():
            torch.testing.assert_close(value, second[group][key], atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(value, explicit[group][key], atol=1e-9, rtol=1e-9)
    assert torch.equal(first["head"]["diagonal_weight"], second["head"]["diagonal_weight"])


def test_scoped_hooks_restore_on_error_and_reject_frequency_changes():
    _, view, _, _ = fixture()
    model = encoder()
    original = streaming_executor._summary

    def fail():
        raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        readout_diagnostics(model, view, fail)
    assert streaming_executor._summary is original
    assert not model.graph_readout._forward_pre_hooks
    model.graph_readout.net[1].frequency = 10
    with pytest.raises(ValueError, match="sine"):
        readout_diagnostics(model, view, fail)
