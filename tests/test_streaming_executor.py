"""Canonical-model parity and memory ownership for complete encoder replay."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ilg_tower.graphs import index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder, PPGNPlusPlusLayer
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.streaming_executor import (
    StreamingEncoder,
    execute_streaming,
    ppgn_layer_forward,
    ppgn_layer_vjp,
)
from ilg_tower.neural.streaming_ops import PairStructure


def backend(kind="dense", *, depth=1, empty=False):
    graph = index_graph(
        [] if empty else [(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(0 if empty else 5)
    )
    if kind == "fourier":
        actions = [] if empty else [np.array([1, 0, 2, 3, 4])]
        return build_fourier_backend(
            graph, actions, depth=depth, transform_chunk_entries=8, product_channel_chunk=1
        )
    return build_line_backend(graph, depth=depth, kind=kind)


def sine(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            sine(child)


def assert_gradients(actual, expected, *, atol, rtol):
    for (name, p), (other, q) in zip(
        actual.named_parameters(), expected.named_parameters(), strict=True
    ):
        assert name == other
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=atol, rtol=rtol, msg=name)


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("activation", ["relu", "sine"])
def test_ppgn_layer_all_gradients_and_owned_adjoint(kind, normalization, activation):
    torch.manual_seed(143)
    b = backend(kind)
    ops = PairStructure(b, row_chunk_size=3)
    layer = PPGNPlusPlusLayer(
        3, 3, product_channels=5, mlp_hidden_dim=4, normalization=normalization
    ).double()
    if activation == "sine":
        sine(layer)
    reference = deepcopy(layer)
    x = (torch.randn(b.pair_state_count, 3, dtype=torch.float64) * 0.15).requires_grad_()
    g = torch.randn_like(x)
    expected = ops.flat(reference(ops.native(x), b))
    expected.backward(g)
    actual = ppgn_layer_forward(layer, x.detach(), ops, 2)
    gradients = {}
    supplied = g.clone()
    dx = ppgn_layer_vjp(layer, x.detach(), supplied, ops, 2, gradients, consume_gradient=True)
    assert dx.data_ptr() == supplied.data_ptr()
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(dx, x.grad, atol=1e-8, rtol=1e-8)
    for (name, p), (_, q) in zip(
        layer.named_parameters(), reference.named_parameters(), strict=True
    ):
        torch.testing.assert_close(
            gradients.get(id(p), torch.zeros_like(p)), q.grad, atol=1e-8, rtol=1e-8, msg=name
        )


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_complete_ppgn_output_and_parameter_gradients(kind, readout, dtype):
    torch.manual_seed(123)
    b = backend(kind)
    model = PPGNPlusPlusEncoder(
        4, 3, layers=3, normalization="layernorm", readout_layers=readout
    ).to(dtype)
    reference = deepcopy(model)
    actual = execute_streaming(model, b, row_chunk_size=3, channel_chunk_size=2)
    expected = reference(b)
    # FP32 tiled LayerNorm adjoints have cancellation near zero; the measured
    # worst vector relative error here is below 5e-7.
    tolerance = 5e-5 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert_gradients(model, reference, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("empty", [False, True])
def test_forward_retains_only_parameters_and_small_summaries(empty):
    b = backend("fourier", empty=empty)
    torch.manual_seed(10)
    model = PPGNPlusPlusEncoder(4, 3, layers=4).double()
    reference = deepcopy(model)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: saved.append(x) or x, lambda x: x):
        actual = execute_streaming(model, b, row_chunk_size=2)
    parameters = tuple(model.parameters())
    assert len(saved) == len(parameters)
    assert all(x is p for x, p in zip(saved, parameters, strict=True))
    expected = reference(b)
    actual.sum().backward()
    expected.sum().backward()
    assert_gradients(model, reference, atol=1e-8, rtol=1e-8)


def test_wrapper_replay_determinism_and_frozen_parameters():
    b = backend("fourier")
    torch.manual_seed(30)
    original = PPGNPlusPlusEncoder(3, 2, layers=2).double()
    original.layers[0].left.diagonal[0].weight.requires_grad_(False)
    reference = deepcopy(original)
    model = StreamingEncoder(original, row_chunk_size=3, channel_chunk_size=1)
    with torch.no_grad():
        no_grad = model(b)
    value = model(b)
    assert torch.equal(no_grad, value.detach())
    value.sum().backward()
    reference(b).sum().backward()
    assert_gradients(original, reference, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder, JointILG3Encoder])
@pytest.mark.parametrize("kind", ["dense", "fourier"])
def test_model_created_in_inference_mode_matches_dense_reference(encoder_type, kind):
    prepared = backend(kind)
    dense = backend("dense")
    with torch.inference_mode():
        torch.manual_seed(940)
        kwargs = {"activation_name": "sine"} if encoder_type is JointILG3Encoder else {}
        model = encoder_type(3, 2, layers=2, **kwargs).double()
        assert next(model.parameters()).is_inference()
        expected = model(dense)
        actual = execute_streaming(model, prepared, row_chunk_size=3, channel_chunk_size=2)
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_joint_relabel_cache_matches_uncached_forward_and_all_gradients(monkeypatch):
    from ilg_tower.neural.relabel_fourier import FourierRelabelFamily

    root = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    p = np.array([4, 2, 0, 1, 3])
    mapped = index_graph(np.sort(p[root.endpoints], axis=1).tolist(), nodes=range(5))
    view = FourierRelabelFamily(backend("fourier"), root).relabel(mapped, p)
    torch.manual_seed(931)
    cached = JointILG3Encoder(
        3, 4, layers=2, normalization="none", activation_name="sine", activation_frequency=5
    ).double()
    uncached = deepcopy(cached)
    cotangent = torch.tensor([0.2, -0.3, 0.4, -0.5], dtype=torch.float64)
    actual = execute_streaming(cached, view, row_chunk_size=3)
    actual.backward(cotangent)
    monkeypatch.setattr(PairStructure, "_relation_cache", lambda self, device: None)
    expected = execute_streaming(uncached, view, row_chunk_size=3)
    expected.backward(cotangent)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert_gradients(cached, uncached, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
def test_ppgn_structural_selection_avoids_scalar_sync_and_boolean_indexing(kind):
    class NoDynamicBooleanSelection(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (
                torch.ops.aten.any.default,
                torch.ops.aten._local_scalar_dense.default,
            )
            if func in (torch.ops.aten.index.Tensor, torch.ops.aten.index_put_.default):
                assert all(index is None or index.dtype != torch.bool for index in args[1])
            if func == torch.ops.aten.nonzero.default:
                assert args[0].device.type == "cpu"
            return func(*args, **(kwargs or {}))

    torch.manual_seed(101)
    prepared = backend(kind)
    ops = PairStructure(prepared, row_chunk_size=3)
    layer = PPGNPlusPlusLayer(3, 3, normalization="layernorm").double()
    pairs = torch.randn(prepared.pair_state_count, 3, dtype=torch.float64)
    gradient = torch.randn_like(pairs)
    # Audit repeated neural-layer work; generic backend one-hot initialization
    # performs its own scalar range validation once, outside these tiled loops.
    with NoDynamicBooleanSelection():
        ppgn_layer_forward(layer, pairs, ops, 1)
        ppgn_layer_vjp(layer, pairs, gradient, ops, 1, {}, consume_gradient=True)


def test_replay_rejects_changed_parameters():
    model = PPGNPlusPlusEncoder(3, 2, layers=2).double()
    value = execute_streaming(model, backend(), row_chunk_size=3)
    with torch.no_grad():
        next(model.parameters()).add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        value.sum().backward()


@pytest.mark.parametrize("replacement", [False, True])
def test_replay_rejects_frozen_weight_mutation_or_parameter_replacement(replacement):
    model = PPGNPlusPlusEncoder(3, 2, layers=2).double()
    parameter = model.layers[0].left.diagonal[0].weight
    parameter.requires_grad_(False)
    value = execute_streaming(model, backend(), row_chunk_size=3)
    with torch.no_grad():
        if replacement:
            model.head[0].weight = torch.nn.Parameter(model.head[0].weight.clone())
        else:
            parameter.add_(1)
    with pytest.raises(RuntimeError, match="parameters changed"):
        value.sum().backward()


@pytest.mark.parametrize("encoder_type", [G2N2Encoder, JointILG3Encoder])
@pytest.mark.parametrize("kind", ["dense", "fourier"])
@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("empty", [False, True])
def test_extra_encoders_complete_canonical_parity(encoder_type, kind, readout, empty):
    torch.manual_seed(782)
    b = backend(kind, empty=empty)
    dense = backend("dense", empty=empty)
    joint = encoder_type is JointILG3Encoder
    kwargs = dict(activation_name="sine", activation_frequency=5, residual=True) if joint else {}
    model = encoder_type(
        3, 2, layers=3, normalization="layernorm", readout_layers=readout, **kwargs
    ).double()
    if not joint:
        sine(model)
    reference = deepcopy(model)
    actual = execute_streaming(model, b, row_chunk_size=3, channel_chunk_size=1)
    expected = reference(dense)
    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert_gradients(model, reference, atol=2e-7, rtol=2e-7)


def test_joint_frozen_initialization():
    model = JointILG3Encoder(
        3, 2, layers=2, activation_name="sine", activation_frequency=5
    ).double()
    for module in (model.initial_relation_embedding, model.pair_initialization):
        module.requires_grad_(False)
    reference = deepcopy(model)
    value = execute_streaming(model, backend("fourier"), row_chunk_size=3)
    value.sum().backward()
    reference(backend()).sum().backward()
    assert_gradients(model, reference, atol=1e-7, rtol=1e-7)
