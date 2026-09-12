"""Canonical output and every-parameter VJP checks for streamed extra layers."""

# ruff: noqa: E402
import weakref
from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from experiments.brec.audit_cfi_cycle_wht import spatial_orbital_indices
from ilg_tower.graphs import index_graph
from ilg_tower.neural import streaming_extra_layers as extra_layers
from ilg_tower.neural.backbones import G2N2Encoder, G2N2Layer
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import MLP, FactoredJointPairLayer
from ilg_tower.neural.matrix_backend import DensePairBackend, build_line_backend
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import StreamingEncoder, StreamingOptions
from ilg_tower.neural.streaming_extra_layers import (
    g2_layer_forward,
    g2_layer_vjp,
    joint_layer_forward,
    joint_layer_vjp,
)
from ilg_tower.neural.streaming_ops import PairStructure


def _backend(kind):
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    if kind == "dense":
        return build_line_backend(graph, depth=1)
    backend = build_fourier_backend(
        graph,
        [np.array([1, 0, 2, 3, 4])],
        depth=1,
        transform_chunk_entries=4,
        product_channel_chunk=1,
    )
    assert len(set(backend.stabilizer_orders)) == 2
    return backend


def _parameter_comparison(
    actual_module, reference_module, values, factor=1, *, atol=2e-8, rtol=2e-8
):
    for (name, parameter), (other_name, reference) in zip(
        actual_module.named_parameters(), reference_module.named_parameters(), strict=True
    ):
        assert name == other_name
        assert parameter.grad is None
        if not parameter.requires_grad or reference.grad is None:
            assert id(parameter) not in values
        else:
            assert id(parameter) in values, name
            torch.testing.assert_close(
                values[id(parameter)],
                factor * reference.grad,
                atol=atol,
                rtol=rtol,
                msg=name,
            )


@pytest.mark.parametrize("kind", ["dense", "fourier"])
@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("channel_chunk,consume", [(1, False), (2, True), (7, False)])
def test_g2_every_input_and_parameter_gradient(kind, normalization, channel_chunk, consume):
    torch.manual_seed(216)
    backend = _backend(kind)
    ops = PairStructure(backend, row_chunk_size=3)
    # Unequal initial pair/node widths and independent branch widths.
    layer = G2N2Layer(
        2,
        1,
        3,
        2,
        product_channels=3,
        hadamard_channels=2,
        diagonal_channels=4,
        matvec_channels=3,
        mlp_hidden_dim=4,
        normalization=normalization,
    ).double()
    reference = deepcopy(layer)
    pairs = torch.randn(ops.pair_state_count, 2, dtype=torch.float64)
    nodes = torch.randn(ops.node_state_count, 1, dtype=torch.float64)
    rp, rn = pairs.clone().requires_grad_(), nodes.clone().requires_grad_()
    expected_p, expected_n = reference(ops.native(rp), rn, backend)
    expected_p = ops.flat(expected_p)
    gp, gn = torch.randn_like(expected_p), torch.randn_like(expected_n)
    (expected_p.mul(gp).sum() + expected_n.mul(gn).sum()).backward()
    actual_p, actual_n = g2_layer_forward(layer, pairs, nodes, ops, channel_chunk)
    torch.testing.assert_close(actual_p, expected_p, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(actual_n, expected_n, atol=1e-10, rtol=1e-10)
    saved_gp, saved_gn = gp.clone(), gn.clone()
    values = {}
    dp, dn = g2_layer_vjp(
        layer,
        pairs,
        nodes,
        gp,
        gn,
        ops,
        channel_chunk,
        values,
        consume_gradient=consume,
    )
    torch.testing.assert_close(dp, rp.grad, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(dn, rn.grad, atol=1e-9, rtol=1e-9)
    _parameter_comparison(layer, reference, values)
    # Mismatched widths prevent reuse; caller gradients remain unchanged.
    torch.testing.assert_close(gp, saved_gp, rtol=0, atol=0)
    torch.testing.assert_close(gn, saved_gn, rtol=0, atol=0)
    assert not actual_p.requires_grad and not actual_n.requires_grad


def _joint_reference_inputs(backend, pairs):
    if isinstance(backend, DensePairBackend):
        n = backend.order
        return pairs.reshape(n, n, -1), backend.relations, None
    i, j = np.indices((backend.order, backend.order))
    labels = torch.tensor(spatial_orbital_indices(backend.orbitals, i, j).astype(np.int64))
    codes = torch.tensor(backend.atomic.astype(np.int64))[labels]
    representatives = (
        torch.tensor(backend.orbitals.representative_sources.astype(np.int64)),
        torch.tensor(backend.orbitals.representative_targets.astype(np.int64)),
    )
    return pairs[labels], codes, representatives


@pytest.mark.parametrize("kind", ["dense", "fourier", "relabeled_fourier"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows,channels", [(1, 1), (3, 2), (100, 7)])
def test_joint_relation_tables_match_original_routes(kind, dtype, rows, channels):
    torch.manual_seed(722)
    backend = _backend("fourier" if kind == "relabeled_fourier" else kind)
    if kind == "dense":
        backend.relations[0, 1], backend.relations[1, 0] = 2, 1
    elif kind == "relabeled_fourier":
        graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
        permutation = np.array([2, 4, 1, 0, 3])
        relabeled = index_graph(permutation[graph.endpoints].tolist(), nodes=range(5))
        backend = FourierRelabelFamily(backend, graph).relabel(relabeled, permutation)
    ops = PairStructure(backend, row_chunk_size=rows)
    layer = FactoredJointPairLayer(4, 2, message_dim=5, relation_dim=3, activation_name="sine").to(
        dtype=dtype
    )
    pairs = torch.randn(ops.pair_state_count, 4, dtype=dtype)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-14
    with torch.no_grad():
        tables = extra_layers._joint_relation_tables(layer)
        assert [tuple(t.shape) for t in tables] == [(3, 5), (3, 5), (1, 5)]
        assert sum(t.numel() for t in tables) == 7 * layer.message_dim
        for stripe in extra_layers._stripes(layer.message_dim, channels):
            for first, last in ops.rows():
                for side in ("left", "right"):
                    args = layer, pairs[first:last], ops, first, last, stripe, side
                    expected = extra_layers._joint_route(*args)
                    actual = extra_layers._joint_route(*args, relation_tables=tables)
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_forward_projects_relations_once_without_retaining_a_parameter_cache(
    dtype, monkeypatch
):
    torch.manual_seed(723)
    backend = _backend("fourier")
    ops = PairStructure(backend, row_chunk_size=3)
    layer = FactoredJointPairLayer(
        3, 1, message_dim=5, relation_dim=2, activation_name="sine", activation_frequency=5
    ).to(dtype=dtype)
    pairs = torch.randn(ops.pair_state_count, 3, dtype=dtype) * 0.1
    original_tables = extra_layers._joint_relation_tables
    table_calls, embedding_calls = [], []

    def tables_once(current):
        table_calls.append(current)
        return original_tables(current)

    monkeypatch.setattr(extra_layers, "_joint_relation_tables", tables_once)
    hook = layer.relation_embedding.register_forward_hook(
        lambda module, args, result: embedding_calls.append(len(result))
    )
    parameters = [(id(p), p._version, p.detach().clone()) for p in layer.parameters()]
    keys = tuple(layer.state_dict())
    rng = torch.get_rng_state().clone()
    try:
        actual = joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
        assert table_calls == [layer]
        assert not embedding_calls
        # None uses the unchanged route projections from the preceding schedule.
        monkeypatch.setattr(extra_layers, "_joint_relation_tables", lambda current: None)
        expected = joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
        assert embedding_calls
    finally:
        hook.remove()
    tolerance = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert torch.equal(torch.get_rng_state(), rng)
    assert tuple(layer.state_dict()) == keys
    for parameter, (identity, version, value) in zip(layer.parameters(), parameters, strict=True):
        assert id(parameter) == identity and parameter._version == version
        assert torch.equal(parameter, value)
    # The next execution must use changed weights rather than a stale table.
    with torch.no_grad():
        layer.relation_embedding.weight.add_(0.125)
    changed_expected = joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
    monkeypatch.setattr(extra_layers, "_joint_relation_tables", tables_once)
    changed_actual = joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
    assert table_calls == [layer, layer]
    torch.testing.assert_close(changed_actual, changed_expected, atol=tolerance, rtol=tolerance)
    assert not torch.equal(actual, changed_actual)


@pytest.mark.parametrize("kind", ["dense", "fourier"])
@pytest.mark.parametrize("channels", [1, 2, 4, 7])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_cached_operands_bitwise_forward_parity(kind, channels, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA parity requires a GPU")
    torch.manual_seed(725)
    backend = _backend(kind)
    if kind == "dense":
        backend.relations[0, 1], backend.relations[1, 0] = 2, 1
    encoder = JointILG3Encoder(
        3,
        7,
        layers=2,
        message_dim=5,
        relation_dim=2,
        activation_name="sine",
        activation_frequency=5,
    ).to(device=device, dtype=torch.float64)
    ordinary = StreamingEncoder(encoder, row_chunk_size=3, channel_chunk_size=channels)
    cached = StreamingEncoder(
        encoder, row_chunk_size=3, channel_chunk_size=channels, cache_joint_operands=True
    )
    state = {key: value.clone() for key, value in encoder.state_dict().items()}
    with torch.no_grad():
        expected, actual = ordinary(backend), cached(backend)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert all(torch.equal(value, state[key]) for key, value in encoder.state_dict().items())


def test_joint_cached_operands_halves_route_calls_and_releases_first_product_inputs(monkeypatch):
    backend = _backend("fourier")
    ops = PairStructure(backend, row_chunk_size=3)
    layer = FactoredJointPairLayer(3, 1, message_dim=5, activation_name="sine").double()
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64)
    original_route = extra_layers._joint_route
    original_operands = extra_layers._joint_sincos_operands
    original_product = extra_layers.product_forward
    route_calls, operands, product_counts = [], [], []

    def route(*args, **kwargs):
        route_calls.append(1)
        return original_route(*args, **kwargs)

    def sincos(*args, **kwargs):
        values = original_operands(*args, **kwargs)
        operands.extend(weakref.ref(value) for value in values)
        return values

    def product(*args, **kwargs):
        live = sum(ref() is not None for ref in operands)
        product_counts.append(live)
        assert live == (4 if len(product_counts) % 2 else 2)
        return original_product(*args, **kwargs)

    monkeypatch.setattr(extra_layers, "_joint_route", route)
    joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
    baseline_calls = len(route_calls)
    route_calls.clear()
    monkeypatch.setattr(extra_layers, "_joint_sincos_operands", sincos)
    monkeypatch.setattr(extra_layers, "product_forward", product)
    joint_layer_forward(layer, nn.Identity(), pairs, ops, 2, cache_joint_operands=True)
    assert len(route_calls) * 2 == baseline_calls
    assert product_counts == [4, 2, 4, 2, 4, 2]
    assert all(ref() is None for ref in operands)


def test_joint_operand_cache_rejects_gradients_and_other_models():
    backend = _backend("dense")
    encoder = JointILG3Encoder(3, 7, layers=1, activation_name="sine").double()
    model = StreamingEncoder(encoder, cache_joint_operands=True)
    with pytest.raises(ValueError, match="no_grad"):
        model(backend)
    other = StreamingEncoder(G2N2Encoder(3, 7, layers=1).double(), cache_joint_operands=True)
    with torch.no_grad(), pytest.raises(ValueError, match="only native"):
        other(backend)
    with pytest.raises(ValueError, match="Boolean"):
        StreamingOptions(cache_joint_operands=1)


@pytest.mark.parametrize("kind", ["dense", "fourier"])
@pytest.mark.parametrize("normalization,residual", [("none", False), ("layernorm", True)])
@pytest.mark.parametrize("channel_chunk,consume", [(1, False), (2, True), (7, False)])
def test_joint_sine_every_pair_and_parameter_gradient(
    kind, normalization, residual, channel_chunk, consume
):
    torch.manual_seed(217)
    backend = _backend(kind)
    if kind == "dense":
        # Exercise rel(g,i), not rel(i,g), with asymmetric structural codes.
        backend.relations[0, 1], backend.relations[1, 0] = 2, 1
    ops = PairStructure(backend, row_chunk_size=3)
    layer = FactoredJointPairLayer(
        3,
        1,
        message_dim=4,
        relation_dim=2,
        pair_chunk_size=3,
        activation_name="sine",
        activation_frequency=5,
        residual=residual,
    ).double()
    norm = nn.LayerNorm(3).double() if normalization == "layernorm" else nn.Identity()
    reference, reference_norm = deepcopy(layer), deepcopy(norm)
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64) * 0.2
    reference_pairs = pairs.clone().requires_grad_()
    dense_pairs, codes, representatives = _joint_reference_inputs(backend, reference_pairs)
    expected = reference_norm(
        reference(dense_pairs, torch.ones(backend.order, 1, dtype=torch.float64), codes)
    )
    expected = (
        expected.reshape(len(pairs), -1) if representatives is None else expected[representatives]
    )
    gradient = torch.randn_like(expected)
    expected.mul(gradient).sum().backward()
    actual = joint_layer_forward(layer, norm, pairs, ops, channel_chunk)
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    saved_gradient = gradient.clone()
    values = {}
    dp = joint_layer_vjp(
        layer,
        norm,
        pairs,
        gradient,
        ops,
        channel_chunk,
        values,
        consume_gradient=consume,
    )
    torch.testing.assert_close(dp, reference_pairs.grad, atol=2e-8, rtol=2e-8)
    _parameter_comparison(layer, reference, values)
    _parameter_comparison(norm, reference_norm, values)
    if consume:
        assert dp.data_ptr() == gradient.data_ptr()
    else:
        torch.testing.assert_close(gradient, saved_gradient, rtol=0, atol=0)
    assert not actual.requires_grad


def test_g2_equal_width_reuses_gradient_and_accumulates_parameter_dictionary():
    torch.manual_seed(218)
    backend = _backend("fourier")
    ops = PairStructure(backend, row_chunk_size=3)
    layer = G2N2Layer(3, 3, 3, 3).double()
    # Frozen weights must not enter the manual accumulation dictionary.
    layer.hadamard_left.weight.requires_grad_(False)
    reference = deepcopy(layer)
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64)
    nodes = torch.randn(ops.node_state_count, 3, dtype=torch.float64)
    rp, rn = pairs.clone().requires_grad_(), nodes.clone().requires_grad_()
    op, on = reference(rp, rn, backend)
    gp, gn = torch.randn_like(op), torch.randn_like(on)
    (op.mul(gp).sum() + on.mul(gn).sum()).backward()
    values = {}
    for _ in range(2):
        owned = gp.clone()
        dp, dn = g2_layer_vjp(layer, pairs, nodes, owned, gn, ops, 2, values, consume_gradient=True)
        assert dp.data_ptr() == owned.data_ptr()
        torch.testing.assert_close(dp, rp.grad)
        torch.testing.assert_close(dn, rn.grad)
    _parameter_comparison(layer, reference, values, factor=2)


def test_joint_rejects_a_non_sine_message_activation():
    backend = _backend("dense")
    ops = PairStructure(backend)
    layer = FactoredJointPairLayer(2, 1).double()
    pairs = torch.zeros(ops.pair_state_count, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="Sine"):
        joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)


@pytest.mark.parametrize("kind", ["g2", "joint"])
def test_pointwise_autograd_never_saves_a_full_width_pair_state(kind):
    backend = _backend("fourier")
    ops = PairStructure(backend, row_chunk_size=2)
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64)
    saved_shapes = []

    def pack(value):
        saved_shapes.append(tuple(value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        if kind == "g2":
            layer = G2N2Layer(3, 3, 3, 3).double()
            nodes = torch.randn(ops.node_state_count, 3, dtype=torch.float64)
            g2_layer_vjp(
                layer,
                pairs,
                nodes,
                torch.ones_like(pairs),
                torch.ones_like(nodes),
                ops,
                1,
                {},
                consume_gradient=True,
            )
        else:
            layer = FactoredJointPairLayer(
                3, 1, activation_name="sine", activation_frequency=5
            ).double()
            joint_layer_vjp(
                layer,
                nn.Identity(),
                pairs,
                torch.ones_like(pairs),
                ops,
                1,
                {},
                consume_gradient=True,
            )
    assert saved_shapes
    assert tuple(pairs.shape) not in saved_shapes


@pytest.mark.parametrize("kind", ["dense", "fourier"])
def test_fp32_sine_output_and_all_gradients(kind):
    torch.manual_seed(219)
    backend = _backend(kind)
    ops = PairStructure(backend, row_chunk_size=2)
    layer = FactoredJointPairLayer(
        4,
        1,
        message_dim=3,
        relation_dim=2,
        residual=True,
        activation_name="sine",
        activation_frequency=5,
    )
    reference = deepcopy(layer)
    pairs = torch.randn(ops.pair_state_count, 4) * 0.1
    rp = pairs.clone().requires_grad_()
    dense, codes, representatives = _joint_reference_inputs(backend, rp)
    expected = reference(dense, torch.ones(backend.order, 1), codes)
    expected = (
        expected.reshape(len(pairs), -1) if representatives is None else expected[representatives]
    )
    gradient = torch.randn_like(expected)
    expected.mul(gradient).sum().backward()
    actual = joint_layer_forward(layer, nn.Identity(), pairs, ops, 2)
    values = {}
    dp = joint_layer_vjp(layer, nn.Identity(), pairs, gradient, ops, 2, values)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(dp, rp.grad, atol=2e-4, rtol=2e-4)
    _parameter_comparison(layer, reference, values, atol=2e-4, rtol=2e-4)


def test_empty_carrier_forward_and_input_adjoints():
    backend = build_line_backend(index_graph([], nodes=range(0)), depth=0)
    ops = PairStructure(backend, row_chunk_size=2)
    pairs, nodes = torch.empty(0, 3), torch.empty(0, 3)
    g2 = G2N2Layer(3, 3, 3, 3)
    assert all(value.shape == (0, 3) for value in g2_layer_forward(g2, pairs, nodes, ops, 1))
    assert all(
        value.shape == (0, 3) for value in g2_layer_vjp(g2, pairs, nodes, pairs, nodes, ops, 1, {})
    )
    joint = FactoredJointPairLayer(3, 1, activation_name="sine", activation_frequency=5)
    assert joint_layer_forward(joint, nn.Identity(), pairs, ops, 1).shape == (0, 3)
    assert joint_layer_vjp(joint, nn.Identity(), pairs, pairs, ops, 1, {}).shape == (0, 3)


@pytest.mark.parametrize("frozen", ["message", "update", "both"])
@pytest.mark.parametrize("message_bias", [True, False])
def test_joint_composition_frozen_parameters_unequal_widths_and_biases(frozen, message_bias):
    torch.manual_seed(220)
    backend = _backend("fourier")
    ops = PairStructure(backend, row_chunk_size=3)
    layer = FactoredJointPairLayer(
        3,
        1,
        message_dim=4,
        relation_dim=2,
        residual=True,
        activation_name="sine",
        activation_frequency=5,
    ).double()
    # State, message and update-hidden widths need not coincide.
    layer.update = MLP(6, 5, 3, activation_name="sine", activation_frequency=5).double()
    if not message_bias:
        layer.message_second.bias = None
    if frozen in ("message", "both"):
        layer.message_second.weight.requires_grad_(False)
    if frozen in ("update", "both"):
        layer.update.net[0].weight.requires_grad_(False)
    norm = nn.LayerNorm(3).double()
    reference, reference_norm = deepcopy(layer), deepcopy(norm)
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64) * 0.2
    rp = pairs.clone().requires_grad_()
    dense, codes, representatives = _joint_reference_inputs(backend, rp)
    expected = reference_norm(reference(dense, torch.ones(backend.order, 1).double(), codes))[
        representatives
    ]
    cotangent = torch.randn_like(expected)
    expected.mul(cotangent).sum().backward()
    actual = joint_layer_forward(layer, norm, pairs, ops, 1)
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    gradients = {}
    for _ in range(2):
        dp = joint_layer_vjp(
            layer, norm, pairs, cotangent.clone(), ops, 1, gradients, consume_gradient=True
        )
        torch.testing.assert_close(dp, rp.grad, atol=2e-8, rtol=2e-8)
    _parameter_comparison(layer, reference, gradients, factor=2)
    _parameter_comparison(norm, reference_norm, gradients, factor=2)


def test_joint_composition_is_once_per_execution_and_never_stale(monkeypatch):
    from ilg_tower.neural import streaming_extra_layers as implementation

    torch.manual_seed(221)
    backend = _backend("dense")
    ops = PairStructure(backend, row_chunk_size=2)
    layer = FactoredJointPairLayer(
        3, 1, message_dim=4, activation_name="sine", activation_frequency=5
    ).double()
    pairs = torch.randn(ops.pair_state_count, 3, dtype=torch.float64) * 0.1
    ids = tuple(id(p) for p in layer.parameters())
    rng = torch.get_rng_state().clone()
    original = implementation._joint_composed_weight
    calls = []

    def composed(module):
        calls.append(1)
        return original(module)

    monkeypatch.setattr(implementation, "_joint_composed_weight", composed)
    first = joint_layer_forward(layer, nn.Identity(), pairs, ops, 1)
    assert len(calls) == 1
    joint_layer_vjp(layer, nn.Identity(), pairs, torch.ones_like(pairs), ops, 1, {})
    assert len(calls) == 2
    # Model mutation represents a later optimizer step; no cached product may survive.
    with torch.no_grad():
        layer.message_second.weight.mul_(0.7)
        layer.update.net[0].weight.add_(0.03)
    second = joint_layer_forward(layer, nn.Identity(), pairs, ops, 1)
    assert len(calls) == 3 and not torch.equal(first, second)
    dense, codes, _ = _joint_reference_inputs(backend, pairs)
    expected = layer(dense, torch.ones(backend.order, 1).double(), codes).reshape_as(second)
    torch.testing.assert_close(second, expected, atol=2e-10, rtol=2e-10)
    assert tuple(id(p) for p in layer.parameters()) == ids
    assert torch.equal(torch.get_rng_state(), rng)
