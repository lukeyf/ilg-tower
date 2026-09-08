"""Equation, gradient and invariance checks for the paper-defined backbones."""

from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from ilg_tower.neural.backbones import (  # noqa: E402
    G2N2Encoder,
    G2N2Layer,
    PPGNPlusPlusEncoder,
    PPGNPlusPlusLayer,
)


class _DenseReferenceBackend:
    """Small independent backend, keeping equation tests independent of compression."""

    def __init__(self, relations):
        self.relations = relations
        self.order = len(relations)
        self.pair_state_count = self.order**2
        self.node_state_count = self.order

    def atomic_features(self, *, dtype, device):
        return torch.nn.functional.one_hot(self.relations.to(device), 3).to(dtype)

    def diagonal_mask(self, *, dtype, device):
        return torch.eye(self.order, dtype=dtype, device=device).unsqueeze(-1)

    def node_ones(self, channels, *, dtype, device):
        return torch.ones(self.order, channels, dtype=dtype, device=device)

    def matmul(self, left, right):
        return torch.einsum("ikc,kjc->ijc", left, right)

    def transpose(self, pairs):
        return pairs.transpose(0, 1)

    def diagonal(self, pairs):
        return pairs.diagonal(dim1=0, dim2=1).transpose(0, 1)

    def diagonal_embed(self, nodes):
        return torch.diag_embed(nodes.T).permute(1, 2, 0)

    def matvec(self, pairs, nodes):
        return torch.einsum("ijc,jc->ic", pairs, nodes)

    def pair_pool(self, pairs):
        return pairs.sum(dim=(0, 1))

    def node_pool(self, nodes):
        return nodes.sum(dim=0)


def _relations(order):
    relations = torch.full((order, order), 2, dtype=torch.long)
    relations.fill_diagonal_(0)
    for node in range(order - 1):
        relations[node, node + 1] = relations[node + 1, node] = 1
    return relations


def _ppgn_reference(layer, pairs):
    order = len(pairs)
    left, right = [], []
    for i in range(order):
        left_row, right_row = [], []
        for j in range(order):
            left_map = layer.left.diagonal if i == j else layer.left.off_diagonal
            right_map = layer.right.diagonal if i == j else layer.right.off_diagonal
            left_row.append(left_map(torch.cat((pairs[i, j], pairs[j, i]))))
            right_row.append(right_map(pairs[i, j]))
        left.append(left_row)
        right.append(right_row)
    result = []
    for i in range(order):
        row = []
        for j in range(order):
            product = sum(left[i][k] * right[k][j] for k in range(order))
            update = layer.update.diagonal if i == j else layer.update.off_diagonal
            row.append(layer.norm(update(torch.cat((product, pairs[i, j])))))
        result.append(torch.stack(row))
    return torch.stack(result)


def _g2n2_reference(layer, pairs, nodes):
    order = len(pairs)
    pair_result, node_result = [], []
    for i in range(order):
        row = []
        for j in range(order):
            product = sum(
                layer.product_left(pairs[i, k]) * layer.product_right(pairs[k, j])
                for k in range(order)
            )
            hadamard = layer.hadamard_left(pairs[i, j]) * layer.hadamard_right(pairs[i, j])
            diagonal = (
                layer.diagonal_map(nodes[i]) if i == j else nodes.new_zeros(layer.diagonal_channels)
            )
            row.append(
                layer.pair_norm(
                    layer.pair_update(torch.cat((pairs[i, j], product, hadamard, diagonal)))
                )
            )
        pair_result.append(torch.stack(row))
        vector = sum(
            layer.matvec_pairs(pairs[i, j]) * layer.matvec_nodes(nodes[j]) for j in range(order)
        )
        node_result.append(layer.node_norm(layer.node_update(torch.cat((nodes[i], vector)))))
    return torch.stack(pair_result), torch.stack(node_result)


@pytest.mark.parametrize("normalization", ["none", "layernorm"])
def test_ppgn_equation_and_parameter_input_gradients(normalization):
    torch.manual_seed(81)
    layer = PPGNPlusPlusLayer(
        3, 4, product_channels=2, mlp_hidden_dim=7, normalization=normalization
    ).double()
    pairs = torch.randn(3, 3, 3, dtype=torch.float64, requires_grad=True)
    actual = layer(pairs, _DenseReferenceBackend(_relations(3)))
    expected = _ppgn_reference(layer, pairs)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    coefficient = torch.randn_like(actual)
    inputs = [pairs, *layer.parameters()]
    actual_grad = torch.autograd.grad((actual * coefficient).sum(), inputs)
    expected_grad = torch.autograd.grad((expected * coefficient).sum(), inputs)
    for first, second in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(first, second, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("normalization", ["none", "layernorm"])
def test_g2n2_equations_and_parameter_input_gradients(normalization):
    torch.manual_seed(82)
    layer = G2N2Layer(
        3,
        2,
        4,
        5,
        product_channels=2,
        hadamard_channels=3,
        diagonal_channels=4,
        matvec_channels=6,
        mlp_hidden_dim=9,
        normalization=normalization,
    ).double()
    pairs = torch.randn(3, 3, 3, dtype=torch.float64, requires_grad=True)
    nodes = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    actual = layer(pairs, nodes, _DenseReferenceBackend(_relations(3)))
    expected = _g2n2_reference(layer, pairs, nodes)
    for first, second in zip(actual, expected, strict=True):
        torch.testing.assert_close(first, second, atol=1e-12, rtol=1e-11)
    coefficients = [torch.randn_like(value) for value in actual]
    inputs = [pairs, nodes, *layer.parameters()]
    actual_loss = sum(
        (value * weight).sum() for value, weight in zip(actual, coefficients, strict=True)
    )
    expected_loss = sum(
        (value * weight).sum() for value, weight in zip(expected, coefficients, strict=True)
    )
    actual_grad = torch.autograd.grad(actual_loss, inputs)
    expected_grad = torch.autograd.grad(expected_loss, inputs)
    for first, second in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(first, second, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("layer_type", ["ppgn", "g2n2"])
def test_layers_are_equivariant_on_asymmetric_pair_states(layer_type):
    torch.manual_seed(83)
    backend = _DenseReferenceBackend(_relations(4))
    permutation = torch.tensor([2, 0, 3, 1])
    permuted_backend = _DenseReferenceBackend(backend.relations[permutation][:, permutation])
    pairs = torch.randn(4, 4, 3, dtype=torch.float64)
    assert not torch.allclose(pairs, pairs.transpose(0, 1))
    permuted = pairs[permutation][:, permutation]
    if layer_type == "ppgn":
        layer = PPGNPlusPlusLayer(3, 5).double()
        actual = layer(permuted, permuted_backend)
        expected = layer(pairs, backend)[permutation][:, permutation]
        torch.testing.assert_close(actual, expected)
    else:
        layer = G2N2Layer(3, 2, 5, 4).double()
        nodes = torch.randn(4, 2, dtype=torch.float64)
        actual_pairs, actual_nodes = layer(permuted, nodes[permutation], permuted_backend)
        expected_pairs, expected_nodes = layer(pairs, nodes, backend)
        torch.testing.assert_close(actual_pairs, expected_pairs[permutation][:, permutation])
        torch.testing.assert_close(actual_nodes, expected_nodes[permutation])


def _select_nonnegative_channels(mlp, indices):
    """Set a ReLU MLP to select nonnegative coordinates exactly."""
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.zero_()
        for output_index, input_index in enumerate(indices):
            mlp[0].weight[output_index, input_index] = 1
            mlp[2].weight[output_index, output_index] = 1


def test_g2n2_selects_primitive_operations_and_old_memories():
    backend = _DenseReferenceBackend(_relations(4))
    pairs = backend.atomic_features(dtype=torch.float64, device=torch.device("cpu"))[..., :2]
    nodes = torch.ones(4, 1, dtype=torch.float64)
    layer = G2N2Layer(
        2,
        1,
        5,
        2,
        product_channels=1,
        hadamard_channels=1,
        diagonal_channels=1,
        matvec_channels=1,
        mlp_hidden_dim=8,
    ).double()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.product_left.weight[0, 1] = layer.product_right.weight[0, 1] = 1
        layer.hadamard_left.weight[0, 0] = layer.hadamard_right.weight[0, 0] = 1
        layer.diagonal_map.weight[0, 0] = 1
        layer.matvec_pairs.weight[0, 1] = layer.matvec_nodes.weight[0, 0] = 1
    _select_nonnegative_channels(layer.pair_update, range(5))
    _select_nonnegative_channels(layer.node_update, range(2))
    next_pairs, next_nodes = layer(pairs, nodes, backend)
    identity, adjacency = pairs[..., 0], pairs[..., 1]
    expected_pairs = torch.stack(
        (identity, adjacency, adjacency @ adjacency, identity, identity), -1
    )
    expected_nodes = torch.cat((nodes, adjacency.sum(1, keepdim=True)), -1)
    torch.testing.assert_close(next_pairs, expected_pairs, rtol=0, atol=0)
    torch.testing.assert_close(next_nodes, expected_nodes, rtol=0, atol=0)


def test_ppgn_can_select_transpose_via_identity_product():
    backend = _DenseReferenceBackend(_relations(3))
    identity = torch.eye(3, dtype=torch.float64)
    asymmetric = torch.arange(9, dtype=torch.float64).reshape(3, 3)
    pairs = torch.stack((identity, asymmetric), -1)
    layer = PPGNPlusPlusLayer(2, 1, product_channels=1, mlp_hidden_dim=3).double()
    for branch in (layer.left.diagonal, layer.left.off_diagonal):
        _select_nonnegative_channels(branch, [3])
    for branch in (layer.right.diagonal, layer.right.off_diagonal):
        _select_nonnegative_channels(branch, [0])
    for branch in (layer.update.diagonal, layer.update.off_diagonal):
        _select_nonnegative_channels(branch, [0])
    torch.testing.assert_close(layer(pairs, backend)[..., 0], asymmetric.T, rtol=0, atol=0)


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
@pytest.mark.parametrize("order", [0, 1, 4])
@pytest.mark.parametrize("readout_layers", ["all", "last"])
def test_encoders_finite_output_and_gradients_for_empty_singleton_and_graphs(
    encoder_type, order, readout_layers
):
    torch.manual_seed(84)
    model = encoder_type(4, 3, layers=2, readout_layers=readout_layers).double()
    output = model(_DenseReferenceBackend(_relations(order)))
    assert output.shape == (3,)
    assert bool(torch.isfinite(output).all())
    output.square().sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
def test_encoder_graph_invariance(encoder_type):
    torch.manual_seed(85)
    relations = _relations(5)
    permutation = torch.tensor([3, 2, 0, 4, 1])
    model = encoder_type(5, 4, layers=3).double()
    torch.testing.assert_close(
        model(_DenseReferenceBackend(relations)),
        model(_DenseReferenceBackend(relations[permutation][:, permutation])),
        atol=1e-12,
        rtol=1e-11,
    )


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
def test_checkpoint_preserves_outputs_and_all_parameter_gradients(encoder_type):
    torch.manual_seed(86)
    backend = _DenseReferenceBackend(_relations(4))
    direct = encoder_type(4, 3, layers=3).double().train()
    recomputed = deepcopy(direct)
    recomputed.checkpoint_layers = True
    output_direct = direct(backend)
    output_recomputed = recomputed(backend)
    torch.testing.assert_close(output_direct, output_recomputed, atol=0, rtol=0)
    output_direct.square().sum().backward()
    output_recomputed.square().sum().backward()
    for first, second in zip(direct.parameters(), recomputed.parameters(), strict=True):
        torch.testing.assert_close(first.grad, second.grad, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
def test_readout_can_preserve_graph_order(encoder_type):
    model = encoder_type(4, 1, layers=1).double()
    # Initial summary starts with the equality count for PPGN++, vertex count
    # for G2N2. The head can therefore preserve order without a separate input.
    _select_nonnegative_channels(model.head, [0])
    for order in (0, 1, 3):
        output = model(_DenseReferenceBackend(_relations(order)))
        torch.testing.assert_close(
            output, torch.tensor([order], dtype=torch.float64), atol=0, rtol=0
        )


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
def test_invalid_configuration_is_rejected(encoder_type):
    for kwargs in (
        {"hidden_dim": 0},
        {"layers": 0},
        {"output_dim": True},
        {"product_channels": 0},
        {"normalization": "batch"},
        {"checkpoint_layers": 1},
        {"readout_layers": "mean"},
    ):
        with pytest.raises(ValueError):
            encoder_type(**kwargs)


def test_no_normalization_by_default():
    assert isinstance(PPGNPlusPlusLayer(3, 4).norm, nn.Identity)
    layer = G2N2Layer(2, 1, 4, 4)
    assert isinstance(layer.pair_norm, nn.Identity)
    assert isinstance(layer.node_norm, nn.Identity)


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
@pytest.mark.parametrize("order", [0, 1, 5])
def test_real_dense_backend_matches_independent_reference(encoder_type, order):
    from ilg_tower.neural.matrix_backend import DensePairBackend

    torch.manual_seed(87)
    relations = _relations(order)
    model = encoder_type(5, 3, layers=2).double()
    torch.testing.assert_close(
        model(DensePairBackend(relations)),
        model(_DenseReferenceBackend(relations)),
        rtol=1e-11,
        atol=1e-12,
    )


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("checkpoint_layers", [False, True])
def test_complete_dense_orbital_encoders_and_parameter_gradients(
    encoder_type, depth, checkpoint_layers
):
    pytest.importorskip("pynauty")
    from ilg_tower.graphs import index_graph
    from ilg_tower.neural.matrix_backend import MatrixBackendLimits, build_line_backend

    # Several vertex orbits, including an isolated vertex at the root.
    graph = index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)], nodes=range(6))
    limits = MatrixBackendLimits(target_batch_size=2, replacement_chunk_size=3)
    dense = build_line_backend(graph, depth=depth, kind="dense", limits=limits)
    orbital = build_line_backend(graph, depth=depth, kind="orbital", limits=limits)
    torch.manual_seed(88 + depth)
    model = encoder_type(4, 3, layers=2, checkpoint_layers=checkpoint_layers).double()
    actual = model(orbital)
    expected = model(dense)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)
    actual_grad = torch.autograd.grad(actual.square().sum(), tuple(model.parameters()))
    expected_grad = torch.autograd.grad(expected.square().sum(), tuple(model.parameters()))
    for first, second in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(first, second, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("encoder_type", [PPGNPlusPlusEncoder, G2N2Encoder])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this host")
def test_cuda_complete_dense_orbital_encoder_gradients(encoder_type):
    import numpy as np

    from ilg_tower.graphs import index_graph
    from ilg_tower.neural.matrix_backend import OrbitalPairBackend, build_line_backend

    graph = index_graph([(i, (i + 1) % 5) for i in range(5)])
    dense = build_line_backend(graph, depth=0, kind="dense")
    orbital = OrbitalPairBackend.from_generators(graph, [np.roll(np.arange(5), -1)])
    torch.manual_seed(89)
    model = encoder_type(4, 3, layers=2, checkpoint_layers=True).cuda().double()
    actual, expected = model(orbital), model(dense)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    actual_grad = torch.autograd.grad(actual.square().sum(), tuple(model.parameters()))
    expected_grad = torch.autograd.grad(expected.square().sum(), tuple(model.parameters()))
    for first, second in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(first, second, atol=1e-9, rtol=1e-9)
