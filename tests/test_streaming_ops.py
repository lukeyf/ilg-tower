"""Dense-oracle checks for bounded pair structure and product adjoints."""

# ruff: noqa: E402
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from experiments.brec.audit_cfi_cycle_wht import spatial_orbital_indices
from ilg_tower.graphs import index_graph
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.matrix_backend import OrbitalPairBackend, build_line_backend
from ilg_tower.neural.streaming_ops import PairStructure, product_forward, product_vjp


def _case(kind):
    # The swap has both fixed points and two-element orbits, including after
    # lifting to edges. Its Fourier representation has unequal stabilizers.
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    actions = [np.array([1, 0, 2, 3, 4])]
    depth = 1 if kind == "fourier" else 0
    dense = build_line_backend(graph, depth=depth)
    if kind == "dense":
        backend = dense
        labels = torch.arange(dense.order**2).reshape(dense.order, dense.order)
        representatives = np.indices((dense.order, dense.order)).reshape(2, -1)
        nodes = torch.arange(dense.order)
    elif kind == "orbital":
        backend = OrbitalPairBackend.from_generators(graph, actions)
        labels = torch.tensor(backend.provider.labels, dtype=torch.long)
        representatives = backend.provider.representatives.T
        nodes = torch.tensor(np.unique(np.diag(backend.provider.labels), return_inverse=True)[1])
    else:
        backend = build_fourier_backend(
            graph, actions, depth=depth, transform_chunk_entries=4, product_channel_chunk=1
        )
        i, j = np.indices((backend.order, backend.order))
        labels = torch.tensor(spatial_orbital_indices(backend.orbitals, i, j).astype(np.int64))
        representatives = (
            backend.orbitals.representative_sources,
            backend.orbitals.representative_targets,
        )
        nodes = torch.tensor(backend.orbitals.point_orbits.point_orbit_labels.astype(np.int64))
        assert len(set(backend.stabilizer_orders)) == 2
    if kind != "dense":
        assert len(set(backend.point_sizes)) == 2
        assert backend.pair_state_count < backend.order**2
    representatives = tuple(torch.tensor(a, dtype=torch.long) for a in representatives)
    return backend, dense, labels, representatives, nodes


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_product_stripe_and_euclidean_vjp_match_dense_oracle(kind, dtype):
    backend, dense, labels, representatives, _ = _case(kind)
    torch.manual_seed(27)
    # Noncontiguous slices represent channels of a larger parent layer state.
    x = torch.randn(backend.pair_state_count, 6, dtype=dtype)[:, ::2].requires_grad_()
    y = torch.randn(backend.pair_state_count, 6, dtype=dtype)[:, 1::2].requires_grad_()
    assert not x.is_contiguous()
    incoming = torch.randn_like(x)
    expected = dense.matmul(x[labels], y[labels])[representatives]
    expected_gradients = torch.autograd.grad(expected, (x, y), incoming)
    actual = product_forward(backend, x, y)
    actual_gradients = product_vjp(backend, x, y, incoming)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert not actual.requires_grad
    for actual_grad, expected_grad in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)
        assert not actual_grad.requires_grad


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_structural_tiles_pooling_and_adjoints_match_dense(kind, dtype):
    backend, dense, labels, _, node_labels = _case(kind)
    ops = PairStructure(backend, row_chunk_size=3)
    torch.manual_seed(51)
    pair = torch.randn(ops.pair_state_count, 4, dtype=dtype, requires_grad=True)
    node = torch.randn(ops.node_state_count, 4, dtype=dtype, requires_grad=True)
    pd, nd = pair[labels], node[node_labels]
    mask = dense.diagonal_mask(dtype=dtype, device="cpu")
    expected_summary = torch.cat((dense.pair_pool(pd * mask), dense.pair_pool(pd * (1 - mask))))
    torch.testing.assert_close(ops.pair_summary(pair), expected_summary)
    torch.testing.assert_close(ops.node_pool(node), dense.node_pool(nd))
    summary_gradient = torch.randn(8, dtype=dtype)
    expected_gradient = torch.autograd.grad(expected_summary, pair, summary_gradient)[0]
    actual_gradient = torch.cat(
        [ops.pair_summary_vjp(summary_gradient, start, stop, pair) for start, stop in ops.rows()]
    )
    torch.testing.assert_close(actual_gradient, expected_gradient)
    node_gradient = torch.randn(4, dtype=dtype)
    torch.testing.assert_close(
        ops.node_pool_vjp(node_gradient),
        torch.autograd.grad(dense.node_pool(nd), node, node_gradient)[0],
    )
    transpose = torch.cat([ops.transpose_indices(a, b, "cpu") for a, b in ops.rows()])
    torch.testing.assert_close(pair[transpose][labels], dense.transpose(pd))
    torch.testing.assert_close(pair[ops.diagonal_indices("cpu")][node_labels], dense.diagonal(pd))
    codes = torch.cat([ops.relation_codes(a, b, "cpu") for a, b in ops.rows()])
    torch.testing.assert_close(codes[labels], dense.relations)
    torch.testing.assert_close(ops.relation_codes_at(transpose, "cpu"), codes[transpose])
    assert ops.flat(ops.native(pair)).data_ptr() == pair.data_ptr()
    assert all(stop - start <= 3 for start, stop in ops.rows())


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tiled_matvec_and_adjoint_preserve_valencies(kind, dtype):
    backend, dense, labels, _, node_labels = _case(kind)
    ops = PairStructure(backend, row_chunk_size=2)
    torch.manual_seed(73)
    pair = torch.randn(ops.pair_state_count, 3, dtype=dtype, requires_grad=True)
    node = torch.randn(ops.node_state_count, 3, dtype=dtype, requires_grad=True)
    # Select one representative per node orbit, so the oracle differentiates
    # one output per stored value, with no unwanted orbit-size factor.
    node_reps = torch.tensor([int((node_labels == i).nonzero()[0]) for i in range(len(node))])
    expected = dense.matvec(pair[labels], node[node_labels])[node_reps]
    gradient = torch.randn_like(expected)
    torch.testing.assert_close(ops.matvec(pair, node), expected)
    expected_grads = torch.autograd.grad(expected, (pair, node), gradient)
    actual_grads = ops.matvec_vjp(pair, node, gradient)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference)


def test_replay_only_saves_the_channel_stripe_and_forward_saves_nothing():
    backend, _, _, _, _ = _case("fourier")
    parent = torch.randn(backend.pair_state_count, 17, dtype=torch.float64, requires_grad=True)
    left, right = parent[:, :2], parent[:, 3:5]
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        product_forward(backend, left, right)
    assert saved == []
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        product_vjp(backend, left, right, torch.ones_like(left))
    assert saved == [left.shape, right.shape]
    assert parent.grad is None


@pytest.mark.parametrize("order", [0, 1])
def test_empty_and_singleton_structure_and_products(order):
    graph = index_graph([], nodes=range(order))
    backend = build_line_backend(graph, depth=0)
    ops = PairStructure(backend, row_chunk_size=1)
    pair = torch.ones(order**2, 2, dtype=torch.float64)
    node = torch.ones(order, 2, dtype=torch.float64)
    torch.testing.assert_close(ops.pair_summary(pair), torch.tensor([order, order, 0, 0]).double())
    torch.testing.assert_close(product_forward(backend, pair, pair), pair)
    left, right = product_vjp(backend, pair, pair, pair)
    torch.testing.assert_close(left, pair)
    torch.testing.assert_close(right, pair)
    torch.testing.assert_close(ops.matvec(pair, node), node)


def test_invalid_backend_and_flat_shapes_fail_clearly():
    with pytest.raises(TypeError, match="dense, orbital, or Fourier"):
        PairStructure(object())
    backend, _, _, _, _ = _case("dense")
    with pytest.raises(ValueError, match="row_chunk_size"):
        PairStructure(backend, 0)
    ops = PairStructure(backend)
    with pytest.raises(ValueError, match="flat pair tensor"):
        ops.native(torch.ones(backend.order, backend.order, 2))
    with pytest.raises(ValueError, match="outside"):
        ops.relation_codes(-1, 1, "cpu")
    with pytest.raises(ValueError, match="outside"):
        ops.relation_codes_at(torch.tensor([backend.pair_state_count]), "cpu")
