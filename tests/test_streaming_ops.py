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


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier", "relabelled-fourier"])
def test_diagonal_selection_matches_atomic_codes_without_reading_them(kind, monkeypatch):
    backend, _, _, _, _ = _case("fourier" if kind == "relabelled-fourier" else kind)
    if kind == "relabelled-fourier":
        from ilg_tower.neural.relabel_fourier import FourierRelabelFamily

        root = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
        permutation = np.array([4, 2, 0, 1, 3])
        relabelled = index_graph(
            [(int(permutation[i]), int(permutation[j])) for i, j in root.iter_edges()],
            nodes=range(5),
        )
        backend = FourierRelabelFamily(backend, root).relabel(relabelled, permutation)
    ops = PairStructure(backend, row_chunk_size=3)
    expected = []
    for start, stop in ops.rows():
        codes = ops.relation_codes(start, stop, "cpu")
        expected.append((torch.nonzero(codes == 0).flatten(), torch.nonzero(codes != 0).flatten()))

    def forbidden(*args, **kwargs):
        raise AssertionError("diagonal selection must not recompute adjacency relations")

    monkeypatch.setattr(ops, "relation_codes", forbidden)
    for (start, stop), (diagonal, off_diagonal) in zip(ops.rows(), expected, strict=True):
        actual = ops.diagonal_selection(start, stop, "cpu")
        torch.testing.assert_close(actual[0], diagonal, rtol=0, atol=0)
        torch.testing.assert_close(actual[1], off_diagonal, rtol=0, atol=0)
        for dtype in (torch.float32, torch.float64):
            mask = torch.zeros(stop - start, 1, dtype=dtype)
            mask[diagonal] = 1
            torch.testing.assert_close(ops.diagonal(start, stop, mask), mask, rtol=0, atol=0)


def test_all_offdiagonal_selection_reuses_only_a_bounded_tile_index():
    graph = index_graph([], nodes=range(10))
    ops = PairStructure(build_line_backend(graph, depth=0), row_chunk_size=4)
    diagonal, first = ops.diagonal_selection(1, 5, "cpu")
    assert diagonal.numel() == 0
    _, second = ops.diagonal_selection(5, 9, "cpu")
    assert first.data_ptr() == second.data_ptr()
    _, shorter = ops.diagonal_selection(6, 8, "cpu")
    assert first.data_ptr() == shorter.data_ptr()
    assert sum(value.numel() for value in ops._row_index_cache.values()) <= 4
    with pytest.raises(ValueError, match="configured row tile"):
        ops.diagonal_selection(0, 100, "cpu")


@pytest.mark.parametrize("order", [0, 1])
def test_diagonal_selection_empty_and_singleton(order):
    ops = PairStructure(
        build_line_backend(index_graph([], nodes=range(order)), depth=0), row_chunk_size=1
    )
    diagonal, off_diagonal = ops.diagonal_selection(0, order, "cpu")
    torch.testing.assert_close(diagonal, torch.arange(order), rtol=0, atol=0)
    assert off_diagonal.numel() == 0


@pytest.mark.parametrize("kind", ["dense", "orbital", "fourier", "relabelled-fourier"])
def test_atomic_cache_preserves_codes_and_constructs_each_tile_once(kind, monkeypatch):
    import gc
    import weakref

    backend, _, _, _, _ = _case("fourier" if kind == "relabelled-fourier" else kind)
    if kind == "relabelled-fourier":
        from ilg_tower.neural.relabel_fourier import FourierRelabelFamily

        root = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
        p = np.array([4, 2, 0, 1, 3])
        mapped = index_graph(np.sort(p[root.endpoints], axis=1).tolist(), nodes=range(5))
        backend = FourierRelabelFamily(backend, root).relabel(mapped, p)
    reference = PairStructure(backend, row_chunk_size=3)
    expected = torch.cat([reference.relation_codes(a, b, "cpu") for a, b in reference.rows()])
    ops = PairStructure(backend, row_chunk_size=3, cache_relation_codes=True)
    calls, original = [], ops._uncached_relation_codes

    def counted(start, stop, device, original=original):
        calls.append((start, stop))
        return original(start, stop, device)

    monkeypatch.setattr(ops, "_uncached_relation_codes", counted)
    for _ in range(3):
        actual = torch.cat([ops.relation_codes(a, b, "cpu") for a, b in ops.rows()])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    transpose = torch.cat([ops.transpose_indices(a, b, "cpu") for a, b in ops.rows()])
    torch.testing.assert_close(
        ops.relation_codes_at(transpose, "cpu"), expected[transpose], rtol=0, atol=0
    )
    # Equality and adjacency are symmetric even when the orbital index changes.
    torch.testing.assert_close(expected[transpose], expected, rtol=0, atol=0)
    assert calls == list(ops.rows())
    assert ops._relation_code_cache.dtype == torch.uint8
    assert ops._relation_code_cache.untyped_storage().nbytes() == backend.pair_state_count
    assert reference._relation_code_cache is None
    cached = weakref.ref(ops._relation_code_cache)
    # The cache belongs to the execution, never to its backend or cohort view.
    monkeypatch.undo()
    del counted, original, ops
    gc.collect()
    assert cached() is None


def test_atomic_cache_hard_bound_falls_back_without_allocation(monkeypatch):
    from ilg_tower.neural import streaming_ops

    backend, _, _, _, _ = _case("fourier")
    monkeypatch.setattr(streaming_ops, "MAX_ATOMIC_CACHE_BYTES", backend.pair_state_count - 1)
    ops = PairStructure(backend, row_chunk_size=3, cache_relation_codes=True)
    expected = PairStructure(backend).relation_codes(0, 3, "cpu")
    torch.testing.assert_close(ops.relation_codes(0, 3, "cpu"), expected, rtol=0, atol=0)
    assert ops._relation_code_cache is None
