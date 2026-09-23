"""Exact matrix-program primitives on dense and fixed orbital carriers."""

# ruff: noqa: E402 -- optional dependencies checked before neural imports.

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, index_graph, line_graph_once
from ilg_tower.neural.matrix_backend import (
    DensePairBackend,
    MatrixBackendLimits,
    OrbitalPairBackend,
    build_line_backend,
    load_backend,
    root_graph_digest,
    save_backend,
)


def _cycle(order=5):
    return index_graph([(i, (i + 1) % order) for i in range(order)])


def _root_backends(kind="cyclic"):
    graph = _cycle()
    actions = [] if kind == "trivial" else [np.roll(np.arange(5), -1)]
    if kind == "dihedral":
        actions.append(np.arange(5)[::-1])
    limits = MatrixBackendLimits(target_batch_size=2, replacement_chunk_size=2)
    orbital = OrbitalPairBackend.from_generators(graph, actions, limits=limits)
    dense = build_line_backend(graph, depth=0, kind="dense", limits=limits)
    return dense, orbital


def _dense_labels(backend):
    if hasattr(backend.provider, "labels"):
        return torch.from_numpy(backend.provider.labels.astype(np.int64))
    provider = backend.provider
    order = backend.order
    result = np.empty((order, order), dtype=np.int64)
    # relation(i,j) is obtained by transporting i to its orbit base.
    for i in range(order):
        if hasattr(provider, "images"):
            mapped = provider.images(provider.transporters[i], np.arange(order))
        else:
            ends = provider.parent.endpoints
            mapped = provider.lookup(
                provider.transporters[i, ends[:, 0]], provider.transporters[i, ends[:, 1]]
            )
        result[i] = provider.relation_by_source[provider.point_sources[i], mapped]
    return torch.from_numpy(result)


def _node_labels(backend, labels):
    mapping = {int(pair): point for point, pair in enumerate(backend.diagonal_indices)}
    return torch.tensor([mapping[int(value)] for value in labels.diag()], dtype=torch.long)


def _assert_primitives_and_gradients(dense, orbital):
    torch.manual_seed(521 + dense.order)
    labels = _dense_labels(orbital)
    nodes = _node_labels(orbital, labels)
    q, p, channels = orbital.pair_state_count, orbital.node_state_count, 3
    left = torch.randn((q, channels), dtype=torch.float64, requires_grad=True)
    right = torch.randn((q, channels), dtype=torch.float64, requires_grad=True)
    node = torch.randn((p, channels), dtype=torch.float64, requires_grad=True)
    dense_left, dense_right, dense_node = left[labels], right[labels], node[nodes]
    kwargs = {"dtype": torch.float64, "device": "cpu"}
    torch.testing.assert_close(
        orbital.atomic_features(**kwargs)[labels], dense.atomic_features(**kwargs)
    )
    torch.testing.assert_close(
        orbital.diagonal_mask(**kwargs)[labels], dense.diagonal_mask(**kwargs)
    )
    torch.testing.assert_close(
        orbital.node_ones(channels, **kwargs)[nodes], dense.node_ones(channels, **kwargs)
    )

    pairs = [
        (orbital.matmul(left, right), dense.matmul(dense_left, dense_right)),
        (orbital.transpose(left), dense.transpose(dense_left)),
        (orbital.diagonal_embed(node), dense.diagonal_embed(dense_node)),
    ]
    node_outputs = [
        (orbital.diagonal(left), dense.diagonal(dense_left)),
        (orbital.matvec(left, node), dense.matvec(dense_left, dense_node)),
    ]
    orbital_loss = left.sum() * 0 + right.sum() * 0 + node.sum() * 0
    dense_loss = left.sum() * 0 + right.sum() * 0 + node.sum() * 0
    for compressed, expanded in pairs:
        torch.testing.assert_close(compressed[labels], expanded, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(orbital.pair_pool(compressed), dense.pair_pool(expanded))
        orbital_loss = orbital_loss + orbital.pair_pool(compressed.square()).sum()
        dense_loss = dense_loss + dense.pair_pool(expanded.square()).sum()
    for compressed, expanded in node_outputs:
        torch.testing.assert_close(compressed[nodes], expanded, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(orbital.node_pool(compressed), dense.node_pool(expanded))
        orbital_loss = orbital_loss + orbital.node_pool(compressed.square()).sum()
        dense_loss = dense_loss + dense.node_pool(expanded.square()).sum()
    actual = torch.autograd.grad(orbital_loss, (left, right, node), retain_graph=True)
    expected = torch.autograd.grad(dense_loss, (left, right, node))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("kind", ("trivial", "cyclic", "dihedral"))
def test_every_primitive_and_gradient_on_arbitrary_orbit_constant_features(kind):
    dense, orbital = _root_backends(kind)
    _assert_primitives_and_gradients(dense, orbital)
    if kind == "trivial":
        assert orbital.pair_state_count == 25
    elif kind == "cyclic":
        assert orbital.pair_state_count == 5
        assert not np.array_equal(orbital.transpose_indices, np.arange(5))
    else:
        assert orbital.pair_state_count == 3


@pytest.mark.parametrize("depth", range(4))
def test_streamed_endpoint_backend_matches_dense_with_multiple_node_fibers(depth):
    pytest.importorskip("pynauty")
    graph = index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)], nodes=range(6))
    limits = MatrixBackendLimits(target_batch_size=2, replacement_chunk_size=3)
    dense = build_line_backend(graph, depth=depth, kind="dense", limits=limits)
    orbital = build_line_backend(graph, depth=depth, kind="orbital", limits=limits)
    assert orbital.node_state_count > 1
    assert dense.root_digest == orbital.root_digest == root_graph_digest(graph)
    assert dense.depth == orbital.depth == depth
    _assert_primitives_and_gradients(dense, orbital)


@pytest.mark.parametrize("order", (0, 1))
def test_empty_and_singleton_all_primitives_and_gradients(order):
    graph = index_graph([], nodes=range(order))
    orbital = OrbitalPairBackend.from_generators(graph, [])
    dense = build_line_backend(graph, depth=0)
    _assert_primitives_and_gradients(dense, orbital)


def test_empty_disappeared_line_preserves_factory_provenance():
    graph = index_graph([(0, 1)])
    backend = build_line_backend(graph, depth=3, kind="orbital")
    assert backend.order == 0
    assert backend.depth == 3
    assert backend.root_digest == root_graph_digest(graph)


def test_product_gradcheck_and_only_operand_states_saved_for_backward():
    _, backend = _root_backends("cyclic")
    left = torch.randn((5, 2), dtype=torch.float64, requires_grad=True)
    right = torch.randn((5, 2), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(backend.matmul, (left, right), atol=1e-6, rtol=1e-5)
    saved_shapes = []

    def pack(value):
        saved_shapes.append(tuple(value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        backend.matmul(left, right).sum().backward()
    assert saved_shapes == [(5, 2), (5, 2)]


def test_limits_invalid_generators_and_shape_contracts():
    graph = index_graph([(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="automorphism"):
        OrbitalPairBackend.from_generators(graph, [np.array([1, 0, 2])])
    with pytest.raises(GraphResourceError, match="max_root_pair_states"):
        OrbitalPairBackend.from_generators(
            graph, [], limits=MatrixBackendLimits(max_root_pair_states=2)
        )
    with pytest.raises(GraphResourceError, match="max_orbitals"):
        OrbitalPairBackend.from_generators(graph, [], limits=MatrixBackendLimits(max_orbitals=2))
    with pytest.raises(GraphResourceError, match="max_order"):
        build_line_backend(graph, depth=0, limits=MatrixBackendLimits(max_dense_order=1))
    _, backend = _root_backends()
    with pytest.raises(ValueError, match="matching channels"):
        backend.matmul(torch.ones((5, 2)), torch.ones((5, 3)))
    with pytest.raises(ValueError, match="shape"):
        backend.diagonal(torch.ones((4, 2)))
    backend.limits = replace(backend.limits, preferred_device_bytes=100, hard_device_bytes=200)
    with pytest.raises(GraphResourceError, match="hard device"):
        backend.matmul(torch.ones((5, 4)), torch.ones((5, 4)))
    with pytest.raises(GraphResourceError, match="hard device"):
        backend.check_training_budget(32, 4)


def test_training_estimate_and_pair_product_chunk_bounds():
    _, backend = _root_backends()
    estimate = backend.check_training_budget(32, 4)
    assert estimate["one_pair_state_bytes"] == 5 * 32 * 4
    assert estimate["within_preferred_budget"]
    assert estimate["cpu_plan_bytes"] == backend.cpu_plan_bytes
    visited = 0
    for start, stop, a, b in backend._chunks(torch.ones((5, 3))):
        assert stop - start <= 2
        assert a.shape == b.shape
        assert a.shape[1] <= 2
        visited += a.numel()
    assert visited == backend.order * backend.pair_state_count


def test_non_graph_relations_are_rejected():
    with pytest.raises(ValueError, match="finite simple graph"):
        DensePairBackend(torch.zeros((2, 2), dtype=torch.long))


@pytest.mark.parametrize("kind,depth", (("dense", 0), ("orbital", 0), ("orbital", 2)))
def test_portable_plan_cache_roundtrip_and_factory_hit(tmp_path, monkeypatch, kind, depth):
    import ilg_tower.neural.matrix_backend as module

    graph = _cycle()
    first = build_line_backend(graph, depth=depth, kind=kind, cache_dir=tmp_path)
    path = next(tmp_path.glob("*.npz"))
    loaded = load_backend(path, expected_root_digest=root_graph_digest(graph), expected_depth=depth)
    assert loaded.depth == depth
    assert loaded.root_digest == first.root_digest
    torch.manual_seed(17)
    shape = (first.order, first.order, 3) if kind == "dense" else (first.pair_state_count, 3)
    left, right = torch.randn(shape, dtype=torch.float64), torch.randn(shape, dtype=torch.float64)
    torch.testing.assert_close(first.matmul(left, right), loaded.matmul(left, right))

    def forbidden(*args, **kwargs):
        raise AssertionError("a cache hit must not repeat structural preparation")

    monkeypatch.setattr(module, "_build_line_backend", forbidden)
    cached = build_line_backend(graph, depth=depth, kind=kind, cache_dir=tmp_path)
    assert not first.cache_hit and cached.cache_hit
    torch.testing.assert_close(cached.matmul(left, right), first.matmul(left, right))
    with pytest.raises(ValueError, match="root digest"):
        load_backend(path, expected_root_digest="different")
    with pytest.raises(ValueError, match="depth"):
        load_backend(path, expected_depth=depth + 1)


def test_plan_cache_is_rebuilt_after_a_source_edit(tmp_path, monkeypatch):
    import ilg_tower.neural.matrix_backend as module

    graph = _cycle()
    assert not build_line_backend(graph, depth=1, cache_dir=tmp_path).cache_hit
    assert build_line_backend(graph, depth=1, cache_dir=tmp_path).cache_hit
    monkeypatch.setattr(module, "_source_digest", lambda: "0" * 64)
    assert not build_line_backend(graph, depth=1, cache_dir=tmp_path).cache_hit
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_cache_checksum_and_empty_carrier(tmp_path):
    path = tmp_path / "empty.npz"
    empty = OrbitalPairBackend.from_generators(index_graph([]), [])
    save_backend(empty, path)
    assert load_backend(path).order == 0
    normal = OrbitalPairBackend.from_generators(_cycle(), [])
    save_backend(normal, path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["weights"][0] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        load_backend(path)


def _generated_group(generators, order):
    identity = tuple(range(order))
    group = {identity}
    queue = [identity]
    for current in queue:
        for generator in generators:
            image = tuple(current[int(value)] for value in generator)
            if image not in group:
                group.add(image)
                queue.append(image)
    return group


@pytest.mark.parametrize("depth", (1, 2, 3))
def test_colored_ancestry_gadget_gives_exact_root_stabilizer_with_shared_ancestors(depth):
    from itertools import permutations

    from experiments.brec.audit_orbital_depth import _lift_generators_to_edges
    from ilg_tower.neural.matrix_backend import _ancestry_stabilizer

    graph = index_graph([(i, j) for i in range(4) for j in range(i + 1, 4)])
    tower = [graph]
    for _ in range(1, depth):
        tower.append(line_graph_once(tower[-1]))
    for target in {0, tower[-1].edge_count // 2, tower[-1].edge_count - 1}:
        expected = set()
        for raw in permutations(range(4)):
            lifted = (np.asarray(raw),)
            for parent in tower:
                lifted = _lift_generators_to_edges(parent, lifted)
            if int(lifted[0][target]) == target:
                expected.add(raw)
        observed = _generated_group(_ancestry_stabilizer(tuple(tower), target), graph.order)
        assert observed == expected


def test_predecessor_route_remains_available_and_matches_root_lifted_execution(tmp_path):
    graph = index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)])
    direct = build_line_backend(graph, depth=3, kind="dense")
    for preparation in ("root_lifted", "predecessor"):
        backend = build_line_backend(
            graph, depth=3, kind="orbital", orbital_preparation=preparation, cache_dir=tmp_path
        )
        _assert_primitives_and_gradients(direct, backend)
        loaded = build_line_backend(
            graph, depth=3, kind="orbital", orbital_preparation=preparation, cache_dir=tmp_path
        )
        _assert_primitives_and_gradients(direct, loaded)


def test_root_ancestry_expansion_is_bounded_even_when_triangle_carriers_stay_small():
    with pytest.raises(GraphResourceError, match="ancestry expansion"):
        build_line_backend(
            _cycle(3),
            depth=30,
            kind="orbital",
            limits=MatrixBackendLimits(max_cpu_plan_bytes=1_000_000),
        )


def test_checkpoint_budget_tracks_saved_inputs_masks_and_one_live_layer():
    _, backend = _root_backends()
    ordinary = backend.memory_estimate(16, 4)
    checkpointed = backend.check_training_budget(16, 4, checkpoint_layers=True)
    assert checkpointed["checkpoint_layers"]
    assert checkpointed["checkpoint_input_estimate_bytes"] > 0
    assert checkpointed["readout_mask_estimate_bytes"] > 0
    assert checkpointed["live_layer_reserve_bytes"] > 0
    assert checkpointed["estimated_device_bytes"] < ordinary["estimated_device_bytes"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this host")
def test_cuda_streamed_forward_backward_parity():
    dense, backend = _root_backends("cyclic")
    labels = _dense_labels(backend).cuda()
    left = torch.randn((5, 3), dtype=torch.float64, device="cuda", requires_grad=True)
    right = torch.randn((5, 3), dtype=torch.float64, device="cuda", requires_grad=True)
    actual = backend.matmul(left, right)
    expected = dense.matmul(left[labels], right[labels])
    torch.testing.assert_close(actual[labels], expected, rtol=1e-10, atol=1e-10)
    a = torch.autograd.grad(backend.pair_pool(actual.square()).sum(), (left, right))
    b = torch.autograd.grad(dense.pair_pool(expected.square()).sum(), (left, right))
    for value, reference in zip(a, b, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-9, atol=1e-9)
