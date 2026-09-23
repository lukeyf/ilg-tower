"""Independent dense parity for the optional real F2-character backend."""

# ruff: noqa: E402
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from experiments.brec.audit_cfi_cycle_wht import spatial_orbital_indices
from ilg_tower.graphs import GraphResourceError, index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.fourier_backend import (
    build_fourier_backend,
    cfi_root_generators,
    fourier_cache_path,
)
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, build_line_backend


def _k4():
    graph = index_graph([(a, b) for a in range(4) for b in range(a + 1, 4)])
    return graph, (np.arange(4) ^ 1, np.arange(4) ^ 2)


def _labels(backend):
    i, j = np.indices((backend.order, backend.order))
    return torch.tensor(spatial_orbital_indices(backend.orbitals, i, j).astype(np.int64))


def _check_primitives(graph, generators, depth):
    backend = build_fourier_backend(
        graph, generators, depth=depth, transform_chunk_entries=8, product_channel_chunk=1
    )
    dense = build_line_backend(graph, depth=depth)
    labels = _labels(backend)
    nodes = torch.tensor(backend.orbitals.point_orbits.point_orbit_labels.astype(np.int64))
    torch.manual_seed(137 + depth)
    x = torch.randn(backend.pair_state_count, 3, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    h = torch.randn(backend.node_state_count, 3, dtype=torch.float64, requires_grad=True)
    xd, yd, hd = x[labels], y[labels], h[nodes]
    torch.testing.assert_close(backend.from_fourier(backend.to_fourier(x)), x)
    torch.testing.assert_close(backend.to_fourier(backend.from_fourier(x)), x)
    comparisons = [
        (backend.matmul(x, y)[labels], dense.matmul(xd, yd)),
        (backend.transpose(x)[labels], dense.transpose(xd)),
        (backend.diagonal(x)[nodes], dense.diagonal(xd)),
        (backend.diagonal_embed(h)[labels], dense.diagonal_embed(hd)),
        (backend.matvec(x, h)[nodes], dense.matvec(xd, hd)),
        (backend.pair_pool(x), dense.pair_pool(xd)),
        (backend.node_pool(h), dense.node_pool(hd)),
    ]
    torch.testing.assert_close(
        backend.atomic_features(dtype=torch.float64, device="cpu")[labels],
        dense.atomic_features(dtype=torch.float64, device="cpu"),
    )
    torch.testing.assert_close(
        backend.diagonal_mask(dtype=torch.float64, device="cpu")[labels],
        dense.diagonal_mask(dtype=torch.float64, device="cpu"),
    )
    for actual, expected in comparisons:
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    actual_loss = sum(v.square().sum() for v, _ in comparisons)
    expected_loss = sum(v.square().sum() for _, v in comparisons)
    actual_grad = torch.autograd.grad(actual_loss, (x, y, h), retain_graph=True)
    expected_grad = torch.autograd.grad(expected_loss, (x, y, h))
    for actual, expected in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-9)
    return backend


@pytest.mark.parametrize("depth", range(4))
def test_every_primitive_and_gradient_at_depth_zero_to_three(depth):
    graph, actions = _k4()
    _check_primitives(graph, actions, depth)


def test_unequal_stabilizers_and_asymmetric_pair_features():
    graph = index_graph([(0, 1), (0, 2), (1, 2), (2, 3)], nodes=range(5))
    backend = _check_primitives(graph, [np.array([1, 0, 2, 3, 4])], 1)
    assert len(set(backend.stabilizer_orders)) == 2
    assert np.any(backend.transpose_indices != np.arange(backend.pair_state_count))


@pytest.mark.parametrize("order", (0, 1, 3))
def test_empty_singleton_and_trivial_action(order):
    graph = index_graph([], nodes=range(order))
    _check_primitives(graph, [], 0)


def test_disappearing_path():
    graph = index_graph([(0, 1)])
    backend = build_fourier_backend(graph, [np.array([1, 0])], depth=3)
    assert backend.order == 0 and backend.pair_state_count == 0
    x = torch.empty(0, 2, requires_grad=True)
    backend.matmul(x, x).sum().backward()
    assert x.grad.shape == x.shape


def test_gradcheck_and_bounded_saved_state():
    graph, actions = _k4()
    backend = build_fourier_backend(
        graph, actions, depth=1, transform_chunk_entries=4, product_channel_chunk=1
    )
    x = torch.randn(backend.pair_state_count, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    for fn, args in (
        (backend.to_fourier, (x,)),
        (backend.from_fourier, (x,)),
        (backend.matmul, (x, y)),
    ):
        assert torch.autograd.gradcheck(fn, args, atol=1e-6, rtol=1e-5)
    saved = []

    def pack(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        backend.matmul(x, y).sum().backward()
    assert saved == [tuple(x.shape), tuple(y.shape)]


@pytest.mark.parametrize("encoder_cls", (PPGNPlusPlusEncoder, G2N2Encoder))
@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("checkpoint", (False, True))
def test_complete_backbone_output_and_parameter_gradients(encoder_cls, depth, checkpoint):
    graph, actions = _k4()
    fourier = build_fourier_backend(
        graph, actions, depth=depth, transform_chunk_entries=8, product_channel_chunk=1
    )
    dense = build_line_backend(graph, depth=depth)
    torch.manual_seed(234)
    model = encoder_cls(hidden_dim=3, output_dim=4, layers=2, checkpoint_layers=checkpoint).double()
    reference = deepcopy(model)
    output, expected = model(fourier), reference(dense)
    torch.testing.assert_close(output, expected, atol=1e-8, rtol=1e-8)
    output.square().sum().backward()
    expected.square().sum().backward()
    for (name, parameter), (other, target) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == other
        if parameter.grad is None or target.grad is None:
            assert parameter.grad is target.grad
        else:
            torch.testing.assert_close(parameter.grad, target.grad, atol=2e-7, rtol=1e-7, msg=name)


def test_cache_binding_checksum_and_generator_basis(tmp_path):
    graph, actions = _k4()
    first = build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path)
    second = build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path)
    assert not first.cache_hit and second.cache_hit
    torch.testing.assert_close(
        first.matmul(
            first.atomic_features(dtype=torch.float64, device="cpu"),
            first.atomic_features(dtype=torch.float64, device="cpu"),
        ),
        second.matmul(
            second.atomic_features(dtype=torch.float64, device="cpu"),
            second.atomic_features(dtype=torch.float64, device="cpu"),
        ),
    )
    assert fourier_cache_path(tmp_path, graph, actions, depth=2) != fourier_cache_path(
        tmp_path, graph, actions[::-1], depth=2
    )
    path = fourier_cache_path(tmp_path, graph, actions, depth=2)
    with np.load(path, allow_pickle=False) as stored:
        arrays = {k: stored[k] for k in stored.files}
    arrays["atomic"][0] = (arrays["atomic"][0] + 1) % 3
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="payload digest"):
        build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path)


@pytest.mark.parametrize("source", ["graphs.py", "neural/matrix_backend.py"])
def test_cache_rebuilds_after_shared_preparation_source_edit(tmp_path, monkeypatch, source):
    import ilg_tower

    graph, actions = _k4()
    original = build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path)
    original_path = fourier_cache_path(tmp_path, graph, actions, depth=2)
    edited = Path(ilg_tower.__file__).parent / source
    read_bytes = Path.read_bytes

    def source_bytes(path):
        data = read_bytes(path)
        return data + b"\n# preparation edit\n" if path == edited else data

    # Simulate a source edit without modifying the installed package or checkout.
    monkeypatch.setattr(Path, "read_bytes", source_bytes)
    assert fourier_cache_path(tmp_path, graph, actions, depth=2) != original_path
    rebuilt = build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path)
    assert not rebuilt.cache_hit
    assert build_fourier_backend(graph, actions, depth=2, cache_dir=tmp_path).cache_hit
    np.testing.assert_array_equal(rebuilt.atomic, original.atomic)


def test_unsupported_actions_and_resource_guards():
    graph, actions = _k4()
    with pytest.raises(ValueError, match="involutions"):
        build_fourier_backend(graph, [np.array([1, 2, 0, 3])], depth=0)
    with pytest.raises(ValueError, match="commute"):
        build_fourier_backend(graph, [np.array([1, 0, 2, 3]), np.array([2, 1, 0, 3])], depth=0)
    with pytest.raises(ValueError, match="preserve"):
        build_fourier_backend(index_graph([(0, 1)], nodes=range(3)), [np.array([0, 2, 1])], depth=0)
    with pytest.raises(GraphResourceError, match="max_orbitals"):
        build_fourier_backend(
            graph, actions, depth=3, limits=replace(MatrixBackendLimits(), max_orbitals=1)
        )
    with pytest.raises(GraphResourceError, match="CPU budget"):
        build_fourier_backend(
            graph, actions, depth=3, limits=replace(MatrixBackendLimits(), max_cpu_plan_bytes=1)
        )
    backend = build_fourier_backend(graph, actions, depth=2)
    estimate = backend.memory_estimate(8, 4, checkpoint_layers=True)
    assert estimate["largest_character_block"] > 0
    assert estimate["product_multiply_adds_per_channel"] == sum(
        len(s) ** 3 for s in backend.layout.supports
    )


@pytest.mark.parametrize("depth", range(4))
def test_actual_cfi_k4_action_dense_product(depth):
    import networkx as nx

    from experiments.brec.audit_cfi_cycle_wht import cycle_basis_masks, root_cycle_permutation
    from ilg_tower.symmetry.cfi import standard_cfi_with_coordinates

    generated, coordinates, edges = standard_cfi_with_coordinates(
        nx.complete_graph(4), twisted=False
    )
    graph = index_graph(generated.edges(), nodes=range(len(generated)))
    actions = tuple(
        root_cycle_permutation(coordinates, edges, mask) for mask in cycle_basis_masks(4, edges)
    )
    # Full CFI(K4) exercises a nonfree action and distinct point fibres.
    _check_primitives(graph, actions, depth)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_product_and_first_order_gradient():
    graph, actions = _k4()
    backend = build_fourier_backend(graph, actions, depth=2)
    x = torch.randn(backend.pair_state_count, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    xc, yc = x.detach().cuda().requires_grad_(), y.detach().cuda().requires_grad_()
    result, reference = backend.matmul(xc, yc), backend.matmul(x, y)
    torch.testing.assert_close(result.cpu(), reference)
    result.square().sum().backward()
    reference.square().sum().backward()
    torch.testing.assert_close(xc.grad.cpu(), x.grad)
    torch.testing.assert_close(yc.grad.cpu(), y.grad)


def test_manifest_action_binding_without_isomorphism_search():
    import json
    from pathlib import Path

    from ilg_tower.symmetry.cfi import CFI_BASE_GRAPH6, decode_graph6, standard_cfi_with_coordinates

    manifest = (
        Path(__file__).resolve().parents[1]
        / "src/ilg_tower/symmetry/cfi_coordinates.json"
    )
    entry = next(
        e for e in json.loads(manifest.read_text())["entries"] if e["index"] == 320
    )
    for side in ("left", "right"):
        generated, _, _ = standard_cfi_with_coordinates(
            decode_graph6(CFI_BASE_GRAPH6[320]), twisted=side == "right"
        )
        key = "generated_even_to_brec_left" if side == "left" else "generated_odd_to_brec_right"
        mapping = entry["coordinate_bijections"][key]["generated_to_dataset"]
        graph = index_graph(
            [(mapping[a], mapping[b]) for a, b in generated.edges()], nodes=range(len(mapping))
        )
        actions = cfi_root_generators(320, side, graph)
        assert actions
        build_fourier_backend(graph, actions, depth=1)
        with pytest.raises(ValueError, match="indexed CFI root"):
            cfi_root_generators(320, side, index_graph([], nodes=range(graph.order)))


def test_cached_plan_respects_new_carrier_and_predecessor_caps(tmp_path):
    graph, actions = _k4()
    build_fourier_backend(graph, actions, depth=3, cache_dir=tmp_path)
    for limits, message in (
        (replace(MatrixBackendLimits(), max_tower_vertices=5), "max_tower_vertices"),
        (replace(MatrixBackendLimits(), max_tower_edges=20), "max_tower_edges"),
    ):
        with pytest.raises(GraphResourceError, match=message):
            build_fourier_backend(graph, actions, depth=3, limits=limits, cache_dir=tmp_path)
