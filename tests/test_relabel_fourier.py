"""Independent dense/fresh-plan checks for shared Fourier relabel families."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from experiments.brec.audit_cfi_cycle_wht import spatial_orbital_indices
from ilg_tower.graphs import GraphResourceError, IndexedGraph, index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.fourier_backend import build_fourier_backend
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest
from ilg_tower.neural.relabel_fourier import FourierRelabelFamily
from ilg_tower.neural.streaming_executor import execute_streaming
from ilg_tower.neural.streaming_ops import PairStructure, product_forward, product_vjp


def _fixture(depth=3):
    graph = index_graph(
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (0, 4), (1, 4)],
        nodes=range(6),
    )
    generators = (np.array([1, 0, 2, 3, 4, 5]), np.array([0, 1, 3, 2, 4, 5]))
    base = build_fourier_backend(
        graph, generators, depth=depth, transform_chunk_entries=64, product_channel_chunk=1
    )
    family = FourierRelabelFamily(base, graph)
    permutation = np.array([5, 0, 4, 1, 3, 2])
    relabelled = IndexedGraph(graph.order, np.sort(permutation[graph.endpoints], axis=1))
    view = family.relabel(relabelled, permutation)
    actions = tuple(permutation[g[np.argsort(permutation)]] for g in generators)
    fresh = build_fourier_backend(
        relabelled, actions, depth=depth, transform_chunk_entries=64, product_channel_chunk=1
    )
    dense = build_line_backend(relabelled, depth=depth)
    return graph, generators, family, permutation, relabelled, view, fresh, dense


@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_gauges_atomic_coordinates_and_replacement_rows_match_actual_relabel(depth):
    _, _, family, _, graph, view, fresh, dense = _fixture(depth)
    i, j = np.indices((view.order, view.order))
    labels = view.carrier_pair_indices(i, j).astype(np.int64)
    fresh_labels = spatial_orbital_indices(fresh.orbitals, i, j).astype(np.int64)
    codes = view.relation_codes_at(np.arange(view.pair_state_count))
    np.testing.assert_array_equal(codes[labels], dense.relations.numpy())
    np.testing.assert_array_equal(codes[labels], fresh.atomic[fresh_labels])
    reps = view.carrier_representatives(np.arange(view.pair_state_count))
    np.testing.assert_array_equal(labels[reps], np.arange(view.pair_state_count))
    sample = np.arange(min(7, view.pair_state_count))
    first, second = view.provider.rows(sample, 0, view.order)
    np.testing.assert_array_equal(first, labels[reps[0][sample, None], np.arange(view.order)])
    np.testing.assert_array_equal(second, labels[np.arange(view.order), reps[1][sample, None]])
    assert view.root_digest == root_graph_digest(graph)
    for field in (
        "weights",
        "sources",
        "targets",
        "valencies",
        "transpose_indices",
        "diagonal_indices",
        "orbitals",
        "layout",
        "transform_plan",
    ):
        assert getattr(view, field) is getattr(family.shared_backend, field)
    with pytest.raises(AttributeError):
        _ = view.atomic
    torch.testing.assert_close(
        view.diagonal_mask(dtype=torch.float64, device="cpu")[:, 0][torch.from_numpy(labels)],
        (dense.relations == 0).double(),
    )
    assert view.relabel_cpu_bytes == 16 * view.order + 10 * view.node_state_count
    assert (
        view.cpu_plan_bytes
        == family.shared_backend.cpu_plan_bytes + family.family_cpu_bytes + view.relabel_cpu_bytes
    )


def test_atomic_hook_and_product_adjoints_equal_dense():
    *_, view, _, dense = _fixture()
    i, j = np.indices((view.order, view.order))
    labels = torch.from_numpy(view.carrier_pair_indices(i, j).astype(np.int64))
    reps = tuple(
        torch.from_numpy(x) for x in view.carrier_representatives(np.arange(view.pair_state_count))
    )
    ops = PairStructure(view, row_chunk_size=29)
    actual_codes = torch.cat([ops.relation_codes(a, b, "cpu") for a, b in ops.rows()])
    torch.testing.assert_close(actual_codes[labels], dense.relations)
    torch.testing.assert_close(
        ops.relation_codes_at(torch.tensor([0, 7, 2]), "cpu"), actual_codes[[0, 7, 2]]
    )
    torch.manual_seed(64)
    x = torch.randn(view.pair_state_count, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    g = torch.randn_like(x)
    expected = dense.matmul(x[labels], y[labels])[reps]
    gradients = torch.autograd.grad(expected, (x, y), g)
    torch.testing.assert_close(product_forward(view, x, y), expected, atol=1e-11, rtol=1e-11)
    for actual, target in zip(product_vjp(view, x, y, g), gradients, strict=True):
        torch.testing.assert_close(actual, target, atol=1e-11, rtol=1e-11)


def _sine(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            _sine(child)


def _model(kind):
    options = dict(hidden_dim=4, output_dim=3, layers=2, normalization="layernorm")
    if kind == "joint":
        return JointILG3Encoder(
            **options,
            activation_name="sine",
            activation_frequency=5,
            residual=True,
            relation_dim=3,
            message_dim=5,
            pair_chunk_size=256,
            replacement_chunk_size=32,
            checkpoint_chunks=False,
        ).double()
    model = {"ppgnpp": PPGNPlusPlusEncoder, "g2n2": G2N2Encoder}[kind](**options).double()
    _sine(model)
    return model


@pytest.mark.parametrize("kind", ["ppgnpp", "g2n2", "joint"])
def test_all_sine5_model_outputs_and_parameter_gradients_match_fresh_and_dense(
    kind, record_property
):
    *_, view, fresh, dense = _fixture()
    torch.manual_seed(77)
    model = _model(kind)
    models = [model, deepcopy(model), deepcopy(model)]
    outputs = [
        execute_streaming(models[0], view, row_chunk_size=23, channel_chunk_size=1),
        execute_streaming(models[1], fresh, row_chunk_size=23, channel_chunk_size=1),
        models[2](dense),
    ]
    cotangent = torch.tensor([0.7, -1.1, 0.4], dtype=torch.float64)
    for output in outputs:
        output.backward(cotangent)
        torch.testing.assert_close(output, outputs[0], atol=1e-8, rtol=1e-8)
    for reference in models[1:]:
        gradient_error_squared = gradient_squared = 0.0
        for (name, actual), (other, expected) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == other
            assert (actual.grad is None) == (expected.grad is None), name
            if actual.grad is not None:
                gradient_error_squared += float((actual.grad - expected.grad).square().sum())
                gradient_squared += float(expected.grad.square().sum())
                torch.testing.assert_close(
                    actual.grad, expected.grad, atol=2e-6, rtol=2e-6, msg=name
                )
        record_property(
            "relative_gradient_l2_fresh"
            if reference is models[1]
            else "relative_gradient_l2_dense",
            (gradient_error_squared / max(gradient_squared, 1e-300)) ** 0.5,
        )


def test_independent_relabelings_use_actual_nonconstant_gauges_and_share_no_predictions():
    graph, _, family, *rest = _fixture()
    views = []
    rng = np.random.default_rng(91)
    for _ in range(32):
        p = rng.permutation(graph.order)
        relabelled = IndexedGraph(graph.order, np.sort(p[graph.endpoints], axis=1))
        views.append(family.relabel(relabelled, p))
    codes = [v.relation_codes_at(np.arange(v.pair_state_count)).tobytes() for v in views]
    assert len(set(codes)) > 1
    assert len({v.root_digest for v in views}) > 1
    assert len({id(v.shared_backend) for v in views}) == 1
    assert all(v._cuda_metadata is None for v in views)
    # The required retained arrays grow with carrier vertices and point orbits,
    # not Q. No output or full atomic vector is retained on any view.
    for view in views:
        own = {
            id(a): a
            for a in vars(view).values()
            if isinstance(a, np.ndarray)
            and all(a is not b for b in vars(family.shared_backend).values())
        }
        assert sum(a.nbytes for a in own.values()) == view.relabel_cpu_bytes
        assert all(not a.flags.writeable for a in own.values())


def test_invalid_bindings_and_small_metadata_budget_fail_before_execution():
    graph, _, family, permutation, target, *_ = _fixture()
    with pytest.raises(ValueError, match="invalid root"):
        family.relabel(target, np.zeros(graph.order, dtype=np.int64))
    with pytest.raises(ValueError, match="does not produce"):
        family.relabel(graph, permutation)
    with pytest.raises(ValueError, match="does not belong"):
        FourierRelabelFamily(family.shared_backend, target)
    from dataclasses import replace

    family.shared_backend.limits = replace(
        family.shared_backend.limits, max_cpu_plan_bytes=family.shared_backend.cpu_plan_bytes
    )
    with pytest.raises(GraphResourceError, match="CPU plan budget"):
        FourierRelabelFamily(family.shared_backend, graph)


def test_views_delegate_to_exactly_one_owner_cuda_cache(monkeypatch):
    _, _, family, _, _, view, *_ = _fixture()
    sentinel = object()
    received = []

    def metadata(value):
        received.append(value)
        return sentinel

    monkeypatch.setattr(family.shared_backend, "_cuda_metadata_for", metadata)
    value = torch.empty(1)
    assert view._cuda_metadata_for(value) is sentinel
    assert view._cuda_metadata_for(value) is sentinel
    assert received == [value, value]
    assert view._cuda_metadata is None


def test_train_cell_releases_cyclic_views_and_both_base_plans_before_return(monkeypatch, tmp_path):
    import gc
    import weakref

    from experiments.neural.train_brec import BrecTrainingConfig, train_cell
    from ilg_tower.neural import relabel_fourier

    base_references = []
    original_family = relabel_fourier.FourierRelabelFamily

    class TrackedFamily(original_family):
        def __init__(self, base_backend, original_root):
            super().__init__(base_backend, original_root)
            base_references.append(weakref.ref(base_backend))

    monkeypatch.setattr(relabel_fourier, "FourierRelabelFamily", TrackedFamily)
    first = index_graph(
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (0, 4), (1, 4)],
        nodes=range(6),
    )
    second = index_graph(
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (0, 4), (1, 4)],
        nodes=range(6),
    )
    actions = (np.array([1, 0, 2, 3, 4, 5]), np.array([0, 1, 3, 2, 4, 5]))
    config = BrecTrainingConfig(
        backbone="ppgnpp",
        backend="fourier",
        depth=1,
        device="cpu",
        dtype="float64",
        loss_dtype="float64",
        hidden_dim=3,
        layers=1,
        relabelings=2,
        batch_graphs=4,
        epochs=1,
        execution="streaming",
        activation_name="sine",
        activation_frequency=5,
        reuse_relabel_plans=True,
    )
    was_enabled = gc.isenabled()
    gc.disable()  # Only train_cell's explicit collection may release its cycles.
    try:
        for cell in range(2):
            result = train_cell(
                first,
                second,
                pair_index=cell,
                config=config,
                cache_dir=tmp_path,
                root_generators=(actions, actions),
            )
            assert result["status"] == "completed", result
            assert result["resident_cpu_plan_bytes"] > 0
            assert len(base_references) == 2 * (cell + 1)
            assert all(reference() is None for reference in base_references)
    finally:
        if was_enabled:
            gc.enable()
