"""Universal-adapter integration with unchanged encoder parameters."""

# ruff: noqa: E402 -- torch is an optional dependency.

from copy import deepcopy
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from ilg_tower.graphs import GraphResourceError, IndexedGraph
from ilg_tower.neural import finite_line_backend as finite_module
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.finite_line_backend import (
    PreparedFiniteRoundBackend,
    build_finite_line_backend,
)
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.matrix_backend import build_line_backend, root_graph_digest
from ilg_tower.neural.universal_adapter import UniversalLineAdapter


@pytest.fixture(autouse=True, scope="module")
def _single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _complete(order):
    return IndexedGraph(order, [(a, b) for a in range(order) for b in range(a + 1, order)])


def _irregular():
    return IndexedGraph(4, [(0, 1), (0, 2), (0, 3), (1, 2)])


def _encoder(kind, layers):
    options = dict(hidden_dim=4, output_dim=3, layers=layers, checkpoint_layers=True)
    if kind == "ppgn":
        return PPGNPlusPlusEncoder(**options).double()
    if kind == "g2":
        return G2N2Encoder(**options).double()
    return JointILG3Encoder(
        **options,
        activation_name="sine",
        activation_frequency=5,
        pair_chunk_size=16,
        replacement_chunk_size=8,
    ).double()


def _outputs_and_gradients_match(actual, expected, model, reference):
    torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-8)
    cotangent = torch.linspace(-0.7, 0.9, actual.numel(), dtype=actual.dtype)
    gradients = torch.autograd.grad((actual * cotangent).sum(), tuple(model.parameters()))
    expected_gradients = torch.autograd.grad(
        (expected * cotangent).sum(), tuple(reference.parameters())
    )
    for actual_gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("mode", ["connected", "general"])
@pytest.mark.parametrize("root,layers", [(_complete(4), 1), (_irregular(), 3)])
def test_r3_adapter_outputs_and_all_parameter_gradients_match_dense(kind, mode, root, layers):
    torch.manual_seed(542)
    encoder = _encoder(kind, layers)
    reference_encoder = deepcopy(encoder)
    original_keys = tuple(encoder.state_dict())
    original_parameters = tuple(id(value) for value in encoder.parameters())
    top = build_finite_line_backend(root, 3, layers, token_chunk_size=7)
    base = build_finite_line_backend(root, 0, layers, token_chunk_size=7)
    dense_top = build_line_backend(root, depth=3, kind="dense")
    dense_base = build_line_backend(root, depth=0, kind="dense")
    assert top.depth == 3 and base.depth == 0
    assert top.root_digest == base.root_digest == root_graph_digest(root)
    assert top.order == dense_top.order
    expected_compiler = (
        "analytic_regular_r3_first_round_v1"
        if layers == 1
        else "bounded_cpu_exact_tuple_histograms_v1"
    )
    assert top.plan.metrics["compiler"] == expected_compiler
    model = UniversalLineAdapter(encoder, 3, mode)
    reference = UniversalLineAdapter(reference_encoder, 3, mode)
    actual = model(root, top, base)
    expected = reference(root, dense_top, dense_base)
    _outputs_and_gradients_match(actual, expected, model, reference)
    assert tuple(encoder.state_dict()) == original_keys
    assert tuple(id(value) for value in encoder.parameters()) == original_parameters
    assert tuple(model.state_dict()) == tuple(reference.state_dict())


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_depth_zero_duplicates_one_encoder_call_without_a_new_module(kind):
    torch.manual_seed(281)
    root = _irregular()
    encoder = _encoder(kind, 2)
    reference = deepcopy(encoder)
    prepared = build_finite_line_backend(root, 0, 2)
    dense = build_line_backend(root, depth=0, kind="dense")
    calls = []
    hook = encoder.register_forward_hook(lambda *args: calls.append(1))
    model = UniversalLineAdapter(encoder, 0, "general")
    actual = model(root, prepared)
    hook.remove()
    expected_once = reference(dense)
    expected = torch.cat((expected_once, expected_once))
    assert calls == [1]
    torch.testing.assert_close(actual[:3], actual[3:])
    _outputs_and_gradients_match(actual, expected, model, reference)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize(
    "root", [IndexedGraph(0, []), IndexedGraph(3, []), IndexedGraph(4, [(0, 1)])]
)
def test_general_adapter_accepts_empty_disconnected_and_vanished_carriers(kind, root):
    torch.manual_seed(482)
    encoder = _encoder(kind, 1)
    reference = deepcopy(encoder)
    top = build_finite_line_backend(root, 3, 1)
    base = build_finite_line_backend(root, 0, 1)
    model = UniversalLineAdapter(encoder, 3, "general")
    actual = model(root, top, base)
    expected = UniversalLineAdapter(reference, 3, "general")(
        root,
        build_line_backend(root, depth=3, kind="dense"),
        build_line_backend(root, depth=0, kind="dense"),
    )
    _outputs_and_gradients_match(actual, expected, model, reference)


def test_factory_provenance_errors_precede_encoder_execution():
    root = _irregular()
    prepared = build_finite_line_backend(root, 3, 1)
    encoder = _encoder("ppgn", 1)
    model = UniversalLineAdapter(encoder, 3, "connected")
    calls = []
    hook = encoder.register_forward_pre_hook(lambda *args: calls.append(1))
    for wrong, message in (
        (replace(prepared, root_digest="another-root"), "provenance"),
        (replace(prepared, depth=2), "line depth"),
        (build_finite_line_backend(_complete(4), 3, 1), "provenance"),
    ):
        with pytest.raises(ValueError, match=message):
            model(root, wrong)
    hook.remove()
    assert calls == []
    with pytest.raises(ValueError, match="root backend"):
        UniversalLineAdapter(encoder, 3, "general")(root, prepared)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_short_analytic_prefix_is_rejected_by_multi_layer_encoder(kind):
    root = _complete(4)
    one_round = build_finite_line_backend(root, 3, 1)
    with pytest.raises(ValueError, match="exactly the encoder"):
        UniversalLineAdapter(_encoder(kind, 2), 3)(root, one_round)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_large_regular_one_round_runs_without_dense_top_construction(kind, monkeypatch):
    root = _complete(8)

    def forbidden(*args, **kwargs):
        pytest.fail("analytic preparation must not construct the top carrier")

    monkeypatch.setattr(finite_module, "_bounded_relations", forbidden)
    prepared = build_finite_line_backend(root, 3, 1, max_order=32)
    assert prepared.order == 1848 > 32
    assert prepared.plan.metrics["top_pairs_enumerated"] == 0
    assert len(prepared.plan.transitions) == 1
    assert prepared.plan.partitions[1].class_count <= 8
    result = UniversalLineAdapter(_encoder(kind, 1), 3)(root, prepared)
    assert result.shape == (4,) and torch.isfinite(result).all()
    assert result[-1].item() == root.order


@pytest.mark.parametrize("layers", [0, 4])
def test_large_regular_later_rounds_refuse_before_last_large_intermediate(layers, monkeypatch):
    root = _complete(8)
    actual_line_graph_once = finite_module.line_graph_once
    calls = []

    def tracked(graph, *, limits):
        calls.append(graph.order)
        return actual_line_graph_once(graph, limits=limits)

    monkeypatch.setattr(finite_module, "line_graph_once", tracked)
    with pytest.raises(GraphResourceError, match="final carrier order 1848"):
        build_finite_line_backend(root, 3, layers, max_order=32)
    assert calls == [8]  # Only L(root); refuse before the L² edge table.


def test_preparation_guards_bound_actual_intermediates_and_analytic_workspace():
    root = _complete(4)
    with pytest.raises(GraphResourceError, match="root order"):
        build_finite_line_backend(root, 0, 1, max_intermediate_order=3)
    with pytest.raises(GraphResourceError, match="root edges"):
        build_finite_line_backend(root, 1, 1, max_intermediate_edges=5)
    with pytest.raises(GraphResourceError, match="max_intermediate_order"):
        build_finite_line_backend(root, 3, 2, max_intermediate_order=4)
    with pytest.raises(GraphResourceError, match="final carrier order"):
        build_finite_line_backend(root, 1, 1, max_order=5)
    with pytest.raises(GraphResourceError, match="max_intermediate_order"):
        build_finite_line_backend(root, 3, 1, max_intermediate_order=5)
    with pytest.raises(GraphResourceError, match="max_working_bytes"):
        build_finite_line_backend(root, 3, 1, max_working_bytes=0)
    with pytest.raises(GraphResourceError, match="tokens"):
        build_finite_line_backend(root, 3, 1, max_tokens=0)
    with pytest.raises(GraphResourceError, match="tokens"):
        build_finite_line_backend(root, 0, 1, max_tokens=0)
    with pytest.raises(GraphResourceError, match="signature entries"):
        build_finite_line_backend(root, 0, 1, max_signature_entries=0)


def test_backend_device_copy_preserves_provenance_and_execution_settings():
    root = _irregular()
    prepared = build_finite_line_backend(root, 2, 2, token_chunk_size=7, joint_execution="tokens")
    copied = prepared.to("meta")
    assert copied.depth == prepared.depth and copied.root_digest == prepared.root_digest
    assert copied.order == prepared.order and copied.token_chunk_size == 7
    assert copied.joint_execution == "tokens" and copied.plan.audit_colors is None
    assert copied.plan.partitions[0].atomic.device.type == "meta"


@pytest.mark.parametrize("edges", [[], [(0, 1)]])
def test_huge_isolated_roots_never_allocate_an_unbounded_degree_vector(edges, monkeypatch):
    root = IndexedGraph(1_000_000, edges)

    def forbidden(_):
        pytest.fail("root degree allocation must be guarded")

    monkeypatch.setattr(IndexedGraph, "degrees", property(forbidden))
    prepared = build_finite_line_backend(root, 3, 1)
    assert prepared.order == 0 and prepared.plan.runtime_tensor_bytes == 0


@pytest.mark.parametrize(
    "option,value",
    [
        ("depth", True),
        ("layers", -1),
        ("max_order", -1),
        ("max_tokens", True),
        ("max_signature_entries", -1),
        ("token_chunk_size", 0),
        ("joint_execution", "approximate"),
        ("max_intermediate_order", -1),
        ("max_intermediate_edges", True),
        ("max_working_bytes", -1),
        ("max_histogram_entries", -1),
        ("max_group_operations", -1),
        ("max_target_pairs", -1),
    ],
)
def test_invalid_factory_configuration(option, value):
    options = {"depth": 0, "layers": 1, option: value}
    with pytest.raises(ValueError, match=option):
        build_finite_line_backend(_irregular(), **options)


def test_prepared_backend_rejects_malformed_metadata():
    root = _irregular()
    prepared = build_finite_line_backend(root, 0, 1)
    with pytest.raises(TypeError, match="root must"):
        build_finite_line_backend(None, 0, 1)
    with pytest.raises(TypeError, match="plan must"):
        PreparedFiniteRoundBackend(None, 0, "root")
    with pytest.raises(ValueError, match="root_digest"):
        replace(prepared, root_digest="")
    with pytest.raises(ValueError, match="partition for every"):
        replace(prepared, plan=replace(prepared.plan, partitions=()))


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("sine", [False, True])
def test_regular_second_round_preserves_full_adapter_and_all_gradients(kind, sine):
    from ilg_tower.neural.layers import Sine

    def replace_relu(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.ReLU):
                setattr(module, name, Sine(5))
            else:
                replace_relu(child)

    root = _complete(4)
    torch.manual_seed(861)
    encoder = _encoder(kind, 2)
    if sine:
        replace_relu(encoder)
    model = UniversalLineAdapter(encoder, 3, "general")
    reference = deepcopy(model)
    top = build_finite_line_backend(root, 3, 2, max_order=0)
    base = build_finite_line_backend(root, 0, 2)
    assert len(top.plan.transitions) == 2
    assert top.plan.partitions[-1].node_count == 2
    assert top.plan.audit_colors is None
    actual = model(root, top, base)
    expected = reference(
        root,
        build_line_backend(root, depth=3, kind="dense"),
        build_line_backend(root, depth=0, kind="dense"),
    )
    _outputs_and_gradients_match(actual, expected, model, reference)


def test_large_second_round_refuses_at_the_query_guard_before_line_construction(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("query guard must precede line construction")

    monkeypatch.setattr(finite_module, "line_graph_once", forbidden)
    with pytest.raises(GraphResourceError, match="max_target_pairs"):
        build_finite_line_backend(_complete(8), 3, 2)
