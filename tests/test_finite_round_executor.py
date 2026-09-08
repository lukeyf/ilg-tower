"""Unchanged-weight, layerwise and reverse-mode audits of class execution."""

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder  # noqa: E402
from ilg_tower.neural.finite_round_executor import (  # noqa: E402
    class_contraction,
    execute_finite_round,
    g2_class_layer,
    joint_class_layer,
    ppgn_class_layer,
)
from ilg_tower.neural.finite_round_plan import build_finite_round_plan  # noqa: E402
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder  # noqa: E402
from ilg_tower.neural.layers import Sine  # noqa: E402
from ilg_tower.neural.matrix_backend import DensePairBackend  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def relations(n=5, edges=None):
    result = torch.full((n, n), 2, dtype=torch.long)
    result.fill_diagonal_(0)
    if edges is None:
        edges = [(i, i + 1) for i in range(n - 1)]
        if n >= 3:
            edges.append((0, 2))
    for a, b in edges:
        result[a, b] = result[b, a] = 1
    return result


def sine_modules(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            sine_modules(child)


def model(kind, activation="relu", normalization="none", readout="all", checkpointed=False):
    common = dict(
        hidden_dim=4,
        output_dim=3,
        layers=3,
        normalization=normalization,
        readout_layers=readout,
        checkpoint_layers=checkpointed,
    )
    if kind == "ppgn":
        result = PPGNPlusPlusEncoder(**common, product_channels=3, mlp_hidden_dim=6)
    elif kind == "g2":
        result = G2N2Encoder(
            **common,
            product_channels=3,
            hadamard_channels=2,
            diagonal_channels=5,
            matvec_channels=6,
            mlp_hidden_dim=7,
        )
    else:
        return JointILG3Encoder(
            **common,
            activation_name=activation,
            activation_frequency=5,
            message_dim=6,
            relation_dim=3,
            pair_chunk_size=4,
            replacement_chunk_size=2,
        ).double()
    if activation == "sine":
        sine_modules(result)
    return result.double()


def compare_gradients(output_a, output_b, inputs_a, inputs_b, *, atol=2e-7, rtol=2e-8):
    cotangent = torch.randn_like(output_a)
    gradients_a = torch.autograd.grad((output_a * cotangent).sum(), inputs_a)
    gradients_b = torch.autograd.grad((output_b * cotangent).sum(), inputs_b)
    for actual, expected in zip(gradients_a, gradients_b, strict=True):
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("activation", ["relu", "sine"])
@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_full_encoder_all_parameter_gradients(
    kind, activation, normalization, readout, checkpointed
):
    torch.manual_seed(431)
    encoder = model(kind, activation, normalization, readout, checkpointed)
    dense = deepcopy(encoder)
    plan = build_finite_round_plan(relations(), layers=3)
    keys = tuple(encoder.state_dict())
    actual = execute_finite_round(encoder, plan, token_chunk_size=3)
    expected = dense(DensePairBackend(relations()))
    assert tuple(encoder.state_dict()) == keys
    torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
    compare_gradients(actual, expected, tuple(encoder.parameters()), tuple(dense.parameters()))


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("n,edges", [(0, []), (1, []), (3, []), (3, [(0, 1), (0, 2), (1, 2)])])
def test_empty_and_missing_atomic_classes_preserve_zero_gradients(kind, n, edges):
    torch.manual_seed(22)
    encoder = model(kind)
    dense = deepcopy(encoder)
    codes = relations(n, edges)
    plan = build_finite_round_plan(codes, layers=3)
    actual = execute_finite_round(encoder, plan, token_chunk_size=2)
    expected = dense(DensePairBackend(codes))
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    compare_gradients(actual, expected, tuple(encoder.parameters()), tuple(dense.parameters()))


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("activation", ["relu", "sine"])
def test_asymmetric_class_inputs_and_every_layer_gradient(kind, activation):
    torch.manual_seed(602)
    codes = relations()
    plan = build_finite_round_plan(codes, layers=2, retain_audit_colors=True)
    before, after = plan.partitions[1:]
    transition = plan.transitions[1]
    encoder = model(kind, activation, normalization="layernorm")
    layer, dense_layer = encoder.layers[1], deepcopy(encoder.layers[1])
    state = torch.randn(before.class_count, 4, dtype=torch.float64, requires_grad=True)
    dense_input = state.detach().clone().requires_grad_(True)
    lifted = dense_input[plan.audit_colors[1]]
    assert not torch.equal(lifted, lifted.transpose(0, 1))
    options = dict(layer=layer, before=before, after=after, transition=transition, chunk=2)
    params_a, params_b = list(layer.parameters()), list(dense_layer.parameters())
    if kind == "ppgn":
        result = ppgn_class_layer(state, **options)[plan.audit_colors[2]]
        expected = dense_layer(lifted, DensePairBackend(codes))
        inputs_a, inputs_b = [state, *params_a], [dense_input, *params_b]
    elif kind == "g2":
        nodes = torch.randn(before.node_count, 4, dtype=torch.float64, requires_grad=True)
        dense_nodes = nodes.detach().clone().requires_grad_(True)
        lifted_nodes = dense_nodes[before.source[plan.audit_colors[1].diagonal()]]
        pair_result, node_result = g2_class_layer(state, nodes, **options)
        expected_pairs, expected_nodes = dense_layer(lifted, lifted_nodes, DensePairBackend(codes))
        result = torch.cat(
            (
                pair_result[plan.audit_colors[2]].flatten(),
                node_result[after.source[plan.audit_colors[2].diagonal()]].flatten(),
            )
        )
        expected = torch.cat((expected_pairs.flatten(), expected_nodes.flatten()))
        inputs_a, inputs_b = [state, nodes, *params_a], [dense_input, dense_nodes, *params_b]
    else:
        norm, dense_norm = encoder.norms[1], deepcopy(encoder.norms[1])
        result = joint_class_layer(
            state,
            **options,
            norm=norm,
            order=len(codes),
            mode="auto",
        )[plan.audit_colors[2]]
        expected = dense_norm(dense_layer(lifted, state.new_ones((len(codes), 1)), codes))
        inputs_a = [state, *params_a, *norm.parameters()]
        inputs_b = [dense_input, *params_b, *dense_norm.parameters()]
    torch.testing.assert_close(result, expected, atol=2e-11, rtol=2e-11)
    compare_gradients(result, expected, inputs_a, inputs_b, atol=2e-9, rtol=2e-9)


def test_joint_sine_tokens_products_and_fresh_relabeling_agree():
    torch.manual_seed(884)
    encoder = model("joint", "sine", "layernorm")
    codes = relations()
    plan = build_finite_round_plan(codes, layers=3)
    first = execute_finite_round(encoder, plan, joint_execution="tokens", token_chunk_size=2)
    second = execute_finite_round(
        encoder, plan, joint_execution="sine_products", token_chunk_size=7
    )
    torch.testing.assert_close(first, second, atol=2e-10, rtol=2e-10)
    compare_gradients(first, second, tuple(encoder.parameters()), tuple(encoder.parameters()))
    permutation = torch.tensor([4, 1, 0, 3, 2])
    relabeled = codes[permutation][:, permutation]
    other_plan = build_finite_round_plan(relabeled, layers=3)
    other = execute_finite_round(encoder, other_plan, token_chunk_size=4)
    torch.testing.assert_close(first, other, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("activation", [None, nn.ReLU(), Sine(5)])
def test_token_backward_retains_only_class_features(activation):
    plan = build_finite_round_plan(relations(), layers=2)
    before = plan.partitions[1]
    left = torch.randn(before.class_count, 3, dtype=torch.float64, requires_grad=True)
    right = torch.randn_like(left, requires_grad=True)
    saved = []

    def pack(value):
        if value.is_floating_point():
            saved.append(value.data_ptr())
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        output = class_contraction(
            plan.transitions[1],
            left,
            right,
            token_chunk_size=2,
            activation=activation,
        )
    assert saved == [left.data_ptr(), right.data_ptr()]
    gradients = torch.autograd.grad(output.square().sum(), (left, right))
    assert all(torch.isfinite(value).all() for value in gradients)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_trace_records_all_rounds_and_uses_class_storage(kind):
    encoder = model(kind)
    codes = relations(7)
    plan = build_finite_round_plan(codes, layers=3)
    trace = execute_finite_round(encoder, plan, return_trace=True)
    assert len(trace.pair_states) == 4
    assert len(trace.node_states) == (4 if kind == "g2" else 0)
    for value, partition in zip(trace.pair_states, plan.partitions, strict=True):
        assert len(value) == partition.class_count
    assert len(trace.pair_states[0]) < len(codes) ** 2


def test_rejects_incomplete_plan_and_inapplicable_sine_rewrite():
    encoder = model("joint")
    plan = build_finite_round_plan(relations(), layers=2)
    with pytest.raises(ValueError, match="exactly"):
        execute_finite_round(encoder, plan)
    plan = build_finite_round_plan(relations(), layers=3)
    with pytest.raises(ValueError, match="Sine"):
        execute_finite_round(encoder, plan, joint_execution="sine_products")
    with pytest.raises(ValueError, match="positive"):
        execute_finite_round(encoder, plan, token_chunk_size=0)
    states = torch.ones(plan.partitions[0].class_count, 3)
    with pytest.raises(ValueError, match="deterministic"):
        class_contraction(plan.transitions[0], states, states, activation=nn.Dropout())


@pytest.mark.parametrize("activation", [nn.ReLU(inplace=True), nn.SiLU(inplace=True)])
def test_rejects_inplace_token_activation_before_forward(activation):
    plan = build_finite_round_plan(relations(), layers=1)
    states = torch.randn(plan.partitions[0].class_count, 3, requires_grad=True)
    with pytest.raises(ValueError, match="inplace"):
        class_contraction(plan.transitions[0], states, states, activation=activation)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize(
    "root_order,root_edges",
    [
        (2, [(0, 1)]),
        (3, [(0, 1), (1, 2), (2, 0)]),
        (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        (4, [(a, b) for a in range(4) for b in range(a + 1, 4)]),
    ],
)
def test_analytic_prefix_executes_unchanged_one_layer_model(kind, root_order, root_edges):
    from ilg_tower.graphs import index_graph
    from ilg_tower.neural.finite_round_plan import plan_from_regular_r3_prefix
    from ilg_tower.neural.matrix_backend import build_line_backend
    from ilg_tower.neural.regular_line_prefix import compile_regular_r3_prefix

    torch.manual_seed(606)
    root = index_graph(root_edges, nodes=range(root_order))
    prefix = compile_regular_r3_prefix(root)
    plan = plan_from_regular_r3_prefix(prefix)
    constructor = {"ppgn": PPGNPlusPlusEncoder, "g2": G2N2Encoder, "joint": JointILG3Encoder}[kind]
    encoder = constructor(hidden_dim=4, output_dim=3, layers=1, normalization="layernorm").double()
    sine_modules(encoder)
    dense = deepcopy(encoder)
    actual = execute_finite_round(encoder, plan, token_chunk_size=2)
    expected = dense(build_line_backend(root, depth=3, kind="dense"))
    torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
    compare_gradients(actual, expected, tuple(encoder.parameters()), tuple(dense.parameters()))
    assert plan.audit_colors is None
    assert plan.partitions[1].class_count <= 8
    assert plan.metrics["top_pairs_enumerated"] == 0


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_eval_inference_and_joint_residual_preserve_equations(kind):
    torch.manual_seed(706)
    encoder = model(kind, "sine", "layernorm", checkpointed=True).eval()
    if kind == "joint":
        for layer in encoder.layers:
            layer.residual = True
    dense = deepcopy(encoder)
    codes = relations()
    plan = build_finite_round_plan(codes, layers=3)
    actual = execute_finite_round(encoder, plan, token_chunk_size=3)
    expected = dense(DensePairBackend(codes))
    compare_gradients(actual, expected, tuple(encoder.parameters()), tuple(dense.parameters()))
    with torch.inference_mode():
        inference = execute_finite_round(encoder, plan, token_chunk_size=3)
        reference = dense(DensePairBackend(codes))
    assert not inference.requires_grad
    torch.testing.assert_close(inference, reference, atol=2e-9, rtol=2e-9)
    torch.testing.assert_close(inference, actual, atol=2e-9, rtol=2e-9)
