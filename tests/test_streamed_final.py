"""Dense complete-model and replay-gradient audits of streamed final summaries."""

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder  # noqa: E402
from ilg_tower.neural.finite_round_executor import (  # noqa: E402
    execute_finite_round,
    g2_class_layer,
    joint_class_layer,
    ppgn_class_layer,
)
from ilg_tower.neural.finite_round_plan import (  # noqa: E402
    FiniteRoundPlan,
    PairTransition,
    build_finite_round_plan,
)
from ilg_tower.neural.gradient_replay import PairGradientReplay  # noqa: E402
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder  # noqa: E402
from ilg_tower.neural.layers import Sine  # noqa: E402
from ilg_tower.neural.matrix_backend import DensePairBackend  # noqa: E402
from ilg_tower.neural.streamed_final import (  # noqa: E402
    FinalPairBatch,
    stream_final_summary,
)


@pytest.fixture(autouse=True, scope="module")
def _one_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _codes(n=5, edges=None):
    result = torch.full((n, n), 2, dtype=torch.long)
    result.fill_diagonal_(0)
    if edges is None:
        edges = [(i, i + 1) for i in range(n - 1)] + ([(0, 2)] if n >= 3 else [])
    for a, b in edges:
        result[a, b] = result[b, a] = 1
    return result


def _replace_relu(module):
    for name, child in list(module.named_children()):
        if type(child) is nn.ReLU:
            setattr(module, name, Sine(5))
        else:
            _replace_relu(child)


def _model(kind, *, layers=3, activation="relu", normalization="none", readout="all"):
    options = dict(
        hidden_dim=5,
        output_dim=4,
        layers=layers,
        normalization=normalization,
        readout_layers=readout,
        checkpoint_layers=(layers == 5),
    )
    if kind == "ppgn":
        model = PPGNPlusPlusEncoder(**options, product_channels=3, mlp_hidden_dim=7)
    elif kind == "g2":
        model = G2N2Encoder(
            **options,
            product_channels=3,
            hadamard_channels=2,
            diagonal_channels=4,
            matvec_channels=6,
            mlp_hidden_dim=7,
        )
    else:
        return JointILG3Encoder(
            **options,
            activation_name=activation,
            activation_frequency=5,
            relation_dim=3,
            message_dim=7,
            pair_chunk_size=4,
            replacement_chunk_size=2,
            residual=True,
        ).double()
    if activation == "sine":
        _replace_relu(model)
    return model.double()


class _ClassBatches:
    """Repeatable audit source from a tiny complete final plan.

    This fixture intentionally retains that final metadata for comparison. It
    is not the proposed implicit source and makes no preparation-memory claim.
    """

    def __init__(self, full, batch_size=3):
        self.order = full.order
        self.transition = full.transitions[-1]
        self.weights = full.partitions[-1].weights
        self.batch_size = batch_size
        self.calls = 0

    def batches(self, device):
        self.calls += 1
        count = len(self.weights)
        starts = range(0, count, self.batch_size) if count else (0,)
        for start in starts:
            stop = min(start + self.batch_size, count)
            transition = self.transition
            selected = (transition.target >= start) & (transition.target < stop)
            step = PairTransition(
                transition.predecessor[start:stop].to(device),
                (transition.target[selected] - start).to(device),
                transition.left[selected].to(device),
                transition.right[selected].to(device),
                transition.multiplicity[selected].to(device),
            )
            yield FinalPairBatch(step, self.weights[start:stop].to(device))


def _problem(codes, layers, batch_size=3):
    full = build_finite_round_plan(codes, layers)
    prefix = FiniteRoundPlan(
        full.order, full.partitions[:-1], full.transitions[:-1], {"layers": layers - 1}
    )
    return full, prefix, _ClassBatches(full, batch_size)


def _active_parameters(model):
    return tuple(parameter for parameter in model.parameters() if parameter.requires_grad)


def _compare_gradients(left, right, left_inputs, right_inputs):
    torch.testing.assert_close(left, right, rtol=3e-9, atol=3e-9)
    cotangent = torch.linspace(-0.8, 1.1, left.numel(), dtype=left.dtype).reshape_as(left)
    actual = torch.autograd.grad(left, left_inputs, cotangent)
    expected = torch.autograd.grad(right, right_inputs, cotangent)
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a, b, rtol=3e-8, atol=3e-7)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("layers", [3, 4, 5])
@pytest.mark.parametrize("activation", ["relu", "sine"])
@pytest.mark.parametrize("normalization", ["none", "layernorm"])
@pytest.mark.parametrize("readout", ["all", "last"])
def test_complete_encoder_outputs_and_all_parameter_gradients(
    kind, layers, activation, normalization, readout
):
    torch.manual_seed(420)
    model = _model(
        kind, layers=layers, activation=activation, normalization=normalization, readout=readout
    )
    dense = deepcopy(model)
    codes = _codes()
    _, prefix, source = _problem(codes, layers)
    actual = execute_finite_round(model, prefix, final_source=source, token_chunk_size=2)
    expected = dense(DensePairBackend(codes))
    _compare_gradients(actual, expected, _active_parameters(model), _active_parameters(dense))
    assert source.calls >= 2


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("n,edges", [(0, []), (1, []), (3, []), (3, [(0, 1), (0, 2), (1, 2)])])
def test_empty_and_absent_atomic_classes_preserve_zero_parameter_gradients(kind, n, edges):
    torch.manual_seed(33)
    model = _model(kind, normalization="layernorm")
    dense = deepcopy(model)
    codes = _codes(n, edges)
    _, prefix, source = _problem(codes, 3, batch_size=1)
    actual = execute_finite_round(model, prefix, final_source=source, token_chunk_size=1)
    expected = dense(DensePairBackend(codes))
    _compare_gradients(actual, expected, _active_parameters(model), _active_parameters(dense))


def _final_modules(model):
    modules = [model.layers[-1]]
    if type(model) is JointILG3Encoder:
        index = len(model.layers) if model.readout_layers == "all" else 0
        modules += [model.norms[-1], model.pair_readouts[index]]
    return modules


def _final_parameters(model):
    return tuple(
        dict.fromkeys(
            parameter for module in _final_modules(model) for parameter in module.parameters()
        )
    )


def _full_final_summary(model, full, states, nodes, mode):
    before, after, transition = full.partitions[-2], full.partitions[-1], full.transitions[-1]
    options = dict(
        layer=model.layers[-1], before=before, after=after, transition=transition, chunk=2
    )
    if type(model) is JointILG3Encoder:
        output = joint_class_layer(
            states, **options, norm=model.norms[-1], order=full.order, mode=mode
        )
        index = len(model.layers) if model.readout_layers == "all" else 0
        return (model.pair_readouts[index](output) * after.weights[:, None]).sum(0)
    if type(model) is G2N2Encoder:
        output, vertices = g2_class_layer(states, nodes, **options)
    else:
        output = ppgn_class_layer(states, **options)
    diagonal = after.atomic == 0
    pair_summary = torch.cat(
        [(output[mask] * after.weights[mask, None]).sum(0) for mask in (diagonal, ~diagonal)]
    )
    if type(model) is G2N2Encoder:
        return torch.cat(((vertices * after.weights[after.diagonal, None]).sum(0), pair_summary))
    return pair_summary


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("activation", ["relu", "sine"])
def test_arbitrary_asymmetric_prefix_input_and_final_parameter_gradients(kind, activation):
    torch.manual_seed(612)
    model = _model(kind, activation=activation, normalization="layernorm", readout="last")
    reference = deepcopy(model)
    full, _, source = _problem(_codes(), 3, batch_size=2)
    before = full.partitions[-2]
    states = torch.randn(before.class_count, 5, dtype=torch.float64, requires_grad=True)
    assert not torch.equal(states, states[before.transpose])
    copied = states.detach().clone().requires_grad_(True)
    nodes = (
        torch.randn(before.node_count, 5, dtype=torch.float64, requires_grad=True)
        if kind == "g2"
        else None
    )
    copied_nodes = nodes.detach().clone().requires_grad_(True) if nodes is not None else None
    mode = "tokens" if activation == "relu" else "sine_products"
    actual = stream_final_summary(
        model, before, states, nodes, source, token_chunk_size=1, joint_execution=mode
    )
    expected = _full_final_summary(reference, full, copied, copied_nodes, mode)
    input_left = (states,) + ((nodes,) if nodes is not None else ()) + _final_parameters(model)
    input_right = (
        (copied,)
        + ((copied_nodes,) if copied_nodes is not None else ())
        + _final_parameters(reference)
    )
    _compare_gradients(actual, expected, input_left, input_right)


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_frozen_parameters_and_repeated_backward(kind):
    torch.manual_seed(219)
    model = _model(kind, activation="sine", normalization="layernorm")
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 3 != 0)
    reference = deepcopy(model)
    codes = _codes()
    _, prefix, source = _problem(codes, 3, batch_size=2)
    actual = execute_finite_round(model, prefix, final_source=source, token_chunk_size=2)
    expected = reference(DensePairBackend(codes))
    for retain in (True, False):
        actual.square().sum().backward(retain_graph=retain)
        expected.square().sum().backward(retain_graph=retain)
    for observed, target in zip(model.parameters(), reference.parameters(), strict=True):
        if observed.requires_grad:
            torch.testing.assert_close(observed.grad, target.grad, rtol=3e-8, atol=4e-7)
        else:
            assert observed.grad is target.grad is None
    assert source.calls == 3


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_no_final_state_or_per_batch_forward_tape_is_saved(kind):
    torch.manual_seed(83)
    model = _model(kind, normalization="layernorm")
    full, _, source = _problem(_codes(), 3, batch_size=2)
    before = full.partitions[-2]
    states = torch.randn(before.class_count, 5, dtype=torch.float64, requires_grad=True)
    nodes = (
        torch.randn(before.node_count, 5, dtype=torch.float64, requires_grad=True)
        if kind == "g2"
        else None
    )
    allowed = {states.data_ptr(), *(p.data_ptr() for p in _final_parameters(model))}
    if nodes is not None:
        allowed.add(nodes.data_ptr())
    saved = []

    def pack(value):
        saved.append(value)
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        result = stream_final_summary(model, before, states, nodes, source, token_chunk_size=2)
    assert result.requires_grad
    assert saved
    assert all(not value.numel() or value.data_ptr() in allowed for value in saved)
    assert source.calls == 1


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_pair_gradient_replay_keeps_identical_streamed_forwards(kind):
    torch.manual_seed(982)
    ordinary = _model(kind, normalization="layernorm")
    replayed = deepcopy(ordinary)
    problems = [_problem(_codes(), 3), _problem(_codes(4), 3)]

    def forward(model, index):
        _, prefix, source = problems[index]
        return execute_finite_round(model, prefix, final_source=source, token_chunk_size=2)

    def loss(left, right):
        return (left - right).square().sum() + 0.2 * (left + right).square().sum()

    loss(forward(ordinary, 0), forward(ordinary, 1)).backward()
    replay = PairGradientReplay(lambda: forward(replayed, 0), lambda: forward(replayed, 1))
    replay.backward(loss(*replay.forward()))
    for observed, expected in zip(replayed.parameters(), ordinary.parameters(), strict=True):
        torch.testing.assert_close(observed.grad, expected.grad, rtol=3e-8, atol=3e-7)


def test_frozen_final_parameter_mutation_is_detected_by_version_check():
    model = _model("ppgn")
    frozen = next(model.layers[-1].parameters())
    frozen.requires_grad_(False)
    _, prefix, source = _problem(_codes(), 3)
    result = execute_finite_round(model, prefix, final_source=source)
    with torch.no_grad():
        frozen.add_(0.1)
    with pytest.raises(RuntimeError, match="modified|version|inplace"):
        result.sum().backward()


def test_autocast_is_rejected_before_streamed_execution():
    model = _model("ppgn")
    full, _, source = _problem(_codes(), 3)
    before = full.partitions[-2]
    states = torch.randn(before.class_count, 5, dtype=torch.float64)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        stream_final_summary(model, before, states, None, source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for device parity")
@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_cuda_complete_encoder_sine5_layernorm_output_and_gradient_parity(kind):
    torch.manual_seed(420)
    model = _model(kind, activation="sine", normalization="layernorm").to("cuda")
    dense = deepcopy(model)
    codes = _codes()
    _, prefix, source = _problem(codes, 3, batch_size=2)
    actual = execute_finite_round(model, prefix, final_source=source, token_chunk_size=2)
    expected = dense(DensePairBackend(codes))
    _compare_gradients(actual, expected, _active_parameters(model), _active_parameters(dense))
    assert source.calls >= 2
