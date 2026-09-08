"""Learned first-round execution of degree-conditioned line counts."""

# ruff: noqa: E402 -- torch is an optional dependency.

from copy import deepcopy
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from ilg_tower.graphs import GraphResourceError, index_graph
from ilg_tower.neural.backbones import G2N2Encoder, PPGNPlusPlusEncoder
from ilg_tower.neural.finite_line_backend import build_finite_line_backend
from ilg_tower.neural.finite_round_executor import execute_finite_round
from ilg_tower.neural.finite_round_plan import plan_from_irregular_r3_prefix
from ilg_tower.neural.irregular_line_prefix import compile_irregular_r3_prefix
from ilg_tower.neural.joint_ilg3 import JointILG3Encoder
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import build_line_backend
from ilg_tower.neural.universal_adapter import UniversalLineAdapter


@pytest.fixture(autouse=True, scope="module")
def _one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


ROOTS = [
    index_graph(edges, nodes=range(order))
    for order, edges in [
        (4, [(0, 1), (1, 2), (2, 3)]),
        (4, [(0, 1), (1, 2), (2, 0), (0, 3)]),
        (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]),
        (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
        (6, [(0, 1), (1, 2), (2, 0), (3, 4)]),
        (5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]),
    ]
]


def _replace_relu(module):
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, Sine(5))
        else:
            _replace_relu(child)


def _encoder(kind, sine):
    constructor = {"ppgn": PPGNPlusPlusEncoder, "g2": G2N2Encoder, "joint": JointILG3Encoder}[kind]
    result = constructor(hidden_dim=4, output_dim=3, layers=1, normalization="layernorm")
    if sine:
        _replace_relu(result)
    return result.double()


def _parity(actual, expected, model, reference):
    torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-8)
    cotangent = torch.linspace(-0.5, 0.7, actual.numel(), dtype=actual.dtype)
    gradients = torch.autograd.grad((actual * cotangent).sum(), tuple(model.parameters()))
    other = torch.autograd.grad((expected * cotangent).sum(), tuple(reference.parameters()))
    for value, wanted in zip(gradients, other, strict=True):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, wanted, rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
@pytest.mark.parametrize("sine", [False, True])
def test_first_round_outputs_and_all_gradients_equal_dense(root, kind, sine):
    torch.manual_seed(725)
    prefix = compile_irregular_r3_prefix(root)
    plan = plan_from_irregular_r3_prefix(prefix)
    encoder = _encoder(kind, sine)
    reference = deepcopy(encoder)
    actual = execute_finite_round(encoder, plan, token_chunk_size=3)
    expected = reference(build_line_backend(root, depth=3, kind="dense"))
    _parity(actual, expected, encoder, reference)
    assert plan.audit_colors is None and plan.metrics["top_pairs_enumerated"] == 0
    assert plan.partitions[0].node_count == 1
    after = plan.partitions[1]
    assert int(after.weights.sum()) == plan.order**2
    assert int(after.node_weights.sum()) == plan.order
    torch.testing.assert_close(after.weights, after.weights[after.transpose])
    torch.testing.assert_close(after.source, after.target[after.transpose])


@pytest.mark.parametrize("kind", ["ppgn", "g2", "joint"])
def test_irregular_root_and_top_share_the_unchanged_encoder(kind):
    root = ROOTS[1]
    torch.manual_seed(921)
    encoder = _encoder(kind, True)
    model = UniversalLineAdapter(encoder, 3, "general")
    reference = deepcopy(model)
    base = build_finite_line_backend(root, 0, 1)
    top = build_finite_line_backend(root, 3, 1, max_order=0)
    assert top.plan.metrics["compiler"] == "analytic_degree_conditioned_r3_first_round_v1"
    assert top.plan.partitions[1].node_count > 1
    actual = model(root, top, base)
    expected = reference(
        root,
        build_line_backend(root, depth=3, kind="dense"),
        build_line_backend(root, depth=0, kind="dense"),
    )
    _parity(actual, expected, model, reference)
    assert tuple(model.state_dict()) == tuple(reference.state_dict())


def test_converter_checks_count_range_and_class_identity():
    prefix = compile_irregular_r3_prefix(ROOTS[1])
    with pytest.raises(GraphResourceError, match="int64"):
        plan_from_irregular_r3_prefix(replace(prefix, initial_weights=(2**63, 0, 0)))
    with pytest.raises(ValueError, match="duplicate"):
        plan_from_irregular_r3_prefix(replace(prefix, classes=prefix.classes * 2))
    with pytest.raises(TypeError, match="IrregularLinePrefix"):
        plan_from_irregular_r3_prefix(None)
