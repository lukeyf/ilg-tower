"""Backbone-independent carrier lifting, not a trained expressivity benchmark."""

# ruff: noqa: E402 -- optional torch must be checked before neural imports.

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.exact import RootLossLedger
from ilg_tower.graphs import GraphResourceError, LineGraphLimits, index_graph, line_graph_once
from ilg_tower.neural.line_adapter import LineGraphAdapter, prepare_line_input
from ilg_tower.neural.model import CumulativeILG3Model, LevelInput


class MatrixEncoder(torch.nn.Module):
    """A second, deliberately simple invariant encoder with a matrix product."""

    def __init__(self):
        super().__init__()
        self.readout = torch.nn.Linear(3, 4)

    def forward(self, relations):
        adjacency = (relations == 1).to(self.readout.weight.dtype)
        features = torch.stack(
            (
                adjacency.sum(),
                (adjacency @ adjacency).square().sum(),
                adjacency.new_tensor(len(adjacency)),
            )
        )
        return self.readout(features)


def _graph():
    return index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)], nodes=range(6))


def _call_existing_ppgn(model, relations):
    features = next(model.parameters()).new_ones((len(relations), 1))
    return model([LevelInput(features, relations)])


def _backbone(kind):
    if kind == "matrix":
        return MatrixEncoder().double(), None
    return (
        CumulativeILG3Model(
            object_dim=1,
            hidden_dim=5,
            output_dim=4,
            max_depth=0,
            refinement_layers=2,
            backend="bilinear",
        ).double(),
        _call_existing_ppgn,
    )


@pytest.mark.parametrize("depth", range(4))
def test_atomic_carrier_matches_explicit_iteration_and_parent_rows(depth):
    graph = _graph()
    current, parent = graph, None
    for _ in range(depth):
        parent, current = current, line_graph_once(current)
    prepared = prepare_line_input(graph, depth=depth, retain_parent_endpoints=True)
    expected = torch.full((current.order, current.order), 2, dtype=torch.long)
    for left, right in current.iter_edges():
        expected[left, right] = expected[right, left] = 1
    expected.fill_diagonal_(0)
    torch.testing.assert_close(prepared.relation_codes, expected)
    assert prepared.order == current.order
    if parent is None:
        assert prepared.parent_endpoints is None
        assert prepared.ledger_values == ()
    else:
        np.testing.assert_array_equal(prepared.parent_endpoints.numpy(), parent.endpoints)
        assert len(prepared.ledger_values) == depth + 1
    assert prepare_line_input(graph, depth=depth).parent_endpoints is None
    torch.testing.assert_close(prepared.to("cpu").relation_codes, expected)


@pytest.mark.parametrize("kind", ("matrix", "ppgn"))
@pytest.mark.parametrize("depth", (0, 1, 3))
def test_existing_encoders_reused_with_identical_output_gradients_and_relabelling(kind, depth):
    torch.manual_seed(743 + depth)
    graph = _graph()
    encoder, call = _backbone(kind)
    wrapped = LineGraphAdapter(encoder, depth=depth, encode=call)
    assert wrapped.encoder is encoder
    assert {id(value) for value in wrapped.parameters()} == {
        id(value) for value in encoder.parameters()
    }
    prepared = prepare_line_input(graph, depth=depth)
    direct = (
        encoder(prepared.relation_codes) if call is None else call(encoder, prepared.relation_codes)
    )
    actual = wrapped(prepared)
    torch.testing.assert_close(actual[:4], direct)
    assert actual[4:].tolist() == list(prepared.ledger_values)
    loss = direct.square().sum()
    loss.backward()
    direct_grads = {name: value.grad.clone() for name, value in encoder.named_parameters()}
    encoder.zero_grad(set_to_none=True)
    wrapped(prepared).square().sum().backward()
    for name, value in encoder.named_parameters():
        torch.testing.assert_close(value.grad, direct_grads[name])
    permutation = np.random.default_rng(18 + depth).permutation(graph.order)
    relabelled = index_graph(
        [(int(permutation[a]), int(permutation[b])) for a, b in graph.iter_edges()],
        nodes=range(graph.order),
    )
    torch.testing.assert_close(
        wrapped(prepare_line_input(relabelled, depth=depth)), actual, rtol=1e-10, atol=1e-9
    )


@pytest.mark.parametrize("depth", (1, 2, 3))
def test_ledger_preserves_claw_exception_and_disappearing_path_components(depth):
    encoder = MatrixEncoder().double()
    wrapped = LineGraphAdapter(encoder, depth=depth)
    triangle = index_graph([(0, 1), (1, 2), (2, 0)])
    claw = index_graph([(0, 1), (0, 2), (0, 3)])
    triangle_input = prepare_line_input(triangle, depth=depth)
    claw_input = prepare_line_input(claw, depth=depth)
    torch.testing.assert_close(wrapped(triangle_input)[:4], wrapped(claw_input)[:4])
    assert triangle_input.ledger_values[0] == 0
    assert claw_input.ledger_values[0] == 1
    assert not torch.equal(wrapped(triangle_input), wrapped(claw_input))
    empty = prepare_line_input(index_graph([]), depth=depth)
    for order in range(1, depth + 1):
        path = index_graph([(i, i + 1) for i in range(order - 1)], nodes=range(order))
        prepared = prepare_line_input(path, depth=depth)
        assert prepared.order == 0
        assert prepared.ledger_values[order] == 1
        torch.testing.assert_close(wrapped(prepared)[:4], wrapped(empty)[:4])
        assert not torch.equal(wrapped(prepared), wrapped(empty))


def test_empty_carrier_contract_and_explicit_trainable_empty_embedding():
    class NonemptyEncoder(MatrixEncoder):
        def forward(self, relations):
            if len(relations) == 0:
                raise ValueError("this encoder requires a nonempty carrier")
            return super().forward(relations)

    encoder = NonemptyEncoder().double()
    empty = prepare_line_input(index_graph([]), depth=2)
    with pytest.raises(ValueError, match="nonempty carrier"):
        LineGraphAdapter(encoder, depth=2)(empty)
    seed = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    wrapped = LineGraphAdapter(encoder, depth=2, empty_embedding=seed)
    result = wrapped(empty)
    torch.testing.assert_close(result[:4], seed)
    assert result[4:].tolist() == [0.0, 0.0, 0.0]
    result.sum().backward()
    torch.testing.assert_close(wrapped.empty_embedding.grad, torch.ones_like(seed))
    assert all(value.grad is None for value in encoder.parameters())
    bad = LineGraphAdapter(encoder, depth=2, empty_embedding=torch.ones(3))
    with pytest.raises(ValueError, match="dimension"):
        bad(prepare_line_input(_graph(), depth=2))


def test_different_depths_share_the_exact_same_backbone_parameters():
    encoder = MatrixEncoder()
    root = LineGraphAdapter(encoder, depth=0)
    line = LineGraphAdapter(encoder, depth=3)
    assert root.encoder is line.encoder
    output = root(prepare_line_input(_graph(), depth=0))
    output = output.sum() + line(prepare_line_input(_graph(), depth=3)).sum()
    output.backward()
    assert encoder.readout.weight.grad.abs().sum() > 0


def test_depth_resource_and_output_contract_guards(monkeypatch):
    import ilg_tower.neural.line_adapter as module

    with pytest.raises(ValueError, match="nonnegative"):
        prepare_line_input(_graph(), depth=True)
    with pytest.raises(ValueError, match="nonnegative"):
        LineGraphAdapter(MatrixEncoder(), depth=-1)
    with pytest.raises(GraphResourceError, match="max_order"):
        prepare_line_input(_graph(), depth=2, max_order=1)
    with pytest.raises(GraphResourceError, match="root.*vertex"):
        prepare_line_input(_graph(), depth=1, limits=LineGraphLimits(max_vertices=1))
    with pytest.raises(GraphResourceError, match="root.*edge"):
        prepare_line_input(_graph(), depth=1, limits=LineGraphLimits(max_edges=1))
    star = index_graph([(0, i) for i in range(1, 6)])
    with pytest.raises(GraphResourceError, match="final.*edge"):
        prepare_line_input(star, depth=1, limits=LineGraphLimits(max_edges=6))
    with pytest.raises(GraphResourceError):
        prepare_line_input(star, depth=3, limits=LineGraphLimits(max_edges=6))

    # A first line input must never construct its unused final edge table.
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected final edge-table materialization")

    monkeypatch.setattr(module, "line_graph_once", forbidden)
    prepared = prepare_line_input(_graph(), depth=1)
    with pytest.raises(ValueError, match="depth"):
        LineGraphAdapter(MatrixEncoder(), depth=0)(prepared)
    with pytest.raises(ValueError, match="floating vectors"):
        LineGraphAdapter(torch.nn.Identity(), depth=1)(prepared)


def test_integer_ledger_is_kept_exact_and_unsafe_float_casts_are_rejected():
    prepared = prepare_line_input(_graph(), depth=1)
    large = replace(prepared, root_ledger=RootLossLedger(1, 2**24 + 1, (0,)))
    assert large.ledger_values[0] == 2**24 + 1
    with pytest.raises(ValueError, match="exact-integer range"):
        LineGraphAdapter(MatrixEncoder(), depth=1)(large)
    output = LineGraphAdapter(MatrixEncoder().double(), depth=1)(large)
    assert int(output[4].item()) == 2**24 + 1
