"""Lossless execution tests; these are not trained expressivity benchmarks."""

# ruff: noqa: E402 -- optional torch must be checked before neural imports.

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ilg_tower.exact import compare_ilg_wl
from ilg_tower.graphs import GraphResourceError, index_graph
from ilg_tower.neural.quotient_endpoint import (
    EndpointQuotientGNN,
    build_endpoint_quotient,
    validate_endpoint_quotient,
)


def _graphs():
    return (
        index_graph([(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)], nodes=range(6)),
        index_graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)], nodes=range(6)),
    )


def _gradients(model, plan, *, dense):
    model.zero_grad(set_to_none=True)
    embeddings = model(plan, dense=dense)
    loss = sum(
        (value * torch.linspace(0.1, 0.9, value.numel())).square().sum() for value in embeddings
    )
    loss.backward()
    return loss.detach(), {
        name: None if value.grad is None else value.grad.detach().clone()
        for name, value in model.named_parameters()
    }


@pytest.mark.parametrize("depth", (0, 1, 2))
@pytest.mark.parametrize("layers", (0, 1, 3))
def test_dense_quotient_all_rounds_outputs_and_parameter_gradients(depth, layers):
    torch.manual_seed(703 + depth)
    plan = build_endpoint_quotient(_graphs(), depth=depth, layers=layers)
    validate_endpoint_quotient(plan)
    model = EndpointQuotientGNN(5, layers=layers).double()
    dense, dense_trace = model(plan, dense=True, return_trace=True)
    quotient, quotient_trace = model(plan, return_trace=True)
    for level, graph_states in enumerate(dense_trace):
        for graph_index, state in enumerate(graph_states):
            torch.testing.assert_close(
                quotient_trace[level][plan.colors[level][graph_index]],
                state,
                atol=1e-10,
                rtol=1e-10,
            )
    for actual, expected in zip(quotient, dense, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-10)
    dense_loss, dense_gradients = _gradients(model, plan, dense=True)
    quotient_loss, quotient_gradients = _gradients(model, plan, dense=False)
    torch.testing.assert_close(quotient_loss, dense_loss, atol=1e-8, rtol=1e-10)
    assert dense_gradients.keys() == quotient_gradients.keys()
    for name, expected in dense_gradients.items():
        actual = quotient_gradients[name]
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            torch.testing.assert_close(
                actual,
                expected,
                atol=1e-7,
                rtol=1e-9,
                msg=lambda message, name=name: f"{name}: {message}",
            )


def test_independent_relabelings_and_joint_batch_composition_do_not_change_output():
    torch.manual_seed(818)
    graphs = _graphs()
    permuted = []
    for graph_index, graph in enumerate(graphs):
        permutation = np.random.default_rng(20 + graph_index).permutation(graph.order)
        permuted.append(
            index_graph(
                [(int(permutation[a]), int(permutation[b])) for a, b in graph.iter_edges()],
                nodes=range(graph.order),
            )
        )
    model = EndpointQuotientGNN(7, layers=3).double()
    joint = build_endpoint_quotient(graphs, depth=2, layers=3)
    independent = build_endpoint_quotient(permuted, depth=2, layers=3)
    expected = model(joint)
    for index, value in enumerate(model(independent)):
        torch.testing.assert_close(value, expected[index], atol=1e-9, rtol=1e-10)
    for index, graph in enumerate(graphs):
        single = build_endpoint_quotient([graph], depth=2, layers=3)
        torch.testing.assert_close(model(single)[0], expected[index], atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("depth", (0, 1, 3))
def test_empty_carriers_paths_and_claw_ledger(depth):
    empty = index_graph([], nodes=[])
    isolated = index_graph([], nodes=[0])
    path_two = index_graph([(0, 1)])
    claw = index_graph([(0, 1), (0, 2), (0, 3)])
    triangle = index_graph([(0, 1), (1, 2), (2, 0)])
    plan = build_endpoint_quotient(
        [empty, isolated, path_two, claw, triangle], depth=depth, layers=2
    )
    validate_endpoint_quotient(plan)
    model = EndpointQuotientGNN(4, layers=2).double()
    for expected, actual in zip(model(plan, dense=True), model(plan), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    if depth == 0:
        assert all(value.numel() == 0 for value in plan.ledgers)
    else:
        assert plan.ledgers[0].tolist() == [0] * (depth + 1)
        assert plan.ledgers[1][1].item() == 1
        assert plan.ledgers[3][0].item() == 1
        assert plan.ledgers[4][0].item() == 0
        torch.testing.assert_close(model(plan)[3][:4], model(plan)[4][:4])
        assert not torch.equal(model(plan)[3], model(plan)[4])
    if depth >= 2:
        assert plan.ledgers[2][2].item() == 1


def test_all_empty_plan_and_device_copy():
    plan = build_endpoint_quotient([index_graph([])], depth=2, layers=3)
    assert plan.class_counts == (3, 0, 0, 0)
    assert plan.token_counts == (0, 0, 0)
    validate_endpoint_quotient(plan)
    model = EndpointQuotientGNN(4, layers=3).double()
    torch.testing.assert_close(model(plan.to("cpu"))[0], model(plan, dense=True)[0])


def test_exact_class_partition_matches_existing_wl_comparison():
    graphs = _graphs()
    for depth in (0, 1, 2):
        plan = build_endpoint_quotient(graphs, depth=depth, layers=2)
        observed = not torch.equal(*plan.final_multiplicities)
        oracle = compare_ilg_wl(*graphs, line_depth=depth, paper_k=3, rounds=2)
        assert observed == oracle.comparison.distinguished


def test_validator_rejects_adversarial_class_merge_and_wrong_weights():
    plan = build_endpoint_quotient(_graphs(), depth=1, layers=2)
    corrupted = plan.colors[1][0].clone()
    distinct = torch.unique(corrupted)
    assert distinct.numel() > 1
    corrupted[corrupted == distinct[-1]] = distinct[0]
    levels = (plan.colors[0], (corrupted, plan.colors[1][1]), plan.colors[2])
    with pytest.raises(ValueError, match="exact replacement signature"):
        validate_endpoint_quotient(replace(plan, colors=levels))
    first = plan.transitions[0]
    weights = first.multiplicity.clone()
    weights[0] += 1
    transitions = (replace(first, multiplicity=weights), *plan.transitions[1:])
    with pytest.raises(ValueError, match="exact replacement signature"):
        validate_endpoint_quotient(replace(plan, transitions=transitions))


def test_planner_resource_guards_and_configuration():
    with pytest.raises(GraphResourceError, match="planner limit"):
        build_endpoint_quotient(_graphs(), depth=1, layers=2, max_order=1)
    with pytest.raises(GraphResourceError, match="tokens"):
        build_endpoint_quotient(_graphs(), depth=1, layers=2, max_tokens=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        build_endpoint_quotient(_graphs(), depth=True, layers=2)
    with pytest.raises(ValueError, match="at least one"):
        build_endpoint_quotient([], depth=1, layers=2)
    plan = build_endpoint_quotient(_graphs(), depth=1, layers=2)
    with pytest.raises(ValueError, match="layer count"):
        EndpointQuotientGNN(4, layers=1)(plan)
