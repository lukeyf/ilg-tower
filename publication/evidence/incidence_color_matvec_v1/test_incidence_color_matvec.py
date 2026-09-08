"""Independent literal line-graph tests for the integer incidence operator."""

from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from publication.evidence.incidence_color_matvec_v1.incidence_color_matvec import (
    MOBIUS_ROUTES,
    PARTIAL_MATCHINGS,
    prepare_incidence_color_operator,
)


def _literal_color_matrices(graph, operator):
    graph = nx.line_graph(nx.line_graph(graph))
    node_by_edges = {frozenset(frozenset(edge) for edge in node): node for node in graph}
    ordered = [
        node_by_edges[frozenset((frozenset((a, b)), frozenset((a, c))))]
        for a, b, c in operator.wedges
    ]
    adjacency = nx.to_numpy_array(graph, nodelist=ordered, dtype=np.int64)
    common = adjacency @ adjacency
    atomic = np.where(adjacency, 1, 2)
    np.fill_diagonal(atomic, 0)
    return np.stack(
        [
            ((atomic == rho) & (common == mu)).astype(np.int64)
            for rho, mu in operator.first_color_labels
        ]
    )


def _regular_small_graphs():
    return [
        graph
        for graph in nx.graph_atlas_g()
        if len(graph) <= 6 and len(set(dict(graph.degree()).values())) <= 1
    ]


def test_all_regular_hosts_with_at_most_six_vertices_signed_weights():
    rng = np.random.default_rng(20260908)
    checked = 0
    for graph in _regular_small_graphs():
        operator = prepare_incidence_color_operator(nx.to_numpy_array(graph, dtype=np.int64))
        matrices = _literal_color_matrices(graph, operator)
        for _ in range(4):
            weights = rng.integers(-11, 13, operator.order, dtype=np.int64)
            actual = operator.apply(weights)
            expected = np.einsum("cij,j->ci", matrices, weights, dtype=np.int64)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                actual.sum(axis=0), np.full(operator.order, weights.sum())
            )
            np.testing.assert_array_equal(actual[0], weights)
            checked += 1
    assert checked >= 80


@pytest.mark.parametrize("graph", [nx.complete_graph(4), nx.cycle_graph(5), nx.complete_graph(6)])
def test_every_basis_vector_recovers_every_literal_color_matrix(graph):
    operator = prepare_incidence_color_operator(nx.to_numpy_array(graph, dtype=np.int64))
    literal = _literal_color_matrices(graph, operator)
    for column in range(operator.order):
        weights = np.zeros(operator.order, dtype=np.int64)
        weights[column] = 1
        np.testing.assert_array_equal(operator.apply(weights), literal[:, :, column])


@pytest.mark.parametrize("seed", range(6))
def test_larger_random_regular_hosts(seed):
    graph = nx.random_regular_graph(3 + seed % 2, 10, seed=seed)
    operator = prepare_incidence_color_operator(nx.to_numpy_array(graph, dtype=np.int64))
    literal = _literal_color_matrices(graph, operator)
    weights = np.random.default_rng(seed).integers(-10_000, 10_000, operator.order, dtype=np.int64)
    np.testing.assert_array_equal(
        operator.apply(weights), np.einsum("cij,j->ci", literal, weights, dtype=np.int64)
    )


def test_rotated_lookup_and_wedge_order_are_literal():
    graph = nx.complete_graph(5)
    operator = prepare_incidence_color_operator(nx.to_numpy_array(graph, dtype=np.int64))
    expected = [
        (center, left, right)
        for center in sorted(graph)
        for left, right in combinations(sorted(graph[center]), 2)
    ]
    assert operator.wedges.tolist() == [list(wedge) for wedge in expected]
    indices = {wedge: i for i, wedge in enumerate(expected)}
    for index, (a, b, c) in enumerate(expected):
        assert operator.rotated_lookup[index, 0] == indices[(b, *sorted((a, c)))]
        assert operator.rotated_lookup[index, 1] == indices[(c, *sorted((a, b)))]
    assert not operator.wedges.flags.writeable
    assert not operator.adjacency.flags.writeable
    assert operator.degree == 4


def test_partial_matchings_and_symmetry_reduction():
    assert len(PARTIAL_MATCHINGS) == 34
    assert len(MOBIUS_ROUTES) == 19
    assert all(
        len(set(z for z, _ in m)) == len(set(x for _, x in m)) == len(m) for m in PARTIAL_MATCHINGS
    )


def test_guards_before_large_preparation(monkeypatch):
    import publication.evidence.incidence_color_matvec_v1.incidence_color_matvec as module

    adjacency = nx.to_numpy_array(nx.complete_graph(5), dtype=np.int64)

    def forbidden(*args, **kwargs):
        raise AssertionError("wedge allocation preceded resource guard")

    monkeypatch.setattr(module.np, "empty", forbidden)
    with pytest.raises(ValueError, match="max_wedges"):
        prepare_incidence_color_operator(adjacency, max_wedges=29)
    with pytest.raises(ValueError, match="max_working_bytes"):
        prepare_incidence_color_operator(adjacency, max_working_bytes=1)
    with pytest.raises(ValueError, match="max_host_order"):
        prepare_incidence_color_operator(adjacency, max_host_order=4)


def test_signed_arithmetic_overflow_and_invalid_weights():
    operator = prepare_incidence_color_operator(
        nx.to_numpy_array(nx.complete_graph(4), dtype=np.int64)
    )
    with pytest.raises(OverflowError, match="int64"):
        operator.apply(np.full(operator.order, np.iinfo(np.int64).min, dtype=np.int64))
    with pytest.raises(OverflowError, match="int64"):
        operator.apply(np.full(operator.order, np.iinfo(np.uint64).max, dtype=np.uint64))
    for weights in (np.ones(operator.order), np.ones((operator.order, 1), dtype=int), [1]):
        with pytest.raises(ValueError, match="integer vector"):
            operator.apply(weights)


@pytest.mark.parametrize("bad", [True, -1, 1.5])
def test_invalid_resource_arguments(bad):
    with pytest.raises(ValueError, match="nonnegative integer"):
        prepare_incidence_color_operator(np.zeros((0, 0), dtype=np.int64), max_wedges=bad)


def test_irregular_or_nonsimple_hosts_are_rejected():
    with pytest.raises(ValueError, match="regular"):
        prepare_incidence_color_operator(nx.to_numpy_array(nx.path_graph(3), dtype=np.int64))
    with pytest.raises(ValueError, match="simple"):
        prepare_incidence_color_operator(np.eye(3, dtype=np.int64))
