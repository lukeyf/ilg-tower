"""Exact Co-Sparsify neighborhood identities, including graph decomposition."""

import networkx as nx
import numpy as np
import pytest

from experiments.neural.cosparsify_topology_audit import (
    block_contraction,
    later_component_certificates,
    literal_contraction,
    paper_triples,
    topology_counts,
)


@pytest.mark.parametrize("official_code", [False, True])
def test_block_contraction_matches_literal_on_every_atlas_graph_up_to_six(official_code):
    rng = np.random.default_rng(413)
    for graph in nx.graph_atlas_g():
        if len(graph) > 6:
            continue
        n = len(graph)
        a, b = rng.normal(size=(2, n, n, 3))
        actual = block_contraction(graph, a, b, official_code=official_code)
        expected = literal_contraction(graph, a, b, official_code=official_code)
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)
        counts = topology_counts(graph)
        field = "official_code_retained_triples" if official_code else "paper_retained_triples"
        assert counts[field] == len(paper_triples(graph, official_code=official_code))


def test_biconnected_paper_is_full_product_and_official_code_omits_one_endpoint():
    graph = nx.cycle_graph(5)
    rng = np.random.default_rng(32)
    a, b = rng.normal(size=(2, 5, 5, 2))
    full = np.einsum("uth,tvh->uvh", a, b)
    np.testing.assert_allclose(block_contraction(graph, a, b), full, atol=2e-14)
    missing = a * b[np.arange(5), np.arange(5)][None, :]
    missing[np.arange(5), np.arange(5)] = 0
    np.testing.assert_allclose(
        block_contraction(graph, a, b, official_code=True), full - missing, atol=2e-14
    )
    assert len(paper_triples(graph)) == 5**3
    assert len(paper_triples(graph, official_code=True)) == 5**3 - 5 * 4


def test_articulations_keep_cross_block_diagonal_and_endpoint_messages():
    graph = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])
    triples = paper_triples(graph)
    assert (0, 3, 0) in triples and (0, 3, 3) in triples
    assert (0, 0, 3) in triples
    assert (0, 3, 2) not in triples
    assert (0, 1, 2) in triples


def test_disconnected_graph_and_isolate_have_no_cross_component_messages():
    graph = nx.disjoint_union(nx.path_graph(3), nx.empty_graph(1))
    triples = paper_triples(graph)
    assert (3, 3, 3) in triples
    assert all(3 not in triple or triple == (3, 3, 3) for triple in triples)
    counts = topology_counts(graph)
    assert counts["paper_active_pairs"] == 10
    assert counts["official_code_allocated_pairs"] == 16


def test_line_bridge_certificate_matches_literal_second_and_third_lines_on_atlas():
    for root in nx.graph_atlas_g():
        if len(root) > 6:
            continue
        line = nx.line_graph(root)
        certificates = later_component_certificates(line)
        for vertices, certificate in zip(nx.connected_components(line), certificates, strict=True):
            second = nx.line_graph(line.subgraph(vertices))
            assert certificate["depth2_component_order"] == len(second)
            if len(second) >= 3:
                assert certificate["depth2_biconnected"] == nx.is_biconnected(second)
            third = nx.line_graph(second)
            assert certificate["depth3_component_order"] == len(third)
            if certificate["all_depths_from2_biconnected"]:
                assert nx.is_biconnected(third)


def test_roundwise_partition_claim_fails_on_path_with_atomic_initialization():
    graph = nx.path_graph(7)
    def color(u, v):
        return 0 if u == v else 1 if graph.has_edge(u, v) else 2
    sparse = paper_triples(graph)
    def signature(u, v, pivots):
        return color(u, v), sorted((color(u, t), color(t, v)) for t in pivots)
    assert signature(1, 3, [t for u, v, t in sparse if (u, v) == (1, 3)]) == signature(
        1, 4, [t for u, v, t in sparse if (u, v) == (1, 4)]
    )
    assert signature(1, 3, graph) != signature(1, 4, graph)
