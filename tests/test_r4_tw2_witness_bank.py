from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np
import pytest

from experiments.brec.audit_r4_tw2_witness_bank import (
    H26_EXPECTED_BOUNDARY_COUNTS,
    H26_PRIORITY_COEFFICIENT,
    H26_PRIORITY_KEY,
    BankLimits,
    ResourceRefusal,
    audit,
    boundary_formula_hom_count,
    boundary_tree_decomposition,
    direct_hom_count,
    expand_boundary,
    h26_first_hits,
    incidence_line_power,
    load_h26_terms,
    normalize_boundary_key,
    preflight_boundary_bank,
    suppressed_boundary_key,
)


def _direct_line_adjacency(graph: nx.Graph) -> np.ndarray:
    nodes = tuple(sorted(graph))
    node_index = {node: index for index, node in enumerate(nodes)}
    edges = tuple(
        sorted(
            tuple(sorted((node_index[left], node_index[right]))) for left, right in graph.edges()
        )
    )
    adjacency = np.zeros((len(edges), len(edges)), dtype=object)
    for first, edge_one in enumerate(edges):
        for second, edge_two in enumerate(edges):
            if first != second and set(edge_one) & set(edge_two):
                adjacency[first, second] = 1
    return adjacency


def test_h26_bank_is_the_pinned_fourth_hit_tw2_bank() -> None:
    terms = load_h26_terms()
    records = h26_first_hits(terms)
    assert tuple(len(record.boundary) for record in records) == H26_EXPECTED_BOUNDARY_COUNTS
    assert [record.pure_support for record in records] == [186, 842, 1_916, 3_300]

    boundary = dict(records[-1].boundary)
    assert boundary[H26_PRIORITY_KEY] == H26_PRIORITY_COEFFICIENT
    assert len(boundary) == 639
    assert Counter(key[0] for key in boundary) == {"one": 633, "two": 6}

    preflight = preflight_boundary_bank(boundary)
    assert preflight.patterns == 639
    assert preflight.maximum_width == 2
    assert preflight.maximum_vertices == 32
    assert preflight.maximum_edges == 34
    assert preflight.bank_sha256 == (
        "f58b4f8b5975a29fda9e019255c5972a7eeb861673380f33e8205bd3c35b9854"
    )
    assert preflight.expanded_graphs_sha256 == (
        "c92e4313a35f0efd48330e8cec1aed95b56423139f94dc3c3d7e769b15f3156b"
    )


@pytest.mark.parametrize(
    "key",
    [
        ("one", (1, 2), (1, 2), 1),
        ("one", (2, 3), (1, 4), 2),
        ("two", 2, 2, 2, 2),
        H26_PRIORITY_KEY,
    ],
)
def test_boundary_expansion_suppression_and_decomposition(key: tuple[object, ...]) -> None:
    expanded = expand_boundary(key)
    assert suppressed_boundary_key(expanded.graph) == normalize_boundary_key(key)
    decomposition = boundary_tree_decomposition(expanded)
    assert decomposition.width <= 2
    assert nx.is_connected(expanded.graph)
    assert expanded.graph.number_of_edges() - expanded.graph.number_of_nodes() + 1 == 3


@pytest.mark.parametrize(
    "key",
    [
        ("one", (1, 2), (1, 2), 1),
        ("two", 2, 2, 2, 2),
    ],
)
@pytest.mark.parametrize(
    "host",
    [nx.path_graph(3), nx.cycle_graph(3), nx.star_graph(3)],
)
def test_closed_formula_matches_independent_hom_backtracking(
    key: tuple[object, ...], host: nx.Graph
) -> None:
    pattern = expand_boundary(key).graph
    direct = direct_hom_count(pattern, host)
    assert boundary_formula_hom_count(key, host) == direct
    assert boundary_formula_hom_count(key, host, modulus=101) == direct % 101


@pytest.mark.parametrize(
    "host",
    [nx.path_graph(4), nx.cycle_graph(4), nx.complete_graph(4)],
)
def test_incidence_line_power_identity_matches_literal_line_graph(host: nx.Graph) -> None:
    line_adjacency = _direct_line_adjacency(host)
    direct = np.eye(len(line_adjacency), dtype=object)
    for length in range(1, 6):
        direct = direct @ line_adjacency
        assert np.array_equal(incidence_line_power(host, length), direct)


def test_resource_gates_and_phase_one_scope_fail_closed() -> None:
    report = audit()
    assert report["h26"]["priority"]["treewidth_upper_bound"] == 2
    assert report["implicit_l4_design"]["executable"] is False
    assert "No pair326 run" in report["scope"]
    assert "inapplicable" in report["scope"] and "pair354" in report["scope"]

    boundary = dict(h26_first_hits(load_h26_terms())[-1].boundary)
    with pytest.raises(ResourceRefusal, match="pattern-count"):
        preflight_boundary_bank(boundary, limits=BankLimits(max_patterns=638))
