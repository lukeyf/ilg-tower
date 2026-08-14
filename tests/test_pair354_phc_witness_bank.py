from __future__ import annotations

import copy
from itertools import product

import networkx as nx

from experiments._provenance import content_sha256
from experiments.brec.audit_pair354_beta9_candidate import width_two_elimination
from experiments.brec.audit_pair354_phc_witness_bank import (
    BRANCH_PROFILES,
    NESTED_CANDIDATES,
    THETA_CANDIDATES,
    _graph_record_is_finite_simple_connected,
    audit,
    build_bank,
    dense_candidate_hom_count,
)


def _direct_width_two_hom_count(pattern: nx.Graph, host: nx.Graph) -> int:
    elimination = width_two_elimination(pattern)
    assert elimination is not None
    order, _bags = elimination
    host_order = host.number_of_nodes()
    factors: list[tuple[tuple[int, ...], dict[tuple[int, ...], int]]] = []
    for left, right in pattern.edges():
        values = {
            (left_image, right_image): int(host.has_edge(left_image, right_image))
            for left_image, right_image in product(range(host_order), repeat=2)
        }
        factors.append(((left, right), values))
    for vertex in order:
        gathered = [factor for factor in factors if vertex in factor[0]]
        factors = [factor for factor in factors if vertex not in factor[0]]
        if not gathered:
            factors.append(((), {(): host_order}))
            continue
        remaining = tuple(
            sorted({item for scope, _values in gathered for item in scope if item != vertex})
        )
        assert len(remaining) <= 2
        reduced: dict[tuple[int, ...], int] = {}
        for remaining_images in product(range(host_order), repeat=len(remaining)):
            assignment = dict(zip(remaining, remaining_images, strict=True))
            subtotal = 0
            for vertex_image in range(host_order):
                assignment[vertex] = vertex_image
                term = 1
                for scope, values in gathered:
                    term *= values[tuple(assignment[item] for item in scope)]
                subtotal += term
            reduced[remaining_images] = subtotal
        factors.append((remaining, reduced))
    result = 1
    for scope, values in factors:
        assert scope == ()
        result *= values[()]
    return result


def _record_graph(record: dict[str, object]) -> nx.Graph:
    graph_record = record["graph"]
    assert isinstance(graph_record, dict)
    graph = nx.Graph()
    graph.add_nodes_from(range(int(graph_record["vertices"])))
    graph.add_edges_from(tuple(edge) for edge in graph_record["edge_list"])
    return graph


def test_phc_bank_is_bounded_canonical_and_structurally_exact() -> None:
    bank, records = build_bank()
    assert bank.path_powers == (2, 3, 4, 5, 6)
    assert len(bank.nodes) == 48
    assert bank.series_recurrences == bank.max_series_recurrences == 32
    assert len(bank.candidates) == len(records) == 32
    assert [candidate.priority for candidate in bank.candidates] == list(range(32))
    assert [candidate.family for candidate in bank.candidates[:NESTED_CANDIDATES]] == [
        "nested_phc"
    ] * NESTED_CANDIDATES
    assert [candidate.family for candidate in bank.candidates[NESTED_CANDIDATES:]] == [
        "four_round_star_theta"
    ] * THETA_CANDIDATES
    assert len(BRANCH_PROFILES) == 4

    for candidate, record in zip(bank.candidates, records, strict=True):
        graph = _record_graph(record)
        decomposition = record["tree_decomposition"]
        assert isinstance(decomposition, dict)
        assert nx.is_connected(graph)
        assert nx.number_of_selfloops(graph) == 0
        assert graph.number_of_edges() - graph.number_of_nodes() + 1 == 9
        assert decomposition["width"] == 2
        assert candidate.graph_sha256 == record["graph"]["edge_list_sha256"]
        assert candidate.decomposition_sha256 == decomposition["certificate_sha256"]
        assert record["rooted_hom_semantics"]["fixed_right_root_vertex"] == 1
        assert record["rooted_hom_semantics"]["summed_left_terminal_vertex"] == 0


def test_nested_and_star_theta_circuits_match_independent_factor_elimination() -> None:
    bank, records = build_bank()
    host = nx.path_graph(2)
    for candidate_index in (0, NESTED_CANDIDATES, len(bank.candidates) - 1):
        graph = _record_graph(records[candidate_index])
        direct = _direct_width_two_hom_count(graph, host)
        assert dense_candidate_hom_count(host, bank, candidate_index) == direct
        assert dense_candidate_hom_count(host, bank, candidate_index, modulus=101) == direct % 101


def test_theta_candidates_have_exact_four_round_star_descendants() -> None:
    _bank, records = build_bank()
    for record in records[NESTED_CANDIDATES:]:
        certificate = record["four_round_star_certificate"]
        assert certificate["rounds"] == 4
        assert certificate["positive_leading_support"] is True
        assert len(certificate["transitions"]) == 4
        assert certificate["final_branch_lengths_in_base_edge_order"][-3:] == [0, 0, 6]


def test_audit_is_source_only_and_content_bound() -> None:
    report = audit()
    assert report["source_only"] is True
    assert report["content_sha256"] == content_sha256(report)
    assert report["controls"] == {
        "candidate_count_32": True,
        "series_recurrence_cap_exact": True,
        "all_finite_simple_connected": True,
        "all_beta_nine": True,
        "all_treewidth_at_most_two": True,
        "all_graphs_pairwise_nonisomorphic": True,
        "all_theta_candidates_have_exact_four_round_star_certificates": True,
    }
    assert "No BREC object" in report["scope"]
    assert "No pair354 evaluation" in report["scope"]


def test_finite_simple_connected_control_checks_the_actual_graph_record() -> None:
    record = audit()["bank"]["candidate_records"][0]["graph"]
    assert _graph_record_is_finite_simple_connected(record)
    for mutation in (
        lambda item: item["edge_list"].append(list(item["edge_list"][0])),
        lambda item: item["edge_list"].__setitem__(0, [0, 0]),
        lambda item: item.__setitem__("vertices", item["vertices"] + 1),
        lambda item: item.__setitem__("edges", item["edges"] + 1),
        lambda item: item.__setitem__("graph6", "forged"),
    ):
        forged = copy.deepcopy(record)
        mutation(forged)
        assert not _graph_record_is_finite_simple_connected(forged)
