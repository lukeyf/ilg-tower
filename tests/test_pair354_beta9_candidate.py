from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np

from experiments._provenance import content_sha256
from experiments.brec.audit_pair354_beta9_candidate import (
    BASE_EDGES,
    BASE_GRAPH6,
    audit,
    base_automorphisms,
    base_graph,
    build_chain,
    canonical_branch_lengths,
    exact_treewidth_small,
    exact_width_two_decomposition,
    final_candidate_branch_profile,
    final_candidate_hom_count,
    length_two_backbone_hom_count,
    line_graph_power_pullback_reference,
    width_two_elimination,
)


def _direct_width_two_hom_count(pattern: nx.Graph, host: nx.Graph) -> int:
    """Generic factor elimination, independent of the candidate's circuit."""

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

    assert all(scope == () for scope, _values in factors)
    result = 1
    for _scope, values in factors:
        result *= values[()]
    return result


def test_pair354_base_and_branch_quotient_are_pinned() -> None:
    graph = base_graph()
    assert nx.to_graph6_bytes(graph, header=False).decode("ascii").strip() == BASE_GRAPH6
    assert tuple(sorted(tuple(sorted(edge)) for edge in graph.edges())) == BASE_EDGES
    assert len(base_automorphisms()) == 36
    assert exact_treewidth_small(graph)[0] == 4

    lengths = tuple(range(1, len(BASE_EDGES) + 1))
    canonical = canonical_branch_lengths(lengths)
    assert canonical <= lengths
    assert canonical_branch_lengths(canonical) == canonical
    assert canonical_branch_lengths((2,) * len(BASE_EDGES)) == (2,) * len(BASE_EDGES)


def test_beta9_chain_is_exact_and_first_reaches_width_two_at_depth_four() -> None:
    states, transitions = build_chain()
    assert [(state.graph.number_of_nodes(), state.graph.number_of_edges()) for state in states] == [
        (22, 30),
        (30, 38),
        (38, 46),
        (46, 54),
        (54, 62),
    ]
    assert [
        state.graph.number_of_edges() - state.graph.number_of_nodes() + 1 for state in states
    ] == [9] * 5
    assert [
        tuple(len(state.branch_paths[index]) - 1 for index in (12, 13, 14)) for state in states
    ] == [(2, 2, 2), (1, 2, 3), (0, 2, 4), (0, 1, 5), (0, 0, 6)]
    assert [width_two_elimination(state.graph) is not None for state in states] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert [transition["centers_sha256"] for transition in transitions] == [
        "b5d6a4694622015834ce954c7c207ec8b1466f09d2c7d889e383cae176355b6d",
        "97de1268d44368854b9499674d32b5196e67a2cfc961a023ec1d09574c987cf3",
        "c75746395107b0959a63f69b7b131ac36ee14bbf81381bc9d711e30ee62f31b4",
        "0a1dc1a770c5b46619ef660c14d9b552b7d772ba42df8445c52b2af1c025067e",
    ]

    decomposition = exact_width_two_decomposition(states[-1].graph)
    assert decomposition["width"] == 2
    assert decomposition["certificate_sha256"] == (
        "bf5233af2178b209f384f528067d73edfa57f98c711db41304b7ef62df8d9609"
    )

    profile = final_candidate_branch_profile(states[-1])
    assert profile["x_to_u_path_lengths"] == [2, 6, 6]
    assert profile["each_u_to_m_path_lengths"] == [2, 6, 6]
    assert profile["closed_walk_length_at_m"] == 6
    assert profile["path_partition_certificate"] == {
        "edge_disjoint": True,
        "interior_vertex_disjoint": True,
        "covered_edges": 62,
    }


def test_final_candidate_matrix_circuit_matches_direct_hom_counts() -> None:
    final_pattern = build_chain()[0][-1].graph
    hosts = (
        nx.empty_graph(1),
        nx.path_graph(2),
        nx.path_graph(3),
        nx.cycle_graph(3),
        nx.cycle_graph(4),
    )
    for host in hosts:
        direct = _direct_width_two_hom_count(final_pattern, host)
        circuit = final_candidate_hom_count(host)
        assert circuit == direct
        assert final_candidate_hom_count(host, modulus=101) == direct % 101


def test_line_graph_power_pullback_identity_is_exact() -> None:
    predecessors = (
        nx.empty_graph(1),
        nx.path_graph(2),
        nx.path_graph(3),
        nx.cycle_graph(3),
        nx.cycle_graph(4),
    )
    for predecessor in predecessors:
        edges = tuple(sorted(tuple(sorted(edge)) for edge in predecessor.edges()))
        incidence = np.zeros((predecessor.number_of_nodes(), len(edges)), dtype=object)
        for edge_index, (left, right) in enumerate(edges):
            incidence[left, edge_index] = 1
            incidence[right, edge_index] = 1
        line_adjacency = incidence.T @ incidence - 2 * np.eye(len(edges), dtype=object)
        for exponent in (2, 6):
            direct = np.linalg.matrix_power(line_adjacency, exponent)
            pulled_back = line_graph_power_pullback_reference(predecessor, exponent)
            assert np.array_equal(pulled_back, direct)


def test_candidate_is_source_only_and_root_leading_coordinate_is_equal() -> None:
    report = audit()
    assert [state["edge_list_sha256"] for state in report["candidate"]["states"]] == [
        "b62b186dd5b79dc308792c550d0942ae78c0d182373e4e7552bd7e03c4faf077",
        "1b367690d0743700c190dc823fce721e9a7017959b9cc8c53f5ec81ddbc70d5c",
        "99a0892754e5f4010baa5c884d38f3c3604788972a3ac49b9c72aae3cabd09f4",
        "1ad1485c5526f2c803a8fc6a21c53ea0f41138487bd5b649268cd57b00cc62c4",
        "fef82206b1f09f41d5d6290235eb4f3b8ecca105c440b627542287f68bfbd034",
    ]
    assert report["root_diagnostic"]["even_hom_count"] == 110_331_589_416_749_484
    assert report["root_diagnostic"]["odd_hom_count"] == 110_331_589_416_749_484
    assert report["root_diagnostic"]["odd_minus_even"] == 0
    assert report["candidate"]["final_matrix_circuit"]["ordinary_matrix_products"] == 5
    assert report["candidate"]["final_matrix_circuit"]["small_host_counts"] == {
        "isolated_vertex": 0,
        "single_edge": 2,
        "triangle": 761_737_383_513_084,
    }
    assert report["beta_three_bank_obstruction"]["applies_to"] == (
        "the complete 639-pattern h26 fourth-boundary bank"
    )
    assert report["scope"] == {
        "brec_loaded": False,
        "line_graph_built": False,
        "separation_claim": False,
        "certified": (
            "an explicit beta-nine local-tree chain, a positive leading pullback "
            "support, and a width-two final source"
        ),
        "not_certified": (
            "hom-count separation at L^4, minimum separation depth four, or any "
            "nonseparation conclusion"
        ),
    }

    # A second, independent tiny-host check keeps the closed root contraction
    # from becoming a CFI-specific hard-coded value.
    host = nx.cycle_graph(3)
    assert length_two_backbone_hom_count(host) == 305_664


def test_persisted_candidate_is_source_bound() -> None:
    path = Path("results/brec_pair354_beta9_candidate.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["content_sha256"] == content_sha256(document)
    expected = audit()
    assert {key: value for key, value in document.items() if key != "content_sha256"} == expected
