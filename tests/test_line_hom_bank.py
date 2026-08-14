from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from experiments.brec.audit_pair354_phc_witness_bank import (
    build_bank,
    dense_candidate_hom_count,
)
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_bank import (
    LineHomBankLimits,
    LineHomBankResourceError,
    PathHadamardBank,
    evaluate_line_hom_bank,
    path_hadamard_bank_sha256,
    preflight_line_hom_bank,
)
from ilg_tower.line_hom_column import _endpoint_digest
from ilg_tower.line_pair_round import LinePointOrbits


def _indexed(graph: nx.Graph) -> IndexedGraph:
    edges = tuple(sorted(tuple(sorted(edge)) for edge in graph.edges()))
    return IndexedGraph(graph.number_of_nodes(), np.asarray(edges, dtype=np.int64).reshape((-1, 2)))


def _singleton_orbits(root: IndexedGraph) -> LinePointOrbits:
    count = root.edge_count
    return LinePointOrbits(
        root_order=root.order,
        line_order=count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=np.arange(count, dtype=np.uint32),
        representatives=np.arange(count, dtype=np.int64),
        sizes=np.ones(count, dtype=np.int64),
    )


def _literal_line_graph(root: IndexedGraph) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(root.edge_count))
    for left in range(root.edge_count):
        endpoints = set(map(int, root.endpoints[left]))
        for right in range(left):
            if endpoints.intersection(map(int, root.endpoints[right])):
                graph.add_edge(left, right)
    return graph


@pytest.mark.parametrize("backend", ["numpy", "scipy"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_column_bank_matches_dense_phc_reference(backend: str, batch_size: int) -> None:
    root = _indexed(nx.cycle_graph(5))
    orbits = _singleton_orbits(root)
    bank = build_bank()[0].prefix(3)
    limits = LineHomBankLimits(
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=1_000_000_000,
        max_candidate_row_updates=1_000_000_000,
        max_estimated_peak_payload_bytes=256 * 1024**2,
        max_rss_bytes=768 * 1024**2,
        rss_headroom_bytes=16 * 1024**2,
    )
    result = evaluate_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=101,
        backend=backend,
        batch_size=batch_size,
        limits=limits,
    )
    target = _literal_line_graph(root)
    expected = np.asarray(
        [dense_candidate_hom_count(target, bank, index, modulus=101) for index in range(3)],
        dtype=np.uint64,
    )
    assert np.array_equal(result.values, expected)
    assert result.orbit_contributions.shape == (3, root.edge_count)
    assert result.bank_sha256 == bank.bank_sha256


def test_bank_preflight_counts_and_resource_refusal_are_fail_closed() -> None:
    root = _indexed(nx.cycle_graph(5))
    orbits = _singleton_orbits(root)
    bank = build_bank()[0].prefix(2)
    admitted = preflight_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=101,
        backend="numpy",
        batch_size=2,
        limits=LineHomBankLimits(
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=1_000_000_000,
            max_candidate_row_updates=1_000_000_000,
            max_estimated_peak_payload_bytes=256 * 1024**2,
            max_rss_bytes=768 * 1024**2,
            rss_headroom_bytes=1,
        ),
    )
    assert admitted.admitted is True
    assert admitted.series_recurrences <= 32
    assert admitted.candidates == 2
    refused_limits = LineHomBankLimits(
        max_q_scalar_matvecs=1,
        max_edge_column_updates=1,
        max_candidate_row_updates=1,
        max_estimated_peak_payload_bytes=1,
        max_rss_bytes=768 * 1024**2,
        rss_headroom_bytes=1,
    )
    refused = preflight_line_hom_bank(
        root,
        orbits,
        bank,
        modulus=101,
        backend="numpy",
        batch_size=2,
        limits=refused_limits,
    )
    assert refused.admitted is False
    assert len(refused.rejection_reasons) >= 4
    with pytest.raises(LineHomBankResourceError):
        evaluate_line_hom_bank(
            root,
            orbits,
            bank,
            modulus=101,
            backend="numpy",
            batch_size=2,
            limits=refused_limits,
        )


def test_bank_digest_and_dependency_closed_prefix_reject_mutation() -> None:
    bank = build_bank()[0]
    prefix = bank.prefix(12)
    assert len(prefix.candidates) == 12
    assert prefix.series_recurrences <= bank.series_recurrences
    assert all(
        factor in {node.identifier for node in prefix.nodes}
        for candidate in prefix.candidates
        for factor in candidate.factors
    )
    with pytest.raises(ValueError, match="digest"):
        PathHadamardBank(
            prefix.path_powers,
            prefix.nodes,
            prefix.candidates,
            "0" * 64,
            prefix.max_series_recurrences,
        )
    assert prefix.bank_sha256 == path_hadamard_bank_sha256(
        prefix.path_powers,
        prefix.nodes,
        prefix.candidates,
        prefix.max_series_recurrences,
    )
