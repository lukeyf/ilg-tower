from __future__ import annotations

import networkx as nx

from experiments.tower_endpoints.audit_cfi_endpoint_search import (
    _has_endpoint_reconvergence,
    _tower_decisions,
    compressed_parity_cfi,
    rook_graph_4_4,
    shrikhande_graph,
)
from experiments.tower_endpoints.audit_endpoint_signatures import (
    GraphRecord,
    _isomorphism_impurities,
    _line_record,
    _wl_classes,
    audit_path_loss_ledger,
    exact_stable_pair_histograms,
    path_loss_ledger,
    targeted_controls,
)


def test_exact_batch_signature_is_relabeling_invariant_and_separates() -> None:
    cycle = nx.cycle_graph(6)
    relabeled = nx.relabel_nodes(cycle, {vertex: 2 * vertex + 5 for vertex in cycle})
    triangles = nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3))

    signatures = exact_stable_pair_histograms([cycle, relabeled, triangles])

    assert signatures[0] == signatures[1]
    assert signatures[0] != signatures[2]


def test_small_atlas_endpoint_classes_are_isomorphism_pure() -> None:
    records = [
        record
        for record in (
            GraphRecord(
                f"atlas:{index}",
                nx.convert_node_labels_to_integers(graph),
            )
            for index, graph in enumerate(nx.graph_atlas_g())
        )
        if record.graph.number_of_nodes() <= 5
    ]
    root_classes = _wl_classes(records, chunk_rows=4)
    line_classes = _wl_classes(
        [_line_record(record) for record in records],
        chunk_rows=4,
    )

    assert not _isomorphism_impurities(root_classes)
    assert not _isomorphism_impurities(line_classes)


def test_targeted_controls_cover_whitney_and_path_extinction() -> None:
    controls = targeted_controls()

    assert "positive_tower_does_not_recover_root" in controls
    assert "top_alone_does_not_recover_prefix" in controls

    assert path_loss_ledger(nx.disjoint_union(nx.path_graph(3), nx.path_graph(4))) == (
        0,
        0,
        1,
        1,
        0,
        0,
        0,
    )
    ledger_audit = audit_path_loss_ledger(
        [GraphRecord("paths", nx.disjoint_union(nx.path_graph(3), nx.path_graph(4)))],
        max_depth=4,
    )
    assert ledger_audit["failures"] == 0


def test_adversarial_graph_constructors_have_the_promised_parameters() -> None:
    untwisted = compressed_parity_cfi(nx.complete_graph(4), twisted=False)
    twisted = compressed_parity_cfi(nx.complete_graph(4), twisted=True)

    assert (untwisted.number_of_nodes(), untwisted.number_of_edges()) == (16, 48)
    assert (twisted.number_of_nodes(), twisted.number_of_edges()) == (16, 48)
    assert sorted(dict(untwisted.degree()).values()) == [6] * 16

    rook = rook_graph_4_4()
    shrikhande = shrikhande_graph()
    assert (rook.number_of_nodes(), rook.number_of_edges()) == (16, 48)
    assert (shrikhande.number_of_nodes(), shrikhande.number_of_edges()) == (16, 48)
    assert sorted(dict(shrikhande.degree()).values()) == [6] * 16


def test_reconvergence_detector_and_small_cfi_trace() -> None:
    def decisions(trace: list[bool]) -> list[dict[str, object]]:
        return [{"equivalent": value} for value in trace]

    assert _has_endpoint_reconvergence(decisions([True, False, True]))
    assert _has_endpoint_reconvergence(decisions([False, True, False, True]))
    assert not _has_endpoint_reconvergence(decisions([True, False, False]))
    assert not _has_endpoint_reconvergence(decisions([True, True, False]))

    untwisted = compressed_parity_cfi(nx.complete_graph(4), twisted=False)
    twisted = compressed_parity_cfi(nx.complete_graph(4), twisted=True)
    assert not nx.is_isomorphic(untwisted, twisted)

    trace = _tower_decisions(untwisted, twisted, max_depth=2)
    assert [record["equivalent"] for record in trace] == [True, False, False]
    assert not _has_endpoint_reconvergence(trace)
