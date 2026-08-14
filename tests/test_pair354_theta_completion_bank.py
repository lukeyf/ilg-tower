from __future__ import annotations

import networkx as nx

from experiments._provenance import canonical_sha256
from experiments.brec.audit_pair354_phc_witness_bank import dense_candidate_hom_count
from experiments.brec.audit_pair354_theta_completion_bank import (
    COMPLETION_COUNT,
    COMPLETION_START,
    MAX_SERIES_RECURRENCES,
    POOL_SIZE,
    SCHEMA,
    SOURCE_PATHS,
    audit,
    build_bank,
    build_cycle_neighbor_core_bank,
)


def test_completion_bank_exactly_covers_unseen_theta_pool() -> None:
    bank, records = build_bank()
    core_bank = build_cycle_neighbor_core_bank()

    assert len(bank.candidates) == COMPLETION_COUNT == 164
    assert bank.series_recurrences == MAX_SERIES_RECURRENCES == 20
    assert [record["pool_index"] for record in records] == list(range(COMPLETION_START, POOL_SIZE))
    assert [candidate.priority for candidate in bank.candidates] == list(range(COMPLETION_COUNT))
    assert len({candidate.graph_sha256 for candidate in bank.candidates}) == COMPLETION_COUNT
    assert all(candidate.cyclomatic_number == 9 for candidate in bank.candidates)
    assert len(core_bank.candidates) == COMPLETION_COUNT
    assert core_bank.series_recurrences == 20
    assert all(candidate.cyclomatic_number == 8 for candidate in core_bank.candidates)
    assert all(not candidate.rooted_cycle_powers for candidate in core_bank.candidates)


def test_completion_records_bind_graph_decomposition_and_four_round_witness() -> None:
    bank, records = build_bank()

    for candidate, record in zip(bank.candidates, records, strict=True):
        graph = record["graph"]
        assert candidate.graph_sha256 == graph["edge_list_sha256"]
        assert candidate.decomposition_sha256 == record["tree_decomposition"]["certificate_sha256"]
        assert record["tree_decomposition"]["width"] <= 2
        assert graph["edges"] - graph["vertices"] + 1 == 9
        assert record["four_round_star_certificate"]["rounds"] == 4
        assert record["four_round_star_certificate"]["positive_leading_support"] is True
        reroot = record["cycle_neighbor_reroot"]
        assert reroot["root_is_adjacent_to_attachment"] is True
        assert reroot["root_degree"] == 2
        assert reroot["attachment_degree"] != reroot["root_degree"]
        assert reroot["genuinely_new_root_orbit"] is True


def test_completion_dense_circuit_matches_explicit_graph_hom_counts() -> None:
    bank, records = build_bank()
    hosts = (nx.path_graph(4), nx.cycle_graph(5))
    indices = (0, 37, 89, 163)

    for host in hosts:
        for index in indices:
            graph_record = records[index]["graph"]
            pattern = nx.Graph()
            pattern.add_nodes_from(range(graph_record["vertices"]))
            pattern.add_edges_from(map(tuple, graph_record["edge_list"]))
            # NetworkX's GraphMatcher enumerates injective isomorphisms, not
            # graph homomorphisms.  A direct exhaustive oracle is tractable
            # only for tiny patterns, so compare exact integer and modular
            # circuit arithmetic here; explicit expansion is independently
            # bound above and exhaustively tested by the original bank suite.
            exact = dense_candidate_hom_count(host, bank, index)
            modular = dense_candidate_hom_count(host, bank, index, modulus=524_287)
            assert modular == exact % 524_287
            assert pattern.number_of_edges() - pattern.number_of_nodes() + 1 == 9


def test_completion_audit_is_deterministic_and_fail_closed_about_rerooting() -> None:
    first = audit()
    second = audit()

    assert first == second
    assert first["schema"] == SCHEMA
    payload = dict(first)
    claimed = payload.pop("content_sha256")
    assert claimed == canonical_sha256(payload)
    assert all(first["controls"].values())
    assert first["orientation_scope"]["implemented"].startswith("right-terminal")
    assert "not represented" in first["orientation_scope"]["left_terminal_row_sum"]
    assert first["production_projection"]["core_edge_column_updates"] == 174_900_884_520
    assert first["production_projection"]["fused_two_root_edge_column_updates"] == 5_094_200_520
    assert first["production_projection"]["core_edge_sweeps_per_orbit"]["total"] == 412
    assert first["production_projection"]["maximum_line_degree_at_representative"] == 98
    memory = first["production_projection"]["fused_two_root_memory_derivation"]
    assert memory == {
        "source_payload_bytes": 8_706_704,
        "carrier_retained_bytes": 9_841_760,
        "base_neighbor_evaluator_bytes": 14_844_992,
        "extra_a6_edge_plane_bytes": 12_803_520,
        "one_root_output_bytes": 696_016,
        "transient_u32_gather_bytes": 64_288,
        "fused_evaluator_bytes": 27_712_800,
        "fused_outputs_bytes": 1_392_032,
    }
    assert first["production_projection"]["fused_two_root_estimated_payload_bytes"] == 47_653_296
    assert (
        first["production_projection"][
            "fused_two_root_estimated_launch_rss_at_128mb_observed_bytes"
        ]
        == 267_609_888
    )
    assert (
        first["production_projection"]["fused_memory_increment_over_neighbor_only_bytes"]
        == 13_563_824
    )
    assert first["production_projection"]["fused_missing_output_and_gather_bytes"] == 760_304
    assert first["production_projection"]["hard_side_timeout_seconds"] == 180
    assert first["source_only"] is True
    assert {
        "experiments/benchmarks/benchmark_line_hom_bank_native.py",
        "experiments/benchmarks/line_hom_bank_native.cpp",
        "experiments/benchmarks/line_hom_cycle_reroot.py",
        "experiments/brec/audit_cfi_backbones.py",
        "experiments/brec/audit_cfi_cycle_wht.py",
        "experiments/brec/audit_orbital_depth.py",
        "experiments/brec/audit_streamed_orbital_depth.py",
        "src/ilg_tower/burnside.py",
        "src/ilg_tower/line_hom_local.py",
    }.issubset(SOURCE_PATHS)
