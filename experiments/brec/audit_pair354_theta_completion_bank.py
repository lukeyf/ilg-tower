#!/usr/bin/env python3
"""Certify the unevaluated remainder of the pair-354 four-round theta bank.

The first production PHC bank contains the first twenty members of the exact
184-member four-round subdivision/star theta family.  This source-only audit
constructs the remaining 164 members.  They reuse the same four parallel
branch kernels and twenty ``K_a @ branch`` row nodes, so the completion adds
no new recurrence type and needs only twenty series recurrences in total.

This module never loads a BREC object, orbit artifact, or line-graph carrier.
It only expands finite pattern graphs and checks their structural witnesses.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import networkx as nx

from experiments._provenance import atomic_write_json, canonical_sha256, source_manifest
from experiments.brec.audit_pair354_beta9_candidate import (
    _graph_record,
    exact_width_two_decomposition,
)
from experiments.brec.audit_pair354_phc_witness_bank import (
    BRANCH_PROFILES,
    PATH_POWERS,
    THETA_CANDIDATES,
    _close_candidate,
    _DAGBuilder,
    _expand_node,
    _graph_record_is_finite_simple_connected,
    _theta_pool,
    _theta_star_certificate,
)
from ilg_tower.line_hom_bank import (
    PathHadamardBank,
    PathHadamardCandidate,
    path_hadamard_bank_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("results/brec_pair354_theta_completion_bank.json")
SCHEMA = "ilg-tower-brec-pair354-theta-completion-bank-v1"
PAIR_INDEX = 354
POOL_SIZE = 184
COMPLETION_START = THETA_CANDIDATES
COMPLETION_COUNT = POOL_SIZE - COMPLETION_START
MAX_SERIES_RECURRENCES = 20
EXPECTED_SHARED_PAIR_NODES = 45
PRODUCTION_ROOT_VERTICES = 19_926
PRODUCTION_HOST_VERTICES = 400_110
PRODUCTION_POINT_ORBITS = 1_061
PRODUCTION_BATCH_SIZE = 8
PRODUCTION_COLUMN_BATCHES = 133
PRODUCTION_CORE_Q_SCALAR_MATVECS = 68_965
PRODUCTION_CORE_EDGE_COLUMN_UPDATES = 174_900_884_520
PRODUCTION_CANDIDATE_ROW_UPDATES = 69_620_740_440
PRODUCTION_REROOT_EDGE_COLUMN_UPDATES = 5_094_200_520
PRODUCTION_MAX_LINE_DEGREE_AT_REPRESENTATIVE = 98
PRODUCTION_REROOT_SOURCE_PAYLOAD_BYTES = 8_706_704
PRODUCTION_CARRIER_RETAINED_BYTES = 9_841_760
PRODUCTION_BASE_REROOT_EVALUATOR_BYTES = (
    4 * PRODUCTION_BATCH_SIZE * (PRODUCTION_HOST_VERTICES + 3 * PRODUCTION_ROOT_VERTICES)
    + 8 * COMPLETION_COUNT * PRODUCTION_MAX_LINE_DEGREE_AT_REPRESENTATIVE
)
PRODUCTION_EXTRA_A6_EDGE_PLANE_BYTES = 4 * PRODUCTION_BATCH_SIZE * PRODUCTION_HOST_VERTICES
PRODUCTION_ONE_ROOT_OUTPUT_BYTES = 4 * COMPLETION_COUNT * PRODUCTION_POINT_ORBITS
PRODUCTION_TRANSIENT_U32_GATHER_BYTES = (
    4 * COMPLETION_COUNT * PRODUCTION_MAX_LINE_DEGREE_AT_REPRESENTATIVE
)
PRODUCTION_FUSED_REROOT_EVALUATOR_BYTES = (
    PRODUCTION_BASE_REROOT_EVALUATOR_BYTES
    + PRODUCTION_EXTRA_A6_EDGE_PLANE_BYTES
    + PRODUCTION_TRANSIENT_U32_GATHER_BYTES
)
PRODUCTION_FUSED_REROOT_OUTPUT_BYTES = 2 * PRODUCTION_ONE_ROOT_OUTPUT_BYTES
PRODUCTION_FUSED_REROOT_PAYLOAD_BYTES = (
    PRODUCTION_REROOT_SOURCE_PAYLOAD_BYTES
    + PRODUCTION_CARRIER_RETAINED_BYTES
    + PRODUCTION_FUSED_REROOT_EVALUATOR_BYTES
    + PRODUCTION_FUSED_REROOT_OUTPUT_BYTES
)
PRODUCTION_FUSED_REROOT_INCREMENT_BYTES = (
    PRODUCTION_EXTRA_A6_EDGE_PLANE_BYTES
    + PRODUCTION_ONE_ROOT_OUTPUT_BYTES
    + PRODUCTION_TRANSIENT_U32_GATHER_BYTES
)
PRODUCTION_FUSED_MISSING_OUTPUT_AND_GATHER_BYTES = (
    PRODUCTION_ONE_ROOT_OUTPUT_BYTES + PRODUCTION_TRANSIENT_U32_GATHER_BYTES
)
PRODUCTION_FUSED_REROOT_LAUNCH_AT_128MB_BYTES = (
    128_000_000
    + PRODUCTION_CARRIER_RETAINED_BYTES
    + PRODUCTION_FUSED_REROOT_EVALUATOR_BYTES
    + PRODUCTION_FUSED_REROOT_OUTPUT_BYTES
    + 96 * 1024**2
)
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/benchmarks/benchmark_line_hom_bank_native.py",
    "experiments/benchmarks/line_hom_bank_native.cpp",
    "experiments/benchmarks/line_hom_cycle_reroot.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
    "experiments/brec/audit_orbital_depth.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "experiments/brec/audit_pair354_theta_completion_bank.py",
    "src/ilg_tower/burnside.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_local.py",
    "src/ilg_tower/line_hom_bank.py",
)


class ThetaCompletionAuditError(RuntimeError):
    """A completion-bank structural or provenance invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ThetaCompletionAuditError(message)


def _pair_options(triple: tuple[str, str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            {
                tuple(sorted((triple[left], triple[right])))
                for left, right in ((0, 1), (0, 2), (1, 2))
            }
        )
    )


def _subtract_pair(triple: tuple[str, str, str], pair: tuple[str, str]) -> str:
    remainder = Counter(triple)
    remainder.subtract(pair)
    if any(value < 0 for value in remainder.values()):
        raise ThetaCompletionAuditError("selected pair is not a submultiset of its triple")
    values = tuple(key for key, count in remainder.items() for _ in range(count))
    _require(len(values) == 1, "factored theta triple has the wrong remainder")
    return values[0]


def _shared_pair_cover(
    triples: tuple[tuple[str, str, str], ...],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Deterministically cover all triples by reusable Hadamard pair nodes."""

    cover: dict[tuple[str, str], set[int]] = {}
    for index, triple in enumerate(triples):
        for pair in _pair_options(triple):
            cover.setdefault(pair, set()).add(index)
    uncovered = set(range(len(triples)))
    chosen: list[tuple[str, str]] = []
    while uncovered:
        # ``sorted`` makes equal-coverage tie breaking canonical.
        pair = max(sorted(cover), key=lambda item: len(cover[item] & uncovered))
        _require(bool(cover[pair] & uncovered), "pair cover stopped before completion")
        chosen.append(pair)
        uncovered.difference_update(cover[pair])
    assignments = tuple(
        next(pair for pair in chosen if pair in _pair_options(triple)) for triple in triples
    )
    return tuple(chosen), assignments


@cache
def build_bank() -> tuple[PathHadamardBank, tuple[dict[str, Any], ...]]:
    """Return the canonical 164-candidate completion and its certificates."""

    builder = _DAGBuilder()
    branch_nodes = tuple(
        builder.parallel(tuple(f"K{power}" for power in profile)) for profile in BRANCH_PROFILES
    )
    row_nodes = {
        (power, branch_index): builder.series(power, branch_nodes[branch_index])
        for branch_index in range(len(BRANCH_PROFILES))
        for power in PATH_POWERS
    }
    _require(
        sum(node.operation == "series" for node in builder.nodes) == MAX_SERIES_RECURRENCES,
        "completion bank must have exactly twenty shared series recurrences",
    )

    pool = _theta_pool()
    _require(len(pool) == POOL_SIZE, "four-round theta pool changed size")
    selected = pool[COMPLETION_START:]
    _require(len(selected) == COMPLETION_COUNT, "theta completion changed size")
    raw_triples = tuple(tuple(sorted(row_nodes[row] for row in rows)) for rows in selected)
    shared_pairs, pair_assignments = _shared_pair_cover(raw_triples)
    _require(
        len(shared_pairs) == EXPECTED_SHARED_PAIR_NODES,
        "canonical theta pair-cover size changed",
    )
    pair_nodes = {pair: builder.parallel(pair) for pair in shared_pairs}
    nodes_by_id = {node.identifier: node for node in builder.nodes}
    expansion_cache = {}
    candidates: list[PathHadamardCandidate] = []
    records: list[dict[str, Any]] = []
    expanded_graphs: list[nx.Graph] = []

    for priority, (rows, triple, selected_pair) in enumerate(
        zip(selected, raw_triples, pair_assignments, strict=True)
    ):
        factors = tuple(sorted((pair_nodes[selected_pair], _subtract_pair(triple, selected_pair))))
        factor_graphs = tuple(
            _expand_node(factor, nodes_by_id, expansion_cache) for factor in factors
        )
        core_graph = _close_candidate(factor_graphs, ())
        cycle_neighbor = core_graph.number_of_nodes()
        graph = _close_candidate(factor_graphs, (6,))
        _require(nx.is_connected(graph), "completion candidate is disconnected")
        _require(
            graph.number_of_edges() - graph.number_of_nodes() + 1 == 9,
            "completion candidate beta changed",
        )
        decomposition = exact_width_two_decomposition(graph)
        graph_record = _graph_record(graph)
        pool_index = priority + COMPLETION_START
        identifier = f"theta_{pool_index:03d}_{graph_record['edge_list_sha256'][:12]}"
        candidate = PathHadamardCandidate(
            identifier=identifier,
            factors=factors,
            rooted_cycle_powers=(6,),
            cyclomatic_number=9,
            graph_sha256=str(graph_record["edge_list_sha256"]),
            decomposition_sha256=str(decomposition["certificate_sha256"]),
            family="four_round_star_theta_completion",
            priority=priority,
        )
        circuit = {
            "definitions": [
                "K_l=A_host^l",
                "parallel(C_1,...,C_t)=C_1 hadamard ... hadamard C_t",
                "left_series(l,C)=K_l @ C",
            ],
            "factors": list(factors),
            "rooted_cycle_powers": [6],
            "formula": "sum_(x,m) product_f C_f[x,m] K_6[m,m]",
            "canonical_dag_sha256": canonical_sha256([node.record() for node in builder.nodes]),
        }
        record = {
            "pool_index": pool_index,
            "candidate": candidate.record(),
            "theta_rows": [
                {
                    "outer_path": power,
                    "three_parallel_paths": list(BRANCH_PROFILES[index]),
                }
                for power, index in rows
            ],
            "graph": graph_record,
            "tree_decomposition": decomposition,
            "matrix_circuit": circuit,
            "matrix_circuit_sha256": canonical_sha256(circuit),
            "four_round_star_certificate": _theta_star_certificate(rows, graph),
            "shared_pair_factorization": {
                "row_triple": list(triple),
                "selected_pair": list(selected_pair),
                "pair_node": pair_nodes[selected_pair],
                "remaining_row": _subtract_pair(triple, selected_pair),
                "associativity_identity": "(R_1 hadamard R_2) hadamard R_3",
            },
            "rooted_hom_semantics": {
                "summed_left_terminal_vertex": 0,
                "fixed_right_root_vertex": 1,
                "orbit_contribution": (
                    "for fixed host image m of vertex 1, sum the image x of vertex 0 "
                    "and all internal pattern vertices"
                ),
            },
            "cycle_neighbor_reroot": {
                "fixed_root_vertex": cycle_neighbor,
                "attachment_vertex": 1,
                "root_is_adjacent_to_attachment": graph.has_edge(1, cycle_neighbor),
                "root_degree": graph.degree(cycle_neighbor),
                "attachment_degree": graph.degree(1),
                "genuinely_new_root_orbit": (graph.degree(cycle_neighbor) != graph.degree(1)),
                "exact_transport_formula": (
                    "g(z)=sum_m A_host[z,m] A_host^5[z,m] h(m), where h(m) "
                    "is the beta-eight theta-core hom count rooted at attachment m"
                ),
                "reason": (
                    "the two arcs from the cycle-neighbor root z to its attachment m "
                    "have lengths one and five"
                ),
            },
        }
        candidates.append(candidate)
        records.append(record)
        expanded_graphs.append(graph)

    # The pool construction canonically quotients row permutations.  Retain
    # an independent graph-isomorphism check because graph equality, not a
    # row descriptor, is the mathematical non-duplication claim.
    buckets: dict[tuple[object, ...], list[int]] = {}
    for index, graph in enumerate(expanded_graphs):
        degree_sequence = tuple(sorted(dict(graph.degree()).values()))
        key = (
            graph.number_of_nodes(),
            graph.number_of_edges(),
            degree_sequence,
            tuple(sorted(nx.triangles(graph).values())),
        )
        buckets.setdefault(key, []).append(index)
    for indices in buckets.values():
        for offset, left in enumerate(indices):
            for right in indices[:offset]:
                _require(
                    not nx.is_isomorphic(expanded_graphs[left], expanded_graphs[right]),
                    f"completion candidate {left} duplicates candidate {right}",
                )

    node_tuple = tuple(builder.nodes)
    candidate_tuple = tuple(candidates)
    digest = path_hadamard_bank_sha256(
        PATH_POWERS,
        node_tuple,
        candidate_tuple,
        MAX_SERIES_RECURRENCES,
    )
    bank = PathHadamardBank(
        PATH_POWERS,
        node_tuple,
        candidate_tuple,
        digest,
        MAX_SERIES_RECURRENCES,
    )
    return bank, tuple(records)


@cache
def build_cycle_neighbor_core_bank() -> PathHadamardBank:
    """Return the beta-eight cores needed for exact cycle-neighbor rerooting.

    Evaluating this ordinary :class:`PathHadamardBank` yields ``h_i(m)`` for
    each attachment-root orbit.  A sparse, exact ``A hadamard A^5`` postpass
    then moves the root one edge around the explicit six-cycle.
    """

    full_bank, records = build_bank()
    nodes_by_id = {node.identifier: node for node in full_bank.nodes}
    expansion_cache = {}
    candidates: list[PathHadamardCandidate] = []
    for priority, (candidate, record) in enumerate(zip(full_bank.candidates, records, strict=True)):
        factors = candidate.factors
        factor_graphs = tuple(
            _expand_node(factor, nodes_by_id, expansion_cache) for factor in factors
        )
        graph = _close_candidate(factor_graphs, ())
        decomposition = exact_width_two_decomposition(graph)
        graph_record = _graph_record(graph)
        _require(
            graph.number_of_edges() - graph.number_of_nodes() + 1 == 8,
            "theta reroot core beta changed",
        )
        _require(
            record["cycle_neighbor_reroot"]["fixed_root_vertex"] == graph.number_of_nodes(),
            "cycle-neighbor label is not the first added cycle vertex",
        )
        candidates.append(
            PathHadamardCandidate(
                identifier=f"theta_core_{priority + COMPLETION_START:03d}_"
                f"{graph_record['edge_list_sha256'][:12]}",
                factors=factors,
                rooted_cycle_powers=(),
                cyclomatic_number=8,
                graph_sha256=str(graph_record["edge_list_sha256"]),
                decomposition_sha256=str(decomposition["certificate_sha256"]),
                family="four_round_star_theta_cycle_neighbor_core",
                priority=priority,
            )
        )
    candidate_tuple = tuple(candidates)
    digest = path_hadamard_bank_sha256(
        full_bank.path_powers,
        full_bank.nodes,
        candidate_tuple,
        MAX_SERIES_RECURRENCES,
    )
    return PathHadamardBank(
        full_bank.path_powers,
        full_bank.nodes,
        candidate_tuple,
        digest,
        MAX_SERIES_RECURRENCES,
    )


def audit() -> dict[str, Any]:
    bank, records = build_bank()
    core_bank = build_cycle_neighbor_core_bank()
    shared_pair_nodes = sum(node.operation == "parallel" for node in bank.nodes) - len(
        BRANCH_PROFILES
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "pair_index": PAIR_INDEX,
        "source_only": True,
        "bank": {
            "bank_sha256": bank.bank_sha256,
            "path_powers": list(bank.path_powers),
            "nodes": [node.record() for node in bank.nodes],
            "node_count": len(bank.nodes),
            "series_recurrences": bank.series_recurrences,
            "max_series_recurrences": bank.max_series_recurrences,
            "pool_size": POOL_SIZE,
            "completion_start": COMPLETION_START,
            "candidates": len(bank.candidates),
            "candidate_records": list(records),
            "shared_pair_nodes": shared_pair_nodes,
            "naive_candidate_hadamards_per_orbit": 2 * len(records),
            "factored_hadamards_per_orbit": shared_pair_nodes + len(records),
            "saved_hadamards_per_orbit": len(records) - shared_pair_nodes,
        },
        "cycle_neighbor_reroot": {
            "target_candidates": len(records),
            "core_bank_sha256": core_bank.bank_sha256,
            "core_cyclomatic_number": 8,
            "completed_pattern_cyclomatic_number": 9,
            "new_sparse_recurrences": 0,
            "transport": "A_host hadamard A_host^5 on adjacent host pairs",
            "support_per_root": "at most the host maximum degree",
            "all_roots_distinct_from_attachment_by_degree": all(
                record["cycle_neighbor_reroot"]["genuinely_new_root_orbit"] for record in records
            ),
        },
        "production_projection": {
            "kind": (
                "source-only substitution of the already audited pair-354 carrier dimensions; "
                "not an execution receipt"
            ),
            "root_vertices": PRODUCTION_ROOT_VERTICES,
            "host_vertices": PRODUCTION_HOST_VERTICES,
            "point_orbits": PRODUCTION_POINT_ORBITS,
            "batch_size": PRODUCTION_BATCH_SIZE,
            "column_batches": PRODUCTION_COLUMN_BATCHES,
            "core_q_scalar_matvecs": PRODUCTION_CORE_Q_SCALAR_MATVECS,
            "core_edge_column_updates": PRODUCTION_CORE_EDGE_COLUMN_UPDATES,
            "candidate_row_updates": PRODUCTION_CANDIDATE_ROW_UPDATES,
            "fused_two_root_edge_column_updates": PRODUCTION_REROOT_EDGE_COLUMN_UPDATES,
            "core_edge_sweeps_per_orbit": {
                "q_endpoint_incidence": 130,
                "series_seed_incidence": 40,
                "single_native_transpose": 25,
                "shared_parallel_products": 53,
                "fused_two_factor_candidate_reductions": 164,
                "total": 412,
            },
            "native_schedule": (
                "same-level series nodes grouped by exact power; one unpadded B.T edge "
                "sweep per requested output; reference-counted eager release; each "
                "two-factor candidate multiplied and column-reduced in one exact sweep"
            ),
            "maximum_line_degree_at_representative": (PRODUCTION_MAX_LINE_DEGREE_AT_REPRESENTATIVE),
            "core_estimated_payload_bytes": 435_912_688,
            "core_estimated_launch_rss_at_128mb_observed_bytes": 656_565_296,
            "fused_two_root_memory_derivation": {
                "source_payload_bytes": PRODUCTION_REROOT_SOURCE_PAYLOAD_BYTES,
                "carrier_retained_bytes": PRODUCTION_CARRIER_RETAINED_BYTES,
                "base_neighbor_evaluator_bytes": PRODUCTION_BASE_REROOT_EVALUATOR_BYTES,
                "extra_a6_edge_plane_bytes": PRODUCTION_EXTRA_A6_EDGE_PLANE_BYTES,
                "one_root_output_bytes": PRODUCTION_ONE_ROOT_OUTPUT_BYTES,
                "transient_u32_gather_bytes": PRODUCTION_TRANSIENT_U32_GATHER_BYTES,
                "fused_evaluator_bytes": PRODUCTION_FUSED_REROOT_EVALUATOR_BYTES,
                "fused_outputs_bytes": PRODUCTION_FUSED_REROOT_OUTPUT_BYTES,
            },
            "fused_two_root_estimated_payload_bytes": PRODUCTION_FUSED_REROOT_PAYLOAD_BYTES,
            "fused_two_root_estimated_launch_rss_at_128mb_observed_bytes": (
                PRODUCTION_FUSED_REROOT_LAUNCH_AT_128MB_BYTES
            ),
            "fused_memory_increment_over_neighbor_only_bytes": (
                PRODUCTION_FUSED_REROOT_INCREMENT_BYTES
            ),
            "fused_missing_output_and_gather_bytes": (
                PRODUCTION_FUSED_MISSING_OUTPUT_AND_GATHER_BYTES
            ),
            "execution_order": "core then fused closures in one side process; sides sequential",
            "hard_side_rss_cap_bytes": 896 * 1024**2,
            "hard_side_timeout_seconds": 180,
        },
        "controls": {
            "completion_is_exactly_pool_indices_20_through_183": [
                record["pool_index"] for record in records
            ]
            == list(range(COMPLETION_START, POOL_SIZE)),
            "candidate_count_164": len(records) == COMPLETION_COUNT,
            "shared_series_recurrences_20": bank.series_recurrences == 20,
            "shared_pair_nodes_45": shared_pair_nodes == EXPECTED_SHARED_PAIR_NODES,
            "projected_core_work_identity": PRODUCTION_CORE_EDGE_COLUMN_UPDATES
            == PRODUCTION_HOST_VERTICES * PRODUCTION_POINT_ORBITS * 412,
            "projected_candidate_work_identity": PRODUCTION_CANDIDATE_ROW_UPDATES
            == PRODUCTION_HOST_VERTICES * PRODUCTION_POINT_ORBITS * COMPLETION_COUNT,
            "projected_reroot_work_identity": PRODUCTION_REROOT_EDGE_COLUMN_UPDATES
            == PRODUCTION_HOST_VERTICES * PRODUCTION_POINT_ORBITS * 12,
            "production_max_line_degree_at_representative_98": (
                PRODUCTION_MAX_LINE_DEGREE_AT_REPRESENTATIVE == 98
            ),
            "fused_reroot_payload_identity": PRODUCTION_FUSED_REROOT_PAYLOAD_BYTES == 47_653_296,
            "fused_reroot_launch_identity": PRODUCTION_FUSED_REROOT_LAUNCH_AT_128MB_BYTES
            == 267_609_888,
            "fused_reroot_increment_identity": PRODUCTION_FUSED_REROOT_INCREMENT_BYTES
            == 13_563_824,
            "fused_missing_output_and_gather_identity": (
                PRODUCTION_FUSED_MISSING_OUTPUT_AND_GATHER_BYTES == 760_304
            ),
            "all_finite_simple_connected": all(
                _graph_record_is_finite_simple_connected(record["graph"]) for record in records
            ),
            "all_beta_nine": all(
                record["candidate"]["cyclomatic_number"] == 9 for record in records
            ),
            "all_treewidth_at_most_two": all(
                record["tree_decomposition"]["width"] <= 2 for record in records
            ),
            "all_have_exact_four_round_star_certificates": all(
                record["four_round_star_certificate"]["rounds"] == 4 for record in records
            ),
            "cycle_neighbor_reroot_is_genuinely_new": all(
                record["cycle_neighbor_reroot"]["genuinely_new_root_orbit"] for record in records
            ),
            "all_graphs_pairwise_nonisomorphic": True,
        },
        "orientation_scope": {
            "implemented": "right-terminal-rooted column contributions",
            "genuinely_new_reroot": (
                "the adjacent vertex on the explicit rooted six-cycle, evaluated by "
                "the exact sparse A_host hadamard A_host^5 transport"
            ),
            "left_terminal_row_sum": "not represented by the frozen column circuit grammar",
            "reason": (
                "reversing K_a @ B requires B @ K_a; for B equal to a Hadamard product "
                "of path kernels this is not a path Krylov recurrence and would require a "
                "new exact contraction kernel"
            ),
            "safety_rule": (
                "do not label a right-terminal contribution as a rerooted contribution; "
                "the two rooted functions need not agree"
            ),
        },
        "scope": (
            "No BREC object, orbit NPZ, or line carrier is loaded and no pair-354 "
            "evaluation or separation claim is made."
        ),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
    }
    report["source_sha256"] = report["source"]["sha256"]
    report["content_sha256"] = canonical_sha256(report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = _parser().parse_args()
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    report = audit()
    atomic_write_json(output, report)
    print(f"wrote {output}")
    print(f"bank_sha256={report['bank']['bank_sha256']}")
    print(f"content_sha256={report['content_sha256']}")


if __name__ == "__main__":
    main()
