#!/usr/bin/env python3
"""Audit a sampled actual-base, four-pullback PHC bank for BREC pair 354.

The thirty profiles in this file were obtained by randomized centre-star
pullbacks starting at the *unsubdivided* seven-vertex pair-354 backbone.  This
artifact deliberately makes no exhaustiveness claim.  Every retained profile
is independently expanded to an explicit simple graph, supplied with an exact
width-two decomposition, and compiled to a path--Hadamard circuit.

This module is source-only: it never reads BREC or a line-graph carrier.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import networkx as nx

from experiments._provenance import atomic_write_json, canonical_sha256, source_manifest
from experiments.brec.audit_pair354_beta9_candidate import (
    BASE_EDGES,
    BASE_GRAPH6,
    _edges,
    _graph_record,
    base_graph,
    exact_width_two_decomposition,
)
from ilg_tower.line_hom_bank import (
    PathHadamardBank,
    PathHadamardCandidate,
    PathHadamardNode,
    path_hadamard_bank_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("results/brec_pair354_actual_base_phc_bank.json")
SCHEMA = "ilg-tower-brec-pair354-actual-base-phc-bank-v1"
PAIR_INDEX = 354
PATH_POWERS = (1, 2, 3, 4, 5)
MAX_SERIES_RECURRENCES = 32
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_actual_base_phc_bank.py",
    "src/ilg_tower/line_hom_bank.py",
)

# A profile is ``((A,B), ell, C)``.  A and B are the lengths of the
# internally-disjoint paths from a common terminal m to terminals x and y;
# ell is the length of the unique x--y path; C lists cycles rooted at m.
PROFILES = (
    (((2, 4), (4, 4, 4, 5, 5, 5)), 5, (4, 5)),
    (((2, 4, 5), (3, 4, 5, 5)), 5, (4, 5, 5)),
    (((2, 4, 5), (3, 4, 5, 5, 5, 5)), 4, (5,)),
    (((2, 4, 5), (4, 4, 4, 4, 5, 5)), 5, (5,)),
    (((2, 4, 5), (4, 4, 4, 5, 5, 5)), 4, (5,)),
    (((2, 4, 5), (4, 4, 5, 5, 5, 5)), 3, (5,)),
    (((2, 4, 5), (4, 4, 5, 5, 5, 5)), 4, (4,)),
    (((2, 4, 5), (4, 5, 5, 5)), 3, (4, 5, 5)),
    (((2, 4, 5, 5), (3, 3, 5)), 5, (5, 5, 5)),
    (((2, 4, 5, 5), (4, 4, 5, 5)), 4, (4, 5)),
    (((2, 5, 5), (3, 4, 5, 5, 5, 5)), 3, (5,)),
    (((2, 5, 5, 5), (3, 3, 4, 5)), 5, (5, 5)),
    (((3, 3, 4), (4, 5, 5, 5)), 3, (5, 5, 5)),
    (((3, 3, 5), (3, 4, 5, 5, 5, 5)), 4, (5,)),
    (((3, 4), (3, 4, 5, 5, 5, 5)), 3, (5, 5)),
    (((3, 4, 4), (3, 4, 5, 5)), 5, (4, 5, 5)),
    (((3, 4, 4), (4, 4, 4, 4)), 5, (5, 5, 5)),
    (((3, 4, 4), (4, 4, 4, 5)), 4, (5, 5, 5)),
    (((3, 4, 4), (4, 4, 4, 5, 5, 5)), 4, (5,)),
    (((3, 4, 4), (4, 4, 5, 5, 5, 5)), 3, (5,)),
    (((3, 4, 4, 5), (4, 4, 5, 5)), 3, (5, 5)),
    (((3, 4, 4, 5, 5, 5), (3, 4, 5)), 4, (5,)),
    (((3, 4, 5), (3, 5, 5, 5)), 2, (5, 5, 5)),
    (((3, 4, 5, 5, 5, 5), (4, 4, 4)), 3, (5,)),
    (((3, 4, 5, 5, 5, 5), (4, 4, 5)), 2, (5,)),
    (((3, 5, 5), (4, 4, 4, 5, 5, 5)), 2, (5,)),
    (((4, 4, 4, 4), (4, 4, 5, 5)), 4, (4, 5)),
    (((4, 4, 4, 5), (4, 5, 5, 5)), 1, (5, 5)),
    (((4, 4, 5), (4, 4, 5, 5)), 1, (5, 5, 5)),
    (((4, 4, 5, 5, 5, 5), (4, 5, 5)), 2, (3,)),
)


class ActualBaseBankError(RuntimeError):
    """A graph, decomposition, or circuit invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActualBaseBankError(message)


def _add_path(graph: nx.Graph, left: int, right: int, length: int, next_vertex: int) -> int:
    _require(type(length) is int and length >= 1, "path length must be positive")
    interior = list(range(next_vertex, next_vertex + length - 1))
    vertices = [left, *interior, right]
    before = graph.number_of_edges()
    graph.add_edges_from(zip(vertices, vertices[1:], strict=False))
    _require(graph.number_of_edges() == before + length, "profile introduced a duplicate edge")
    return next_vertex + length - 1


def expand_profile(
    profile: tuple[tuple[tuple[int, ...], tuple[int, ...]], int, tuple[int, ...]],
) -> nx.Graph:
    """Expand one suppressed profile with terminals ``m=0,x=1,y=2``."""

    (left_bundle, right_bundle), cross_length, rooted_cycles = profile
    graph = nx.Graph()
    graph.add_nodes_from((0, 1, 2))
    next_vertex = 3
    for length in left_bundle:
        next_vertex = _add_path(graph, 0, 1, length, next_vertex)
    for length in right_bundle:
        next_vertex = _add_path(graph, 0, 2, length, next_vertex)
    next_vertex = _add_path(graph, 1, 2, cross_length, next_vertex)
    for length in rooted_cycles:
        first = next_vertex
        next_vertex = _add_path(graph, 0, first, 1, next_vertex + 1)
        # The first edge above creates the first cycle vertex.  Close the
        # remaining length-1 edges by a path from it back to the root.
        next_vertex = _add_path(graph, first, 0, length - 1, next_vertex)
    graph.add_nodes_from(range(next_vertex))
    _require(
        tuple(sorted(graph)) == tuple(range(next_vertex)),
        "profile labels are not consecutive",
    )
    _require(nx.is_connected(graph) and nx.number_of_selfloops(graph) == 0, "bad profile graph")
    _require(
        graph.number_of_nodes() == 39 and graph.number_of_edges() == 47,
        "profile size changed",
    )
    _require(graph.number_of_edges() - graph.number_of_nodes() + 1 == 9, "profile beta changed")
    return graph


class _DAGBuilder:
    def __init__(self) -> None:
        self.nodes: list[PathHadamardNode] = []
        self.identifiers: dict[tuple[Any, ...], str] = {}
        self.beta: dict[str, int] = {f"K{power}": 0 for power in PATH_POWERS}

    def bundle(self, lengths: tuple[int, ...]) -> str:
        children = tuple(sorted(f"K{length}" for length in lengths))
        if len(children) == 1:
            return children[0]
        key = ("parallel", children)
        if key not in self.identifiers:
            identifier = "P[" + ",".join(children) + "]"
            beta = len(children) - 1
            self.nodes.append(PathHadamardNode(identifier, "parallel", children, None, beta))
            self.identifiers[key] = identifier
            self.beta[identifier] = beta
        return self.identifiers[key]

    def series(self, power: int, child: str) -> str:
        key = ("series", power, child)
        if key not in self.identifiers:
            identifier = f"S[K{power};{child}]"
            beta = self.beta[child]
            self.nodes.append(PathHadamardNode(identifier, "series", (child,), power, beta))
            self.identifiers[key] = identifier
            self.beta[identifier] = beta
        return self.identifiers[key]


def build_bank() -> tuple[PathHadamardBank, tuple[dict[str, Any], ...]]:
    _require(len(PROFILES) == len(set(PROFILES)) == 30, "profile bank is not thirty distinct rows")
    builder = _DAGBuilder()
    candidates: list[PathHadamardCandidate] = []
    records: list[dict[str, Any]] = []
    graph_hashes: set[str] = set()
    for priority, profile in enumerate(PROFILES):
        (left_bundle, right_bundle), cross_length, rooted_cycles = profile
        _require(
            tuple(sorted(left_bundle)) == left_bundle
            and tuple(sorted(right_bundle)) == right_bundle
            and tuple(sorted(rooted_cycles)) == rooted_cycles,
            "profile components are not canonical",
        )
        _require(
            len(left_bundle) + len(right_bundle) + len(rooted_cycles) - 1 == 9,
            "profile is not beta nine",
        )
        graph = expand_profile(profile)
        graph_record = _graph_record(graph)
        decomposition = exact_width_two_decomposition(graph)
        graph_hash = str(graph_record["edge_list_sha256"])
        _require(graph_hash not in graph_hashes, "two profiles expanded to the same labelled graph")
        graph_hashes.add(graph_hash)
        left_node = builder.bundle(left_bundle)
        right_node = builder.bundle(right_bundle)
        series_node = builder.series(cross_length, right_node)
        factors = tuple(sorted((left_node, series_node)))
        identifier = f"actual-base-{priority:02d}"
        candidates.append(
            PathHadamardCandidate(
                identifier,
                factors,
                rooted_cycles,
                9,
                graph_hash,
                decomposition["certificate_sha256"],
                "sampled-actual-base-four-centre-star-profile",
                priority,
            )
        )
        records.append(
            {
                "identifier": identifier,
                "profile": {
                    "left_bundle": list(left_bundle),
                    "right_bundle": list(right_bundle),
                    "cross_path": cross_length,
                    "rooted_cycles": list(rooted_cycles),
                },
                "graph": graph_record,
                "width_two_decomposition": decomposition,
                "matrix_circuit": {
                    "definitions": [
                        f"A=hadamard_{{a in {left_bundle}}} K_a",
                        f"B=hadamard_{{b in {right_bundle}}} K_b",
                        f"S=K_{cross_length} @ B",
                    ],
                    "formula": (
                        "sum_(x,m) A[x,m] * S[x,m] * "
                        + " * ".join(f"K_{length}[m,m]" for length in rooted_cycles)
                    ),
                    "bank_factors": list(factors),
                },
            }
        )
    nodes = tuple(builder.nodes)
    candidate_tuple = tuple(candidates)
    digest = path_hadamard_bank_sha256(
        PATH_POWERS, nodes, candidate_tuple, MAX_SERIES_RECURRENCES
    )
    bank = PathHadamardBank(
        PATH_POWERS,
        nodes,
        candidate_tuple,
        digest,
        MAX_SERIES_RECURRENCES,
    )
    _require(bank.series_recurrences == 23, "shared series recurrence count changed")
    return bank, tuple(records)


def audit() -> dict[str, Any]:
    backbone = base_graph()
    _require(_edges(backbone) == BASE_EDGES, "actual base changed")
    bank, candidates = build_bank()
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "pair_index": PAIR_INDEX,
        "depth": 4,
        "status": "ok",
        "construction_scope": {
            "start": "actual unsubdivided pair-354 backbone",
            "base_graph6": BASE_GRAPH6,
            "base_edge_list": [list(edge) for edge in BASE_EDGES],
            "pullback_support": "four centre-star local-tree transitions",
            "sampling_seed": 354354,
            "sampling_trials": 100000,
            "exhaustive": False,
            "claim": (
                "The profiles are sampled circuit shapes.  This artifact certifies every "
                "explicit width-two graph and circuit but does not claim family coverage."
            ),
        },
        "bank": {
            "path_powers": list(bank.path_powers),
            "nodes": [node.record() for node in bank.nodes],
            "candidates": [candidate.record() for candidate in bank.candidates],
            "max_series_recurrences": bank.max_series_recurrences,
            "series_recurrences": bank.series_recurrences,
            "bank_sha256": bank.bank_sha256,
        },
        "candidate_certificates": list(candidates),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
    }
    record["content_sha256"] = canonical_sha256(record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = audit()
    atomic_write_json(args.output, result)
    print(args.output)
    print(result["bank"]["bank_sha256"])


if __name__ == "__main__":
    main()
