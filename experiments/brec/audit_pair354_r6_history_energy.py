#!/usr/bin/env python3
"""Certify the universal depth-six ancestry-energy minimum.

Let ``B_i`` be unsigned incidence from ``L^(i-1)(G)`` to ``L^i(G)``
and ``C_6 = B_1 ... B_6``.  This audit proves, by exhaustive enumeration
of the finite support catalogue, that every diagonal entry of
``C_6.T C_6`` is at least ``binom(12, 6) = 924``.  Equality occurs exactly
for the canonical level-six history of a simple six-edge path, whose root
ancestry weights are ``(1, 6, 15, 20, 15, 6, 1)``.

The enumeration is universal, rather than a sample of the BREC graphs.  A
depth-six line history has connected root support with at most six edges,
so after deleting isolates its support is one of the connected unlabeled
simple graphs with at most six edges.  Such a graph has at most seven
vertices, and NetworkX's graph atlas is a complete catalogue at that order.
For every catalogue graph we form six line graphs literally while propagating
the exact integer ancestry columns.  Extra edges outside a history's support
are irrelevant, so the catalogue covers every finite simple root graph.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    runtime_metadata,
    source_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "results/brec_pair354_r6_history_energy.json"
SCHEMA = "ilg-tower-brec-pair354-r6-history-energy-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_r6_history_energy.py",
)

DEPTH = 6
MAX_SUPPORT_EDGES = 6
TARGET_ENERGY = math.comb(2 * DEPTH, DEPTH)
EXPECTED_PATH_WEIGHTS = (1, 1, 6, 6, 15, 15, 20)
EXPECTED_SUPPORT_GRAPHS = 52
EXPECTED_LOCAL_HISTORIES = 405_693
EXPECTED_MAXIMUM_CARRIER = 136_500
EXPECTED_EQUALITY_CASES = 1
EXPECTED_NEXT_ENERGY = 926
EXPECTED_EQUALITY_GRAPH6 = "FhCK?"
EXPECTED_CATALOGUE_SHA256 = (
    "90f8c53d963bc6d21a4f66f41c6bbf1a447f2eb7370b53f2a0fdb72b4ff0de4c"
)
EXPECTED_SUPPORT_TABLE_SHA256 = (
    "f596aeaffc856e0dd5e4db781a6d07485d7dede3e43ec71a02c2e50daecebc78"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _line_step(
    graph: nx.Graph, ancestry: np.ndarray
) -> tuple[nx.Graph, np.ndarray]:
    """Take one literal line step and add the two exact ancestry columns."""

    edges = tuple(sorted(tuple(sorted(map(int, edge))) for edge in graph.edges()))
    line = nx.Graph()
    line.add_nodes_from(range(len(edges)))
    incident: list[list[int]] = [[] for _ in range(len(graph))]
    for edge_index, (left, right) in enumerate(edges):
        incident[left].append(edge_index)
        incident[right].append(edge_index)
    for bucket in incident:
        for position, left in enumerate(bucket):
            for right in bucket[position + 1 :]:
                line.add_edge(left, right)

    if not edges:
        return line, np.empty((0, ancestry.shape[1]), dtype=np.int64)
    endpoints = np.asarray(edges, dtype=np.int64)
    next_ancestry = ancestry[endpoints[:, 0]] + ancestry[endpoints[:, 1]]
    return line, next_ancestry


def _is_path_equality_case(
    graph: nx.Graph, ancestry: np.ndarray, history: int
) -> bool:
    row = ancestry[history]
    support = np.flatnonzero(row)
    induced = graph.subgraph(map(int, support))
    return (
        len(support) == DEPTH + 1
        and induced.number_of_edges() == DEPTH
        and nx.is_connected(induced)
        and tuple(sorted(dict(induced.degree()).values()))
        == (1, 1, 2, 2, 2, 2, 2)
        and tuple(sorted(map(int, row[support]))) == EXPECTED_PATH_WEIGHTS
    )


def audit() -> dict[str, Any]:
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    energies: set[int] = set()
    total_local_histories = 0
    maximum_carrier = 0
    equality_cases: list[dict[str, Any]] = []

    for atlas_index, raw_graph in enumerate(nx.graph_atlas_g()):
        if (
            not raw_graph
            or raw_graph.number_of_edges() == 0
            or raw_graph.number_of_edges() > MAX_SUPPORT_EDGES
            or not nx.is_connected(raw_graph)
        ):
            continue
        graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")
        graph6 = nx.to_graph6_bytes(graph, header=False).strip().decode("ascii")
        current = graph
        ancestry = np.eye(len(graph), dtype=np.int64)
        carrier_orders: list[int] = []
        for _ in range(DEPTH):
            current, ancestry = _line_step(current, ancestry)
            carrier_orders.append(len(current))

        minimum_energy: int | None = None
        graph_equalities = 0
        if len(current):
            energy = np.einsum("ij,ij->i", ancestry, ancestry, dtype=np.int64)
            unique_energy = tuple(sorted(map(int, np.unique(energy))))
            energies.update(unique_energy)
            minimum_energy = unique_energy[0]
            total_local_histories += len(current)
            maximum_carrier = max(maximum_carrier, len(current))
            _require(
                minimum_energy >= TARGET_ENERGY,
                f"energy below {TARGET_ENERGY} on support {graph6}",
            )
            for history in map(int, np.flatnonzero(energy == TARGET_ENERGY)):
                _require(
                    _is_path_equality_case(graph, ancestry, history),
                    f"non-path equality case on support {graph6}",
                )
                graph_equalities += 1
                equality_cases.append(
                    {
                        "atlas_index": atlas_index,
                        "graph6": graph6,
                        "history": history,
                        "ancestry": list(map(int, ancestry[history])),
                    }
                )

        records.append(
            {
                "atlas_index": atlas_index,
                "graph6": graph6,
                "vertices": len(graph),
                "edges": graph.number_of_edges(),
                "line_carrier_orders": carrier_orders,
                "minimum_depth6_energy": minimum_energy,
                "depth6_equality_cases": graph_equalities,
            }
        )

    ordered_energy = sorted(energies)
    _require(len(records) == EXPECTED_SUPPORT_GRAPHS, "support catalogue changed")
    _require(
        total_local_histories == EXPECTED_LOCAL_HISTORIES,
        "local history count changed",
    )
    _require(
        maximum_carrier == EXPECTED_MAXIMUM_CARRIER,
        "maximum local carrier changed",
    )
    _require(ordered_energy[0] == TARGET_ENERGY, "minimum energy changed")
    _require(ordered_energy[1] == EXPECTED_NEXT_ENERGY, "next energy changed")
    _require(
        len(equality_cases) == EXPECTED_EQUALITY_CASES,
        "equality-case count changed",
    )
    _require(
        equality_cases[0]["graph6"] == EXPECTED_EQUALITY_GRAPH6,
        "the equality support is no longer P7",
    )
    catalogue_sha256 = canonical_sha256(
        [[record["atlas_index"], record["graph6"]] for record in records]
    )
    support_table_sha256 = canonical_sha256(records)
    _require(
        catalogue_sha256 == EXPECTED_CATALOGUE_SHA256,
        "NetworkX support catalogue changed",
    )
    _require(
        support_table_sha256 == EXPECTED_SUPPORT_TABLE_SHA256,
        "support energy table changed",
    )

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "claim": {
            "depth": DEPTH,
            "minimum_ancestry_energy": TARGET_ENERGY,
            "next_energy": EXPECTED_NEXT_ENERGY,
            "equality_iff_canonical_six_edge_path": True,
            "equality_ancestry_weights": [1, 6, 15, 20, 15, 6, 1],
            "universal_for_finite_simple_graphs": True,
        },
        "enumeration": {
            "connected_unlabeled_support_graphs": len(records),
            "local_depth6_histories": total_local_histories,
            "maximum_local_depth6_carrier": maximum_carrier,
            "catalogue_sha256": catalogue_sha256,
            "support_table_sha256": support_table_sha256,
            "equality_cases": equality_cases,
            "support_table": records,
        },
        "proof_scope": {
            "history_support_connected": True,
            "history_support_edge_upper_bound": MAX_SUPPORT_EDGES,
            "support_vertex_upper_bound": DEPTH + 1,
            "atlas_complete_through_vertices": 7,
        },
        "source_manifest": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": {**runtime_metadata(), "networkx": nx.__version__},
        "elapsed_seconds": time.monotonic() - started,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    result = audit()
    atomic_write_json(arguments.output, result)
    print(f"wrote {arguments.output}")
    print(
        "certified: depth-six ancestry energy is at least "
        f"{TARGET_ENERGY}, with equality exactly on P7"
    )


if __name__ == "__main__":
    main()
