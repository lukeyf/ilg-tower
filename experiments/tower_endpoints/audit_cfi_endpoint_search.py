#!/usr/bin/env python3
"""Targeted exact search for endpoint-signature reconvergence.

The complete order-eight census contains no nonisomorphic root paper-3-WL
class, so it cannot stress the proposed ``T_0 + T_r`` reduction.  This
companion audit constructs compressed parity-CFI pairs over every connected
cubic base through order eight, plus the Petersen base, and follows each pair
through two line transformations.  These are deliberately chosen root pairs
on which paper-3-WL equivalence is nontrivial.

It also checks the classical rook/Shrikhande pair.  Every comparison uses the
project's collision-safe joint exact oracle.  The decisive forbidden pattern
at depth two is ``equivalent, distinguished, equivalent``: equal root and top
signatures with a missing depth-one distinction.  No such reconvergence is
accepted silently; the executable reports and exits nonzero if one appears.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from time import monotonic

import networkx as nx

from ilg_tower.exact import ResourceLimits, compare_paper_wl

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH8 = ROOT.parent / "backward_transfer" / "computations" / "data" / "graph8c.g6"


def compressed_parity_cfi(base: nx.Graph, *, twisted: bool) -> nx.Graph:
    """Return the four-vertices-per-base-vertex compression over a cubic base."""

    base = nx.convert_node_labels_to_integers(base)
    if not nx.is_connected(base) or any(degree != 3 for _, degree in base.degree()):
        raise ValueError("the compressed construction requires a connected cubic base")
    incidence = {vertex: tuple(sorted(base.neighbors(vertex))) for vertex in base}
    gadget_vertices: list[tuple[int, tuple[int, ...]]] = []
    for vertex in sorted(base):
        parity = int(twisted and vertex == 0)
        for bits in itertools.product((0, 1), repeat=3):
            if sum(bits) % 2 == parity:
                gadget_vertices.append((vertex, bits))

    index = {state: offset for offset, state in enumerate(gadget_vertices)}
    by_base_vertex = {
        vertex: [state for state in gadget_vertices if state[0] == vertex] for vertex in base
    }
    result = nx.Graph()
    result.add_nodes_from(range(len(gadget_vertices)))
    for left, right in base.edges():
        if left > right:
            left, right = right, left
        left_port = incidence[left].index(right)
        right_port = incidence[right].index(left)
        for left_state in by_base_vertex[left]:
            for right_state in by_base_vertex[right]:
                if left_state[1][left_port] == right_state[1][right_port]:
                    result.add_edge(index[left_state], index[right_state])
    return result


def shrikhande_graph() -> nx.Graph:
    """Cayley realization on Z4 x Z4."""

    graph = nx.Graph()
    graph.add_nodes_from(range(16))
    differences = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    for first in range(4):
        for second in range(4):
            source = 4 * first + second
            for delta_first, delta_second in differences:
                target = 4 * ((first + delta_first) % 4) + (second + delta_second) % 4
                graph.add_edge(source, target)
    return graph


def rook_graph_4_4() -> nx.Graph:
    return nx.convert_node_labels_to_integers(nx.line_graph(nx.complete_bipartite_graph(4, 4)))


def _exact_equivalent(left: nx.Graph, right: nx.Graph) -> dict[str, object]:
    left = nx.convert_node_labels_to_integers(left)
    right = nx.convert_node_labels_to_integers(right)
    comparison = compare_paper_wl(
        left.edges(),
        right.edges(),
        left_nodes=range(left.number_of_nodes()),
        right_nodes=range(right.number_of_nodes()),
        limits=ResourceLimits(
            max_vertices=None,
            max_edges=None,
            max_states=None,
            max_color_lookups_per_round=None,
            max_atomic_checks=None,
            max_signature_bytes=None,
            memory_budget_mb=8_192,
        ),
    )
    return {
        "order": left.number_of_nodes(),
        "edges": left.number_of_edges(),
        "equivalent": not comparison.distinguished,
        "first_separating_round": comparison.first_separating_round,
        "rounds_executed": comparison.rounds_executed,
    }


def _tower_decisions(
    left: nx.Graph,
    right: nx.Graph,
    *,
    max_depth: int,
) -> list[dict[str, object]]:
    decisions = []
    for depth in range(max_depth + 1):
        decisions.append({"depth": depth, **_exact_equivalent(left, right)})
        if depth < max_depth:
            left = nx.convert_node_labels_to_integers(nx.line_graph(left))
            right = nx.convert_node_labels_to_integers(nx.line_graph(right))
    return decisions


def _connected_cubic_bases(graph8: Path) -> list[tuple[str, nx.Graph]]:
    bases = []
    for atlas_index, graph in enumerate(nx.graph_atlas_g()):
        if (
            graph.number_of_nodes() >= 4
            and nx.is_connected(graph)
            and all(degree == 3 for _, degree in graph.degree())
        ):
            bases.append((f"atlas:{atlas_index}", graph))
    order_eight = [
        nx.convert_node_labels_to_integers(graph)
        for graph in nx.read_graph6(graph8)
        if all(degree == 3 for _, degree in graph.degree())
    ]
    if len(order_eight) != 5:
        raise AssertionError(
            f"expected five connected cubic order-eight graphs, found {len(order_eight)}"
        )
    bases.extend((f"graph8-cubic:{index}", graph) for index, graph in enumerate(order_eight))
    bases.append(("petersen", nx.petersen_graph()))
    return bases


def _has_endpoint_reconvergence(decisions: list[dict[str, object]]) -> bool:
    equivalent = [bool(record["equivalent"]) for record in decisions]
    for top in range(2, len(equivalent)):
        if equivalent[0] and equivalent[top] and not all(equivalent[: top + 1]):
            return True
        if equivalent[1] and equivalent[top] and not all(equivalent[1 : top + 1]):
            return True
    return False


def run_search(
    *,
    graph8: Path = DEFAULT_GRAPH8,
    max_depth: int = 2,
) -> dict[str, object]:
    if max_depth < 2:
        raise ValueError("max_depth must be at least two")
    started = monotonic()
    records = []
    for label, base in _connected_cubic_bases(graph8):
        left = compressed_parity_cfi(base, twisted=False)
        right = compressed_parity_cfi(base, twisted=True)
        decisions = _tower_decisions(left, right, max_depth=max_depth)
        records.append(
            {
                "family": "compressed-parity-CFI",
                "base": label,
                "base_order": base.number_of_nodes(),
                "base_graph6": nx.to_graph6_bytes(
                    nx.convert_node_labels_to_integers(base),
                    header=False,
                )
                .decode("ascii")
                .strip(),
                "levels": decisions,
                "endpoint_reconvergence": _has_endpoint_reconvergence(decisions),
            }
        )

    rook_decisions = _tower_decisions(
        rook_graph_4_4(),
        shrikhande_graph(),
        max_depth=max_depth,
    )
    records.append(
        {
            "family": "rook-vs-Shrikhande",
            "levels": rook_decisions,
            "endpoint_reconvergence": _has_endpoint_reconvergence(rook_decisions),
        }
    )
    failures = [record for record in records if record["endpoint_reconvergence"]]
    return {
        "exact": True,
        "max_depth": max_depth,
        "pairs": records,
        "endpoint_reconvergence_count": len(failures),
        "elapsed_seconds": monotonic() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph8", type=Path, default=DEFAULT_GRAPH8)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = run_search(graph8=args.graph8, max_depth=args.max_depth)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output)
    if payload["endpoint_reconvergence_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
