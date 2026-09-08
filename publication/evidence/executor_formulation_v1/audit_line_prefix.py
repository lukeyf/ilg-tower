"""Reproduce the bounded combinatorial checks for the implicit-line analysis.

This is an independent literal NetworkX audit, not the proposed large-carrier
compiler and not a neural or GPU experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx


def patterns():
    paw = nx.Graph([(0, 1), (1, 2), (2, 0), (0, 3)])
    fork = nx.Graph([(0, 1), (0, 2), (0, 3), (3, 4)])
    diamond = nx.complete_graph(4)
    diamond.remove_edge(0, 1)
    return (
        {
            "P4": nx.path_graph(4),
            "paw": paw,
            "C4": nx.cycle_graph(4),
            "diamond": diamond,
            "K4": nx.complete_graph(4),
        },
        {
            "P4": nx.path_graph(5),
            "paw": fork,
            "C4": nx.cycle_graph(4),
            "diamond": paw,
            "K4": nx.star_graph(4),
        },
    )


def induced_counts(graph, targets):
    counts = Counter()
    for vertices in combinations(graph.nodes(), 4):
        candidate = graph.subgraph(vertices)
        for name, pattern in targets.items():
            counts[name] += int(nx.is_isomorphic(candidate, pattern))
    return {name: counts[name] for name in targets}


def chosen_edge_counts(graph, targets):
    counts = Counter()
    for edges in combinations(graph.edges(), 4):
        candidate = nx.Graph()
        candidate.add_edges_from(edges)
        for name, pattern in targets.items():
            counts[name] += int(nx.is_isomorphic(candidate, pattern))
    return {name: counts[name] for name in targets}


def audit():
    line_patterns, root_patterns = patterns()
    lifts, regular = [], []
    for atlas_index, graph in enumerate(nx.graph_atlas_g()):
        n, m = graph.number_of_nodes(), graph.number_of_edges()
        if n <= 5:
            line = nx.line_graph(graph)
            left = induced_counts(line, line_patterns)
            right = chosen_edge_counts(graph, root_patterns)
            if left != right:
                raise AssertionError((atlas_index, "graphlet lift", left, right))
            lifts.append(
                {
                    "atlas_index": atlas_index,
                    "root_order": n,
                    "root_edges": m,
                    "induced_line_counts": left,
                    "chosen_root_edge_counts": right,
                }
            )

        degrees = list(dict(graph.degree()).values())
        if not degrees or len(set(degrees)) != 1:
            continue
        d = degrees[0]
        line = nx.line_graph(graph)

        def atomic(first, second, carrier=line):
            return 0 if first == second else 1 if carrier.has_edge(first, second) else 2

        common_neighbor_classes, disjoint = set(), Counter()
        triangle_adjacent = 0
        for first in line:
            for second in line:
                relation = atomic(first, second)
                common = len(set(line[first]) & set(line[second]))
                k, order = 2 * d - 2, len(line)
                if relation == 0:
                    predicted = {(0, 0): 1, (1, 1): k, (2, 2): order - k - 1}
                elif relation == 1:
                    predicted = {
                        (0, 1): 1,
                        (1, 0): 1,
                        (1, 1): common,
                        (1, 2): k - 1 - common,
                        (2, 1): k - 1 - common,
                        (2, 2): order - 2 * k + common,
                    }
                else:
                    predicted = {
                        (0, 2): 1,
                        (2, 0): 1,
                        (1, 1): common,
                        (1, 2): k - common,
                        (2, 1): k - common,
                        (2, 2): order - 2 - 2 * k + common,
                    }
                actual = Counter((atomic(first, g), atomic(g, second)) for g in line)
                if min(predicted.values()) < 0 or actual != {
                    token: count for token, count in predicted.items() if count
                }:
                    raise AssertionError((atlas_index, "full first-round replacement histogram"))
                common_neighbor_classes.add((relation, common))
                if relation == 1:
                    center = next(iter(set(first) & set(second)))
                    left = next(iter(set(first) - {center}))
                    right = next(iter(set(second) - {center}))
                    expected = d - 2 + int(graph.has_edge(left, right))
                    if common != expected:
                        raise AssertionError((atlas_index, "adjacent common neighbors"))
                    triangle_adjacent += int(common == d - 1)
                elif relation == 2:
                    expected = sum(
                        graph.has_edge(left, right) for left in first for right in second
                    )
                    if common != expected:
                        raise AssertionError((atlas_index, "disjoint common neighbors"))
                    disjoint[common] += 1
        if len(common_neighbor_classes) > 8:
            raise AssertionError((atlas_index, "more than eight first classes"))

        graphlets = induced_counts(graph, {"2K2": nx.Graph([(0, 1), (2, 3)]), **line_patterns})
        expected_disjoint = [
            2 * graphlets["2K2"],
            2 * graphlets["P4"],
            2 * graphlets["paw"] + 4 * graphlets["C4"],
            4 * graphlets["diamond"],
            6 * graphlets["K4"],
        ]
        actual_disjoint = [disjoint[index] for index in range(5)]
        if actual_disjoint != expected_disjoint:
            raise AssertionError((atlas_index, "disjoint class multiplicities"))
        triangles = sum(nx.triangles(graph).values()) // 3
        if triangle_adjacent != 6 * triangles:
            raise AssertionError((atlas_index, "triangle class multiplicity"))
        if sum(actual_disjoint) != m * (m - 1) - m * (2 * d - 2):
            raise AssertionError((atlas_index, "disjoint total"))
        regular.append(
            {
                "atlas_index": atlas_index,
                "root_order": n,
                "root_edges": m,
                "root_degree": d,
                "line_order": len(line),
                "first_class_count": len(common_neighbor_classes),
                "first_classes_atomic_and_common_neighbors": sorted(common_neighbor_classes),
                "ordered_disjoint_class_counts": actual_disjoint,
                "graphlet_predicted_disjoint_counts": expected_disjoint,
                "ordered_triangle_adjacent_count": triangle_adjacent,
                "six_times_root_triangles": 6 * triangles,
            }
        )
    return {
        "schema": "ilg-implicit-line-prefix-bounded-audit-v1",
        "scope": "literal finite combinatorial checks; no compiler, neural or GPU execution",
        "networkx_version": nx.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": {
            "atlas_roots_through_five_vertices": len(lifts),
            "graphlet_lift_equalities_checked": 5 * len(lifts),
            "nonempty_regular_atlas_roots_through_seven_vertices": len(regular),
            "regular_roots_with_nonempty_line_carriers": sum(
                row["line_order"] > 0 for row in regular
            ),
            "regular_line_ordered_pairs_checked": sum(row["line_order"] ** 2 for row in regular),
            "full_replacement_histograms_checked": sum(row["line_order"] ** 2 for row in regular),
            "all_checks_passed": True,
        },
        "graphlet_lift_checks": lifts,
        "regular_first_class_checks": regular,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("line_prefix_cpu.json")
    )
    args = parser.parse_args()
    result = audit()
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
