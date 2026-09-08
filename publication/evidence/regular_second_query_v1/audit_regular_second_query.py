"""Bounded independent NetworkX audit of the regular second-round query.

This retained research script deliberately constructs literal small line graphs
for comparison. Its query function itself never receives the replacement
carrier or its pair matrices. It is not a production plan compiler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np


def wedge(center, arms):
    return center, tuple(sorted(arms))


def edge_pair(value):
    center, (left, right) = value
    return frozenset((frozenset((center, left)), frozenset((center, right))))


def equality_first_color(first, second, degree):
    """First-round color on L²(K), using only wedge-coordinate equality."""

    left, right = edge_pair(first), edge_pair(second)
    if left == right:
        return 0, 4 * degree - 6
    shared = left & right
    if shared:
        a, b = next(iter(left - shared)), next(iter(right - shared))
        return 1, 2 * degree - 4 + int(bool(a & b))
    return 2, sum(bool(a & b) for a in left for b in right)


def second_query(first, second, adjacency, common, degree):
    """Return the complete replacement histogram without enumerating L²(K)."""

    n = len(adjacency)
    vertices = sorted({first[0], *first[1], second[0], *second[1]})
    s = len(vertices)
    local_a = adjacency[np.ix_(vertices, vertices)]
    local_c = common[np.ix_(vertices, vertices)]
    outside_common = local_c - local_a.T @ local_a
    outside_degree = degree - local_a.sum(axis=1)
    assert np.array_equal(outside_common.diagonal(), outside_degree)
    one_named_arm = degree * outside_degree - outside_common.sum(axis=1)
    ordered_two_outside = (
        (n - s) * degree * (degree - 1)
        - 2 * (degree - 1) * int(outside_degree.sum())
        + int(outside_common.sum() - np.trace(outside_common))
    )
    assert np.all(outside_common >= 0) and np.all(one_named_arm >= 0)
    assert ordered_two_outside >= 0 and ordered_two_outside % 2 == 0
    histogram = Counter()
    category_counts = Counter()

    def add(center, arms, count, category):
        count = int(count)
        assert count >= 0
        if count:
            replacement = wedge(center, arms)
            key = (
                equality_first_color(first, replacement, degree),
                equality_first_color(replacement, second, degree),
            )
            histogram[key] += count
            category_counts[category] += count

    # Each unspecified coordinate receives a fresh, distinct symbol. Since
    # graph labels are range(n), n,n+1,n+2 are outside the target coordinate set.
    for i, center in enumerate(vertices):
        arms = [j for j in range(s) if j != i]
        for j, k in combinations(arms, 2):
            add(
                center,
                (vertices[j], vertices[k]),
                local_a[i, j] * local_a[i, k],
                "named_center_two_named_arms",
            )
        for j in arms:
            add(
                center,
                (vertices[j], n),
                local_a[i, j] * outside_degree[i],
                "named_center_one_named_arm",
            )
        add(
            center,
            (n, n + 1),
            outside_degree[i] * (outside_degree[i] - 1) // 2,
            "named_center_no_named_arms",
        )
    for j, k in combinations(range(s), 2):
        add(
            n,
            (vertices[j], vertices[k]),
            outside_common[j, k],
            "outside_center_two_named_arms",
        )
    for j in range(s):
        add(n, (vertices[j], n + 1), one_named_arm[j], "outside_center_one_named_arm")
    add(n, (n + 1, n + 2), ordered_two_outside // 2, "outside_center_no_named_arms")
    assert sum(histogram.values()) == n * degree * (degree - 1) // 2
    return histogram, category_counts


def audit(graph, atlas_index):
    n = len(graph)
    degree = graph.degree(0) if n else 0
    adjacency = nx.to_numpy_array(graph, nodelist=list(range(n)), dtype=np.int64)
    common = adjacency @ adjacency
    literal = nx.line_graph(nx.line_graph(graph))
    nodes = list(literal)
    wedges = []
    for left, right in nodes:
        center = set(left) & set(right)
        assert len(center) == 1
        center = next(iter(center))
        wedges.append(wedge(center, (set(left) | set(right)) - {center}))
    order = len(nodes)
    assert order == n * degree * (degree - 1) // 2
    line_a = nx.to_numpy_array(literal, nodelist=nodes, dtype=np.int64)
    line_c = line_a @ line_a
    relation = np.where(line_a, 1, 2)
    np.fill_diagonal(relation, 0)
    colors = sorted({(int(a), int(c)) for a, c in zip(relation.flat, line_c.flat, strict=True)})
    color_index = {color: i for i, color in enumerate(colors)}
    first = np.empty((order, order), dtype=np.int64)
    for i in range(order):
        for j in range(order):
            actual = int(relation[i, j]), int(line_c[i, j])
            assert equality_first_color(wedges[i], wedges[j], degree) == actual
            first[i, j] = color_index[actual]
    next_signatures = set()
    category_counts = Counter()
    maximum_histogram_entries = 0
    maximum_target_support = 0
    for i in range(order):
        for j in range(order):
            histogram, categories = second_query(wedges[i], wedges[j], adjacency, common, degree)
            expected = np.bincount(first[i] * len(colors) + first[:, j], minlength=len(colors) ** 2)
            actual = np.zeros_like(expected)
            for (left, right), count in histogram.items():
                actual[color_index[left] * len(colors) + color_index[right]] = count
            assert np.array_equal(actual, expected), (atlas_index, i, j, actual, expected)
            next_signatures.add((int(first[i, j]), tuple(int(value) for value in actual)))
            category_counts.update(categories)
            maximum_histogram_entries = max(maximum_histogram_entries, len(histogram))
            maximum_target_support = max(
                maximum_target_support,
                len({wedges[i][0], *wedges[i][1], wedges[j][0], *wedges[j][1]}),
            )
    return {
        "atlas_index": atlas_index,
        "root_order": n,
        "root_degree": degree,
        "root_graph6": nx.to_graph6_bytes(graph, header=False).decode().strip(),
        "carrier_order": order,
        "ordered_pair_queries_checked": order**2,
        "literal_replacement_visits": order**3,
        "first_round_classes": len(colors),
        "second_round_classes": len(next_signatures),
        "maximum_histogram_entries": maximum_histogram_entries,
        "maximum_target_support": maximum_target_support,
        "replacement_counts_by_category_across_queries": dict(sorted(category_counts.items())),
        "all_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cpu_receipt.json"))
    args = parser.parse_args()
    started = perf_counter()
    records = []
    for index, graph in enumerate(nx.graph_atlas_g()):
        if len(graph) <= 7 and (not len(graph) or len({d for _, d in graph.degree()}) == 1):
            records.append(audit(graph, index))
    result = {
        "schema": "regular-second-round-query-cpu-audit-v1",
        "scope": "All ordered targets on every regular NetworkX atlas graph through seven vertices",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "regular_atlas_graphs": len(records),
        "ordered_pair_queries_checked": sum(row["ordered_pair_queries_checked"] for row in records),
        "literal_replacement_visits": sum(row["literal_replacement_visits"] for row in records),
        "all_checks_passed": all(row["all_checks_passed"] for row in records),
        "elapsed_seconds": perf_counter() - started,
        "records": records,
    }
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}))


if __name__ == "__main__":
    main()
