"""Exact BREC carrier sizes through depth four, without constructing line graphs.

This is a resource preflight, not a neural or graph-separation experiment.
The last size follows from degree moments over root incident-edge sets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx

from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    load_brec_artifact,
    subcategory_for_index,
)


def carrier_orders_through_four(graph: nx.Graph) -> tuple[int, ...]:
    """Return |V(L^r(G))| for r=0,...,4 using integer degree identities.

    If an incident root-edge set has k elements with line degrees d_i,
    sum_{i<j} binom(d_i+d_j-2,2) equals
    ((k-2)*sum(d_i^2) + sum(d_i)^2 - 5*(k-1)*sum(d_i)
     + 3*k*(k-1))/2.
    Every adjacent line-edge pair has a unique root endpoint.
    """
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("Expected a finite simple undirected graph")
    degrees = dict(graph.degree())
    incident: dict[object, list[int]] = {vertex: [] for vertex in graph}
    third = 0
    for left, right in graph.edges():
        degree = degrees[left] + degrees[right] - 2
        third += degree * (degree - 1) // 2
        incident[left].append(degree)
        incident[right].append(degree)
    fourth = 0
    for values in incident.values():
        count, total = len(values), sum(values)
        squares = sum(value * value for value in values)
        twice = (
            (count - 2) * squares
            + total * total
            - 5 * (count - 1) * total
            + 3 * count * (count - 1)
        )
        if twice < 0 or twice % 2:
            raise AssertionError("Invalid degree-moment identity")
        fourth += twice // 2
    return (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        sum(degree * (degree - 1) // 2 for degree in degrees.values()),
        third,
        fourth,
    )


def validate_size_identity() -> int:
    """Compare with literal NetworkX iteration on all 19 atlas graphs up to order four."""
    checked = 0
    for graph in nx.graph_atlas_g():
        if graph.number_of_nodes() > 4:
            continue
        expected = carrier_orders_through_four(graph)
        current = graph
        observed = [current.number_of_nodes()]
        for _ in range(4):
            current = nx.line_graph(current)
            observed.append(current.number_of_nodes())
        if tuple(observed) != expected:
            raise AssertionError(f"Carrier count mismatch: {observed} != {expected}")
        checked += 1
    return checked


def main() -> None:
    checked = validate_size_identity()
    dataset = load_brec_artifact()
    rows = []
    for index in range(400):
        orders = [carrier_orders_through_four(graph) for graph in dataset[index]]
        rows.append(
            {
                "pair_index": index,
                "subcategory": subcategory_for_index(index),
                "orders_by_side": orders,
                "joint_pair_states_by_depth": [
                    orders[0][depth] ** 2 + orders[1][depth] ** 2 for depth in range(5)
                ],
            }
        )
    caps = (256, 512, 1024, 2048, 4096)
    summaries = []
    for depth in range(5):
        maximum = max(max(row["orders_by_side"][s][depth] for s in (0, 1)) for row in rows)
        summaries.append(
            {
                "depth": depth,
                "maximum_carrier_order": maximum,
                "pairs_with_both_carriers_at_most": {
                    str(cap): sum(
                        all(orders[depth] <= cap for orders in row["orders_by_side"])
                        for row in rows
                    )
                    for cap in caps
                },
            }
        )
    repo = Path(__file__).resolve().parents[2]
    sources = [
        "experiments/neural/line_depth_size_census.py",
        "experiments/brec/common.py",
    ]
    result = {
        "schema_version": 1,
        "scope": "Exact carrier-size preflight only; no neural execution or separation claims",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "literal_identity_checks": checked,
        "interpretation": (
            "Pair-state counts are tensor positions, not measured peak memory. "
            "Multiply by width and element bytes for one pair activation; training uses more. "
            "Order-cap coverage is not a prediction of runtime, trainability, or discrimination."
        ),
        "summary_by_depth": summaries,
        "pair354": rows[354],
        "rows": rows,
        "source_sha256": {
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in sources
        },
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(destination), "summary": summaries, "pair354": rows[354]}))


if __name__ == "__main__":
    main()
