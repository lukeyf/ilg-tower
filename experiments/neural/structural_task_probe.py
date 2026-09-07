"""Exact, bounded validation of a hub-connected SRG module learning task.

This is a task-feasibility probe, not a neural training experiment.  The
WL convention is paper 3-WL = ordered-pair 2-FWL.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from experiments.tower_endpoints.audit_cfi_endpoint_search import (
    rook_graph_4_4,
    shrikhande_graph,
)
from ilg_tower.exact import compare_paper_wl


def module_graph(module_count: int, rook_count: int) -> nx.Graph:
    """Join a single universal hub to disjoint rook/Shrikhande modules."""
    modules = [
        rook_graph_4_4() if index < rook_count else shrikhande_graph()
        for index in range(module_count)
    ]
    graph = nx.disjoint_union_all(modules)
    hub = 16 * module_count
    graph.add_node(hub)
    graph.add_edges_from((hub, vertex) for vertex in range(hub))
    return graph


def k4_count(graph: nx.Graph) -> int:
    count = 0
    for clique in nx.enumerate_all_cliques(graph):
        if len(clique) > 4:
            break
        count += len(clique) == 4
    return count


def coherent_certificate(graph: nx.Graph) -> dict[str, object]:
    """Verify a common seven-relation coherent partition by integer products."""
    order = graph.number_of_nodes()
    hub = order - 1
    colors = np.empty((order, order), dtype=np.int64)
    for left, right in itertools.product(range(order), repeat=2):
        if left == right:
            color = 0 if left == hub else 1
        elif left == hub:
            color = 2
        elif right == hub:
            color = 3
        elif left // 16 != right // 16:
            color = 6
        else:
            color = 4 if graph.has_edge(left, right) else 5
        colors[left, right] = color
    active = sorted(int(color) for color in np.unique(colors))
    basis = [(colors == color).astype(np.int64) for color in active]
    multiplication = []
    for left, right in itertools.product(basis, repeat=2):
        product = left @ right
        coefficients = []
        for color in active:
            values = np.unique(product[colors == color])
            if len(values) != 1:
                raise AssertionError("Proposed partition is not coherent")
            coefficients.append(int(values[0]))
        multiplication.append(coefficients)
    return {
        "relation_ids": active,
        "relation_names": {
            "0": "hub diagonal",
            "1": "module vertex diagonal",
            "2": "hub to module vertex",
            "3": "module vertex to hub",
            "4": "adjacent in the same module",
            "5": "distinct nonadjacent in the same module",
            "6": "different modules",
        },
        "sizes": [int(np.count_nonzero(colors == color)) for color in active],
        "transpose_ids": [0, 1, 3, 2, 4, 5] + ([6] if 6 in active else []),
        "intersection_coefficients_by_ordered_relation_pair": multiplication,
    }


def compare(left: nx.Graph, right: nx.Graph) -> dict[str, object]:
    start = time.perf_counter()
    left = nx.convert_node_labels_to_integers(left)
    right = nx.convert_node_labels_to_integers(right)
    result = compare_paper_wl(
        left.edges(),
        right.edges(),
        left_nodes=left.nodes(),
        right_nodes=right.nodes(),
        paper_k=3,
    )
    return {
        "elapsed_seconds": time.perf_counter() - start,
        "result": result.to_dict(),
    }


def main() -> None:
    records = []
    for module_count in (1, 2):
        graphs = [module_graph(module_count, count) for count in range(module_count + 1)]
        certificates = [coherent_certificate(graph) for graph in graphs]
        if any(certificate != certificates[0] for certificate in certificates):
            raise AssertionError("Module mixtures have different coherent certificates")
        graph_records = []
        for count, graph in enumerate(graphs):
            actual_count = k4_count(graph)
            expected_count = 32 * module_count + 8 * count
            if actual_count != expected_count:
                raise AssertionError("K4 label formula failed")
            graph_records.append(
                {
                    "rook_modules": count,
                    "shrikhande_modules": module_count - count,
                    "vertices": graph.number_of_nodes(),
                    "edges": graph.number_of_edges(),
                    "degree_histogram": sorted(Counter(dict(graph.degree()).values()).items()),
                    "k4_count_exact": actual_count,
                    "k4_count_formula": expected_count,
                }
            )
        comparisons = []
        for left, right in itertools.combinations(range(module_count + 1), 2):
            root = compare(graphs[left], graphs[right])
            line = compare(nx.line_graph(graphs[left]), nx.line_graph(graphs[right]))
            if root["result"]["distinguished"] or not root["result"]["stable"]:
                raise AssertionError("Root stable 3-WL equivalence failed")
            if not line["result"]["distinguished"]:
                raise AssertionError("First-line 3-WL separation failed")
            comparisons.append(
                {
                    "left_rook_modules": left,
                    "right_rook_modules": right,
                    "root": root,
                    "line_depth_one": line,
                }
            )
            print(
                json.dumps(
                    {
                        "modules": module_count,
                        "pair": [left, right],
                        "root_stable": root["result"]["stable"],
                        "root_distinguished": root["result"]["distinguished"],
                        "line_first_separating_round": line["result"]["first_separating_round"],
                        "line_seconds": line["elapsed_seconds"],
                    }
                ),
                flush=True,
            )
        records.append(
            {
                "module_count": module_count,
                "graphs": graph_records,
                "common_coherent_certificate": certificates[0],
                "comparisons": comparisons,
            }
        )
    output = {
        "schema_version": 1,
        "status": "exact structural-task feasibility probe; no neural training",
        "construction": "One universal hub joined to s disjoint 16-vertex rook/Shrikhande modules",
        "label": "Number of unlabelled K4 subgraphs: 32*s + 8*rook_modules",
        "scope": (
            "Only s=1 and s=2 are executed; common coherent partition explains "
            "root equivalence for every fixed s"
        ),
        "generalization_caveat": (
            "A two-module vocabulary supports compositional-size generalization, "
            "not unseen-motif generalization"
        ),
        "records": records,
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
