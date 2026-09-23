"""Reproduce the exact depth-two CFI witness used in the graph theory appendix."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from ilg_tower.coherent import PairKernelConfig
from ilg_tower.exact import ResourceLimits, compare_paper_wl

ROOT = Path(__file__).resolve().parents[2]


def shared_wire_cfi_k4(*, twisted: bool) -> nx.Graph:
    """The manuscript's 28-vertex shared-wire construction, not 40-vertex CFI."""
    base_edges = tuple(itertools.combinations(range(4), 2))
    graph = nx.Graph()
    for edge_id in range(6):
        graph.add_nodes_from([("wire", edge_id, 0), ("wire", edge_id, 1)])
    for vertex in range(4):
        incident = [i for i, edge in enumerate(base_edges) if vertex in edge]
        for bits in itertools.product((0, 1), repeat=3):
            if sum(bits) % 2:
                continue
            parity_vertex = ("parity", vertex, bits)
            for edge_id, bit in zip(incident, bits, strict=True):
                flip = int(twisted and edge_id == 0 and vertex == base_edges[0][0])
                graph.add_edge(parity_vertex, ("wire", edge_id, bit ^ flip))
    return nx.convert_node_labels_to_integers(graph, ordering="default")


def graph_record(graph: nx.Graph) -> dict:
    record = {
        "vertices": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "degree_histogram": sorted(Counter(dict(graph.degree()).values()).items()),
    }
    return record


def exact_decision(left: nx.Graph, right: nx.Graph, *, paper_k: int, kernel: str) -> dict:
    limits = ResourceLimits(
        max_vertices=150,
        max_edges=5_000,
        max_states=100_000,
        max_color_lookups_per_round=10_000_000,
        max_atomic_checks=2_000_000,
        max_signature_bytes=256 * 1024 * 1024,
        max_recorded_histogram_entries=50_000,
        memory_budget_mb=512,
    )
    result = compare_paper_wl(
        left.edges(),
        right.edges(),
        left_nodes=range(len(left)),
        right_nodes=range(len(right)),
        paper_k=paper_k,
        rounds=12,
        limits=limits,
        pair_kernel=PairKernelConfig(backend=kernel),
    )
    if not result.distinguished and not result.stable:
        raise RuntimeError("An exact comparison did not reach a decision")
    return {
        "paper_k": paper_k,
        "stored_tuple_arity": result.arity,
        "kernel": kernel if paper_k == 3 else "generic-exact-multiset",
        "distinguished": result.distinguished,
        "stable": result.stable,
        "first_separating_round": result.first_separating_round,
        "rounds_executed": result.rounds_executed,
        "joint_color_trajectory": [row.colors for row in result.round_trace],
        "terminal_histograms": [
            list(result.round_trace[-1].left_histogram),
            list(result.round_trace[-1].right_histogram),
        ],
    }

def certificate() -> dict:
    left, right = (shared_wire_cfi_k4(twisted=twisted) for twisted in (False, True))
    root_edges = [sorted([sorted(edge) for edge in graph.edges()]) for graph in (left, right)]
    root_comparison = exact_decision(left, right, paper_k=4, kernel="multiset")
    assert root_comparison["distinguished"]
    levels = []
    for depth in range(3):
        comparison = exact_decision(left, right, paper_k=3, kernel="adaptive")
        crosscheck = exact_decision(left, right, paper_k=3, kernel="multiset")
        for key in ("distinguished", "stable", "first_separating_round", "joint_color_trajectory"):
            assert comparison[key] == crosscheck[key], (depth, key)
        assert comparison["distinguished"] == (depth == 2)
        assert (len(left), left.number_of_edges()) == ((28, 48), (48, 120), (120, 480))[depth]
        levels.append(dict(depth=depth, left=graph_record(left), right=graph_record(right),
                           comparison=comparison, exact_multiset_crosscheck=crosscheck))
        if depth < 2:
            left, right = (nx.convert_node_labels_to_integers(nx.line_graph(graph))
                           for graph in (left, right))
    return dict(schema="ilg-tower-cfi-k4-depth-two-v1", name="shared_wire_cfi_k4",
                root_order=28, root_edges=root_edges, first_separating_line_depth=2,
                levels=levels, root_4wl=root_comparison,
                runtime_environment=dict(python=platform.python_version(),
                                         numpy=np.__version__, networkx=nx.__version__))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/exact/cfi_k4_depth_two.json")
    args = parser.parse_args()
    result = certificate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
