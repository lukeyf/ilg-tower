#!/usr/bin/env python3
"""Reproduce exact small witnesses and an arithmetic resource census.

Run from the repository root with:
    PYTHONPATH=src:. python experiments/complexity_tradeoff/run_census.py

Counts are per graph and per direct synchronous round. They are not measured
running times, memory peaks, or matched-expressivity guarantees. The BREC
census reads the existing content-addressed structural growth artifact; it
does not rerun deep WL or infer nonseparation from absent observations.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.brec.common import load_brec_artifact
from experiments.tower_endpoints.audit_cfi_endpoint_search import (
    rook_graph_4_4,
    shrikhande_graph,
)
from ilg_tower.coherent import PairKernelConfig
from ilg_tower.exact import ResourceLimits, compare_paper_wl

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "publication/evidence/complexity_tradeoff_v1.json"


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
    edges = sorted([sorted(edge) for edge in graph.edges()])
    record = {
        "vertices": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "degree_histogram": sorted(Counter(dict(graph.degree()).values()).items()),
        "edge_list_sha256": canonical_sha256(edges),
    }
    return record


def fwl_counts(order: int, *, arity: int) -> dict:
    """Counts for a direct full replacement scan, excluding exact interning."""
    return {
        "tuple_arity": arity,
        "persistent_states_per_color_array": order**arity,
        "replacement_messages_per_round": order ** (arity + 1),
        "scalar_color_lookups_per_round": arity * order ** (arity + 1),
    }


def feng_counts(order: int, *, k: int, t: int) -> dict:
    width = sum(math.comb(k, j) * math.comb(t, j) for j in range(min(k, t) + 1))
    assert width == math.comb(k + t, k)
    return {
        "stored_tuple_arity": k,
        "aggregation_tuple_arity": t,
        "persistent_states_per_color_array": order**k,
        "leaf_neighborhoods_per_round": order ** (k + t),
        "colors_per_leaf_neighborhood": width,
        "scalar_leaf_color_entries_per_round": width * order ** (k + t),
        "hierarchical_multiset_groups_per_round": order**k * sum(order**j for j in range(t)),
        "hierarchical_group_inputs_per_round": order**k * sum(order**j for j in range(1, t + 1)),
        "implemented_or_timed": False,
        "separation_claim": None,
    }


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


def witness_census() -> list[dict]:
    pairs = [
        ("rook_shrikhande", rook_graph_4_4(), shrikhande_graph(), 1),
        (
            "shared_wire_cfi_k4",
            shared_wire_cfi_k4(twisted=False),
            shared_wire_cfi_k4(twisted=True),
            2,
        ),
    ]
    records = []
    for name, left, right, separating_depth in pairs:
        print(f"Checking {name}", flush=True)
        root_order = len(left)
        root_comparison = exact_decision(left, right, paper_k=4, kernel="multiset")
        assert root_comparison["distinguished"]
        root_edges = [sorted([sorted(edge) for edge in graph.edges()]) for graph in (left, right)]
        levels = []
        for depth in range(separating_depth + 1):
            result = exact_decision(left, right, paper_k=3, kernel="adaptive")
            independent_route = exact_decision(left, right, paper_k=3, kernel="multiset")
            for key in (
                "distinguished",
                "stable",
                "first_separating_round",
                "joint_color_trajectory",
            ):
                assert result[key] == independent_route[key], (name, depth, key)
            assert result["distinguished"] == (depth == separating_depth)
            left_stats, right_stats = graph_record(left), graph_record(right)
            assert left_stats["vertices"] == right_stats["vertices"]
            assert left_stats["edges"] == right_stats["edges"]
            levels.append(
                {
                    "depth": depth,
                    "left": left_stats,
                    "right": right_stats,
                    "pair_counts": fwl_counts(len(left), arity=2),
                    "comparison": result,
                    "exact_multiset_crosscheck": independent_route,
                }
            )
            if depth < separating_depth:
                left = nx.convert_node_labels_to_integers(nx.line_graph(left))
                right = nx.convert_node_labels_to_integers(nx.line_graph(right))
                assert len(left) == left_stats["edges"]
        top = levels[-1]["pair_counts"]
        baseline = fwl_counts(root_order, arity=3)
        records.append(
            {
                "name": name,
                "root_order": root_order,
                "root_edges": root_edges,
                "first_separating_line_depth": separating_depth,
                "levels": levels,
                "root_4wl": root_comparison,
                "root_4wl_counts": baseline,
                "root_feng_2_2_counts_only": feng_counts(root_order, k=2, t=2),
                "top_over_root_4wl_state_ratio": top["persistent_states_per_color_array"]
                / baseline["persistent_states_per_color_array"],
                "top_over_root_4wl_message_ratio": top["replacement_messages_per_round"]
                / baseline["replacement_messages_per_round"],
                "top_over_root_4wl_lookup_ratio": top["scalar_color_lookups_per_round"]
                / baseline["scalar_color_lookups_per_round"],
            }
        )
    return records


def brec_structural_census() -> dict:
    path = ROOT / "publication/evidence/brec_growth_v1.json"
    data = json.loads(path.read_text())
    assert content_sha256(data) == data["content_sha256"], "Stale BREC artifact digest"
    dataset = load_brec_artifact(ROOT / ".cache/brec/brec_nonGNN.npy")
    # These identities compute n_1, n_2, n_3 from root degrees and edges alone.
    # Thus all reported BREC sizes receive an independent structural check.
    checked_graphs = 0
    for row in data["results"]:
        for side_index, side in enumerate(("left", "right")):
            graph = dataset[row["index"], side_index]
            degrees = dict(graph.degree())
            orders = [
                graph.number_of_nodes(),
                graph.number_of_edges(),
                sum(math.comb(degree, 2) for degree in degrees.values()),
                sum(math.comb(degrees[u] + degrees[v] - 2, 2) for u, v in graph.edges()),
            ]
            for level in row[side]["levels"]:
                if level["depth"] <= 3:
                    assert level["vertices"] == orders[level["depth"]], (row["index"], side)
            checked_graphs += 1
    groups = defaultdict(list)
    pair_rows = []
    for row in data["results"]:
        for depth in (1, 2, 3):
            levels = []
            for side in ("left", "right"):
                matches = [level for level in row[side]["levels"] if level["depth"] == depth]
                if not matches or matches[0]["vertices"] is None:
                    break
                levels.append((row[side]["levels"][0]["vertices"], matches[0]["vertices"]))
            if len(levels) != 2:
                continue
            record = {
                "index": row["index"],
                "category": row["category"],
                "depth": depth,
                "root_orders": [n for n, _ in levels],
                "line_orders": [big_n for _, big_n in levels],
                "both_sides_fewer_states_than_root_4wl": all(
                    big_n**2 < n**3 for n, big_n in levels
                ),
                "both_sides_fewer_messages_than_root_4wl": all(
                    big_n**3 < n**4 for n, big_n in levels
                ),
                "both_sides_fewer_scalar_lookups_than_root_4wl": all(
                    2 * big_n**3 < 3 * n**4 for n, big_n in levels
                ),
            }
            pair_rows.append(record)
            groups[("all", depth)].append(record)
            groups[(row["category"], depth)].append(record)
    summary = []
    for (category, depth), rows in sorted(groups.items()):
        summary.append(
            {
                "category": category,
                "depth": depth,
                "pairs_with_both_orders": len(rows),
                "fewer_states": sum(row["both_sides_fewer_states_than_root_4wl"] for row in rows),
                "fewer_messages": sum(
                    row["both_sides_fewer_messages_than_root_4wl"] for row in rows
                ),
                "fewer_scalar_lookups": sum(
                    row["both_sides_fewer_scalar_lookups_than_root_4wl"] for row in rows
                ),
            }
        )
    return {
        "input": {
            "path": str(path.relative_to(ROOT)),
            "file_sha256": file_sha256(path),
            "content_sha256": data["content_sha256"],
        },
        "dataset_sha256": data.get("dataset", {}).get("sha256"),
        "independent_root_identity_audit": {
            "graphs_checked": checked_graphs,
            "depths": [0, 1, 2, 3],
            "line_graphs_materialized": False,
            "identities": [
                "n0=|V|",
                "n1=|E|",
                "n2=sum_v binom(d(v),2)",
                "n3=sum_uv_in_E binom(d(u)+d(v)-2,2)",
            ],
        },
        "comparison": "Strict arithmetic thresholds only; no matched expressivity or timing claim",
        "source_pair_count": len(data["results"]),
        "summary": summary,
        "pairs": pair_rows,
    }


def regular_order_sequence(order: int, degree: int, max_depth: int) -> list[dict]:
    sequence = []
    for depth in range(max_depth + 1):
        sequence.append(
            {"depth": depth, "vertices": order, "degree": degree, **fwl_counts(order, arity=2)}
        )
        assert order * degree % 2 == 0
        order, degree = order * degree // 2, 2 * degree - 2
    return sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    record = {
        "schema": "ilg-tower-complexity-tradeoff-v1",
        "methodology": {
            "counts": "Per graph, per direct synchronous round, excluding interning and sorting",
            "state_unit": "Integer slot in one persistent color array; not bytes or peak RAM",
            "runtime_claim": False,
            "witness_checks": "Shared complete keys; adaptive and sorted-multiset routes agree",
            "brec": "Pinned structural artifact; arithmetic only, no new separation claim",
            "regular_projection": "Exact regular-carrier recurrence; deeper WL not executed",
        },
        "witnesses": witness_census(),
        "brec_structural_census": brec_structural_census(),
        "regular_growth": [
            {
                "name": "cubic_16",
                "root_order": 16,
                "root_degree": 3,
                "levels": regular_order_sequence(16, 3, 8),
            },
            {
                "name": "rook_16",
                "root_order": 16,
                "root_degree": 6,
                "levels": regular_order_sequence(16, 6, 8),
            },
            {
                "name": "complete_16",
                "root_order": 16,
                "root_degree": 15,
                "levels": regular_order_sequence(16, 15, 8),
            },
        ],
        "sources": {
            "feng": {
                "url": "https://papers.nips.cc/paper_files/paper/2023/file/1cac8326ce3fbe79171db9754211530c-Paper-Conference.pdf",
                "locations": "Definition A.2; equation (6); Prop. 3.1; Thm. 3.2; B.2 (p22)",
            },
            "optimized_wl": {
                "url": "https://arxiv.org/abs/1907.09582",
                "scope": "Fixed-arity stable-refinement upper bound; not a measurement",
            },
        },
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "networkx": nx.__version__,
        },
        "source": source_manifest(
            [
                Path(__file__).relative_to(ROOT),
                "src/ilg_tower/exact.py",
                "src/ilg_tower/coherent.py",
                "src/ilg_tower/graphs.py",
                "src/ilg_tower/growth.py",
                "experiments/_provenance.py",
                "experiments/tower_endpoints/audit_cfi_endpoint_search.py",
                "experiments/brec/common.py",
            ],
            root=ROOT,
        ),
    }
    atomic_write_json(args.output, record)
    print(f"Wrote {args.output.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
