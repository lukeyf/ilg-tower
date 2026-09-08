"""Exact root-group orders and depth-three orbital storage lower bounds.

No line graph is constructed. Bounds concern representations storing a value
for every ordered-pair orbit, not arbitrary exact algorithms or WL quotients.
"""

from __future__ import annotations

import argparse
import math
import signal
from pathlib import Path
from time import perf_counter

import networkx as nx
import pynauty
import sympy
from sympy.combinatorics import Permutation, PermutationGroup

from experiments._provenance import atomic_write_json, source_manifest
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
)
from experiments.neural.line_depth_size_census import carrier_orders_through_four
from ilg_tower.neural.matrix_backend import root_graph_digest

ROOT = Path(__file__).resolve().parents[2]
AUTOMORPHISM_SOURCE = (
    "https://www.combinatorics.org/ojs/index.php/eljc/article/download/v31i3p27/pdf/"
)


def exact_root_group(graph):
    """Use nauty's full generating set, then exact Schreier--Sims arithmetic."""
    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = {index[v]: [index[w] for w in graph[v]] for v in nodes}
    generators, mantissa, exponent, _, vertex_orbits = pynauty.autgrp(
        pynauty.Graph(len(nodes), adjacency_dict=adjacency)
    )
    edges = {tuple(sorted((index[u], index[v]))) for u, v in graph.edges()}
    for generator in generators:
        if (
            sorted(generator) != list(range(len(nodes)))
            or {tuple(sorted((generator[u], generator[v]))) for u, v in edges} != edges
        ):
            raise AssertionError("nauty returned a non-automorphism generator")
    group = PermutationGroup(
        [Permutation(generator) for generator in generators]
        or [Permutation(list(range(len(nodes))))]
    )
    order = int(group.order())
    approximation = mantissa * 10**exponent
    if not math.isclose(order, approximation, rel_tol=1e-10):
        raise AssertionError("exact generator-group order disagrees with nauty's report")
    return {
        "exact_group_order": order,
        "group_order_method": "SymPy deterministic Schreier-Sims on nauty autgrp generators",
        "generators": generators,
        "generator_count": len(generators),
        "each_generator_verified_against_root_edges": True,
        "nauty_reported_mantissa": mantissa,
        "nauty_reported_exponent": exponent,
        "root_vertex_orbit_count": vertex_orbits,
    }


def _timeout(_signal, _frame):
    raise TimeoutError("root group computation exceeded its declared time budget")


def run_census(*, minimum_n3=50_000, seconds_per_graph=30):
    dataset = load_brec_artifact()
    order_table = [[carrier_orders_through_four(graph) for graph in pair] for pair in dataset[:400]]
    selected = sorted(
        set(range(360, 380))
        | {
            i
            for i, pair in enumerate(order_table)
            if max(values[3] for values in pair) >= minimum_n3
        }
    )
    # Run the requested largest-carrier category first, then the other selected roots.
    schedule = list(range(360, 380)) + [i for i in selected if i not in range(360, 380)]
    rows = []
    old_handler = signal.signal(signal.SIGALRM, _timeout)
    try:
        for index in schedule:
            for side in (0, 1):
                graph = dataset[index, side]
                orders = order_table[index][side]
                connected = nx.is_connected(graph)
                row = {
                    "pair_index": index,
                    "side": side,
                    "subcategory": subcategory_for_index(index),
                    "orders_depth_0_to_3": list(orders[:4]),
                    "root_digest": root_graph_digest(to_indexed_graph(graph)),
                    "root_connected": connected,
                    "root_simple": not graph.is_multigraph() and not nx.number_of_selfloops(graph),
                    "full_line_automorphism_lifting_applicable": connected and min(orders[:3]) >= 5,
                }
                start = perf_counter()
                try:
                    signal.setitimer(signal.ITIMER_REAL, seconds_per_graph)
                    row.update(exact_root_group(graph))
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    n3, group_order = orders[3], row["exact_group_order"]
                    q_lower = (n3 * n3 + group_order - 1) // group_order
                    row.update(
                        status="completed",
                        ordered_pairs_at_depth3=n3 * n3,
                        pair_orbit_lower_bound=q_lower,
                        pair_orbit_count_exact_if_trivial=(n3 * n3 if group_order == 1 else None),
                        one_float32_channel_lower_bytes=4 * q_lower,
                        one_float64_channel_lower_bytes=8 * q_lower,
                        float32_width32_lower_bytes=128 * q_lower,
                        float32_width1_exceeds_80gb=4 * q_lower > 80_000_000_000,
                        float32_width32_exceeds_80gb=128 * q_lower > 80_000_000_000,
                    )
                except TimeoutError as error:
                    row.update(status="timeout", error=str(error))
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                row["elapsed_seconds"] = perf_counter() - start
                rows.append(row)
            if index in (360, 369, 379) or len(rows) % 20 == 0:
                print(
                    f"Computed {len(rows)} / {2 * len(selected)} selected root groups", flush=True
                )
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    complete = [row for row in rows if row["status"] == "completed"]
    return {
        "schema": "ilg-tower-r3-orbital-lower-bound-census-v1",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "selection": {
            "mandatory_pair_range": [360, 379],
            "minimum_n3": minimum_n3,
            "selected_pair_indices": selected,
            "seconds_per_graph": seconds_per_graph,
        },
        "method": "root-degree moments; nauty generators; exact Schreier-Sims; orbit-size bound",
        "bound": "q >= ceil(N3^2 / |Aut(G)|); each pair orbit has at most |Aut(G)| elements",
        "scope": "complete pair-orbit state representation; no universal algorithm lower bound",
        "memory_scope": (
            "one graph, one stored pair activation; no gradients, optimizer, metadata or workspaces"
        ),
        "full_line_group_condition": "G connected and |V(L^i G)| >= 5 for i=0,1,2",
        "full_line_group_reference": {
            "url": AUTOMORPHISM_SOURCE,
            "theorem": "Theorem 3 and following paragraph",
        },
        "trust_boundary": (
            "nauty full automorphism-generator contract; SymPy exact generated-group order; "
            "not a formal certificate of nauty completeness"
        ),
        "versions": {
            "pynauty": pynauty.__version__,
            "sympy": sympy.__version__,
            "networkx": nx.__version__,
        },
        "summary": {
            "selected_pairs": len(selected),
            "completed_graphs": len(complete),
            "timed_out_graphs": len(rows) - len(complete),
            "graphs_one_float32_channel_exceeds_80gb": sum(
                r["float32_width1_exceeds_80gb"] for r in complete
            ),
            "pairs_any_side_one_float32_channel_exceeds_80gb": sorted(
                {r["pair_index"] for r in complete if r["float32_width1_exceeds_80gb"]}
            ),
            "pairs_any_side_float32_width32_exceeds_80gb": sorted(
                {r["pair_index"] for r in complete if r["float32_width32_exceeds_80gb"]}
            ),
            "all_completed_full_line_group_condition": all(
                r["full_line_automorphism_lifting_applicable"] for r in complete
            ),
        },
        "rows": sorted(rows, key=lambda row: (row["pair_index"], row["side"])),
        "source_manifest": source_manifest(
            [
                Path(__file__),
                "experiments/neural/line_depth_size_census.py",
                "experiments/brec/common.py",
                "experiments/_provenance.py",
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/graphs.py",
            ],
            root=ROOT,
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "publication/evidence/autodl_r3_orbital_lower_bounds_v1.json",
    )
    parser.add_argument("--minimum-n3", type=int, default=50_000)
    parser.add_argument("--seconds-per-graph", type=int, default=30)
    args = parser.parse_args(argv)
    if args.minimum_n3 < 0 or args.seconds_per_graph <= 0:
        parser.error("invalid selection or time budget")
    result = run_census(minimum_n3=args.minimum_n3, seconds_per_graph=args.seconds_per_graph)
    atomic_write_json(args.output, result)
    print(result["summary"])


if __name__ == "__main__":
    main()
