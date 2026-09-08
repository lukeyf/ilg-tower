"""Audit Co-Sparsify's exact paper neighborhood and BREC topology, without GNNs.

The reference contraction below is a numerical identity for arbitrary pair
arrays, not a neural backend. The census constructs only G and L(G), then
uses the cut-vertex/bridge correspondence to certify later line carriers.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

from experiments._provenance import atomic_write_json, content_sha256, source_manifest
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
)

ROOT = Path(__file__).resolve().parents[2]
PAPER = "https://arxiv.org/html/2511.12838v1"
OFFICIAL_COMMIT = "505f6b50f019dc78edc88653d771667c0c561f5f"
OFFICIAL_SOURCE = f"https://github.com/RongqinChen/Co-Sparsify/tree/{OFFICIAL_COMMIT}"


def reporting_category(index):
    segment = category_for_index(index)
    return "Regular" if segment in {"4-Vertex_Condition", "Distance_Regular"} else segment


def paper_triples(graph, *, official_code=False):
    """Return (target source, target destination, pivot), with no duplicates."""
    triples = set()
    for component in nx.connected_components(graph):
        for u in component:
            triples.add((u, u, u))
            for v in component - {u}:
                triples.add((u, v, u))
                if not official_code:
                    triples.add((u, v, v))
                triples.add((u, u, v))
    for block in nx.biconnected_components(graph):
        if len(block) >= 3:
            triples.update((u, v, t) for u in block for v in block - {u} for t in block - {u, v})
    return triples


def literal_contraction(graph, left, right, *, official_code=False):
    """Small-graph reference using the explicitly enumerated neighborhood."""
    output = np.zeros_like(left)
    for u, v, t in sorted(paper_triples(graph, official_code=official_code)):
        output[u, v] += left[u, t] * right[t, v]
    return output


def block_contraction(graph, left, right, *, official_code=False):
    """Evaluate the same contraction with block GEMMs and quadratic endpoint work.

    Nodes must be 0,...,n-1 and inputs have shape (n,n,h). Cross-component
    output entries remain zero. The optional official-code variant omits the
    target-endpoint pivot exactly as the pinned upstream transform does.
    """
    n = graph.number_of_nodes()
    if set(graph) != set(range(n)) or left.shape != right.shape or left.shape[:2] != (n, n):
        raise ValueError("expected equally shaped arrays indexed by vertices 0,...,n-1")
    if left.ndim != 3:
        raise ValueError("pair arrays must have shape (n,n,h)")
    output = np.zeros_like(left)
    for component in nx.connected_components(graph):
        nodes = np.array(sorted(component), dtype=np.int64)
        a, b = left[nodes[:, None], nodes], right[nodes[:, None], nodes]
        diagonal = np.arange(len(nodes))
        endpoints = a[diagonal, diagonal][:, None] * b
        if not official_code:
            endpoints = endpoints + a * b[diagonal, diagonal][None, :]
        endpoints[diagonal, diagonal] = (a * b.transpose(1, 0, 2)).sum(axis=1)
        output[nodes[:, None], nodes] = endpoints
    for block in nx.biconnected_components(graph):
        if len(block) < 3:
            continue
        nodes = np.array(sorted(block), dtype=np.int64)
        a, b = left[nodes[:, None], nodes], right[nodes[:, None], nodes]
        diagonal = np.arange(len(nodes))
        product = np.einsum("uth,tvh->uvh", a, b)
        correction = (
            product - a[diagonal, diagonal][:, None] * b - a * b[diagonal, diagonal][None, :]
        )
        correction[diagonal, diagonal] = 0
        output[nodes[:, None], nodes] += correction
    return output


def topology_counts(graph):
    """Exact interaction counts; these are not measured time or allocator usage."""
    components = [len(c) for c in nx.connected_components(graph)]
    blocks = [len(b) for b in nx.biconnected_components(graph) if len(b) >= 3]
    n = len(graph)
    distinct = sum(b * (b - 1) * (b - 2) for b in blocks)
    two = sum(c * (c - 1) for c in components)
    paper = distinct + 3 * two + n
    official = distinct + 2 * two + n
    return {
        "order": n,
        "edges": graph.number_of_edges(),
        "connected_component_orders": sorted(components, reverse=True),
        "biconnected_block_orders_at_least_three": sorted(blocks, reverse=True),
        "dense_global_pairs": n**2,
        "paper_active_pairs": sum(c**2 for c in components),
        "official_code_allocated_pairs": n**2,
        "dense_global_triples": n**3,
        "dense_component_triples": sum(c**3 for c in components),
        "paper_retained_triples": paper,
        "official_code_retained_triples": official,
        "paper_can_remove_global_triples": paper < n**3,
        "paper_can_remove_within_component_triples": paper < sum(c**3 for c in components),
        "single_biconnected_component": n >= 3 and nx.is_biconnected(graph),
    }


def later_component_certificates(line):
    """Certify L² and persistence from bridges of literal L(G), without L².

    For connected H, deleting the line vertex corresponding to edge uv splits
    L(H) iff uv is a bridge and both components of H-uv contain an edge.
    For a bridge, the latter condition is deg(u),deg(v)>1. Thus L(H) with
    at least three vertices is biconnected iff H has no such internal bridge.
    Once biconnected, every subsequent line graph is biconnected as well.
    """
    rows = []
    for vertices in nx.connected_components(line):
        component = line.subgraph(vertices)
        degrees = dict(component.degree())
        bridges = list(nx.bridges(component))
        internal = sum(degrees[u] > 1 and degrees[v] > 1 for u, v in bridges)
        n2 = component.number_of_edges()
        n3 = sum(d * (d - 1) // 2 for d in degrees.values())
        certified = n2 >= 3 and internal == 0
        rows.append(
            {
                "predecessor_component_order": len(component),
                "predecessor_component_edges": n2,
                "predecessor_bridges": len(bridges),
                "predecessor_internal_bridges": internal,
                "depth2_component_order": n2,
                "depth3_component_order": n3,
                "depth2_biconnected": certified,
                "all_depths_from2_biconnected": certified,
                "certificate": (
                    "bridgeless-predecessor"
                    if certified and not bridges
                    else "no-internal-bridge-predecessor"
                    if certified
                    else "vanishing-or-at-most-two-vertices"
                    if n2 <= 2
                    else "internal-bridge-obstruction-at-depth2"
                ),
            }
        )
    return rows


def _summaries(rows, key):
    summaries = {}
    for row in rows:
        group = summaries.setdefault(
            row[key], {"carriers": 0, "root": Counter(), "line1": Counter(), "later": Counter()}
        )
        group["carriers"] += 1
        for depth in ("root", "line1"):
            for metric in (
                "single_biconnected_component",
                "paper_can_remove_global_triples",
                "paper_can_remove_within_component_triples",
            ):
                group[depth][metric] += row[depth][metric]
        later = row["later_components"]
        active2 = [c for c in later if c["depth2_component_order"] > 0]
        group["later"]["depth2_single_biconnected_component"] += (
            len(active2) == 1 and active2[0]["depth2_biconnected"]
        )
        group["later"]["all_depths_from2_no_within_component_sparsification"] += all(
            c["all_depths_from2_biconnected"] or c["depth2_component_order"] <= 2 for c in active2
        )
    return summaries


def run_census(dataset_path):
    data = load_brec_artifact(dataset_path)
    rows = []
    for index in range(400):
        for side, root in enumerate(data[index]):
            line = nx.line_graph(root)
            rows.append(
                {
                    "pair_index": index,
                    "side": side,
                    "reporting_category": reporting_category(index),
                    "artifact_segment": category_for_index(index),
                    "subcategory": subcategory_for_index(index),
                    "root": topology_counts(root),
                    "line1": topology_counts(line),
                    "later_components": later_component_certificates(line),
                }
            )
    return {
        "schema": "cosparsify-brec-topology-audit-v1",
        "scope": "Nontraining topology census; no measured neural accuracy, runtime or memory.",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "paper": PAPER,
        "official_code": OFFICIAL_SOURCE,
        "official_commit": OFFICIAL_COMMIT,
        "paper_code_difference": (
            "The paper retains both endpoint pivots for off-diagonal pairs; pinned "
            "official compute_2fwl_connsp.py omits the target-endpoint pivot. The "
            "official implementation allocates all n² pairs, including disconnected ones."
        ),
        "later_scope": (
            "Only G and L(G) are materialized. Later records are bridge certificates "
            "and exact degree counts."
        ),
        "by_reporting_category": _summaries(rows, "reporting_category"),
        "by_artifact_segment": _summaries(rows, "artifact_segment"),
        "by_subcategory": _summaries(rows, "subcategory"),
        "carriers": rows,
        "source_manifest": source_manifest(
            [
                "experiments/neural/cosparsify_topology_audit.py",
                "experiments/_provenance.py",
                "experiments/brec/common.py",
            ],
            root=ROOT,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".cache/brec/brec_nonGNN.npy"))
    parser.add_argument(
        "--output", type=Path, default=Path("publication/evidence/cosparsify_brec_topology_v1.json")
    )
    args = parser.parse_args()
    record = run_census(args.dataset)
    record["content_sha256"] = content_sha256(record)
    atomic_write_json(args.output, record)
    print(
        {
            "output": str(args.output),
            "content_sha256": record["content_sha256"],
            "by_reporting_category": record["by_reporting_category"],
        }
    )


if __name__ == "__main__":
    main()
