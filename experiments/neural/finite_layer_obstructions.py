"""Collision-free root/line refinement traces for four finite-layer obstructions.

This is exact integer refinement, not neural inference. Full signature bytes
are compared; cryptographic hashes only bind retained data and source files.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments._provenance import atomic_write_json, content_sha256, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from ilg_tower.coherent import PairKernelConfig, refine_joint_pair_round
from ilg_tower.graphs import GraphResourceError, LineGraphLimits, line_graph_once
from ilg_tower.neural.matrix_backend import root_graph_digest

ROOT = Path(__file__).resolve().parents[2]
PAIR_INDICES = (275, 280, 282, 298)
ROUNDS = 5
MAX_ORDER = 512
MAX_SIGNATURE_BYTES = 128_000_000


def atomic_colors(graph):
    if graph.order > MAX_ORDER:
        raise GraphResourceError("finite-round certificate exceeds the carrier order cap")
    colors = np.full((graph.order, graph.order), 2, dtype=np.uint64)
    np.fill_diagonal(colors, 0)
    if graph.edge_count:
        left, right = graph.endpoints.T
        colors[left, right] = colors[right, left] = 1
    return colors


def pair_trace(left, right, *, rounds=ROUNDS):
    """Record complete joint-namespace histograms after exactly each round."""
    colors = (atomic_colors(left), atomic_colors(right))
    palette = 3
    trace = []
    for step in range(rounds + 1):
        histograms = [
            np.bincount(c.reshape(-1).astype(np.int64), minlength=palette).tolist() for c in colors
        ]
        record = {
            "round": step,
            "joint_palette_size": palette,
            "class_histograms": histograms,
            "histograms_equal": histograms[0] == histograms[1],
            "per_graph_class_counts": [sum(value > 0 for value in h) for h in histograms],
            "color_matrix_sha256": [sha256(c.astype("<u8").tobytes()).hexdigest() for c in colors],
        }
        trace.append(record)
        if step == rounds:
            break
        update = refine_joint_pair_round(
            colors,
            palette,
            config=PairKernelConfig(
                backend="multiset", row_chunk_size=4, max_signature_bytes=MAX_SIGNATURE_BYTES
            ),
        )
        record["next_round_unique_signature_bytes"] = update.unique_signature_bytes
        record["next_round_workspace_estimate_bytes"] = update.estimated_workspace_bytes
        colors, palette = update.colors, update.color_count
    return trace


def run_certificate():
    dataset = load_brec_artifact()
    ledger = json.loads((ROOT / "results/brec_min_depth_ledger.json").read_text())
    if (
        content_sha256(ledger) != ledger["content_sha256"]
        or ledger["dataset_sha256"] != BREC_ARTIFACT_SHA256
    ):
        raise ValueError("invalid exact-depth ledger provenance")
    if len(ledger["pairs"]) != 400 or {r["index"] for r in ledger["pairs"]} != set(range(400)):
        raise ValueError("exact-depth ledger must cover all 400 pairs")
    if any(r["status"] != "exact_minimum" for r in ledger["pairs"]):
        raise ValueError("exact minima required for the stable ceiling")
    stable_positive = sorted(r["index"] for r in ledger["pairs"] if r["minimum_depth"] <= 1)
    records = []
    for index in PAIR_INDICES:
        roots = [to_indexed_graph(g) for g in dataset[index]]
        carriers = [
            roots,
            [line_graph_once(g, limits=LineGraphLimits(MAX_ORDER, 100_000)) for g in roots],
        ]
        row = {
            "pair_index": index,
            "root_digests": [root_graph_digest(g) for g in roots],
            "root_orders": [g.order for g in roots],
            "carriers": [],
        }
        for depth, pair in enumerate(carriers):
            start = perf_counter()
            trace = pair_trace(*pair)
            row["carriers"].append(
                {
                    "line_depth": depth,
                    "orders": [g.order for g in pair],
                    "edges": [g.edge_count for g in pair],
                    "carrier_digests": [root_graph_digest(g) for g in pair],
                    "trace": trace,
                    "first_distinguishing_round": next(
                        (t["round"] for t in trace if not t["histograms_equal"]), None
                    ),
                    "elapsed_seconds": perf_counter() - start,
                }
            )
        records.append(row)
        print(index, [c["first_distinguishing_round"] for c in row["carriers"]], flush=True)
    for record in records:
        if (
            record["pair_index"] not in stable_positive
            or any(
                not step["histograms_equal"]
                for carrier in record["carriers"]
                for step in carrier["trace"][:5]
            )
            or any(c["first_distinguishing_round"] != 5 for c in record["carriers"])
        ):
            raise AssertionError("the finite-layer obstruction was not reproduced")
    return {
        "schema": "ilg-depth1-four-layer-obstructions-v1",
        "status": "completed",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "ledger_content_sha256": ledger["content_sha256"],
        "pair_indices": list(PAIR_INDICES),
        "rounds": ROUNDS,
        "configuration": {
            "backend": "exact-full-multiset-bytes",
            "row_chunk_size": 4,
            "max_carrier_order": MAX_ORDER,
            "max_unique_signature_bytes": MAX_SIGNATURE_BYTES,
        },
        "stable_depth1_positive_indices": stable_positive,
        "stable_depth1_ceiling": len(stable_positive),
        "four_layer_ceiling": len(stable_positive) - len(PAIR_INDICES),
        "scope": "four-layer exact-arithmetic PPGN++/G2N2 upper bound, not a neural measurement",
        "proof_dependency": "docs/FINITE_ROUND_NEURAL_EXECUTION.md: pair/node color induction",
        "records": records,
        "source_manifest": source_manifest(
            [
                Path(__file__),
                "src/ilg_tower/coherent.py",
                "src/ilg_tower/graphs.py",
                "src/ilg_tower/neural/matrix_backend.py",
                "src/ilg_tower/neural/backbones.py",
                "src/ilg_tower/neural/universal_adapter.py",
                "experiments/brec/common.py",
                "experiments/_provenance.py",
            ],
            root=ROOT,
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "publication/evidence/brec_depth1_four_layer_obstructions_v1.json",
    )
    args = parser.parse_args(argv)
    record = run_certificate()
    atomic_write_json(args.output, record)
    print(
        f"Stable ceiling {record['stable_depth1_ceiling']}; "
        f"four-layer ceiling {record['four_layer_ceiling']}"
    )


if __name__ == "__main__":
    main()
