"""Join the 19 selected depth-one training cells to unchanged numerical audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments._provenance import atomic_write_json, content_sha256, source_manifest

ROOT = Path(__file__).resolve().parents[2]
CONTROLS = (275, 280, 282, 298)


def _read(path):
    value = json.loads(path.read_text())
    if value.get("content_sha256") != content_sha256(value):
        raise ValueError(f"content hash mismatch: {path}")
    return value


def join_results(results_root, exact_receipt):
    results_root, exact_receipt = Path(results_root), Path(exact_receipt)
    proof = _read(exact_receipt)
    proof_rows = {item["pair_index"]: item for item in proof["records"]}
    if set(proof_rows) != set(CONTROLS):
        raise ValueError("unexpected finite-round control cohort")
    for item in proof_rows.values():
        if {c["line_depth"] for c in item["carriers"]} != {0, 1}:
            raise ValueError("both root and line carriers are required")
        for carrier in item["carriers"]:
            trace = carrier["trace"]
            if (
                [r["round"] for r in trace] != list(range(6))
                or [r["histograms_equal"] for r in trace] != [True] * 5 + [False]
                or any(
                    r["histograms_equal"] != (r["class_histograms"][0] == r["class_histograms"][1])
                    for r in trace
                )
            ):
                raise ValueError("unexpected exact-round trace")
    selected = [("selected", 118, b, 4) for b in ("ppgnpp", "g2n2")]
    selected += [("selected", 125, "ppgnpp", 4)]
    selected += [
        (f"L{layers}", index, backbone, layers)
        for layers in (4, 5)
        for index in CONTROLS
        for backbone in ("ppgnpp", "g2n2")
    ]
    records = []
    for group, index, backbone, layers in selected:
        run = results_root / (
            "depth1-verification-v1" if group == "selected" else "depth1-layer-controls-v1"
        )
        folder = "cells" if group == "selected" else group
        filename = f"{backbone}-general-r1-s100-p{index:03}.json"
        paths = {"training": run / folder / filename, "audit": run / "audits" / folder / filename}
        impossible = index in proof_rows and layers <= 4
        row = {
            "group": group,
            "pair_index": index,
            "backbone": backbone,
            "layers": layers,
            "line_depth": 1,
            "training_status": "missing",
            "audit_status": "missing",
            "exact_arithmetic_separation_impossible_by_this_round_bound": impossible,
        }
        if paths["training"].exists():
            training = _read(paths["training"])
            config = training["config"]
            if (
                (training["pair_index"], config["backbone"], config["layers"])
                != (index, backbone, layers)
                or (config["depth"], config["seed"], config["adapter"]) != (1, 100, "general")
                or training["dataset_sha256"] != proof["dataset_sha256"]
                or (
                    index in proof_rows
                    and training["root_digests"] != proof_rows[index]["root_digests"]
                )
            ):
                raise ValueError(f"training identity mismatch: {paths['training']}")
            row.update(
                training_path=paths["training"].relative_to(results_root).as_posix(),
                training_content_sha256=training["content_sha256"],
                training_status=training["status"],
                training_config=config,
                raw_rpc=training.get("raw_rpc"),
                raw_rpc_conflicts_with_round_bound=(
                    impossible and training.get("raw_rpc", {}).get("passed", False)
                ),
            )
        if paths["audit"].exists():
            audit = _read(paths["audit"])
            if (
                audit["training_result_content_sha256"] != row.get("training_content_sha256")
                or audit["checkpoint_sha256"] != training["model_checkpoint"]["sha256"]
                or audit["training_config"] != training["config"]
                or audit["root_digests"] != training["root_digests"]
            ):
                raise ValueError(f"audit identity mismatch: {paths['audit']}")
            row.update(
                audit_path=paths["audit"].relative_to(results_root).as_posix(),
                audit_content_sha256=audit["content_sha256"],
                audit_status=audit["status"],
                audit_config=audit["audit_config"],
                relative_cross_graph_mean_gap=audit.get("relative_cross_graph_mean_gap"),
                relative_max_permutation_variation=audit.get("relative_max_permutation_variation"),
                original_line_depth_alarm=audit.get("numerical_false_positive_alarm"),
                large_float64_gap_conflicts_with_round_bound=(
                    impossible and audit.get("large_cross_graph_gap", False)
                ),
            )
        records.append(row)
    return {
        "schema": "ilg-depth1-selected-verification-join-v1",
        "scope": "selected observations; no missing score imputation or full-benchmark result",
        "planned_selected_cells": 19,
        "recorded_training_cells": sum(r["training_status"] != "missing" for r in records),
        "completed_audits": sum(r["audit_status"] == "completed" for r in records),
        "exact_round_content_sha256": proof["content_sha256"],
        "dataset_sha256": proof["dataset_sha256"],
        "interpretation": (
            "The four control pairs are impossible at L4 in exact arithmetic. "
            "This obstruction does not certify L5 incapacity or guarantee L5 success. "
            "The unchanged generic audit alarm concerns line depth, not layer count."
        ),
        "source_manifest": source_manifest([Path(__file__)], root=ROOT),
        "records": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/autodl")
    parser.add_argument(
        "--exact-receipt",
        type=Path,
        default=ROOT / "publication/evidence/brec_depth1_four_layer_obstructions_v1.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output path; retained joins are not overwritten")
    record = join_results(args.results_root, args.exact_receipt)
    atomic_write_json(args.output, record)
    print(f"{record['recorded_training_cells']} recorded; {record['completed_audits']} audited")


if __name__ == "__main__":
    main()
