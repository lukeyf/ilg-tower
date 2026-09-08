"""Read-only audit of retained ILG-WL deterministic and untrained neural results.

This validates receipts and recomputes saved numerical margins. It does not
rerun the old refinement, reconstruct missing neural runs, or import old code.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    source_manifest,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256

ROOT = Path(__file__).resolve().parents[2]
ORACLE_SCHEMA = "brec-ilg3-oracle-v2"
ORACLE_FIELDS = (
    "index",
    "category",
    "ilg_3wl",
    "rounds_ilg_3wl",
    "ilg_3wl_converged",
    "ilg_3wl_early_stop_on_distinguish",
    "ilg_line_depth",
    "ilg_3wl_stop_reason",
)
NEURAL_DIRECTORY = "runs/neural/dense_ilg3_safe_k4_cluster_audit_v3"


def _receipt(path):
    record = json.loads(path.read_text())
    if record.get("content_sha256") != content_sha256(record):
        raise ValueError(f"invalid receipt content hash: {path.name}")
    return record


def _source_state(old_root, files):
    rows = {}
    for name, historical in files.items():
        path = old_root / name
        current = file_sha256(path) if path.is_file() else None
        rows[name] = {
            "historical_sha256": historical,
            "current_sha256": current,
            "status": "matches"
            if current == historical
            else "missing"
            if current is None
            else "changed",
        }
    return {"historical_manifest_sha256": canonical_sha256(files), "files": rows}


def recompute_stage(stage):
    """Recompute the actual old cluster criterion from all retained embeddings."""
    k = stage["K"]
    left, right = (
        np.asarray(stage["left_embeddings"], dtype=np.float64),
        np.asarray(stage["right_embeddings"], dtype=np.float64),
    )
    if k not in (2, 4) or left.shape != (k, 16) or right.shape != (k, 16):
        raise ValueError("invalid old neural embedding population")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("nonfinite retained embeddings")
    boundary = float(np.linalg.norm(left[:, None] - right[None, :], axis=-1).min())
    within_left = float(np.linalg.norm(left[:, None] - left[None, :], axis=-1).max())
    within_right = float(np.linalg.norm(right[:, None] - right[None, :], axis=-1).max())
    tau = math.sqrt(1e-7 * 72.34)
    margin = boundary - max(within_left, within_right) - tau
    quantities = {
        "B": boundary,
        "W_left": within_left,
        "W_right": within_right,
        "tau": tau,
        "M": margin,
    }
    if any(
        not math.isclose(stage[key], value, rel_tol=1e-12, abs_tol=1e-12)
        for key, value in quantities.items()
    ) or stage["strict_pass"] != (margin > 0):
        raise ValueError("stored stage disagrees with recomputed cluster margin")
    return {"K": k, **quantities, "strict_pass": margin > 0}


def audit_previous(old_root):
    old_root = Path(old_root).resolve()
    git = ["git", "--no-optional-locks", "-C", str(old_root)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if file_sha256(old_root / ".cache/brec/brec_nonGNN.npy") != BREC_ARTIFACT_SHA256:
        raise ValueError("old dataset differs from the pinned BREC binary")
    deterministic, exact_files, provenance = [], {}, None
    directory = old_root / "runs/brec/brec_ilg3_oracle_pairs"
    for path in sorted(directory.glob("pair_*.json")):
        record = _receipt(path)
        observed_provenance = {k: v for k, v in record["provenance"].items() if k != "runtime"}
        if provenance is None:
            provenance = observed_provenance
        if (
            observed_provenance != provenance
            or record["settings"]["brec_sha256"] != BREC_ARTIFACT_SHA256
        ):
            raise ValueError("mixed deterministic source or dataset provenance")
        if record["settings_sha256"] != canonical_sha256(record["settings"]):
            raise ValueError("invalid old deterministic settings hash")
        result = record["result"]
        if type(result["ilg_3wl"]) is not bool or result["ilg_line_depth"] != 1:
            raise ValueError("invalid old deterministic result")
        if not result["ilg_3wl"] and result["ilg_3wl_stop_reason"] != "stable":
            raise ValueError("old deterministic negative did not reach stability")
        deterministic.append({key: result.get(key) for key in ORACLE_FIELDS})
        exact_files[str(path.relative_to(old_root))] = {
            "file_sha256": file_sha256(path),
            "content_sha256": record["content_sha256"],
        }
    deterministic.sort(key=lambda row: row["index"])
    if [row["index"] for row in deterministic] != list(range(400)):
        raise ValueError("old deterministic receipts do not cover exactly 400 pairs")
    oracle = canonical_sha256(
        {"schema": ORACLE_SCHEMA, "provenance": provenance, "results": deterministic}
    )
    positives = {row["index"] for row in deterministic if row["ilg_3wl"]}
    negatives = set(range(400)) - positives
    neural_root = old_root / NEURAL_DIRECTORY
    manifest_path = next(neural_root.glob("manifest*.json"))
    manifest = json.loads(manifest_path.read_text())
    if manifest["manifest_sha256"] != canonical_sha256(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    ):
        raise ValueError("invalid old neural manifest hash")
    summary_path = next(neural_root.glob("summary*.json"))
    summary = _receipt(summary_path)
    neural, neural_files, source_files = [], {}, None
    for path in sorted((neural_root / "cells").rglob("*.json")):
        record = _receipt(path)
        if record["dataset"]["sha256"] != BREC_ARTIFACT_SHA256 or record["status"] != "completed":
            raise ValueError("invalid old neural record dataset or status")
        if record["manifest_sha256"] != manifest["manifest_sha256"] or record["run_seed"] != 500:
            raise ValueError("mixed old neural run policies")
        observed_sources = record["source"]["files_sha256"]
        if record["source"]["source_sha256"] != canonical_sha256(observed_sources):
            raise ValueError("invalid old neural source manifest")
        if source_files is None:
            source_files = observed_sources
        if observed_sources != source_files:
            raise ValueError("mixed old neural sources")
        execution = record["execution"]
        if (
            record["architecture"] != manifest["architecture"]
            or any(
                execution[key]
                for key in (
                    "training",
                    "optimizer_constructed",
                    "backward_called",
                    "gradient_steps",
                )
            )
            or execution["parameter_sha256_before"] != execution["parameter_sha256_after"]
        ):
            raise ValueError("old neural execution differs from the fixed untrained policy")
        stages = [recompute_stage(stage) for stage in record["result"]["stages"]]
        terminal = stages[-1]
        certified = terminal["K"] == 4 and terminal["strict_pass"]
        if certified != record["result"]["certified_separation"]:
            raise ValueError("old neural certification differs from recomputed terminal margin")
        index = record["pair"]["index"]
        neural.append(
            {
                "index": index,
                "certified": certified,
                "oracle_positive": index in positives,
                "stages": stages,
                "content_sha256": record["content_sha256"],
                "pair_data_sha256": record["dataset"]["pair_data_sha256"],
            }
        )
        neural_files[str(path.relative_to(old_root))] = file_sha256(path)
    indices = [row["index"] for row in neural]
    if len(set(indices)) != len(indices) or any(i not in range(400) for i in indices):
        raise ValueError("duplicate or invalid old neural pair indices")
    certified_indices = sorted(row["index"] for row in neural if row["certified"])
    if (
        summary["completed"] != len(neural)
        or summary["certificate"]["certified_indices"] != certified_indices
    ):
        raise ValueError("old neural summary differs from cell receipts")
    ledger = _receipt(ROOT / "results/brec_min_depth_ledger.json")
    ledger_positive = {row["index"] for row in ledger["pairs"] if row["minimum_depth"] <= 1}
    if positives != ledger_positive:
        raise ValueError("old deterministic verdicts differ from current exact-depth ledger")
    return {
        "schema": "ilg-previous-359-provenance-audit-v1",
        "scope": (
            "receipt verification and recomputed saved numerical margins; "
            "no old refinement or neural inference rerun"
        ),
        "old_repository": {
            "head": head,
            "tracked_worktree_clean": not dirty,
            "files_modified_by_audit": False,
        },
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "deterministic": {
            "completed": 400,
            "positive_count": len(positives),
            "negative_count": len(negatives),
            "positive_indices": sorted(positives),
            "negative_indices": sorted(negatives),
            "all_negatives_stable": True,
            "semantic_oracle_sha256": oracle,
            "semantic_provenance": provenance,
            "decisions": deterministic,
            "receipts": exact_files,
            "receipt_manifest_sha256": canonical_sha256(exact_files),
            "sources_at_audit": _source_state(old_root, provenance["source_files_sha256"]),
            "agrees_with_current_exact_depth_ledger": True,
            "current_ledger_content_sha256": ledger["content_sha256"],
        },
        "old_neural_v3": {
            "completed": len(neural),
            "certified_count": len(certified_indices),
            "observed_oracle_positive_count": len(set(indices) & positives),
            "observed_oracle_negative_count": len(set(indices) & negatives),
            "false_certification_indices": sorted(set(certified_indices) & negatives),
            "missing_positive_indices": sorted(positives - set(indices)),
            "missing_negative_indices": sorted(negatives - set(indices)),
            "full_359_neural_claim_verified": (
                len(neural) == 400 and set(certified_indices) == positives
            ),
            "protocol": manifest["architecture"],
            "certificate_rule": manifest["certificate"],
            "not_official_brec_rpc": True,
            "trained": False,
            "manifest_filename": str(manifest_path.relative_to(old_root)),
            "manifest_content_sha256": manifest["manifest_sha256"],
            "manifest_file_sha256": file_sha256(manifest_path),
            "summary_filename": str(summary_path.relative_to(old_root)),
            "summary_content_sha256": summary["content_sha256"],
            "summary_file_sha256": file_sha256(summary_path),
            "receipts": neural_files,
            "receipt_manifest_sha256": canonical_sha256(neural_files),
            "sources_at_audit": _source_state(old_root, source_files),
            "recomputed_cells": sorted(neural, key=lambda row: row["index"]),
        },
        "comparison": (
            "Old reported neural row: untrained joint-message sine MLP, width32, five layers, "
            "seed500-derived per-pair weights, CPUfloat64 sorted reductions, "
            "four-copy cluster margin. Current trained PPGN++/G2N2, ReLU, "
            "four/five layers, seed100 and BREC RPC is a new experiment. "
            "Missing historical neural cells are not inferred from deterministic positives."
        ),
        "audit_source_manifest": source_manifest(
            [Path(__file__), "experiments/_provenance.py", "experiments/brec/common.py"], root=ROOT
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-repo", type=Path, default=ROOT.parent / "ilg-wl")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "publication/evidence/previous_ilg359_provenance_audit_v1.json",
    )
    args = parser.parse_args(argv)
    record = audit_previous(args.old_repo)
    atomic_write_json(args.output, record)
    print(
        {
            "deterministic": record["deterministic"]["positive_count"],
            "neural_completed": record["old_neural_v3"]["completed"],
            "neural_certified": record["old_neural_v3"]["certified_count"],
        }
    )


if __name__ == "__main__":
    main()
