"""Summarize retained neural BREC cells without imputing missing measurements."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    source_manifest,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256

CELL_SCHEMA = "ilg-tower-brec-matrix-training-v1"
REPORT_SCHEMA = "ilg-tower-brec-neural-summary-v1"
DEFAULT_SEEDS = tuple(range(100, 1001, 100))


def _indices(values, name, *, maximum=None):
    values = tuple(values)
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError(f"{name} must be nonempty nonnegative integers")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {name}")
    if maximum is not None and any(v >= maximum for v in values):
        raise ValueError(f"{name} must be below {maximum}")
    return tuple(sorted(values))


def _checked_json(path):
    record = json.loads(Path(path).read_text())
    if record.get("content_sha256") != content_sha256(record):
        raise ValueError(f"content hash mismatch: {path}")
    return record


def _source(record, path):
    manifest = record.get("source_manifest", {})
    files = manifest.get("files", {})
    if not files or manifest.get("sha256") != canonical_sha256(files):
        raise ValueError(f"invalid source manifest: {path}")
    for name, digest in files.items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"invalid source entry: {path}")
    return manifest


def _validate_decisions(record, path):
    if record["status"] != "completed":
        return
    raw = record.get("raw_rpc") or {}
    if any(type(raw.get(k)) is not bool for k in ("passed", "separated", "reliable")):
        raise ValueError(f"completed cell lacks raw RPC decision: {path}")
    if raw["passed"] != (raw["separated"] and raw["reliable"]):
        raise ValueError(f"inconsistent raw RPC decision: {path}")
    ridge = record.get("ridge_diagnostic") or {}
    if ridge.get("status") not in ("completed", "failed") or type(ridge.get("passed")) is not bool:
        raise ValueError(f"completed cell lacks ridge diagnostic status: {path}")
    if ridge["status"] == "failed" and ridge["passed"]:
        raise ValueError(f"failed ridge diagnostic cannot pass: {path}")


def _ledger(path):
    record = _checked_json(path)
    if record.get("dataset_sha256") != BREC_ARTIFACT_SHA256:
        raise ValueError("ledger dataset differs from pinned BREC")
    depths = {}
    for item in record["pairs"]:
        index = item["index"]
        if type(index) is not int or index not in range(400) or index in depths:
            raise ValueError("invalid or duplicate ledger pair")
        value = item.get("minimum_depth") if item.get("status") == "exact_minimum" else None
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("invalid exact minimum in ledger")
        depths[index] = value
    return depths, {"filename": Path(path).name, "content_sha256": record["content_sha256"]}


def _row(cells, *, pairs, seed, depth, scheduled_depths, cumulative, exact_depths):
    required = tuple(range(depth + 1)) if cumulative else (depth,)
    entries = {(pair, d): cells.get((seed, d, pair)) for pair in pairs for d in required}
    counts = Counter(item["status"] if item else "missing" for item in entries.values())
    completed = [item for item in entries.values() if item and item["status"] == "completed"]
    raw_passes, ridge_passes = set(), set()
    for (pair, _), item in entries.items():
        if not item or item["status"] != "completed":
            continue
        if item["raw_rpc"]["passed"]:
            raw_passes.add(pair)
        if item["ridge_diagnostic"]["status"] == "completed" and item["ridge_diagnostic"]["passed"]:
            ridge_passes.add(pair)
    hard = {p for p in pairs if exact_depths.get(p) is not None and exact_depths[p] > 0}
    first_three = {p for p in pairs if exact_depths.get(p) == 3}
    fully_evaluated = sum(
        all(entries[pair, d] and entries[pair, d]["status"] == "completed" for d in required)
        for pair in pairs
    )
    missing_schedule = sorted(set(required) - set(scheduled_depths))
    complete = not missing_schedule and len(completed) == len(entries)
    return {
        "seed": seed,
        "depth": depth,
        "mode": "cumulative" if cumulative else "fixed",
        "required_depths": list(required),
        "unscheduled_required_depths": missing_schedule,
        "declared_pairs": len(pairs),
        "required_cells": len(entries),
        "recorded_cells": len(entries) - counts["missing"],
        "completed_cells": len(completed),
        "fully_evaluated_pairs": fully_evaluated,
        "pending_cells": counts["missing"] + counts["running"],
        "resource_limited_cells": counts["resource_limited"],
        "failed_cells": counts["failed"],
        "complete": complete,
        "observed_raw_passed_pairs": sorted(raw_passes),
        "observed_raw_passed_count": len(raw_passes),
        "observed_ridge_passed_pairs": sorted(ridge_passes),
        "observed_ridge_passed_count": len(ridge_passes),
        "raw_reliability_failed_cells": sum(not item["raw_rpc"]["reliable"] for item in completed),
        "ridge_diagnostic_failed_cells": sum(
            item["ridge_diagnostic"]["status"] == "failed" for item in completed
        ),
        "root_hard_cohort_size": len(hard),
        "observed_raw_root_hard_gains": len(raw_passes & hard),
        "observed_ridge_root_hard_gains": len(ridge_passes & hard),
        "first_depth_three_cohort_size": len(first_three),
        "observed_raw_first_depth_three_passes": len(raw_passes & first_three),
        "observed_ridge_first_depth_three_passes": len(ridge_passes & first_three),
        "unknown_exact_cohort_pairs": sum(exact_depths.get(p) is None for p in pairs),
        "score_status": "complete" if complete else "incomplete_observations_only",
    }


def summarize_results(
    results_dir,
    *,
    ledger_path,
    pair_indices=tuple(range(400)),
    seeds=DEFAULT_SEEDS,
    depths=(0, 1, 2, 3),
    expected_config=None,
    expected_source_sha256=None,
):
    """Group compatible cells and report fixed/prefix counts with coverage.

    Source manifests are validated as historical receipts, not required to
    match today's checkout. Different source versions and Torch versions are
    different groups. An optional source digest pins one requested version.
    No completed seed averages are emitted for partially observed comparisons.
    """
    pairs = _indices(pair_indices, "pair indices", maximum=400)
    seeds = _indices(seeds, "seeds")
    depths = _indices(depths, "depths")
    exact_depths, ledger_receipt = _ledger(ledger_path)
    requested = (
        {k: v for k, v in expected_config.items() if k not in ("seed", "depth")}
        if expected_config is not None
        else None
    )
    groups = {}
    inputs = []
    ignored = 0
    for path in sorted(Path(results_dir).rglob("*.json")):
        unchecked = json.loads(path.read_text())
        # Our own report and the runner's progress summaries are not cells.
        if unchecked.get("schema") != CELL_SCHEMA:
            continue
        record = _checked_json(path)
        source = _source(record, path)
        if record.get("dataset_sha256") != BREC_ARTIFACT_SHA256:
            raise ValueError(f"cell dataset differs from pinned BREC: {path}")
        config = record["config"]
        index, seed, depth = record["pair_index"], config["seed"], config["depth"]
        if any(type(v) is not int or v < 0 for v in (index, seed, depth)) or index >= 400:
            raise ValueError(f"invalid cell coordinates: {path}")
        if index not in pairs or seed not in seeds or depth not in depths:
            ignored += 1
            continue
        configuration = {k: v for k, v in config.items() if k not in ("seed", "depth")}
        if requested is not None and configuration != requested:
            raise ValueError(f"cell differs from declared configuration: {path}")
        if expected_source_sha256 is not None and source["sha256"] != expected_source_sha256:
            raise ValueError(f"cell differs from declared source digest: {path}")
        if record.get("status") not in ("completed", "failed", "resource_limited", "running"):
            raise ValueError(f"unknown cell status: {path}")
        _validate_decisions(record, path)
        identity = {
            "config": configuration,
            "limits": record["limits"],
            "source_manifest": source,
            "torch_version": record.get("torch_version"),
            "cuda_runtime_version": record.get("cuda_runtime_version"),
        }
        key = canonical_sha256(identity)
        group = groups.setdefault(key, {"identity": identity, "cells": {}})
        cell_key = seed, depth, index
        if cell_key in group["cells"]:
            raise ValueError(f"duplicate cell for one configuration/source: {path}")
        group["cells"][cell_key] = record
        inputs.append(
            {
                "path": str(path.relative_to(results_dir)),
                "content_sha256": record["content_sha256"],
                "group_id": key,
            }
        )
    # A requested configuration remains visibly pending even before its first cell.
    if not groups and requested is not None:
        identity = {
            "config": requested,
            "limits": None,
            "source_manifest": None,
            "torch_version": None,
            "cuda_runtime_version": None,
        }
        groups[canonical_sha256(identity)] = {"identity": identity, "cells": {}}
    summaries = []
    for key, group in sorted(groups.items()):
        rows = [
            _row(
                group["cells"],
                pairs=pairs,
                seed=seed,
                depth=depth,
                scheduled_depths=depths,
                cumulative=cumulative,
                exact_depths=exact_depths,
            )
            for depth in depths
            for cumulative in (False, True)
            for seed in seeds
        ]
        aggregate = []
        for depth in depths:
            for mode in ("fixed", "cumulative"):
                selected = [r for r in rows if r["depth"] == depth and r["mode"] == mode]
                complete = all(row["complete"] for row in selected)
                item = {
                    "depth": depth,
                    "mode": mode,
                    "declared_seeds": len(seeds),
                    "complete_seeds": sum(row["complete"] for row in selected),
                    "status": "complete" if complete else "pending_or_incomplete",
                    "declared_pair_denominator": len(pairs),
                    "raw_mean_count": None,
                    "raw_sample_std_count": None,
                    "ridge_mean_count": None,
                    "ridge_sample_std_count": None,
                }
                if complete:
                    for kind in ("raw", "ridge"):
                        values = [r[f"observed_{kind}_passed_count"] for r in selected]
                        item[f"{kind}_mean_count"] = statistics.mean(values)
                        if len(values) > 1:
                            item[f"{kind}_sample_std_count"] = statistics.stdev(values)
                aggregate.append(item)
        observed = list(group["cells"].values())
        summaries.append(
            {
                "group_id": key,
                **group["identity"],
                "canonical_protocol_receipts": (
                    all(
                        r.get("canonical_schedule", False) and r.get("canonical_rpc_shape", False)
                        for r in observed
                        if r["status"] == "completed"
                    )
                    if any(r["status"] == "completed" for r in observed)
                    else None
                ),
                "rows": rows,
                "seed_statistics": aggregate,
            }
        )
    return {
        "schema": REPORT_SCHEMA,
        "report_source": source_manifest(
            [Path(__file__), "experiments/_provenance.py"],
            root=Path(__file__).resolve().parents[2],
        ),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "declared_pair_indices": list(pairs),
        "declared_seeds": list(seeds),
        "declared_depths": list(depths),
        "full_400_pair_study": pairs == tuple(range(400)),
        "benchmark_pair_count": 400,
        "planned_cells_per_configuration": len(pairs) * len(seeds) * len(depths),
        "status": "no_cells_pending" if not inputs else "observations_available",
        "ignored_outside_declared_scope": ignored,
        "ledger": ledger_receipt,
        "input_receipts": inputs,
        "groups": summaries,
        "reporting_policy": (
            "Observed reliable passes only; missing/failed cells are not imputed. "
            "Cumulative evaluation requires every depth 0..r. Seed means/std require "
            "all declared cells completed. Ridge diagnostics are not standard BREC scores. "
            "Different configurations, limits, source manifests and Torch versions stay separate."
        ),
    }


def render_markdown(report):
    lines = [
        "# Neural BREC observations",
        "",
        f"Declared scope: {len(report['declared_pair_indices'])}/400 pairs; "
        f"{len(report['declared_seeds'])} seeds; depths "
        + ", ".join(map(str, report["declared_depths"]))
        + ".",
        "",
        "Counts below are observed reliable passes. Pending and failed runs are not "
        "measured failures. Ridge counts are an uncalibrated diagnostic, not standard RPC.",
        "",
    ]
    if not report["groups"]:
        lines.append("Pending: no matching training cells have been recorded.")
    for group in report["groups"]:
        config = group["config"]
        lines += [
            f"## {group['group_id'][:12]}",
            "",
            ", ".join(
                f"{k}={config.get(k)}"
                for k in (
                    "backbone",
                    "adapter",
                    "backend",
                    "hidden_dim",
                    "layers",
                    "normalization",
                    "dtype",
                )
            ),
            "",
            "| Seed | Depth | Mode | Completed cells | Raw passes | Ridge passes | "
            "Root-hard raw | First-r3 raw | Pending | Resource / failed |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in group["rows"]:
            lines.append(
                f"| {row['seed']} | {row['depth']} | {row['mode']} | "
                f"{row['completed_cells']}/{row['required_cells']} | "
                f"{row['observed_raw_passed_count']}/{row['declared_pairs']} | "
                f"{row['observed_ridge_passed_count']}/{row['declared_pairs']} | "
                f"{row['observed_raw_root_hard_gains']}/{row['root_hard_cohort_size']} | "
                f"{row['observed_raw_first_depth_three_passes']}/"
                f"{row['first_depth_three_cohort_size']} | "
                f"{row['pending_cells']} | {row['resource_limited_cells']} / "
                f"{row['failed_cells']} |"
            )
        lines += ["", "Seed summaries (counts; sample standard deviation):", ""]
        for item in group["seed_statistics"]:
            if item["status"] != "complete":
                value = (
                    f"pending ({item['complete_seeds']}/{item['declared_seeds']} complete seeds)"
                )
            else:
                value = (
                    f"raw mean {item['raw_mean_count']}, SD {item['raw_sample_std_count']}; "
                    f"ridge mean {item['ridge_mean_count']}, SD {item['ridge_sample_std_count']}"
                )
            lines.append(f"- Depth {item['depth']}, {item['mode']}: {value}.")
        if group["canonical_protocol_receipts"] is False:
            lines += [
                "",
                "These cells include a noncanonical protocol; their counts are diagnostics.",
            ]
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--ledger", type=Path, default=Path("results/brec_min_depth_ledger.json"))
    parser.add_argument("--pair-indices", type=int, nargs="+", default=list(range(400)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--config", type=Path, help="Optional exact training config JSON")
    parser.add_argument("--source-sha256")
    args = parser.parse_args(argv)
    report = summarize_results(
        args.results_dir,
        ledger_path=args.ledger,
        pair_indices=args.pair_indices,
        seeds=args.seeds,
        depths=args.depths,
        expected_config=json.loads(args.config.read_text()) if args.config else None,
        expected_source_sha256=args.source_sha256,
    )
    markdown = args.markdown or args.output.with_suffix(".md")
    protected = {args.ledger.resolve()} | {
        (args.results_dir / r["path"]).resolve() for r in report["input_receipts"]
    }
    if args.output.resolve() in protected or markdown.resolve() in protected:
        raise ValueError("summary outputs must not overwrite a training cell or exact ledger")
    if args.output.resolve() == markdown.resolve():
        raise ValueError("JSON and Markdown need different output paths")
    atomic_write_json(args.output, report)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
