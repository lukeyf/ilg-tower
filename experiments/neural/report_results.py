"""Summarize the final BREC scores by category and measured depth-three cost."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from experiments.brec.common import BREC_FINE_SUBCATEGORIES
from experiments.neural.common import atomic_json
from experiments.neural.run_canonical_fourier import R3_PAIRS
from experiments.neural.run_untrained_lower import allowed_pairs

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "publication/evidence"


def retained_records(evidence=EVIDENCE):
    lower = json.loads(
        (evidence / "completed_r3_backbones_20260914/lower_depth_all_cells.json").read_text()
    )
    records = list(lower["records"])
    for name in (
        "completed_r3_backbones_20260914/ppgnpp.json",
        "completed_r3_backbones_20260914/g2n2.json",
        "native_ilg_unscaled_r3_20260914/results.json",
    ):
        records.extend(
            row.get("result", row) for row in json.loads((evidence / name).read_text())["records"]
        )
    return records


def summarize(records):
    cells, observed, costs = {}, {}, defaultdict(list)
    for row in records:
        key = row["model"], row["depth"], row["seed"], row["pair"]
        if key in observed:
            raise ValueError(f"duplicate cell: {key}")
        observed[key] = row
        if row.get("status") != "complete":
            continue
        main, own = row["t2_main"], row["t2_reliability"]
        if not all(math.isfinite(value) for value in (main, own)):
            raise ValueError("nonfinite BREC statistic")
        separated = main > 72.34 and abs(main - own) > 1e-6 + 1e-5 * abs(own)
        reliable = own < 72.34
        if row["passed"] != (separated and reliable) or row["reliable"] != reliable:
            raise ValueError("recorded decision disagrees with main/own-control statistics")
        cells[key] = row
        gpu = row.get("gpu")
        if row["depth"] == 3 and isinstance(gpu, str) and gpu.lower() not in ("cpu", ""):
            costs[(row["model"], gpu)].append(row)
    groups = []
    for model, depth, seed in sorted({key[:3] for key in observed}):
        attempts = {
            key[-1]: row for key, row in observed.items() if key[:3] == (model, depth, seed)
        }
        selected = {key[-1]: row for key, row in cells.items() if key[:3] == (model, depth, seed)}
        # New runs record their binding; resume permits source edits, so report
        # mixed source versions and refuse mixed model configurations.
        bindings = [
            row["binding"] for row in attempts.values() if isinstance(row.get("binding"), dict)
        ]
        if len({json.dumps(b.get("config"), sort_keys=True) for b in bindings}) > 1:
            raise ValueError(f"{model}/r{depth}/seed{seed} mixes model configurations")
        sources = {
            json.dumps(b["source_manifest"], sort_keys=True)
            for b in bindings
            if "source_manifest" in b
        }
        expected = set(allowed_pairs(model, depth) if depth < 3 else R3_PAIRS)
        if not set(attempts) <= expected:
            raise ValueError(f"unexpected pair in {model}/r{depth}/seed{seed}")
        complete = set(selected) == expected
        previous_depths = range(1 if model == "jointilg3" else 0, depth + 1)
        cumulative_complete = all(
            {key[-1] for key in cells if key[:3] == (model, previous, seed)}
            == set(allowed_pairs(model, previous) if previous < 3 else R3_PAIRS)
            and all(
                row["reliable"] for key, row in cells.items() if key[:3] == (model, previous, seed)
            )
            for previous in previous_depths
        )
        # Depth three has one seed; its cumulative curve uses the same seed below.
        cumulative = {
            key[-1]
            for key, row in cells.items()
            if key[0] == model and key[1] <= depth and key[2] == seed and row["passed"]
        }
        groups.append(
            dict(
                model=model,
                depth=depth,
                seed=seed,
                attempted=len(attempts),
                evaluated=len(selected),
                status_counts=dict(
                    Counter(row.get("status", "unknown") for row in attempts.values())
                ),
                unfinished_pairs={
                    pair: row.get("status", "unknown")
                    for pair, row in attempts.items()
                    if row.get("status") != "complete"
                },
                complete=complete,
                source_versions=len(sources) if bindings else None,
                missing_pairs=sorted(expected - set(selected)),
                valid_controls=bool(selected) and all(row["reliable"] for row in selected.values()),
                separated=sum(bool(row["passed"]) for row in selected.values()),
                reliable=sum(bool(row["reliable"]) for row in selected.values()),
                cumulative=len(cumulative) if cumulative_complete else None,
                categories={
                    category.name: dict(
                        size=category.size,
                        evaluated=sum(category.contains(pair) for pair in selected),
                        new_separations=sum(
                            category.contains(pair) and row["passed"]
                            for pair, row in selected.items()
                        ),
                        cumulative=sum(category.contains(pair) for pair in cumulative)
                        if cumulative_complete
                        else None,
                    )
                    for category in BREC_FINE_SUBCATEGORIES
                },
            )
        )
    resource = []
    for (model, gpu), rows in sorted(costs.items()):
        resource.append(
            dict(
                model=model,
                gpu=gpu,
                pairs=len(rows),
                evaluation_gpu_hours=sum(row["evaluation_seconds"] for row in rows) / 3600,
                peak_reserved_gb=max(row.get("cuda_peak_reserved_bytes") or 0 for row in rows)
                / 1e9,
            )
        )
    return dict(
        cells=len(cells),
        observed_cells=len(observed),
        groups=groups,
        depth_three_resources=resource,
        cost_scope=(
            "GPU records only; CPU evaluations are excluded. Sum of reported "
            "evaluation time excludes preparation. Peak "
            "reserved memory uses decimal GB."
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, help="Read a new run directory instead of retained paper results"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs/brec_summary.json")
    args = parser.parse_args(argv)
    records = (
        [json.loads(path.read_text()) for path in args.results.rglob("result.json")]
        if args.results
        else retained_records()
    )
    report = summarize(records)
    atomic_json(args.output, report)
    print(
        "| Model | Depth | Seed | Evaluated | Separated | Cumulative | Complete "
        "| Source versions | Status counts |"
    )
    print("|---|---:|---:|---:|---:|---:|---|---:|---|")
    for row in report["groups"]:
        print(
            f"| {row['model']} | {row['depth']} | {row['seed']} | {row['evaluated']} "
            f"| {row['separated']} | {row['cumulative']} | {row['complete']} "
            f"| {row['source_versions']} | {row['status_counts']} |"
        )
    print(json.dumps(report["depth_three_resources"], indent=2))


if __name__ == "__main__":
    main()
