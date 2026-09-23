"""Recompute completed BREC decisions from retained evidence, without a GPU."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from experiments._provenance import atomic_write_json, file_sha256

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "publication/evidence"
PAIRS = set(range(320, 360)) - {354}


def _require(condition, message: str = "retained evidence check failed") -> None:
    """Fail even under ``python -O``, unlike ``assert``."""
    if not condition:
        raise ValueError(message)


def statistic(values: list) -> float:
    h = torch.tensor(values, dtype=torch.float64)
    _require(h.shape == (64, 16) and torch.isfinite(h).all())
    differences = (h[0::2] - h[1::2]).T
    mean = differences.mean(dim=1, keepdim=True)
    return (mean.T @ torch.linalg.pinv(torch.cov(differences)) @ mean).item()


def relabeling_spread(embeddings: dict) -> float:
    """Largest distance of a relabeled copy's embedding from its graph's mean.

    Main and control cohorts interleave two graphs; every copy of one graph is
    isomorphic, so exact arithmetic would give zero.
    """
    spread = 0.0
    for cohort in ("main", "reliability"):
        h = torch.tensor(embeddings[cohort], dtype=torch.float64)
        for copies in (h[0::2], h[1::2]):
            spread = max(spread, (copies - copies.mean(dim=0)).norm(dim=1).max().item())
    return spread


def decision(main: float, own: float) -> bool:
    _require(math.isfinite(main) and math.isfinite(own))
    return main > 72.34 and own < 72.34 and abs(main - own) > 1e-6 + 1e-5 * abs(own)


def audit() -> dict:
    torch.set_num_threads(1)
    inputs = {}

    def read(relative: str) -> dict:
        path = EVIDENCE / relative
        inputs[str(path.relative_to(ROOT))] = file_sha256(path)
        return json.loads(path.read_text())

    lower = read("completed_r3_backbones_20260914/lower_depth_10seeds_summary.json")
    _require(lower["status"] == "complete" and not lower["own_control_issues"])
    expected_groups, expected_cells = set(), set()
    for model in ("ppgnpp", "g2n2", "jointilg3"):
        depths = (1, 2) if model == "jointilg3" else (0, 1, 2)
        for seed in range(100, 1001, 100):
            for depth in depths:
                key = f"{model}/r{depth}/seed{seed}"
                expected_groups.add(key)
                row = lower["groups"][key]
                total, passed = (
                    (400, 359)
                    if model == "jointilg3" and depth == 1
                    else {0: (400, 270), 1: (89, 89), 2: (1, 1)}[depth]
                )
                _require(row["status"] == "complete")
                _require((row["model"], row["seed"], row["depth"]) == (model, seed, depth))
                _require(row["completed"] == row["total"] == total)
                _require(row["passed"] == passed and row["valid_negative"] == total - passed)
                pairs = (
                    range(400)
                    if total == 400
                    else (380,)
                    if depth == 2
                    else (*range(110, 160), *range(360, 380), *range(381, 400))
                )
                expected_cells.update(f"{key}/pair{pair:03d}" for pair in pairs)
    _require(set(lower["groups"]) == expected_groups)
    _require(sum(r["completed"] for r in lower["groups"].values()) == lower["completed"] == 13810)
    _require(sum(r["passed"] for r in lower["groups"].values()) == lower["passed"] == 10800)

    lower_cells = read("completed_r3_backbones_20260914/lower_depth_all_cells.json")
    cells = lower_cells["records"]
    _require(len(cells) == len({r["cell_id"] for r in cells}) == 13810)
    _require({r["cell_id"] for r in cells} == expected_cells)
    for row in cells:
        _require(
            row["cell_id"]
            == f"{row['model']}/r{row['depth']}/seed{row['seed']}/pair{row['pair']:03d}"
        )
        _require(row["status"] == "complete" and row["reliable"] and row["t2_reliability"] < 72.34)
        _require(decision(row["t2_main"], row["t2_reliability"]) == row["passed"])
    for key in expected_groups:
        grouped = [r for r in cells if r["cell_id"].startswith(key + "/")]
        _require(len(grouped) == lower["groups"][key]["completed"])
        _require(sum(r["passed"] for r in grouped) == lower["groups"][key]["passed"])

    results = {}
    for model, filename, expected_passes in (
        ("ppgnpp", "completed_r3_backbones_20260914/ppgnpp.json", 39),
        ("g2n2", "completed_r3_backbones_20260914/g2n2.json", 24),
        ("jointilg3", "native_ilg_unscaled_r3_20260914/results.json", 39),
    ):
        source = read(filename)
        seen, passed, rows = set(), [], []
        for record in source["records"]:
            raw = record.get("result", record)
            pair = raw["pair"]
            _require(pair not in seen)
            seen.add(pair)
            _require(raw["status"] == "complete" and raw["finite"] and raw["reliable"])
            _require((raw["model"], raw["depth"], raw["seed"]) == (model, 3, 100))
            _require(
                raw["training_mode"] == "untrained" and raw["epochs"] == raw["optimizer_steps"] == 0
            )
            config = source["bindings"][record["binding_id"]]["config"]
            expected = dict(
                model=model,
                hidden_dim=16,
                output_dim=16,
                layers=5,
                dtype="float64",
                activation="sine",
                frequency=5.0,
                relabelings=32,
                adapter="top-only",
                scale_reference_order=None,
                seed_policy="preceding-model-construction",
                hidden_norm="none" if model == "jointilg3" else "layernorm",
                output_layernorm=model == "jointilg3",
            )
            _require(all(config.get(k) == v for k, v in expected.items()))
            main = statistic(record["embeddings"]["main"])
            own = statistic(record["embeddings"]["reliability"])
            result = decision(main, own)
            _require(result == decision(raw["t2_main"], raw["t2_reliability"]) == raw["passed"])
            _require(own < 72.34)
            if result:
                passed.append(pair)
            rows.append(
                dict(
                    pair=pair,
                    passed=result,
                    cpu_main=main,
                    cpu_own=own,
                    relabeling_spread=relabeling_spread(record["embeddings"]),
                )
            )
        _require(seen == PAIRS and len(passed) == expected_passes)
        if "passed_pairs" in source:
            _require(sorted(passed) == sorted(source["passed_pairs"]))
        categories = (sum(p < 340 for p in passed), sum(p >= 340 for p in passed))
        _require(categories == ((15, 9) if model == "g2n2" else (20, 19)))
        results[model] = dict(
            completed=len(seen),
            passed=len(passed),
            own_controls_passed=len(seen),
            cfi_3wl_hard_passed=categories[0],
            cfi_4wl_hard_passed=categories[1],
            nonseparated_pairs=sorted(PAIRS - set(passed)),
            cumulative_through_depth_three=360 + len(passed),
            max_relabeling_spread=max(row["relabeling_spread"] for row in rows),
            min_relabeling_spread_of_nonseparated=min(
                (row["relabeling_spread"] for row in rows if not row["passed"]), default=None
            ),
            cpu_recomputed=rows,
        )

    return dict(
        schema="ilg-completed-brec-audit-v1",
        inputs=inputs,
        source={str(Path(__file__).resolve().relative_to(ROOT)): file_sha256(__file__)},
        verification_runtime=dict(torch=torch.__version__, device="cpu", dtype="float64"),
        lower_depth=dict(
            groups=len(expected_groups),
            completed=13810,
            passed=10800,
            own_controls_passed=13810,
            all_cell_decisions_checked=True,
            scope=(
                "All retained per-cell scores and groups checked; lower-depth "
                "embeddings are not recomputed."
            ),
            archival_status=lower_cells["archival_status"],
        ),
        depth_three=results,
        total_cells=13927,
        scope=(
            "CPU recomputation of all 117 depth-three decisions; original "
            "CUDA statistics remain the reported results. No new neural "
            "experiment."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/evidence_audit.json")
    args = parser.parse_args()
    report = audit()
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "lower_depth_cells": report["lower_depth"]["completed"],
                "depth_three": {
                    k: {f: v[f] for f in ("completed", "passed", "own_controls_passed")}
                    for k, v in report["depth_three"].items()
                },
                "total_cells": report["total_cells"],
            }
        )
    )


if __name__ == "__main__":
    main()
