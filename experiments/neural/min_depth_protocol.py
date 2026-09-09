"""Portable oracle-assigned BREC cells, with no imputed learned successes.

Line depth comes from a frozen exact ledger. Refinement-round certificates
describe the oracle, not the injectivity or optimization of a finite GNN.
Loading this schedule never opens the historical, untracked evidence files.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

from experiments._provenance import canonical_sha256, content_sha256
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    category_for_index,
    subcategory_for_index,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEDULE = ROOT / "publication/evidence/brec_min_depth_schedule_v1.json"
SCHEDULE_SCHEMA = "ilg-tower-brec-minimum-depth-schedule-v1"
SUMMARY_SCHEMA = "ilg-tower-brec-assigned-depth-summary-v1"
PINNED_LEDGER_CONTENT_SHA256 = "15aa0773b6b885f0708978e5907ad09d960d02e582def4a398e1beb71a00e851"
# Updated only when the independently checked schedule is deliberately replaced.
PINNED_SCHEDULE_CONTENT_SHA256 = "e448d87f043828d531ee56bc910e345d66171649c03f02feba9deaed00b6bf4e"
ROUND_SEMANTICS = {
    "exact_first_round",
    "exact_separating_round_upper_bound",
    "not_certified_for_finite_layers",
}
STATUSES = {"completed", "failed", "resource_limited", "running"}
CANONICAL_TRAINING_SCHEDULE = {
    "relabelings": 32,
    "output_dim": 16,
    "epochs": 20,
    "batch_graphs": 32,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "early_stop_loss": 0.2,
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _indices(values, name, *, maximum=None):
    values = list(values)
    _require(bool(values), f"{name} must be nonempty")
    _require(
        all(type(v) is int and v >= 0 for v in values),
        f"{name} must be nonnegative integers",
    )
    _require(len(values) == len(set(values)), f"duplicate {name}")
    if maximum is not None:
        _require(all(v < maximum for v in values), f"{name} out of range")
    return sorted(values)


def _validate_schedule(schedule):
    _require(isinstance(schedule, Mapping), "schedule must be an object")
    _require(schedule.get("schema") == SCHEDULE_SCHEMA, "unsupported schedule schema")
    _require(
        schedule.get("content_sha256") == content_sha256(schedule),
        "schedule content hash mismatch",
    )
    _require(schedule.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "schedule dataset mismatch")
    _require(
        schedule.get("ledger_content_sha256") == PINNED_LEDGER_CONTENT_SHA256,
        "schedule ledger binding mismatch",
    )
    pairs = schedule.get("pairs")
    _require(isinstance(pairs, list) and len(pairs) == 400, "schedule must cover all 400 pairs")
    for index, row in enumerate(pairs):
        _require(isinstance(row, Mapping), "invalid schedule row")
        _require(
            type(row.get("index")) is int and row["index"] == index,
            "schedule indices must be unique and ordered 0..399",
        )
        depth = row.get("minimum_depth")
        _require(type(depth) is int and depth >= 0, "invalid minimum depth")
        _require(row.get("category") == category_for_index(index), "schedule category mismatch")
        _require(
            row.get("subcategory") == subcategory_for_index(index),
            "schedule subcategory mismatch",
        )
        bound, semantics = row.get("round_upper_bound"), row.get("round_semantics")
        _require(semantics in ROUND_SEMANTICS, "unknown round semantics")
        if semantics == "not_certified_for_finite_layers":
            _require(index == 354 and bound is None, "invalid uncertified round bound")
        else:
            _require(type(bound) is int and bound >= 0, "invalid certified round bound")
        hashes = row.get("source_evidence_hashes")
        _require(
            isinstance(hashes, Mapping)
            and set(hashes) == {"lower", "upper"}
            and all(_sha(v) for v in hashes.values()),
            "invalid source evidence hashes",
        )
    _require(
        dict(Counter(row["minimum_depth"] for row in pairs)) == {0: 270, 1: 89, 2: 1, 3: 39, 6: 1},
        "unexpected exact-depth profile",
    )
    _require(
        schedule["content_sha256"] == PINNED_SCHEDULE_CONTENT_SHA256,
        "schedule differs from the pinned evidence snapshot",
    )
    return schedule


def load_minimum_schedule(path=DEFAULT_SCHEDULE):
    """Load and validate the immutable, dataset-bound 400-pair schedule."""

    return _validate_schedule(json.loads(Path(path).read_text(encoding="utf-8")))


def assignments(schedule, pair_indices, max_depth):
    """Return copied eligible rows and once-per-pair exclusions at a depth cap."""

    _validate_schedule(schedule)
    indices = _indices(pair_indices, "pair indices", maximum=400)
    _require(type(max_depth) is int and max_depth >= 0, "invalid maximum depth")
    eligible, excluded = [], []
    for index in indices:
        row = deepcopy(schedule["pairs"][index])
        if row["minimum_depth"] <= max_depth:
            eligible.append(row)
        else:
            row["reason"] = "minimum_depth_exceeds_cap"
            excluded.append(row)
    return eligible, excluded


def _identity(cell):
    config = cell.get("config")
    _require(isinstance(config, Mapping), "cell configuration missing")
    pair = cell.get("pair_index")
    _require(type(pair) is int and pair in range(400), "invalid cell pair index")
    backbone, seed, depth = (config.get(name) for name in ("backbone", "seed", "depth"))
    _require(isinstance(backbone, str) and bool(backbone), "invalid cell backbone")
    _require(type(seed) is int and seed >= 0, "invalid cell seed")
    _require(type(depth) is int and depth >= 0, "invalid cell depth")
    for name, value in (("backbone", backbone), ("seed", seed), ("depth", depth)):
        if name in cell:
            _require(
                type(cell[name]) is type(value) and cell[name] == value,
                f"cell {name} conflicts with configuration",
            )
    return backbone, seed, pair


def _checked_manifest(manifest):
    _require(isinstance(manifest, Mapping), "invalid source manifest")
    files = manifest.get("files")
    _require(isinstance(files, Mapping) and bool(files), "source manifest files missing")
    _require(
        all(
            isinstance(path, str)
            and not Path(path).is_absolute()
            and ".." not in Path(path).parts
            and _sha(digest)
            for path, digest in files.items()
        ),
        "invalid source manifest entry",
    )
    _require(manifest.get("sha256") == canonical_sha256(files), "source manifest hash mismatch")
    return manifest["sha256"]


def _experiment(plan):
    experiment = plan.get("experiment", "assigned-depth")
    _require(experiment in ("assigned-depth", "baseline"), "unsupported experiment mode")
    return experiment


def _plan_cells(plan, schedule):
    _require(plan.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "plan dataset mismatch")
    binding = plan.get("schedule_content_sha256")
    if binding is None:
        binding = plan.get("schedule", {}).get("content_sha256")
    _require(binding == schedule["content_sha256"], "plan schedule binding mismatch")
    baseline = _experiment(plan) == "baseline"
    if baseline:
        indices = _indices(plan["pair_indices"], "pair indices", maximum=400)
        eligible = [deepcopy(schedule["pairs"][index]) for index in indices]
        excluded = []
    else:
        eligible, excluded = assignments(schedule, plan["pair_indices"], plan["max_depth"])
    seeds = _indices(plan["seeds"], "seeds")
    backbones = list(plan["backbones"])
    _require(
        bool(backbones)
        and all(isinstance(v, str) and v for v in backbones)
        and len(backbones) == len(set(backbones)),
        "invalid or duplicate backbones",
    )
    actual_excluded = plan.get("excluded_pairs")
    _require(isinstance(actual_excluded, list), "plan exclusions missing")
    _require(len(actual_excluded) == len(excluded), "plan exclusions mismatch")
    expected_excluded = {r["index"]: r for r in excluded}
    seen = set()
    for row in actual_excluded:
        index = row.get("index", row.get("pair_index"))
        _require(index not in seen and index in expected_excluded, "invalid duplicate exclusion")
        seen.add(index)
        expected = expected_excluded[index]
        _require(
            row.get("minimum_depth") == expected["minimum_depth"]
            and row.get("reason") == expected["reason"],
            "plan exclusion reason or depth mismatch",
        )
    expected = {
        (model, seed, row["index"]): 0 if baseline else row["minimum_depth"]
        for model in backbones
        for seed in seeds
        for row in eligible
    }
    cells = {}
    for cell in plan["cells"]:
        key = _identity(cell)
        _require(key not in cells, "duplicate planned cell")
        _require(key in expected, "unassigned planned cell")
        _require(cell["config"]["depth"] == expected[key], "wrong assigned depth in plan")
        if baseline:
            _require(cell["config"].get("adapter") == "root", "baseline requires root adapter")
            _require(cell["config"].get("backend") == "dense", "baseline requires dense backend")
        else:
            _require(
                cell["config"].get("adapter") != "root",
                "root baseline cannot be mixed with assigned-depth measurements",
            )
        cells[key] = cell
    _require(set(cells) == set(expected), "plan must contain every assigned model/seed/pair cell")
    return cells, eligible, excluded, backbones, seeds


def _counts(keys, records):
    keys = list(keys)
    selected = [records[key] for key in keys if key in records]
    statuses = Counter(record["status"] for record in selected)
    completed = [record for record in selected if record["status"] == "completed"]
    passed = [
        record
        for record in completed
        if all(record["raw_rpc"][name] is True for name in ("passed", "separated", "reliable"))
    ]
    complete = len(completed) == len(keys)
    return {
        "required_cells": len(keys),
        "recorded_cells": len(selected),
        "completed_cells": len(completed),
        "missing_cells": len(keys) - len(selected),
        "running_cells": statuses["running"],
        "failed_cells": statuses["failed"],
        "resource_limited_cells": statuses["resource_limited"],
        "raw_passed_count": len(passed),
        "raw_reliability_failed_cells": sum(not r["raw_rpc"]["reliable"] for r in completed),
        "all_assigned_cells_completed": complete,
        "score_status": (
            "no_assigned_cells"
            if not keys
            else "complete_assigned_observations"
            if complete
            else "incomplete_observations_only"
        ),
    }


def _protocol_settings(cells, seeds):
    """Expose actual settings, including incomplete or mixed configurations."""

    fields = (
        *CANONICAL_TRAINING_SCHEDULE,
        "hidden_dim",
        "layers",
        "dtype",
        "loss_dtype",
        "activation_name",
        "activation_frequency",
        "normalization",
        "adapter",
        "execution",
    )
    configs = [cell["config"] for cell in cells.values()]
    settings = {
        name: sorted({json.dumps(config.get(name)) for config in configs}) for name in fields
    }
    settings = {name: [json.loads(value) for value in values] for name, values in settings.items()}
    return {
        "configuration_values": settings,
        "canonical_rpc_shape": bool(configs)
        and all(
            settings[name] == [CANONICAL_TRAINING_SCHEDULE[name]]
            for name in ("relabelings", "output_dim")
        ),
        "canonical_schedule": bool(configs)
        and all(settings[name] == [value] for name, value in CANONICAL_TRAINING_SCHEDULE.items()),
        "declared_seeds": seeds,
        "canonical_seed_set": seeds == list(range(100, 1001, 100)),
        "note": "Canonical schedule describes training/RPC settings, not fixed-depth scoring "
        "or bitwise reproduction of upstream BREC.",
    }


def summarize_assigned(plan, records):
    """Summarize declared cells from one assigned-depth or root-baseline plan.

    Records are ordinary training receipts, with a full config and dataset hash.
    Optional receipt/source hashes are checked; the caller may additionally bind
    one source manifest in the plan. Config differences, duplicate identities,
    and measurements at any unassigned depth are rejected.
    """

    _require(isinstance(plan, Mapping), "plan must be an object")
    if "content_sha256" in plan:
        _require(plan["content_sha256"] == content_sha256(plan), "plan content hash mismatch")
    schedule = load_minimum_schedule()
    cells, eligible, excluded, backbones, seeds = _plan_cells(plan, schedule)
    experiment = _experiment(plan)
    baseline = experiment == "baseline"
    expected_source = (
        _checked_manifest(plan["source_manifest"]) if "source_manifest" in plan else None
    )
    observations = {}
    for record in records:
        _require(isinstance(record, Mapping), "training record must be an object")
        if "content_sha256" in record:
            _require(
                record["content_sha256"] == content_sha256(record),
                "training record content hash mismatch",
            )
        _require(record.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "record dataset mismatch")
        if "experiment" in record:
            _require(record["experiment"] == experiment, "measurement experiment mismatch")
        key = _identity(record)
        _require(key not in observations, "duplicate measured cell")
        _require(key in cells, "measurement is not an assigned cell")
        _require(
            record["config"]["depth"] == cells[key]["config"]["depth"],
            "measurement has wrong assigned depth",
        )
        _require(record["config"] == cells[key]["config"], "measurement configuration mismatch")
        _require(record.get("status") in STATUSES, "unknown training status")
        source = record.get("source_manifest")
        if source is not None or expected_source is not None:
            observed_source = _checked_manifest(source)
            if expected_source is not None:
                _require(observed_source == expected_source, "measurement source mismatch")
        if record["status"] == "completed":
            raw = record.get("raw_rpc") or {}
            _require(isinstance(raw, Mapping), "invalid raw RPC decision object")
            _require(
                all(type(raw.get(k)) is bool for k in ("passed", "separated", "reliable")),
                "completed measurement lacks raw RPC decisions",
            )
            _require(
                raw["passed"] == (raw["separated"] and raw["reliable"]),
                "inconsistent raw RPC decision",
            )
        observations[key] = record
    by_model, by_model_seed, by_depth, by_family = [], [], [], []
    for model in backbones:
        model_keys = [key for key in cells if key[0] == model]
        by_model.append({"backbone": model, **_counts(model_keys, observations)})
        for seed in seeds:
            keys = [key for key in model_keys if key[1] == seed]
            identity = {"backbone": model, "seed": seed}
            by_model_seed.append({**identity, **_counts(keys, observations)})
            for depth in sorted({cell["config"]["depth"] for cell in cells.values()}):
                selected = [key for key in keys if cells[key]["config"]["depth"] == depth]
                by_depth.append({**identity, "depth": depth, **_counts(selected, observations)})
            for family in dict.fromkeys(row["subcategory"] for row in eligible):
                selected = [key for key in keys if subcategory_for_index(key[2]) == family]
                by_family.append(
                    {
                        **identity,
                        "category": category_for_index(selected[0][2]),
                        "subcategory": family,
                        **_counts(selected, observations),
                    }
                )
    result = {
        "schema": SUMMARY_SCHEMA,
        "experiment": experiment,
        "mode": "root_baseline" if baseline else "oracle_assigned_minimum_depth",
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "schedule_content_sha256": schedule["content_sha256"],
        "ledger_content_sha256": schedule["ledger_content_sha256"],
        "plan_content_sha256": content_sha256(plan),
        "requested_pair_count": len(plan["pair_indices"]),
        "assigned_pair_count": len(eligible),
        "excluded_pairs": excluded,
        "protocol_settings": _protocol_settings(cells, seeds),
        "total": _counts(cells, observations),
        "by_model": by_model,
        "by_model_seed": by_model_seed,
        "by_depth": by_depth,
        "by_family": by_family,
        "reporting_note": (
            "Measured raw RPC successes at r=0 with a native root-only model on every "
            "requested pair. The minimum-depth ledger supplies dataset/category metadata "
            "only; it neither excludes pairs nor supplies learned outcomes. No credit for "
            "missing, failed, unreliable, or resource-limited measurements. Aggregate counts "
            "across models/seeds count cells, not distinct BREC pairs."
            if baseline
            else "Measured raw RPC successes at each pair's declared minimum line depth only. "
            "No fixed-depth or cumulative score, carry-forward, or credit for excluded, "
            "missing, failed, unreliable, or resource-limited measurements. Aggregate counts "
            "across models/seeds count cells, not distinct BREC pairs. Oracle round bounds "
            "do not guarantee finite-width learned separation."
        ),
    }
    result["content_sha256"] = content_sha256(result)
    return result


def render_assigned_markdown(summary):
    """Render compact cohort means only after every declared seed completes.

    The depth columns are disjoint oracle-assigned cohorts, not fixed-depth
    scores. Pending counts pool observed cells across seeds, explicitly. The
    complete per-seed/fine-family observations remain in the JSON summary.
    """

    import statistics

    baseline = summary.get("mode") == "root_baseline"
    labels = {"ppgnpp": "PPGN++", "g2n2": "G²N²", "jointilg3": "Joint ILG³-3-GNN"}
    models = [row["backbone"] for row in summary["by_model"]]
    seeds = {
        model: {row["seed"] for row in summary["by_model_seed"] if row["backbone"] == model}
        for model in models
    }

    def aggregate(rows, model):
        per_seed = {}
        for row in rows:
            if row["backbone"] == model:
                counts = per_seed.setdefault(row["seed"], Counter())
                for name in ("required_cells", "completed_cells", "raw_passed_count"):
                    counts[name] += row[name]
        if not per_seed or not any(row["required_cells"] for row in per_seed.values()):
            return "—"
        completed = sum(row["completed_cells"] for row in per_seed.values())
        expected_per_seed = max(row["required_cells"] for row in per_seed.values())
        required = expected_per_seed * len(seeds[model])
        if set(per_seed) != seeds[model] or any(
            row["completed_cells"] != expected_per_seed
            or row["required_cells"] != expected_per_seed
            for row in per_seed.values()
        ):
            passed = sum(row["raw_passed_count"] for row in per_seed.values())
            return f"pending: {passed} passes; {completed}/{required} complete"
        values = [row["raw_passed_count"] for row in per_seed.values()]
        if len(values) == 1:
            return f"{values[0]} (one seed)"
        return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"

    depths = (
        [] if baseline else sorted({0, 1, 2, 3} | {row["depth"] for row in summary["by_depth"]})
    )
    sizes = {
        depth: max(
            (row["required_cells"] for row in summary["by_depth"] if row["depth"] == depth),
            default=0,
        )
        for depth in depths
    }
    columns = [f"Assigned r={depth} (n={sizes[depth]})" for depth in depths]
    subset = summary["requested_pair_count"] != 400
    lines = [
        (
            "Native r=0 baseline measurements on every requested pair."
            if baseline
            else "Minimum-depth assigned measurements (not a fixed-depth or cumulative BREC score)."
        ),
        "",
    ]
    protocol = summary["protocol_settings"]
    settings = protocol["configuration_values"]

    def setting(name):
        return (
            "/".join("unspecified" if value is None else str(value) for value in settings[name])
            or "none"
        )

    if not protocol["canonical_schedule"]:
        lines.extend(
            [
                "**Noncanonical training/RPC configuration.** These diagnostic or smoke "
                "measurements are not standard-schedule BREC results.",
                "",
            ]
        )
    lines.extend(
        [
            f"Settings: width {setting('hidden_dim')}; {setting('layers')} layers; "
            f"model/state {setting('dtype')}, loss {setting('loss_dtype')}; "
            f"activation {setting('activation_name')} "
            f"(frequency {setting('activation_frequency')}); "
            f"{setting('normalization')}; {setting('adapter')} adapter; "
            f"{setting('execution')} execution.",
            "",
            f"Schedule: {setting('relabelings')} relabelings per main/reliability side; "
            f"output dimension {setting('output_dim')}; at most {setting('epochs')} epochs; "
            f"batch {setting('batch_graphs')} graphs; learning rate {setting('learning_rate')}; "
            f"weight decay {setting('weight_decay')}; "
            f"early-stop loss {setting('early_stop_loss')}. "
            f"Declared seeds: {', '.join(map(str, protocol['declared_seeds']))}.",
            "",
        ]
    )
    if not protocol["canonical_seed_set"]:
        lines.extend(
            [
                "The declared seed set differs from the standard ten seeds; "
                "statistics cover only the declared seeds.",
                "",
            ]
        )
    total_label = "r=0 baseline /400" if baseline else "Assigned-depth total /400"
    lines.extend(
        [
            "| Model | " + " | ".join([*columns, total_label]) + " |",
            "| --- | " + " | ".join("---:" for _ in range(len(columns) + 1)) + " |",
        ]
    )
    for model in models:
        cells = [
            aggregate([row for row in summary["by_depth"] if row["depth"] == depth], model)
            for depth in depths
        ]
        total = aggregate(summary["by_model_seed"], model)
        if subset and total != "—":
            total = f"subset only: {total}"
        lines.append(f"| {labels.get(model, model)} | " + " | ".join([*cells, total]) + " |")
    lines.extend(
        [
            "",
            "Completed cohorts show mean raw passes ± sample SD across all declared seeds; "
            "a single seed has no SD. Pending passes and completion counts sum across seeds. "
            "An em dash denotes no planned cells.",
            "",
            f"Requested pairs: {summary['requested_pair_count']}; "
            f"assigned: {summary['assigned_pair_count']}; "
            f"excluded: {len(summary['excluded_pairs'])}. "
            + (
                "The minimum-depth ledger does not exclude any requested baseline pair "
                "or supply learned outcomes."
                if baseline
                else "Excluded pairs receive no measured credit and are not measured failures."
            ),
        ]
    )
    if subset:
        lines.extend(["", "This subset does not establish a /400 score."])

    # Match report_brec_categories.PAPER_CATEGORIES: the release's final two
    # Regular segments are stored after CFI, but remain Regular in the paper.
    def paper_family(row):
        category = row["category"]
        return "Regular" if category in ("4-Vertex_Condition", "Distance_Regular") else category

    lines.extend(
        [
            "",
            (
                "By BREC paper section, all at r=0:"
                if baseline
                else "By BREC paper section, at each pair's assigned depth:"
            ),
            "",
            "| Section | " + " | ".join(labels.get(model, model) for model in models) + " |",
            "| --- | " + " | ".join("---:" for _ in models) + " |",
        ]
    )
    for family in ("Basic", "Regular", "Extension", "CFI"):
        rows = [row for row in summary["by_family"] if paper_family(row) == family]
        cells = [aggregate(rows, model) for model in models]
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    lines.extend(["", "Per-seed and finer-family observations are retained in the JSON report."])
    return "\n".join(lines) + "\n"
