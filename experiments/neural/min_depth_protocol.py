"""Fixed exact-depth assignments for BREC, independent of neural outcomes."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    category_for_index,
    subcategory_for_index,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEDULE = ROOT / "publication/evidence/brec_min_depth_schedule_v1.json"
SCHEDULE_SCHEMA = "ilg-tower-brec-minimum-depth-schedule-v1"
ROUND_SEMANTICS = {
    "exact_first_round",
    "exact_separating_round_upper_bound",
    "not_certified_for_finite_layers",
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
    _require(schedule.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "schedule dataset mismatch")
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
    return schedule


def load_minimum_schedule(path=DEFAULT_SCHEDULE):
    """Load and validate the dataset-bound 400-pair schedule."""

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
