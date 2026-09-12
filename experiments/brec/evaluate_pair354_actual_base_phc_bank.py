#!/usr/bin/env python3
"""Evaluate the sampled actual-base PHC bank on one audited pair-354 side.

Each invocation evaluates exactly one side in a fresh process.  The output is
a durable candidate-by-point-orbit residue matrix and a JSON receipt binding
the bank, full-automorphism input, native build, resource plan, and totals.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MODULUS,
    CompiledNativeBank,
    NativeBankLimits,
    evaluate_native_bank,
    preflight_native_bank,
)
from experiments.brec.audit_pair354_actual_base_phc_bank import (
    DEFAULT_OUTPUT as DEFAULT_BANK_ARTIFACT,
)
from experiments.brec.audit_pair354_actual_base_phc_bank import SCHEMA as BANK_SCHEMA
from experiments.brec.audit_pair354_actual_base_phc_bank import build_bank
from experiments.brec.evaluate_pair354_q4_full_aut import (
    DEFAULT_BURNSIDE_TOP,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_actual_base_phc_bank_eval")
SCHEMA = "ilg-tower-brec-pair354-actual-base-phc-side-v1"
CONTRIBUTION_SCHEMA = "ilg-tower-brec-pair354-actual-base-phc-contributions-v1"
COMPARISON_SCHEMA = "ilg-tower-brec-pair354-actual-base-phc-comparison-v1"
SIDE_RSS_CAP_BYTES = 896 * 1024**2
WHOLE_JOB_RSS_BOUNDARY_BYTES = 1024**3
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/benchmarks/benchmark_line_hom_bank_native.py",
    "experiments/benchmarks/line_hom_bank_native.cpp",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_actual_base_phc_bank.py",
    "experiments/brec/evaluate_pair354_actual_base_phc_bank.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_bank.py",
    "src/ilg_tower/line_pair_round.py",
)


class ActualBaseEvaluationError(RuntimeError):
    """An audited input, result, or durable-artifact invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActualBaseEvaluationError(message)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".npz", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _array_sha256(array: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _load_and_validate_bank(path: Path) -> tuple[Any, dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    _require(document.get("schema") == BANK_SCHEMA, "bank artifact schema changed")
    _require(document.get("content_sha256") == content_sha256(document), "bank content changed")
    bank, _records = build_bank()
    _require(
        document.get("bank", {}).get("bank_sha256") == bank.bank_sha256,
        "bank artifact disagrees with regenerated source",
    )
    return bank, document


def evaluate_side(
    side: str,
    *,
    bank_artifact: Path,
    burnside_top: Path,
    output_dir: Path,
    batch_size: int,
    workers: int,
) -> dict[str, Any]:
    bank, bank_document = _load_and_validate_bank(bank_artifact)
    burnside = validate_burnside_input(
        burnside_top,
        validate_npz_payloads=False,
        npz_payload_side=side,
    )
    validate_pinned_production_input(burnside)
    orbit_input = burnside.side(side)
    root, point_orbits = _load_orbit_problem(orbit_input)
    limits = NativeBankLimits(max_rss_bytes=SIDE_RSS_CAP_BYTES)
    with CompiledNativeBank() as compiled:
        plan = preflight_native_bank(
            root,
            point_orbits,
            bank,
            batch_size=batch_size,
            workers=workers,
            limits=limits,
        )
        _require(plan.admitted, "; ".join(plan.rejection_reasons))
        result = evaluate_native_bank(
            root,
            point_orbits,
            bank,
            compiled=compiled,
            batch_size=batch_size,
            workers=workers,
            limits=limits,
        )
        build_receipt = compiled.build_receipt.to_dict()

    contributions = np.asarray(result.contributions, dtype="<u4", order="C")
    values = np.asarray(result.values, dtype="<u4", order="C")
    representatives = np.asarray(point_orbits.representatives, dtype="<u8", order="C")
    sizes = np.asarray(point_orbits.sizes, dtype="<u8", order="C")
    _require(contributions.shape == (30, 1061), "unexpected contribution shape")
    recomputed = np.zeros(30, dtype=np.uint64)
    for orbit_index, orbit_size in enumerate(sizes):
        recomputed += (
            contributions[:, orbit_index].astype(np.uint64) * (int(orbit_size) % MODULUS)
        ) % MODULUS
        recomputed %= MODULUS
    _require(np.array_equal(recomputed.astype("<u4"), values), "weighted totals changed")

    contribution_path = output_dir / f"{side}_contributions.npz"
    identifiers = np.asarray(
        [candidate.identifier for candidate in bank.candidates], dtype="<U32"
    )
    _atomic_npz(
        contribution_path,
        contributions=contributions,
        values=values,
        orbit_representatives=representatives,
        orbit_sizes=sizes,
        candidate_identifiers=identifiers,
        modulus=np.asarray([MODULUS], dtype="<u4"),
    )
    descriptor = {
        "schema": CONTRIBUTION_SCHEMA,
        "path": str(contribution_path.resolve()),
        "bytes": contribution_path.stat().st_size,
        "file_sha256": file_sha256(contribution_path),
        "contributions": {
            "dtype": "<u4",
            "shape": list(contributions.shape),
            "array_sha256": _array_sha256(contributions),
            "semantic_sha256": result.contribution_sha256,
        },
        "values": {
            "dtype": "<u4",
            "shape": list(values.shape),
            "array_sha256": _array_sha256(values),
        },
    }
    descriptor["content_sha256"] = canonical_sha256(descriptor)
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "pair_index": 354,
        "depth": 4,
        "side": side,
        "modulus": MODULUS,
        "bank_binding": {
            "path": str(bank_artifact.resolve()),
            "file_sha256": file_sha256(bank_artifact),
            "content_sha256": bank_document["content_sha256"],
            "bank_sha256": bank.bank_sha256,
        },
        "burnside_binding": {
            "path": str(burnside_top.resolve()),
            "file_sha256": burnside.file_sha256,
            "content_sha256": burnside.document["content_sha256"],
            "orbit_npz_file_sha256": orbit_input.descriptor["file_sha256"],
            "point_orbits": point_orbits.orbit_count,
        },
        "settings": {
            "batch_size": batch_size,
            "workers": workers,
            "fresh_process_per_side": True,
            "profiles_exhaustive": False,
            "side_rss_cap_bytes": SIDE_RSS_CAP_BYTES,
        },
        "values": [int(value) for value in values],
        "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
        "contribution_artifact": descriptor,
        "result": {
            "contribution_sha256": result.contribution_sha256,
            "elapsed_seconds": result.elapsed_seconds,
            "peak_rss_bytes": result.peak_rss_bytes,
            "preflight": result.plan.to_dict(),
        },
        "native_build_receipt": build_receipt,
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": runtime_metadata(),
    }
    record["content_sha256"] = content_sha256(record)
    receipt_path = output_dir / f"{side}.json"
    atomic_write_json(receipt_path, record)
    return record


def compare_sides(output_dir: Path) -> dict[str, Any]:
    """Reload both durable matrices and prove literal coordinatewise equality."""

    documents: dict[str, dict[str, Any]] = {}
    archives: dict[str, dict[str, np.ndarray]] = {}
    required_arrays = {
        "contributions",
        "values",
        "orbit_representatives",
        "orbit_sizes",
        "candidate_identifiers",
        "modulus",
    }
    for side in ("left", "right"):
        receipt_path = output_dir / f"{side}.json"
        document = json.loads(receipt_path.read_text(encoding="utf-8"))
        _require(document.get("schema") == SCHEMA, f"{side} receipt schema changed")
        _require(
            document.get("content_sha256") == content_sha256(document),
            f"{side} receipt changed",
        )
        descriptor = document["contribution_artifact"]
        npz_path = Path(descriptor["path"])
        _require(
            npz_path.is_file()
            and npz_path.stat().st_size == descriptor["bytes"]
            and file_sha256(npz_path) == descriptor["file_sha256"],
            f"{side} contribution NPZ changed",
        )
        with np.load(npz_path, allow_pickle=False) as archive:
            _require(set(archive.files) == required_arrays, f"{side} NPZ fields changed")
            arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
        _require(
            arrays["contributions"].dtype.str == "<u4"
            and arrays["contributions"].shape == (30, 1061)
            and _array_sha256(arrays["contributions"])
            == descriptor["contributions"]["array_sha256"],
            f"{side} contribution array changed",
        )
        _require(
            arrays["values"].dtype.str == "<u4"
            and arrays["values"].shape == (30,)
            and _array_sha256(arrays["values"]) == descriptor["values"]["array_sha256"],
            f"{side} totals array changed",
        )
        _require(
            [int(value) for value in arrays["values"]] == document["values"],
            f"{side} JSON and NPZ totals disagree",
        )
        documents[side] = document
        archives[side] = arrays

    fields = tuple(sorted(required_arrays))
    field_equalities = {
        field: bool(np.array_equal(archives["left"][field], archives["right"][field]))
        for field in fields
    }
    _require(all(field_equalities.values()), "left and right durable coordinates differ")
    _require(
        documents["left"]["bank_binding"] == documents["right"]["bank_binding"],
        "side receipts use different banks",
    )
    parent_peak = _peak_rss_bytes()
    maximum_side_peak = max(
        int(documents[side]["result"]["peak_rss_bytes"]) for side in ("left", "right")
    )
    conservative_envelope = parent_peak + maximum_side_peak
    _require(
        maximum_side_peak < SIDE_RSS_CAP_BYTES,
        "an observed side peak did not finish below its strict cap",
    )
    _require(
        conservative_envelope < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "conservative parent-plus-max-side envelope reached one GiB",
    )
    record: dict[str, Any] = {
        "schema": COMPARISON_SCHEMA,
        "status": "ok",
        "pair_index": 354,
        "depth": 4,
        "modulus": MODULUS,
        "candidate_count": 30,
        "point_orbits": 1061,
        "coordinatewise_equal": True,
        "field_equalities": field_equalities,
        "values": documents["left"]["values"],
        "contribution_array_sha256": _array_sha256(archives["left"]["contributions"]),
        "semantic_contribution_sha256": documents["left"]["result"]["contribution_sha256"],
        "side_receipts": {
            side: {
                "path": str((output_dir / f"{side}.json").resolve()),
                "file_sha256": file_sha256(output_dir / f"{side}.json"),
                "content_sha256": documents[side]["content_sha256"],
                "contribution_npz_file_sha256": documents[side]["contribution_artifact"][
                    "file_sha256"
                ],
            }
            for side in ("left", "right")
        },
        "resource_envelope": {
            "fresh_process_per_side": True,
            "side_rss_cap_bytes": SIDE_RSS_CAP_BYTES,
            "observed_side_peak_rss_bytes": {
                side: int(documents[side]["result"]["peak_rss_bytes"])
                for side in ("left", "right")
            },
            "comparison_parent_peak_rss_bytes": parent_peak,
            "maximum_side_peak_rss_bytes": maximum_side_peak,
            "conservative_parent_plus_max_side_peak_bytes": conservative_envelope,
            "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "strictly_below_boundary": True,
        },
        "claim_boundary": (
            "Literal equality is proved only for this sampled thirty-candidate bank; "
            "it is neither an exhaustive center-star result nor a 3-WL nonseparability proof."
        ),
        "runtime": runtime_metadata(),
    }
    record["content_sha256"] = content_sha256(record)
    atomic_write_json(output_dir / "comparison.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--side", choices=("left", "right"))
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--bank-artifact", type=Path, default=DEFAULT_BANK_ARTIFACT)
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.compare:
        result = compare_sides(args.output_dir)
        print(args.output_dir / "comparison.json")
        print(result["coordinatewise_equal"])
        print(result["contribution_array_sha256"])
        return
    result = evaluate_side(
        args.side,
        bank_artifact=args.bank_artifact,
        burnside_top=args.burnside_top,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(args.output_dir / f"{args.side}.json")
    print(result["values"])
    print(result["result"]["contribution_sha256"])


if __name__ == "__main__":
    main()
