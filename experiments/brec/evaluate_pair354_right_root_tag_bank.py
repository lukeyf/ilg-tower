#!/usr/bin/env python3
"""Artifact-only exact evaluator for pair-354 right-root tags.

Default mode is preflight.  ``--evaluate`` is explicit and evaluates the two
audited endpoint carriers sequentially.  It combines each newly computed
tag-by-orbit matrix with the frozen 32-by-1,061 PHC rooted-contribution
receipt.  A mismatch is converted to an explicit simple width-two graph and
tree decomposition; equal residues remain inconclusive.

The runner never opens the BREC object array and never rebuilds a line tower.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import signal
import sys
import tempfile
import time
import traceback
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.audit_pair354_right_root_tag_bank import (
    DEFAULT_OUTPUT as DEFAULT_TAG_BANK,
)
from experiments.brec.audit_pair354_right_root_tag_bank import SCHEMA as TAG_AUDIT_SCHEMA
from experiments.brec.audit_pair354_right_root_tag_bank import audit as audit_tag_bank
from experiments.brec.evaluate_pair354_q4_full_aut import (
    BurnsideInput,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)
from experiments.brec.evaluate_pair354_rooted_gluing_closure import (
    DEFAULT_BANK_RESULT,
    ClosureInput,
    _load_existing_bank_result,
    _open_contributions,
)
from ilg_tower.right_root_tags import (
    CANONICAL_BASE_CANDIDATES,
    CANONICAL_POINT_ORBITS,
    CANONICAL_ROOT_VERTICES,
    CANONICAL_TARGET_VERTICES,
    RightRootTagLimits,
    RightRootTagPreflight,
    build_right_root_tag_bank,
    combine_tagged_contributions,
    evaluate_right_root_tag_orbits,
    preflight_right_root_tags,
)
from ilg_tower.rooted_gluing import one_point_union_certificate

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
MODULUS = 524_287
SIDE_ORDER = ("left", "right")
SCHEMA = "ilg-tower-brec-pair354-right-root-tag-evaluation-v1"
TAG_RECEIPT_SCHEMA = "ilg-tower-brec-pair354-right-root-tag-values-v1"
RESIDUE_RECEIPT_SCHEMA = "ilg-tower-brec-pair354-right-root-tag-residues-v1"
SIDE_WORKER_SCHEMA = "ilg-tower-brec-pair354-right-root-tag-side-worker-v1"
SIDE_RUNTIME_SCHEMA = "ilg-tower-brec-pair354-right-root-tag-side-runtime-v1"
SIDE_REQUEST_SCHEMA = "ilg-tower-brec-pair354-right-root-tag-side-request-v1"
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_right_root_tag_bank_eval")
ABSOLUTE_ACTIVE_NUMERIC_BYTES = 256 * 1024**2
ABSOLUTE_RECEIPT_BYTES = 8 * 1024**2
ABSOLUTE_RSS_CAP_BYTES = 896 * 1024**2
WHOLE_JOB_RSS_BOUNDARY_BYTES = 1024**3
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "experiments/brec/audit_pair354_right_root_tag_bank.py",
    "experiments/brec/common.py",
    "experiments/brec/evaluate_pair354_phc_witness_bank.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "experiments/brec/evaluate_pair354_right_root_tag_bank.py",
    "experiments/brec/evaluate_pair354_rooted_gluing_closure.py",
    "src/ilg_tower/burnside.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_hom_bank.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/right_root_tags.py",
    "src/ilg_tower/rooted_gluing.py",
)


class Pair354RightRootTagEvaluationError(RuntimeError):
    """A production input, receipt, resource, or terminal invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354RightRootTagEvaluationError(message)


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def _array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<u8").tobytes(order="C")).hexdigest()


def _request_sha256(request: dict[str, Any]) -> str:
    return canonical_sha256(
        {key: value for key, value in request.items() if key != "request_sha256"}
    )


@dataclass(frozen=True, slots=True)
class ProductionInput:
    closure: ClosureInput
    burnside: BurnsideInput
    tag_artifact_path: Path
    tag_artifact_file_sha256: str
    tag_artifact_content_sha256: str
    tag_bank_sha256: str
    phc_result_document: dict[str, Any]
    carrier_overlap: dict[str, Any]

    def binding(self) -> dict[str, Any]:
        left = self.closure.side("left")
        right = self.closure.side("right")
        record: dict[str, Any] = {
            "phc": self.closure.binding(),
            "burnside": self.burnside.binding(),
            "orbit_npzs": {side: self.burnside.side(side).binding() for side in SIDE_ORDER},
            "tag_bank": {
                "path": str(self.tag_artifact_path.resolve()),
                "file_sha256": self.tag_artifact_file_sha256,
                "content_sha256": self.tag_artifact_content_sha256,
                "bank_sha256": self.tag_bank_sha256,
            },
            "required_miss": {
                "phc_separated": False,
                "left_right_contribution_file_sha256": left.contribution_file_sha256,
                "byte_identical_phc_root_matrices": (
                    left.contribution_file_sha256 == right.contribution_file_sha256
                ),
                "byte_identical_orbit_weights": np.array_equal(
                    left.orbit_weights, right.orbit_weights
                ),
            },
            "carrier_overlap": self.carrier_overlap,
        }
        record["input_sha256"] = canonical_sha256(record)
        return record


def _load_tag_artifact(path: Path) -> tuple[dict[str, Any], str]:
    resolved = path.resolve()
    _require(resolved.is_file(), "right-root tag-bank artifact is missing")
    persisted = json.loads(resolved.read_text(encoding="utf-8"))
    live = audit_tag_bank()
    _require(
        persisted.get("schema") == TAG_AUDIT_SCHEMA
        and persisted.get("source_only") is True
        and persisted.get("content_sha256") == content_sha256(persisted)
        and persisted == live,
        "right-root tag-bank artifact disagrees with its live source audit",
    )
    return persisted, file_sha256(resolved)


def _carrier_overlap(burnside: BurnsideInput) -> dict[str, Any]:
    left_root, left_orbits = _load_orbit_problem(burnside.side("left"))
    right_root, right_orbits = _load_orbit_problem(burnside.side("right"))
    left_edges = left_root.endpoints
    right_edges = right_root.endpoints
    left_only_vertices: set[int] = set()
    right_only_vertices: set[int] = set()
    left_index = right_index = shared = 0
    while left_index < len(left_edges) and right_index < len(right_edges):
        left_edge = tuple(map(int, left_edges[left_index]))
        right_edge = tuple(map(int, right_edges[right_index]))
        if left_edge == right_edge:
            shared += 1
            left_index += 1
            right_index += 1
        elif left_edge < right_edge:
            left_only_vertices.update(left_edge)
            left_index += 1
        else:
            right_only_vertices.update(right_edge)
            right_index += 1
    for edge in left_edges[left_index:]:
        left_only_vertices.update(map(int, edge))
    for edge in right_edges[right_index:]:
        right_only_vertices.update(map(int, edge))
    left_only = len(left_edges) - shared
    right_only = len(right_edges) - shared
    record: dict[str, Any] = {
        "left_edges": len(left_edges),
        "right_edges": len(right_edges),
        "shared_edges": shared,
        "shared_fraction": shared / len(left_edges),
        "left_only_edges": left_only,
        "right_only_edges": right_only,
        "vertices_incident_to_left_only_edges": len(left_only_vertices),
        "vertices_incident_to_right_only_edges": len(right_only_vertices),
        "vertices_incident_to_any_side_only_edge": len(left_only_vertices | right_only_vertices),
        "degree_vectors_pointwise_equal": np.array_equal(left_root.degrees, right_root.degrees),
        "orbit_representatives_equal": np.array_equal(
            left_orbits.representatives, right_orbits.representatives
        ),
        "orbit_sizes_equal": np.array_equal(left_orbits.sizes, right_orbits.sizes),
        "representative_endpoint_rows_equal": np.array_equal(
            left_edges[left_orbits.representatives],
            right_edges[right_orbits.representatives],
        ),
        "orbit_label_mismatches": int(np.count_nonzero(left_orbits.labels != right_orbits.labels)),
        "optimization_note": (
            "future paired execution may share the common carrier and propagate only "
            "the sparse side difference; this frozen runner evaluates sides sequentially"
        ),
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _load_production_input(bank_result: Path, tag_artifact: Path) -> ProductionInput:
    closure = _load_existing_bank_result(bank_result)
    document = json.loads(bank_result.resolve().read_text(encoding="utf-8"))
    _require(
        document.get("comparison", {}).get("separated") is False
        and document.get("comparison", {}).get("mismatches") == [],
        "right-root tags require the completed no-positive PHC bank result",
    )
    left_request = document["requests"]["left"]
    right_request = document["requests"]["right"]
    burnside = validate_burnside_input(
        Path(left_request["burnside_top_path"]),
        left_npz=Path(left_request["left_npz_path"]),
        right_npz=Path(right_request["right_npz_path"]),
        validate_npz_payloads=True,
    )
    validate_pinned_production_input(burnside)
    left = closure.side("left")
    right = closure.side("right")
    _require(
        closure.modulus == MODULUS
        and len(closure.candidate_identifiers) == CANONICAL_BASE_CANDIDATES
        and left.contribution_shape
        == right.contribution_shape
        == (CANONICAL_BASE_CANDIDATES, CANONICAL_POINT_ORBITS),
        "frozen PHC root matrices have noncanonical dimensions",
    )
    _require(
        left.contribution_file_sha256 == right.contribution_file_sha256
        and left.contribution_bytes == right.contribution_bytes
        and np.array_equal(left.orbit_weights, right.orbit_weights),
        "production bank requires byte-identical PHC root matrices and orbit weights",
    )
    artifact, artifact_sha256 = _load_tag_artifact(tag_artifact)
    carrier_overlap = _carrier_overlap(burnside)
    _require(
        carrier_overlap["shared_edges"] == 396_526
        and carrier_overlap["left_only_edges"] == carrier_overlap["right_only_edges"] == 3_584
        and carrier_overlap["vertices_incident_to_any_side_only_edge"] == 1_760
        and carrier_overlap["degree_vectors_pointwise_equal"] is True
        and carrier_overlap["orbit_representatives_equal"] is True
        and carrier_overlap["orbit_sizes_equal"] is True
        and carrier_overlap["representative_endpoint_rows_equal"] is True,
        "pair-354 carrier-overlap certificate changed",
    )
    return ProductionInput(
        closure=closure,
        burnside=burnside,
        tag_artifact_path=tag_artifact.resolve(),
        tag_artifact_file_sha256=artifact_sha256,
        tag_artifact_content_sha256=str(artifact["content_sha256"]),
        tag_bank_sha256=str(artifact["bank"]["bank_sha256"]),
        phc_result_document=document,
        carrier_overlap=carrier_overlap,
    )


def _limits(settings: dict[str, Any]) -> RightRootTagLimits:
    return RightRootTagLimits(
        max_tags=int(settings["max_tags"]),
        max_combined_candidates=int(settings["max_combined_candidates"]),
        max_q_scalar_matvecs=int(settings["max_q_scalar_matvecs"]),
        max_q_block_matvecs=int(settings["max_q_block_matvecs"]),
        max_endpoint_column_updates=int(settings["max_endpoint_column_updates"]),
        max_cycle_dot_multiplications=int(settings["max_cycle_dot_multiplications"]),
        max_active_numeric_bytes=int(settings["max_active_numeric_bytes"]),
        max_receipt_bytes=int(settings["max_receipt_bytes"]),
    )


def _preflight(problem: ProductionInput, settings: dict[str, Any]) -> RightRootTagPreflight:
    plans: list[RightRootTagPreflight] = []
    for side in SIDE_ORDER:
        orbit = problem.burnside.side(side)
        _require(
            int(orbit.metadata["l3_order"]) == CANONICAL_ROOT_VERTICES
            and int(orbit.metadata["target_order"]) == CANONICAL_TARGET_VERTICES
            and int(orbit.metadata["orbit_count"]) == CANONICAL_POINT_ORBITS,
            f"{side} endpoint carrier dimensions changed",
        )
        plans.append(
            preflight_right_root_tags(
                int(orbit.metadata["l3_order"]),
                int(orbit.metadata["target_order"]),
                int(orbit.metadata["orbit_count"]),
                base_candidates=len(problem.closure.candidate_identifiers),
                invariant_batch_size=int(settings["invariant_batch_size"]),
                cycle_batch_size=int(settings["cycle_batch_size"]),
                limits=_limits(settings),
            )
        )
    _require(plans[0].to_dict() == plans[1].to_dict(), "side preflights disagree")
    _require(plans[0].admitted, "; ".join(plans[0].rejection_reasons))
    return plans[0]


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    temporary.replace(path)


def _promote_array(values: np.ndarray, directory: Path) -> dict[str, Any]:
    normalized = np.asarray(values, dtype="<u8", order="C")
    payload = normalized.tobytes(order="C")
    digest = hashlib.sha256(payload).hexdigest()
    destination = directory / f"{digest}.u64"
    if destination.is_file():
        _require(file_sha256(destination) == digest, "existing receipt changed")
    else:
        temporary = directory / f".{digest}.{uuid.uuid4().hex}.tmp"
        _atomic_write_bytes(temporary, payload)
        directory.mkdir(parents=True, exist_ok=True)
        temporary.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": len(payload),
    }


def _promote_file(source: Path, directory: Path) -> dict[str, Any]:
    _require(source.is_file(), "worker output is missing")
    digest = file_sha256(source)
    destination = directory / f"{digest}{source.suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        _require(file_sha256(destination) == digest, "existing promoted receipt changed")
    else:
        temporary = directory / f".{digest}.{uuid.uuid4().hex}.tmp"
        with source.open("rb") as source_handle, temporary.open("wb") as target_handle:
            while chunk := source_handle.read(1024**2):
                target_handle.write(chunk)
        _require(file_sha256(temporary) == digest, "promoted receipt copy changed")
        temporary.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": destination.stat().st_size,
    }


def _evaluate_side(
    problem: ProductionInput,
    side: str,
    plan: RightRootTagPreflight,
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    root, point_orbits = _load_orbit_problem(problem.burnside.side(side))
    _require(
        root.order == plan.root_vertices
        and root.edge_count == plan.target_vertices
        and point_orbits.orbit_count == plan.point_orbits,
        f"{side} loaded carrier disagrees with preflight",
    )
    tag_values = evaluate_right_root_tag_orbits(
        root.endpoints,
        point_orbits.labels,
        point_orbits.representatives,
        modulus=MODULUS,
        invariant_batch_size=plan.invariant_batch_size,
        cycle_batch_size=plan.cycle_batch_size,
    )
    base = _open_contributions(problem.closure, problem.closure.side(side))
    residues = combine_tagged_contributions(
        base,
        tag_values,
        point_orbits.sizes,
        MODULUS,
    )
    del base
    observed_peak = _peak_rss_bytes()
    _require(
        observed_peak < int(settings["max_rss_bytes"]),
        f"{side} observed RSS {observed_peak:,} reaches cap {settings['max_rss_bytes']:,}",
    )
    return (
        tag_values,
        residues,
        {
            "side": side,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": observed_peak,
            "tag_values_sha256": _array_sha256(tag_values),
            "residues_sha256": _array_sha256(residues),
        },
    )


def _runtime_context() -> dict[str, Any]:
    return {
        "schema": "ilg-tower-nondecisional-runtime-context-v1",
        "decision_semantics": "environment metadata only; never a mathematical decision",
        "metadata": runtime_metadata(),
        "psutil_version": psutil.__version__,
    }


def _valid_runtime_context(value: object, *, expected_pid: int | None = None) -> bool:
    try:
        metadata = value["metadata"]
        return (
            isinstance(value, dict)
            and set(value) == {"schema", "decision_semantics", "metadata", "psutil_version"}
            and value["schema"] == "ilg-tower-nondecisional-runtime-context-v1"
            and value["decision_semantics"]
            == "environment metadata only; never a mathematical decision"
            and value["psutil_version"] == psutil.__version__
            and isinstance(metadata, dict)
            and set(metadata)
            == {"python", "implementation", "platform", "machine", "hostname", "pid"}
            and isinstance(metadata["python"], str)
            and isinstance(metadata["implementation"], str)
            and isinstance(metadata["platform"], str)
            and isinstance(metadata["machine"], str)
            and isinstance(metadata["hostname"], str)
            and type(metadata["pid"]) is int
            and metadata["pid"] > 0
            and (expected_pid is None or metadata["pid"] == expected_pid)
        )
    except (KeyError, TypeError, Pair354RightRootTagEvaluationError):
        return False


def _side_request(
    problem: ProductionInput,
    side: str,
    settings: dict[str, Any],
    source: dict[str, Any],
    input_binding: dict[str, Any],
    config_sha256: str,
    plan: RightRootTagPreflight,
    *,
    bank_result: Path,
    tag_artifact: Path,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "schema": SIDE_REQUEST_SCHEMA,
        "run_nonce": uuid.uuid4().hex,
        "side": side,
        "bank_result_path": str(bank_result.resolve()),
        "tag_artifact_path": str(tag_artifact.resolve()),
        "settings": settings,
        "source": source,
        "source_sha256": source["sha256"],
        "input": input_binding,
        "input_sha256": input_binding["input_sha256"],
        "config_sha256": config_sha256,
        "plan": plan.to_dict(),
        "plan_sha256": canonical_sha256(plan.to_dict()),
        "tag_bank_sha256": problem.tag_bank_sha256,
        "orbit_npz_file_sha256": problem.burnside.side(side).descriptor["file_sha256"],
        "parent_launch_peak_rss_bytes": _peak_rss_bytes(),
    }
    request["request_sha256"] = _request_sha256(request)
    return request


def _validate_side_request(
    request: object,
    *,
    rehash_inputs: bool,
) -> tuple[ProductionInput | None, RightRootTagPreflight | None]:
    _require(isinstance(request, dict), "side request is not a record")
    expected = {
        "schema",
        "run_nonce",
        "side",
        "bank_result_path",
        "tag_artifact_path",
        "settings",
        "source",
        "source_sha256",
        "input",
        "input_sha256",
        "config_sha256",
        "plan",
        "plan_sha256",
        "tag_bank_sha256",
        "orbit_npz_file_sha256",
        "parent_launch_peak_rss_bytes",
        "request_sha256",
    }
    _require(set(request) == expected, "side request fields changed")
    _require(
        request["schema"] == SIDE_REQUEST_SCHEMA
        and request["side"] in SIDE_ORDER
        and isinstance(request["run_nonce"], str)
        and len(request["run_nonce"]) == 32
        and len(bytes.fromhex(request["run_nonce"])) == 16
        and request["request_sha256"] == _request_sha256(request),
        "side request identity is invalid",
    )
    settings = request["settings"]
    _require(
        isinstance(settings, dict)
        and settings.get("mode") == "evaluate"
        and type(settings.get("max_rss_bytes")) is int
        and 0 < settings["max_rss_bytes"] <= ABSOLUTE_RSS_CAP_BYTES
        and type(settings.get("max_child_seconds")) is int
        and settings["max_child_seconds"] >= 1,
        "side request settings are invalid",
    )
    _require(
        request["source_sha256"] == request["source"].get("sha256")
        and request["input_sha256"] == request["input"].get("input_sha256")
        and request["plan_sha256"] == canonical_sha256(request["plan"])
        and request["config_sha256"]
        == canonical_sha256({"settings": settings, "input": request["input"]}),
        "side request bindings are invalid",
    )
    parent_peak = request["parent_launch_peak_rss_bytes"]
    _require(
        type(parent_peak) is int
        and parent_peak >= 0
        and parent_peak + settings["max_rss_bytes"] < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "side request does not fit the strict parent-plus-child envelope",
    )
    if not rehash_inputs:
        return None, None
    live_source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(
        live_source == request["source"] and live_source["sha256"] == request["source_sha256"],
        "worker source manifest changed after parent admission",
    )
    problem = _load_production_input(
        Path(request["bank_result_path"]),
        Path(request["tag_artifact_path"]),
    )
    _require(
        problem.binding() == request["input"]
        and problem.binding()["input_sha256"] == request["input_sha256"]
        and problem.tag_bank_sha256 == request["tag_bank_sha256"]
        and problem.burnside.side(request["side"]).descriptor["file_sha256"]
        == request["orbit_npz_file_sha256"],
        "worker physical input binding changed after parent admission",
    )
    plan = _preflight(problem, settings)
    _require(
        plan.to_dict() == request["plan"]
        and canonical_sha256(plan.to_dict()) == request["plan_sha256"],
        "worker preflight changed after parent admission",
    )
    return problem, plan


def _side_worker(
    request: dict[str, Any],
    result_path: Path,
    tag_path: Path,
    residue_path: Path,
) -> None:
    started = time.perf_counter()
    problem, plan = _validate_side_request(request, rehash_inputs=True)
    _require(problem is not None and plan is not None, "worker did not rehash its inputs")
    tag_values, residues, kernel = _evaluate_side(
        problem,
        request["side"],
        plan,
        request["settings"],
    )
    tag_payload = np.asarray(tag_values, dtype="<u8", order="C").tobytes(order="C")
    residue_payload = np.asarray(residues, dtype="<u8", order="C").tobytes(order="C")
    _atomic_write_bytes(tag_path, tag_payload)
    _atomic_write_bytes(residue_path, residue_payload)
    peak = _peak_rss_bytes()
    cap = int(request["settings"]["max_rss_bytes"])
    _require(peak < cap, "worker reached its declared RSS cap")
    document: dict[str, Any] = {
        "schema": SIDE_WORKER_SCHEMA,
        "status": "ok",
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "request_sha256": request["request_sha256"],
        "source_sha256": request["source_sha256"],
        "input_sha256": request["input_sha256"],
        "config_sha256": request["config_sha256"],
        "plan_sha256": request["plan_sha256"],
        "tag_bank_sha256": request["tag_bank_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "tag_output": {
            "dtype": "<u8",
            "shape": [plan.tags, plan.point_orbits],
            "bytes": len(tag_payload),
            "file_sha256": hashlib.sha256(tag_payload).hexdigest(),
        },
        "residue_output": {
            "dtype": "<u8",
            "shape": [plan.tags, plan.base_candidates],
            "bytes": len(residue_payload),
            "file_sha256": hashlib.sha256(residue_payload).hexdigest(),
        },
        "kernel": kernel,
        "elapsed_seconds": time.perf_counter() - started,
        "resource": {
            "worker_pid": os.getpid(),
            "worker_process_group_id": os.getpgrp(),
            "worker_peak_rss_bytes": peak,
            "declared_rss_cap_bytes": cap,
            "worker_below_declared_cap": peak < cap,
        },
        "runtime": _runtime_context(),
    }
    document["content_sha256"] = content_sha256(document)
    atomic_write_json(result_path, document)


def _side_worker_entry(
    request: dict[str, Any],
    result_path: str,
    tag_path: str,
    residue_path: str,
    handshake: Any,
) -> None:
    try:
        os.setsid()
        handshake.send({"pid": os.getpid(), "process_group_id": os.getpgrp()})
        handshake.close()
        _side_worker(request, Path(result_path), Path(tag_path), Path(residue_path))
    except BaseException as error:
        with suppress(Exception):
            atomic_write_json(
                Path(result_path),
                {
                    "schema": SIDE_WORKER_SCHEMA,
                    "status": "error",
                    "side": request.get("side"),
                    "run_nonce": request.get("run_nonce"),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
        raise


def _process_group_members(process_group_id: int | None) -> list[psutil.Process]:
    if process_group_id is None:
        return []
    members: list[psutil.Process] = []
    for candidate in psutil.process_iter(("pid", "status")):
        with suppress(psutil.Error, OSError):
            if (
                os.getpgid(candidate.pid) == process_group_id
                and candidate.status() != psutil.STATUS_ZOMBIE
            ):
                members.append(candidate)
    return members


def _terminate_process_tree(process: Any, *, process_group_id: int | None = None) -> None:
    pid = getattr(process, "pid", None)
    descendants: list[psutil.Process] = []
    if type(pid) is int and pid > 0:
        with suppress(psutil.Error):
            descendants = psutil.Process(pid).children(recursive=True)
        if process_group_id is not None:
            with suppress(OSError):
                os.killpg(process_group_id, signal.SIGTERM)
    for descendant in descendants:
        with suppress(psutil.Error):
            descendant.terminate()
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    survivors = []
    for descendant in descendants:
        with suppress(psutil.Error):
            if descendant.is_running():
                survivors.append(descendant)
    group_members = _process_group_members(process_group_id)
    if process.is_alive() or survivors or group_members:
        if process_group_id is not None:
            with suppress(OSError):
                os.killpg(process_group_id, signal.SIGKILL)
        for descendant in [*survivors, *group_members]:
            with suppress(psutil.Error):
                descendant.kill()
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        with suppress(psutil.Error):
            psutil.wait_procs([*survivors, *group_members], timeout=5)
    _require(not process.is_alive(), "child remained live after terminate/kill/join")
    _require(
        not _process_group_members(process_group_id),
        "process-group member remained live after kill/join",
    )


def _tree_rss_bytes(pid: int) -> int:
    try:
        process = psutil.Process(pid)
        return int(process.memory_info().rss) + sum(
            int(child.memory_info().rss) for child in process.children(recursive=True)
        )
    except psutil.Error:
        return 0


def _watch_spawned_process(
    process: Any,
    *,
    process_group_id: int,
    parent_launch_peak_rss_bytes: int,
    child_rss_cap_bytes: int,
    timeout_seconds: float,
    started: float,
) -> dict[str, int | float]:
    parent_process = psutil.Process(os.getpid())
    maximum_parent_peak = max(parent_launch_peak_rss_bytes, _peak_rss_bytes())
    maximum_live_child_tree = 0
    maximum_live_combined = 0
    breached = False
    while process.is_alive() and time.monotonic() - started < timeout_seconds:
        parent_live = int(parent_process.memory_info().rss)
        maximum_parent_peak = max(maximum_parent_peak, _peak_rss_bytes(), parent_live)
        child_tree = _tree_rss_bytes(process.pid)
        maximum_live_child_tree = max(maximum_live_child_tree, child_tree)
        maximum_live_combined = max(maximum_live_combined, parent_live + child_tree)
        if (
            child_tree >= child_rss_cap_bytes
            or parent_live + child_tree >= WHOLE_JOB_RSS_BOUNDARY_BYTES
        ):
            breached = True
            break
        process.join(timeout=0.025)
    process.join(timeout=0)
    timed_out = process.is_alive() and time.monotonic() - started >= timeout_seconds
    if timed_out or breached:
        if process.is_alive() or _process_group_members(process_group_id):
            _terminate_process_tree(process, process_group_id=process_group_id)
        raise Pair354RightRootTagEvaluationError(
            "side worker timed out" if timed_out else "side worker exceeded its RSS envelope"
        )
    return {
        "maximum_parent_peak_rss_bytes": max(maximum_parent_peak, _peak_rss_bytes()),
        "maximum_live_child_tree_rss_bytes": maximum_live_child_tree,
        "maximum_live_combined_rss_bytes": maximum_live_combined,
        "elapsed_seconds": time.monotonic() - started,
    }


def _valid_worker_document(
    document: object,
    request: dict[str, Any],
    tag_path: Path,
    residue_path: Path,
    plan: RightRootTagPreflight,
) -> bool:
    try:
        if not isinstance(document, dict) or set(document) != {
            "schema",
            "status",
            "side",
            "run_nonce",
            "request_sha256",
            "source_sha256",
            "input_sha256",
            "config_sha256",
            "plan_sha256",
            "tag_bank_sha256",
            "orbit_npz_file_sha256",
            "tag_output",
            "residue_output",
            "kernel",
            "elapsed_seconds",
            "resource",
            "runtime",
            "content_sha256",
        }:
            return False
        tag_output = document["tag_output"]
        residue_output = document["residue_output"]
        kernel = document["kernel"]
        worker_resource = document["resource"]
        elapsed = document["elapsed_seconds"]
        kernel_elapsed = kernel["elapsed_seconds"]
        return (
            document["schema"] == SIDE_WORKER_SCHEMA
            and document["status"] == "ok"
            and document["side"] == request["side"]
            and document["run_nonce"] == request["run_nonce"]
            and document["request_sha256"] == request["request_sha256"]
            and document["source_sha256"] == request["source_sha256"]
            and document["input_sha256"] == request["input_sha256"]
            and document["config_sha256"] == request["config_sha256"]
            and document["plan_sha256"] == request["plan_sha256"]
            and document["tag_bank_sha256"] == request["tag_bank_sha256"]
            and document["orbit_npz_file_sha256"] == request["orbit_npz_file_sha256"]
            and document["content_sha256"] == content_sha256(document)
            and set(tag_output) == {"dtype", "shape", "bytes", "file_sha256"}
            and tag_output["dtype"] == "<u8"
            and tag_output["shape"] == [plan.tags, plan.point_orbits]
            and tag_output["bytes"] == plan.tag_receipt_bytes_per_side
            and tag_path.is_file()
            and tag_path.stat().st_size == tag_output["bytes"]
            and file_sha256(tag_path) == tag_output["file_sha256"]
            and set(residue_output) == {"dtype", "shape", "bytes", "file_sha256"}
            and residue_output["dtype"] == "<u8"
            and residue_output["shape"] == [plan.tags, plan.base_candidates]
            and residue_output["bytes"] == plan.residue_receipt_bytes // 2
            and residue_path.is_file()
            and residue_path.stat().st_size == residue_output["bytes"]
            and file_sha256(residue_path) == residue_output["file_sha256"]
            and set(kernel)
            == {
                "side",
                "elapsed_seconds",
                "peak_rss_bytes",
                "tag_values_sha256",
                "residues_sha256",
            }
            and kernel["side"] == request["side"]
            and type(kernel_elapsed) in {int, float}
            and np.isfinite(kernel_elapsed)
            and 0 <= kernel_elapsed <= elapsed
            and kernel["tag_values_sha256"] == tag_output["file_sha256"]
            and kernel["residues_sha256"] == residue_output["file_sha256"]
            and type(elapsed) in {int, float}
            and np.isfinite(elapsed)
            and elapsed >= 0
            and set(worker_resource)
            == {
                "worker_pid",
                "worker_process_group_id",
                "worker_peak_rss_bytes",
                "declared_rss_cap_bytes",
                "worker_below_declared_cap",
            }
            and type(worker_resource["worker_pid"]) is int
            and worker_resource["worker_pid"] > 0
            and worker_resource["worker_process_group_id"] == worker_resource["worker_pid"]
            and type(worker_resource["worker_peak_rss_bytes"]) is int
            and worker_resource["worker_peak_rss_bytes"] >= kernel["peak_rss_bytes"]
            and worker_resource["declared_rss_cap_bytes"] == request["settings"]["max_rss_bytes"]
            and worker_resource["worker_below_declared_cap"]
            is (
                worker_resource["worker_peak_rss_bytes"] < worker_resource["declared_rss_cap_bytes"]
            )
            and worker_resource["worker_below_declared_cap"] is True
            and _valid_runtime_context(
                document["runtime"], expected_pid=worker_resource["worker_pid"]
            )
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _valid_monitor_record(value: object, request: dict[str, Any]) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "monitor",
            "strict_sequential_side",
            "fresh_spawn_child",
            "worker_pid",
            "worker_process_group_id",
            "parent_launch_peak_rss_bytes",
            "maximum_parent_peak_rss_bytes",
            "maximum_live_child_tree_rss_bytes",
            "maximum_live_combined_rss_bytes",
            "worker_reported_peak_rss_bytes",
            "conservative_child_tree_peak_rss_bytes",
            "conservative_parent_plus_child_peak_rss_bytes",
            "declared_child_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
            "child_below_declared_cap",
            "parent_plus_child_below_one_gib",
            "timeout_seconds",
            "elapsed_seconds",
            "content_sha256",
        }:
            return False
        numeric_keys = set(value) - {
            "monitor",
            "strict_sequential_side",
            "fresh_spawn_child",
            "child_below_declared_cap",
            "parent_plus_child_below_one_gib",
            "elapsed_seconds",
            "content_sha256",
        }
        if any(type(value[key]) is not int or value[key] < 0 for key in numeric_keys):
            return False
        elapsed = value["elapsed_seconds"]
        conservative_child = max(
            value["maximum_live_child_tree_rss_bytes"],
            value["worker_reported_peak_rss_bytes"],
        )
        conservative_combined = value["maximum_parent_peak_rss_bytes"] + conservative_child
        return (
            value["content_sha256"] == content_sha256(value)
            and value["monitor"] == "parent recursive live process-tree RSS watchdog"
            and value["strict_sequential_side"] is True
            and value["fresh_spawn_child"] is True
            and value["worker_pid"] > 0
            and value["worker_process_group_id"] == value["worker_pid"]
            and value["parent_launch_peak_rss_bytes"] == request["parent_launch_peak_rss_bytes"]
            and value["maximum_parent_peak_rss_bytes"] >= value["parent_launch_peak_rss_bytes"]
            and value["maximum_live_combined_rss_bytes"]
            <= value["maximum_parent_peak_rss_bytes"] + value["maximum_live_child_tree_rss_bytes"]
            and value["conservative_child_tree_peak_rss_bytes"] == conservative_child
            and value["conservative_parent_plus_child_peak_rss_bytes"] == conservative_combined
            and value["declared_child_rss_cap_bytes"] == request["settings"]["max_rss_bytes"]
            and value["whole_job_rss_boundary_bytes"] == WHOLE_JOB_RSS_BOUNDARY_BYTES
            and value["child_below_declared_cap"]
            is (conservative_child < value["declared_child_rss_cap_bytes"])
            and value["parent_plus_child_below_one_gib"]
            is (conservative_combined < WHOLE_JOB_RSS_BOUNDARY_BYTES)
            and value["child_below_declared_cap"] is True
            and value["parent_plus_child_below_one_gib"] is True
            and value["timeout_seconds"] == request["settings"]["max_child_seconds"]
            and type(elapsed) in {int, float}
            and np.isfinite(elapsed)
            and elapsed >= 0
        )
    except (KeyError, TypeError, ValueError):
        return False


def _run_fresh_side(
    request: dict[str, Any],
    plan: RightRootTagPreflight,
    worker_directory: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    _validate_side_request(request, rehash_inputs=False)
    cap = int(request["settings"]["max_rss_bytes"])
    timeout_seconds = int(request["settings"]["max_child_seconds"])
    parent_launch = int(request["parent_launch_peak_rss_bytes"])
    _require(
        parent_launch + cap < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "fresh side does not fit the strict parent-plus-child envelope",
    )
    worker_directory.mkdir(parents=True, exist_ok=True)
    result_path = worker_directory / "side.json"
    tag_path = worker_directory / "tag.u64"
    residue_path = worker_directory / "residue.u64"
    context = mp.get_context("spawn")
    handshake_reader, handshake_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_side_worker_entry,
        args=(
            request,
            str(result_path),
            str(tag_path),
            str(residue_path),
            handshake_writer,
        ),
        name=f"pair354-right-root-tag-{request['side']}",
    )
    process.start()
    handshake_writer.close()
    started = time.monotonic()
    handshake_deadline = started + min(10.0, float(timeout_seconds))
    while (
        process.is_alive()
        and not handshake_reader.poll(0.025)
        and time.monotonic() < handshake_deadline
    ):
        pass
    handshake_record: object = None
    if handshake_reader.poll():
        with suppress(EOFError, OSError):
            handshake_record = handshake_reader.recv()
    handshake_reader.close()
    process_group_id = (
        handshake_record.get("process_group_id") if isinstance(handshake_record, dict) else None
    )
    if (
        not isinstance(handshake_record, dict)
        or set(handshake_record) != {"pid", "process_group_id"}
        or handshake_record["pid"] != process.pid
        or type(process_group_id) is not int
        or process_group_id != process.pid
    ):
        if process.is_alive():
            _terminate_process_tree(process)
        else:
            process.join(timeout=0)
        raise Pair354RightRootTagEvaluationError(
            "side worker did not establish its isolated process group"
        )
    observed = _watch_spawned_process(
        process,
        process_group_id=process_group_id,
        parent_launch_peak_rss_bytes=parent_launch,
        child_rss_cap_bytes=cap,
        timeout_seconds=float(timeout_seconds),
        started=started,
    )
    lingering = _process_group_members(process_group_id)
    if process.exitcode != 0 or not result_path.is_file() or lingering:
        if lingering:
            _terminate_process_tree(process, process_group_id=process_group_id)
        detail = ""
        with suppress(OSError, ValueError):
            detail = f": {json.loads(result_path.read_text(encoding='utf-8')).get('error', '')}"
        raise Pair354RightRootTagEvaluationError(
            f"side worker failed with status {process.exitcode}{detail}"
        )
    document = json.loads(result_path.read_text(encoding="utf-8"))
    _require(
        _valid_worker_document(document, request, tag_path, residue_path, plan),
        "fresh side worker document failed terminal validation",
    )
    maximum_parent_peak = int(observed["maximum_parent_peak_rss_bytes"])
    maximum_live_child_tree = int(observed["maximum_live_child_tree_rss_bytes"])
    maximum_live_combined = int(observed["maximum_live_combined_rss_bytes"])
    worker_peak = int(document["resource"]["worker_peak_rss_bytes"])
    conservative_child = max(maximum_live_child_tree, worker_peak)
    conservative_combined = maximum_parent_peak + conservative_child
    monitor: dict[str, Any] = {
        "monitor": "parent recursive live process-tree RSS watchdog",
        "strict_sequential_side": True,
        "fresh_spawn_child": True,
        "worker_pid": int(process.pid),
        "worker_process_group_id": process_group_id,
        "parent_launch_peak_rss_bytes": parent_launch,
        "maximum_parent_peak_rss_bytes": maximum_parent_peak,
        "maximum_live_child_tree_rss_bytes": maximum_live_child_tree,
        "maximum_live_combined_rss_bytes": maximum_live_combined,
        "worker_reported_peak_rss_bytes": worker_peak,
        "conservative_child_tree_peak_rss_bytes": conservative_child,
        "conservative_parent_plus_child_peak_rss_bytes": conservative_combined,
        "declared_child_rss_cap_bytes": cap,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "child_below_declared_cap": conservative_child < cap,
        "parent_plus_child_below_one_gib": (conservative_combined < WHOLE_JOB_RSS_BOUNDARY_BYTES),
        "timeout_seconds": timeout_seconds,
        "elapsed_seconds": float(observed["elapsed_seconds"]),
    }
    monitor["content_sha256"] = content_sha256(monitor)
    _require(_valid_monitor_record(monitor, request), "side monitor record is invalid")
    return document, monitor, tag_path, residue_path


def _tag_descriptor(
    side: str,
    receipt: dict[str, Any],
    problem: ProductionInput,
    plan: RightRootTagPreflight,
    source_sha256: str,
    config_sha256: str,
) -> dict[str, Any]:
    record = {
        "schema": TAG_RECEIPT_SCHEMA,
        "side": side,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "input_sha256": problem.binding()["input_sha256"],
        "tag_bank_sha256": problem.tag_bank_sha256,
        "orbit_npz_file_sha256": problem.burnside.side(side).descriptor["file_sha256"],
        "modulus": MODULUS,
        "representation": "tag-major rooted hom residues in full-Aut point-orbit order",
        "dtype": "<u8",
        "shape": [plan.tags, plan.point_orbits],
        "bytes": receipt["bytes"],
        "file_sha256": receipt["file_sha256"],
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _residue_descriptor(
    receipt: dict[str, Any],
    problem: ProductionInput,
    plan: RightRootTagPreflight,
    source_sha256: str,
    config_sha256: str,
) -> dict[str, Any]:
    record = {
        "schema": RESIDUE_RECEIPT_SCHEMA,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "input_sha256": problem.binding()["input_sha256"],
        "tag_bank_sha256": problem.tag_bank_sha256,
        "phc_bank_sha256": problem.closure.bank_sha256,
        "modulus": MODULUS,
        "order": "side-major, then tag priority, then PHC priority",
        "side_order": list(SIDE_ORDER),
        "dtype": "<u8",
        "shape": [2, plan.tags, plan.base_candidates],
        "bytes": receipt["bytes"],
        "file_sha256": receipt["file_sha256"],
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _open_receipt(
    receipt: object,
    descriptor: object,
    *,
    shape: tuple[int, ...],
    schema: str,
) -> np.memmap:
    _require(isinstance(receipt, dict) and isinstance(descriptor, dict), "receipt is missing")
    path = Path(receipt["path"])
    expected_bytes = 8 * int(np.prod(shape))
    _require(
        descriptor.get("schema") == schema
        and descriptor.get("dtype") == "<u8"
        and descriptor.get("shape") == list(shape)
        and receipt.get("file_sha256") == descriptor.get("file_sha256")
        and receipt.get("bytes") == descriptor.get("bytes") == expected_bytes
        and path.is_file()
        and path.name == f"{receipt['file_sha256']}.u64"
        and path.stat().st_size == expected_bytes
        and file_sha256(path) == receipt["file_sha256"],
        "physical receipt validation failed",
    )
    values = np.memmap(path, dtype="<u8", mode="r", shape=shape)
    _require(not values.size or int(values.max()) < MODULUS, "receipt is not reduced")
    return values


def _comparison(
    problem: ProductionInput,
    residues: np.ndarray,
    plan: RightRootTagPreflight,
) -> dict[str, Any]:
    flat_left = np.asarray(residues[0]).reshape(-1)
    flat_right = np.asarray(residues[1]).reshape(-1)
    differences = np.flatnonzero(flat_left != flat_right)
    witness = None
    if len(differences):
        priority = int(differences[0])
        tag_priority, phc_priority = divmod(priority, plan.base_candidates)
        tags = build_right_root_tag_bank()
        descriptor: dict[str, Any] = {
            "schema": "ilg-tower-right-root-tagged-witness-v1",
            "priority": priority,
            "tag_priority": tag_priority,
            "phc_priority": phc_priority,
            "candidate_identifiers": [
                problem.closure.rooted_graphs[phc_priority].identifier,
                tags[tag_priority].identifier,
            ],
            "construction": "identify only the PHC right root and tag root zero",
        }
        descriptor["descriptor_sha256"] = canonical_sha256(descriptor)
        certificate = one_point_union_certificate(
            (
                problem.closure.rooted_graphs[phc_priority],
                tags[tag_priority].graph,
            ),
            descriptor,
        )
        witness = {
            "priority": priority,
            "tag_priority": tag_priority,
            "phc_priority": phc_priority,
            "left_residue": int(flat_left[priority]),
            "right_residue": int(flat_right[priority]),
            "descriptor": descriptor,
            "explicit_one_point_union": certificate,
        }
    return {
        "modulus": MODULUS,
        "mismatch_count": int(len(differences)),
        "separated": bool(len(differences)),
        "first_positive_witness": witness,
        "claim": (
            "exact-positive-width-two-hom-witness"
            if len(differences)
            else "no-positive-witness-in-right-root-tag-bank-at-prime"
        ),
        "positive_semantics": (
            "one unequal modular residue proves unequal integer hom counts for the "
            "explicit simple width-two one-point-union graph"
        ),
        "equal_semantics": "equal residues are inconclusive",
        "hashes_decide_equality": False,
    }


def _exactness_record() -> dict[str, str]:
    return {
        "line_adjacency": "X=B^T B-2I on the audited L3 endpoint carrier",
        "trees": "shared exact rooted-tree messages modulo the declared prime",
        "cycles": "diag(X^3), diag(X^4), and diag(X^5) by shared batched recurrences",
        "attachment": "pointwise rooted product followed by exact orbit-size weighting",
        "positive": "an unequal residue is a rigorous integer hom-count witness",
        "equal": "equal residues are inconclusive",
        "hashes": "physical/provenance binding only; never equality decisions",
    }


def _resource_envelope(plan: RightRootTagPreflight, settings: dict[str, Any]) -> dict[str, Any]:
    launch_peak = _peak_rss_bytes()
    projected = launch_peak + plan.active_numeric_bytes
    _require(
        projected < int(settings["max_rss_bytes"]),
        f"projected RSS {projected:,} reaches cap {settings['max_rss_bytes']:,}",
    )
    return {
        "launch_peak_rss_bytes": launch_peak,
        "active_numeric_bytes": plan.active_numeric_bytes,
        "projected_peak_rss_bytes": projected,
        "max_rss_bytes": int(settings["max_rss_bytes"]),
        "admitted": True,
        "execution": None,
        "semantics": (
            "preflight launch high-water plus exact active NumPy payload; evaluation "
            "replaces execution=null with the strict spawned-child terminal envelope"
        ),
    }


def _execution_resource_record(side_runtime: dict[str, Any]) -> dict[str, Any]:
    _require(set(side_runtime) == set(SIDE_ORDER), "side runtime order is incomplete")
    maximum_parent = max(
        int(side_runtime[side]["monitor"]["maximum_parent_peak_rss_bytes"]) for side in SIDE_ORDER
    )
    maximum_child = max(
        int(side_runtime[side]["monitor"]["conservative_child_tree_peak_rss_bytes"])
        for side in SIDE_ORDER
    )
    conservative = maximum_parent + maximum_child
    record: dict[str, Any] = {
        "fresh_spawn_child_per_side": True,
        "strict_sequential_sides": True,
        "side_order": list(SIDE_ORDER),
        "side_runtime_content_sha256": {
            side: side_runtime[side]["content_sha256"] for side in SIDE_ORDER
        },
        "maximum_parent_peak_rss_bytes": maximum_parent,
        "maximum_child_tree_peak_rss_bytes": maximum_child,
        "conservative_parent_plus_max_child_peak_rss_bytes": conservative,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "parent_plus_max_child_below_one_gib": (conservative < WHOLE_JOB_RSS_BOUNDARY_BYTES),
    }
    record["content_sha256"] = content_sha256(record)
    _require(
        record["parent_plus_max_child_below_one_gib"] is True,
        "terminal parent-plus-max-child envelope reached one GiB",
    )
    return record


def _valid_resource_envelope(
    value: object,
    plan: RightRootTagPreflight,
    settings: dict[str, Any],
    side_runtime: object,
) -> bool:
    try:
        return (
            isinstance(value, dict)
            and set(value)
            == {
                "launch_peak_rss_bytes",
                "active_numeric_bytes",
                "projected_peak_rss_bytes",
                "max_rss_bytes",
                "admitted",
                "execution",
                "semantics",
            }
            and type(value["launch_peak_rss_bytes"]) is int
            and value["launch_peak_rss_bytes"] >= 0
            and value["active_numeric_bytes"] == plan.active_numeric_bytes
            and value["projected_peak_rss_bytes"]
            == value["launch_peak_rss_bytes"] + plan.active_numeric_bytes
            and value["max_rss_bytes"] == settings["max_rss_bytes"]
            and value["projected_peak_rss_bytes"] < value["max_rss_bytes"]
            and value["admitted"] is True
            and (
                (settings["mode"] == "preflight" and value["execution"] is None)
                or (
                    settings["mode"] == "evaluate"
                    and isinstance(side_runtime, dict)
                    and value["execution"] == _execution_resource_record(side_runtime)
                )
            )
            and isinstance(value["semantics"], str)
            and bool(value["semantics"])
        )
    except (KeyError, TypeError, Pair354RightRootTagEvaluationError):
        return False


def _side_runtime_record(
    side: str,
    side_index: int,
    request: dict[str, Any],
    worker_document: dict[str, Any],
    monitor: dict[str, Any],
    tag_receipt: dict[str, Any],
    residue_receipt: dict[str, Any],
    residue_slice: np.ndarray,
) -> dict[str, Any]:
    normalized_slice = np.asarray(residue_slice, dtype="<u8", order="C")
    record: dict[str, Any] = {
        "schema": SIDE_RUNTIME_SCHEMA,
        "side": side,
        "side_index": side_index,
        "request": request,
        "worker_document": worker_document,
        "monitor": monitor,
        "tag_receipt": tag_receipt,
        "residue_slice": {
            "aggregate_file_sha256": residue_receipt["file_sha256"],
            "aggregate_bytes": residue_receipt["bytes"],
            "side_index": side_index,
            "dtype": "<u8",
            "shape": list(normalized_slice.shape),
            "bytes": normalized_slice.nbytes,
            "file_sha256": _array_sha256(normalized_slice),
        },
        "elapsed_seconds": worker_document["elapsed_seconds"],
        "peak_rss_bytes": worker_document["resource"]["worker_peak_rss_bytes"],
        "declared_rss_cap_bytes": worker_document["resource"]["declared_rss_cap_bytes"],
        "runtime": worker_document["runtime"],
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _valid_side_runtime(
    value: object,
    *,
    side: str,
    side_index: int,
    settings: dict[str, Any],
    source: dict[str, Any],
    input_binding: dict[str, Any],
    config_sha256: str,
    plan: RightRootTagPreflight,
    tag_receipt: dict[str, Any],
    residue_receipt: dict[str, Any],
    residue_slice: np.ndarray,
) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "schema",
            "side",
            "side_index",
            "request",
            "worker_document",
            "monitor",
            "tag_receipt",
            "residue_slice",
            "elapsed_seconds",
            "peak_rss_bytes",
            "declared_rss_cap_bytes",
            "runtime",
            "content_sha256",
        }:
            return False
        request = value["request"]
        worker = value["worker_document"]
        monitor = value["monitor"]
        slice_binding = value["residue_slice"]
        normalized_slice = np.asarray(residue_slice, dtype="<u8", order="C")
        _validate_side_request(request, rehash_inputs=False)
        invalid = (
            value["content_sha256"] != content_sha256(value)
            or value["schema"] != SIDE_RUNTIME_SCHEMA
            or value["side"] != side
            or value["side_index"] != side_index
            or request["side"] != side
            or request["settings"] != settings
            or request["source"] != source
            or request["source_sha256"] != source["sha256"]
            or request["input"] != input_binding
            or request["input_sha256"] != input_binding["input_sha256"]
            or request["config_sha256"] != config_sha256
            or request["plan"] != plan.to_dict()
            or request["plan_sha256"] != canonical_sha256(plan.to_dict())
            or value["tag_receipt"] != tag_receipt
            or not isinstance(worker, dict)
            or set(worker)
            != {
                "schema",
                "status",
                "side",
                "run_nonce",
                "request_sha256",
                "source_sha256",
                "input_sha256",
                "config_sha256",
                "plan_sha256",
                "tag_bank_sha256",
                "orbit_npz_file_sha256",
                "tag_output",
                "residue_output",
                "kernel",
                "elapsed_seconds",
                "resource",
                "runtime",
                "content_sha256",
            }
            or worker.get("content_sha256") != content_sha256(worker)
            or worker.get("schema") != SIDE_WORKER_SCHEMA
            or worker.get("status") != "ok"
            or worker.get("side") != side
            or worker.get("run_nonce") != request["run_nonce"]
            or worker.get("request_sha256") != request["request_sha256"]
            or worker.get("source_sha256") != source["sha256"]
            or worker.get("input_sha256") != input_binding["input_sha256"]
            or worker.get("config_sha256") != config_sha256
            or worker.get("plan_sha256") != request["plan_sha256"]
            or worker.get("tag_bank_sha256") != request["tag_bank_sha256"]
            or worker.get("orbit_npz_file_sha256") != request["orbit_npz_file_sha256"]
            or set(worker.get("tag_output", {})) != {"dtype", "shape", "bytes", "file_sha256"}
            or worker.get("tag_output", {}).get("dtype") != "<u8"
            or worker.get("tag_output", {}).get("file_sha256") != tag_receipt["file_sha256"]
            or worker.get("tag_output", {}).get("bytes") != tag_receipt["bytes"]
            or worker.get("tag_output", {}).get("shape") != [plan.tags, plan.point_orbits]
            or set(worker.get("residue_output", {})) != {"dtype", "shape", "bytes", "file_sha256"}
            or worker.get("residue_output", {}).get("dtype") != "<u8"
            or worker.get("residue_output", {}).get("file_sha256")
            != _array_sha256(normalized_slice)
            or worker.get("residue_output", {}).get("bytes") != normalized_slice.nbytes
            or worker.get("residue_output", {}).get("shape") != [plan.tags, plan.base_candidates]
            or slice_binding
            != {
                "aggregate_file_sha256": residue_receipt["file_sha256"],
                "aggregate_bytes": residue_receipt["bytes"],
                "side_index": side_index,
                "dtype": "<u8",
                "shape": list(normalized_slice.shape),
                "bytes": normalized_slice.nbytes,
                "file_sha256": _array_sha256(normalized_slice),
            }
            or value["elapsed_seconds"] != worker.get("elapsed_seconds")
            or type(value["elapsed_seconds"]) not in {int, float}
            or not np.isfinite(value["elapsed_seconds"])
            or value["elapsed_seconds"] < 0
            or value["peak_rss_bytes"] != worker.get("resource", {}).get("worker_peak_rss_bytes")
            or set(worker.get("resource", {}))
            != {
                "worker_pid",
                "worker_process_group_id",
                "worker_peak_rss_bytes",
                "declared_rss_cap_bytes",
                "worker_below_declared_cap",
            }
            or value["declared_rss_cap_bytes"] != settings["max_rss_bytes"]
            or type(value["peak_rss_bytes"]) is not int
            or not (0 <= value["peak_rss_bytes"] < value["declared_rss_cap_bytes"])
            or worker.get("resource", {}).get("worker_process_group_id")
            != worker.get("resource", {}).get("worker_pid")
            or worker.get("resource", {}).get("declared_rss_cap_bytes") != settings["max_rss_bytes"]
            or worker.get("resource", {}).get("worker_below_declared_cap") is not True
            or set(worker.get("kernel", {}))
            != {
                "side",
                "elapsed_seconds",
                "peak_rss_bytes",
                "tag_values_sha256",
                "residues_sha256",
            }
            or worker.get("kernel", {}).get("side") != side
            or worker.get("kernel", {}).get("tag_values_sha256") != tag_receipt["file_sha256"]
            or worker.get("kernel", {}).get("residues_sha256") != _array_sha256(normalized_slice)
            or type(worker.get("kernel", {}).get("elapsed_seconds")) not in {int, float}
            or not np.isfinite(worker.get("kernel", {}).get("elapsed_seconds"))
            or not (
                0 <= worker.get("kernel", {}).get("elapsed_seconds") <= value["elapsed_seconds"]
            )
            or type(worker.get("kernel", {}).get("peak_rss_bytes")) is not int
            or not (0 <= worker.get("kernel", {}).get("peak_rss_bytes") <= value["peak_rss_bytes"])
            or value["runtime"] != worker.get("runtime")
            or not _valid_runtime_context(
                value["runtime"],
                expected_pid=worker.get("resource", {}).get("worker_pid"),
            )
            or not _valid_monitor_record(monitor, request)
            or monitor["worker_pid"] != worker["resource"]["worker_pid"]
            or monitor["worker_process_group_id"] != worker["resource"]["worker_process_group_id"]
        )
        return not invalid
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        Pair354RightRootTagEvaluationError,
    ):
        return False


def _validate_evaluation_receipts(
    document: dict[str, Any],
    problem: ProductionInput,
    plan: RightRootTagPreflight,
) -> tuple[bool, np.ndarray | None]:
    try:
        tag_values: dict[str, np.ndarray] = {}
        for side in SIDE_ORDER:
            expected_descriptor = _tag_descriptor(
                side,
                document["tag_receipts"][side],
                problem,
                plan,
                document["source_sha256"],
                document["config_sha256"],
            )
            if document["tag_artifacts"][side] != expected_descriptor:
                return False, None
            tag_values[side] = _open_receipt(
                document["tag_receipts"][side],
                document["tag_artifacts"][side],
                shape=(plan.tags, plan.point_orbits),
                schema=TAG_RECEIPT_SCHEMA,
            )
        expected_residue_descriptor = _residue_descriptor(
            document["residue_receipt"],
            problem,
            plan,
            document["source_sha256"],
            document["config_sha256"],
        )
        if document["residue_artifact"] != expected_residue_descriptor:
            return False, None
        residues = _open_receipt(
            document["residue_receipt"],
            document["residue_artifact"],
            shape=(2, plan.tags, plan.base_candidates),
            schema=RESIDUE_RECEIPT_SCHEMA,
        )
        for side_index, side in enumerate(SIDE_ORDER):
            base = _open_contributions(problem.closure, problem.closure.side(side))
            expected = combine_tagged_contributions(
                base,
                tag_values[side],
                problem.closure.side(side).orbit_weights,
                MODULUS,
            )
            if not np.array_equal(expected, residues[side_index].reshape(-1)):
                return False, None
            if not _valid_side_runtime(
                document["side_runtime"][side],
                side=side,
                side_index=side_index,
                settings=document["settings"],
                source=document["source"],
                input_binding=document["input"],
                config_sha256=document["config_sha256"],
                plan=plan,
                tag_receipt=document["tag_receipts"][side],
                residue_receipt=document["residue_receipt"],
                residue_slice=residues[side_index],
            ):
                return False, None
        return True, residues
    except (KeyError, OSError, TypeError, ValueError, Pair354RightRootTagEvaluationError):
        return False, None


def _cached_result_valid(
    document: object,
    *,
    settings: dict[str, Any],
    input_binding: dict[str, Any],
    source: dict[str, Any],
    config_sha256: str,
    problem: ProductionInput,
    plan: RightRootTagPreflight,
) -> bool:
    try:
        if (
            not isinstance(document, dict)
            or document.get("schema") != SCHEMA
            or document.get("status") != "ok"
            or document.get("content_sha256") != content_sha256(document)
            or document.get("settings") != settings
            or document.get("input") != input_binding
            or document.get("source") != source
            or document.get("source_sha256") != source["sha256"]
            or document.get("config_sha256") != config_sha256
            or document.get("preflight") != plan.to_dict()
            or document.get("exactness") != _exactness_record()
            or not _valid_runtime_context(document.get("runtime"))
            or not _valid_resource_envelope(
                document.get("resource_envelope"),
                plan,
                settings,
                document.get("side_runtime"),
            )
        ):
            return False
        if settings["mode"] == "preflight":
            return (
                document.get("tag_receipts") is None
                and document.get("tag_artifacts") is None
                and document.get("residue_receipt") is None
                and document.get("residue_artifact") is None
                and document.get("comparison") is None
                and document.get("side_runtime") is None
            )
        valid, residues = _validate_evaluation_receipts(document, problem, plan)
        return bool(valid and residues is not None) and document.get("comparison") == _comparison(
            problem, residues, plan
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354RightRootTagEvaluationError):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-result", type=Path, default=DEFAULT_BANK_RESULT)
    parser.add_argument("--tag-bank", type=Path, default=DEFAULT_TAG_BANK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--invariant-batch-size", type=int, default=8)
    parser.add_argument("--cycle-batch-size", type=int, default=8)
    parser.add_argument("--max-tags", type=int, default=128)
    parser.add_argument("--max-combined-candidates", type=int, default=4_096)
    parser.add_argument("--max-q-scalar-matvecs", type=int, default=4_000)
    parser.add_argument("--max-q-block-matvecs", type=int, default=512)
    parser.add_argument("--max-endpoint-column-updates", type=int, default=3_500_000_000)
    parser.add_argument("--max-cycle-dot-multiplications", type=int, default=1_500_000_000)
    parser.add_argument("--max-active-mib", type=int, default=128)
    parser.add_argument("--max-receipt-mib", type=int, default=4)
    parser.add_argument("--max-rss-mib", type=int, default=512)
    parser.add_argument("--max-child-seconds", type=int, default=3_600)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    numeric = tuple(
        value
        for key, value in vars(args).items()
        if key.startswith("max_") or key.endswith("batch_size")
    )
    if any(type(value) is not int or value < 1 for value in numeric):
        parser.error("all resource limits and batch sizes must be positive integers")
    if args.max_active_mib * 1024**2 > ABSOLUTE_ACTIVE_NUMERIC_BYTES:
        parser.error("active numeric cap may not exceed 256 MiB")
    if args.max_receipt_mib * 1024**2 > ABSOLUTE_RECEIPT_BYTES:
        parser.error("receipt cap may not exceed 8 MiB")
    if args.max_rss_mib > 896:
        parser.error("RSS cap may not exceed 896 MiB")
    if args.max_child_seconds > 14_400:
        parser.error("child timeout may not exceed four hours")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    problem = _load_production_input(args.bank_result, args.tag_bank)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "evaluate" if args.evaluate else "preflight",
        "modulus": MODULUS,
        "invariant_batch_size": args.invariant_batch_size,
        "cycle_batch_size": args.cycle_batch_size,
        "max_tags": args.max_tags,
        "max_combined_candidates": args.max_combined_candidates,
        "max_q_scalar_matvecs": args.max_q_scalar_matvecs,
        "max_q_block_matvecs": args.max_q_block_matvecs,
        "max_endpoint_column_updates": args.max_endpoint_column_updates,
        "max_cycle_dot_multiplications": args.max_cycle_dot_multiplications,
        "max_active_numeric_bytes": args.max_active_mib * 1024**2,
        "max_receipt_bytes": args.max_receipt_mib * 1024**2,
        "max_rss_bytes": args.max_rss_mib * 1024**2,
        "max_child_seconds": args.max_child_seconds,
        "input_policy": "terminal-valid frozen PHC receipts plus pinned Burnside orbit NPZs",
        "opens_brec_object_array": False,
        "rebuilds_line_tower": False,
        "evaluates_phc_circuits": False,
        "side_execution": "strictly sequential fresh spawn children",
        "rss_monitor": "parent recursive live process-tree watchdog",
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
    }
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    input_binding = problem.binding()
    config_sha256 = canonical_sha256({"settings": settings, "input": input_binding})
    plan = _preflight(problem, settings)
    resource_envelope = _resource_envelope(plan, settings)
    destination = args.output_dir / settings["mode"] / f"pair_{PAIR_INDEX:06d}.json"
    if destination.is_file() and not args.rerun:
        with suppress(OSError, ValueError):
            candidate = json.loads(destination.read_text(encoding="utf-8"))
            if _cached_result_valid(
                candidate,
                settings=settings,
                input_binding=input_binding,
                source=source,
                config_sha256=config_sha256,
                problem=problem,
                plan=plan,
            ):
                print(json.dumps({"status": "cached", "path": str(destination)}, sort_keys=True))
                return

    tag_receipts = None
    tag_artifacts = None
    residue_receipt = None
    residue_artifact = None
    comparison = None
    side_runtime = None
    if args.evaluate:
        tag_receipts = {}
        tag_artifacts = {}
        side_runtime = {}
        worker_evidence: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        residue_matrix = np.empty((2, plan.tags, plan.base_candidates), dtype="<u8")
        worker_parent = args.output_dir / ".workers" / config_sha256
        worker_parent.mkdir(parents=True, exist_ok=True)
        for side_index, side in enumerate(SIDE_ORDER):
            request = _side_request(
                problem,
                side,
                settings,
                source,
                input_binding,
                config_sha256,
                plan,
                bank_result=args.bank_result,
                tag_artifact=args.tag_bank,
            )
            with tempfile.TemporaryDirectory(
                dir=worker_parent,
                prefix=f"{side}-{request['run_nonce']}-",
            ) as temporary_directory:
                worker_document, monitor, tag_path, residue_path = _run_fresh_side(
                    request,
                    plan,
                    Path(temporary_directory),
                )
                receipt = _promote_file(tag_path, args.output_dir / "tag_receipts")
                _require(
                    receipt["file_sha256"] == worker_document["tag_output"]["file_sha256"],
                    f"{side} promoted tag receipt changed",
                )
                residues = np.memmap(
                    residue_path,
                    dtype="<u8",
                    mode="r",
                    shape=(plan.tags, plan.base_candidates),
                )
                _require(
                    _array_sha256(residues) == worker_document["residue_output"]["file_sha256"],
                    f"{side} worker residue slice changed",
                )
                residue_matrix[side_index] = residues
                del residues
                tag_receipts[side] = receipt
                tag_artifacts[side] = _tag_descriptor(
                    side, receipt, problem, plan, source["sha256"], config_sha256
                )
                worker_evidence[side] = (request, worker_document, monitor)
        residue_receipt = _promote_array(residue_matrix, args.output_dir / "residue_receipts")
        residue_artifact = _residue_descriptor(
            residue_receipt, problem, plan, source["sha256"], config_sha256
        )
        for side_index, side in enumerate(SIDE_ORDER):
            request, worker_document, monitor = worker_evidence[side]
            side_runtime[side] = _side_runtime_record(
                side,
                side_index,
                request,
                worker_document,
                monitor,
                tag_receipts[side],
                residue_receipt,
                residue_matrix[side_index],
            )
            _require(
                _valid_side_runtime(
                    side_runtime[side],
                    side=side,
                    side_index=side_index,
                    settings=settings,
                    source=source,
                    input_binding=input_binding,
                    config_sha256=config_sha256,
                    plan=plan,
                    tag_receipt=tag_receipts[side],
                    residue_receipt=residue_receipt,
                    residue_slice=residue_matrix[side_index],
                ),
                f"{side} final runtime binding is invalid",
            )
        resource_envelope["execution"] = _execution_resource_record(side_runtime)
        comparison = _comparison(problem, residue_matrix, plan)
        del residue_matrix

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "input": input_binding,
        "config_sha256": config_sha256,
        "preflight": plan.to_dict(),
        "resource_envelope": resource_envelope,
        "tag_receipts": tag_receipts,
        "tag_artifacts": tag_artifacts,
        "residue_receipt": residue_receipt,
        "residue_artifact": residue_artifact,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "side_runtime": side_runtime,
        "runtime": _runtime_context(),
    }
    atomic_write_json(destination, report)
    print(json.dumps({"status": "ok", "path": str(destination)}, sort_keys=True))


if __name__ == "__main__":
    main()
