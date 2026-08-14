"""Exact full first pair-refinement round for pair 354 at depth four.

This source-bound runner consumes only the independently audited Burnside top
artifact and its two full-automorphism orbit NPZs.  For each side, the NPZ is
the edge table of ``H=L^3(G)`` together with the 1,061 full-Aut point orbits of
``L(H)=L^4(G)``.  The exact first folklore-2-WL histogram is computed without
materialising an ordered-pair matrix.

The default mode is preflight.  ``--evaluate`` is required to refine.  Each
side runs sequentially in a fresh spawned interpreter under a strict sub-GiB
RSS watchdog.  Successful evaluation
produces content-addressed NPZs whose rows are the sorted literal signatures

``(atomic(e,f), degree(e), degree(f), |N(e) intersect N(f)|, multiplicity)``.

Comparison is therefore in one joint mathematical namespace, never through
independently assigned local colour identifiers.  This module never loads the
BREC object array and never rebuilds a CFI graph or line-graph tower.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import threading
import time
import traceback
import uuid
from contextlib import suppress
from dataclasses import dataclass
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
from experiments.brec.audit_pair354_full_aut_burnside import (
    DEPTH,
    FULL_AUT_ORDER,
    ORBIT_NPZ_SCHEMA,
    PAIR_INDEX,
    _orbit_artifact_matches_result,
    _validate_orbit_npz,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SCHEMA as BURNSIDE_SCHEMA,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SIDE_SCHEMA as BURNSIDE_SIDE_SCHEMA,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SOURCE_PATHS as BURNSIDE_SOURCE_PATHS,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_pair_round import (
    ATOMIC_DIAGONAL,
    ATOMIC_EDGE,
    ATOMIC_NONEDGE,
    HISTOGRAM_COLUMNS,
    LinePairRoundHistogram,
    LinePairRoundLimits,
    LinePairRoundResourceError,
    LinePointOrbits,
    _endpoint_digest,
    compare_line_pair_round_histograms,
    line_pair_round_histogram,
    load_line_pair_round_histogram,
    preflight_line_pair_round,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_L3_ORDER = 19_926
EXPECTED_L4_ORDER = 400_110
EXPECTED_POINT_ORBITS = 1_061
EXPECTED_ROW_EVALUATIONS = EXPECTED_L4_ORDER * EXPECTED_POINT_ORBITS

SCHEMA = "ilg-tower-brec-pair354-first-pair-round-full-aut-v1"
SIDE_SCHEMA = "ilg-tower-brec-pair354-first-pair-round-side-v1"
HISTOGRAM_DESCRIPTOR_SCHEMA = "ilg-tower-brec-pair354-first-pair-round-histogram-v1"
HISTOGRAM_RECEIPT_SCHEMA = "ilg-tower-content-addressed-npz-receipt-v1"
DEFAULT_BURNSIDE_TOP = Path("results/brec_pair354_full_aut_burnside/execute/pair_000354.json")
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_first_round_full_aut")

# The configurable per-process cap may be at most 960 MiB.  The watchdog
# terminates when observed RSS >= the declared cap, and the parent plus the
# sole live child must have a conservative peak sum strictly below one GiB.
WHOLE_JOB_RSS_BOUNDARY_BYTES = 1024**3
ABSOLUTE_RSS_CAP_BYTES = 960 * 1024**2
DEFAULT_RSS_CAP_BYTES = 896 * 1024**2
DEFAULT_PAYLOAD_CAP_BYTES = 640 * 1024**2
DEFAULT_RSS_HEADROOM_BYTES = 128 * 1024**2
DEFAULT_MAX_ORBIT_ROW_EVALUATIONS = 425_000_000
PINNED_CANDIDATE_SHA256 = "a008db45183f3e93990d9d80ca9de56ad7a74e8d257d44c549956c289b0da9ab"

PINNED_BURNSIDE_TOP_FILE_SHA256 = "7f601f5fe4f6b039e762c3c2a5d76c0b0f11d96cdcc430b182879e1d99a2dcd0"
PINNED_BURNSIDE_TOP_CONTENT_SHA256 = (
    "4f7435b727b0ae95675024b664a9dd9ff9c358ca7f4c1ad899dbff14c514b5da"
)
PINNED_ORBIT_BINDINGS = {
    "left": {
        "file_sha256": "d31198c29d9c85026e69ad8b0ac4e71bdabf1147af36f6ec65f90d3d6ec5d2a5",
        "orbit_count": EXPECTED_POINT_ORBITS,
        "partition_sha256": "ff92e816fd6a04728e8a92c9b84074217b663b8f3e8ea6be782c7d4bdf956f98",
        "coordinate_sha256": "309ff7650cf6a2959b58cd7a9b71a16440cc574c27d5a284e65308546859f163",
        "target_graph_sha256": "fd5461d2530ebd173739006539afc89c7e8efe06602c7faedbf6e844da4f8258",
        "l4_vertex_endpoints_sha256": (
            "9b1148aa8b4b48c04851286880bfed1497086fcb18a4b942461e5109c611c717"
        ),
    },
    "right": {
        "file_sha256": "14ea703486598207cdd1da74cfcfe8611d390372b07782a936bed2099a99a374",
        "orbit_count": EXPECTED_POINT_ORBITS,
        "partition_sha256": "b7c8cb29f81ee24d1b80c5e56747b0d3cf0e5a6d196199662396691c0f464d1e",
        "coordinate_sha256": "d35ed9cc79519de3b7d042236e0ad1d7fa403fbd21e298486b597cb17b28fcb7",
        "target_graph_sha256": "0f04260e400924be08af5573f6f8276ab76ff19c851f216a5659a29551704de0",
        "l4_vertex_endpoints_sha256": (
            "2487def9b742edc73c855be6aaa08afa663886d0f4e3887fc57037a1e07dbe13"
        ),
    },
}

SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/evaluate_pair354_first_round_full_aut.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
)


class Pair354FirstRoundError(RuntimeError):
    """A source, input, candidate, resource, worker, or cache check failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354FirstRoundError(message)


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _pair_round_candidate_certificate() -> dict[str, object]:
    """Return and validate the exact mathematical candidate being screened."""

    _require(
        (ATOMIC_DIAGONAL, ATOMIC_EDGE, ATOMIC_NONEDGE) == (0, 1, 2),
        "atomic-type encoding changed",
    )
    _require(
        HISTOGRAM_COLUMNS
        == ("atomic", "left_degree", "right_degree", "common_neighbors", "multiplicity"),
        "literal histogram columns changed",
    )
    candidate: dict[str, object] = {
        "schema": "ilg-tower-exact-first-folklore-2wl-candidate-v1",
        "dimension": 2,
        "round": 1,
        "state_space": "ordered vertex pairs of G=L(H)",
        "initial_atomic_types": {
            "diagonal": ATOMIC_DIAGONAL,
            "edge": ATOMIC_EDGE,
            "nonedge": ATOMIC_NONEDGE,
        },
        "literal_signature": [
            "atomic(e,f)",
            "degree_G(e)",
            "degree_G(f)",
            "|N_G(e) intersection N_G(f)|",
        ],
        "histogram_columns": list(HISTOGRAM_COLUMNS),
        "histogram_order": "lexicographic on the four literal signature coordinates",
        "multiplicity_semantics": "number of ordered pairs with that literal signature",
        "compression": "exact full-automorphism point-orbit weighting",
        "comparison": "equality of sorted literal signature-and-multiplicity rows",
        "positive_witness": "different histograms imply first-round pair-refinement separation",
        "equal_case": "inconclusive beyond the first exact refinement round",
    }
    _require(
        canonical_sha256(candidate) == PINNED_CANDIDATE_SHA256,
        "first-round mathematical candidate changed",
    )
    return candidate


@dataclass(frozen=True, slots=True)
class OrbitInput:
    side: str
    path: Path
    descriptor: dict[str, Any]
    metadata: dict[str, Any]

    def binding(self) -> dict[str, object]:
        return {
            "side": self.side,
            "path": str(self.path.resolve()),
            "file_sha256": self.descriptor["file_sha256"],
            "bytes": self.descriptor["bytes"],
            "partition_sha256": self.metadata["partition_sha256"],
            "coordinate_sha256": self.metadata["coordinate_sha256"],
            "target_graph_sha256": self.metadata["target_graph_sha256"],
            "l4_vertex_endpoints_sha256": self.metadata["l4_vertex_endpoints_sha256"],
            "orbit_count": self.metadata["orbit_count"],
            "target_order": self.metadata["target_order"],
            "l3_order": self.metadata["l3_order"],
        }


@dataclass(frozen=True, slots=True)
class BurnsideInput:
    path: Path
    document: dict[str, Any]
    file_sha256: str
    sides: tuple[OrbitInput, OrbitInput]

    def side(self, name: str) -> OrbitInput:
        return next(value for value in self.sides if value.side == name)

    def binding(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "file_sha256": self.file_sha256,
            "content_sha256": self.document["content_sha256"],
            "source_sha256": self.document["source_sha256"],
            "config_sha256": self.document["config_sha256"],
            "dataset_sha256": self.document["dataset_sha256"],
        }


def _validate_source_record(document: dict[str, Any], *, label: str) -> None:
    source = document.get("source")
    _require(isinstance(source, dict), f"{label} source manifest is missing")
    files = source.get("files")
    _require(isinstance(files, dict), f"{label} source files are missing")
    _require(
        set(files) == set(BURNSIDE_SOURCE_PATHS),
        f"{label} source coordinate set changed",
    )
    _require(
        source.get("sha256") == canonical_sha256(files) == document.get("source_sha256"),
        f"{label} source digest changed",
    )
    for relative, expected in files.items():
        candidate = (REPO_ROOT / relative).resolve()
        try:
            candidate.relative_to(REPO_ROOT.resolve())
        except ValueError as error:
            raise Pair354FirstRoundError(f"{label} source path escapes the repository") from error
        _require(file_sha256(candidate) == expected, f"{label} source file changed: {relative}")


def _resolve_npz_path(top: dict[str, Any], *, side: str, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    return Path(str(top["orbit_artifacts"][side]["path"])).resolve()


def validate_burnside_input(
    path: Path,
    *,
    left_npz: Path | None = None,
    right_npz: Path | None = None,
    expected_l3_order: int = EXPECTED_L3_ORDER,
    expected_l4_order: int = EXPECTED_L4_ORDER,
    expected_point_orbits: int = EXPECTED_POINT_ORBITS,
    validate_npz_payloads: bool = True,
    npz_payload_side: str | None = None,
) -> BurnsideInput:
    """Validate the exact top, side, promotion, and orbit-payload bindings."""

    _require(
        npz_payload_side in {None, "left", "right"},
        "NPZ payload side must be left, right, or omitted",
    )
    top_path = path.resolve()
    document = json.loads(top_path.read_text(encoding="utf-8"))
    _require(document.get("schema") == BURNSIDE_SCHEMA, "Burnside top schema changed")
    _require(
        document.get("content_sha256") == content_sha256(document),
        "Burnside top content changed",
    )
    _validate_source_record(document, label="Burnside top")
    settings = document.get("settings")
    _require(isinstance(settings, dict), "Burnside settings are missing")
    _require(document.get("config_sha256") == canonical_sha256(settings), "Burnside config changed")
    _require(settings.get("pair_index") == PAIR_INDEX, "Burnside input is not pair 354")
    _require(settings.get("depth") == DEPTH, "Burnside input is not depth four")
    _require(settings.get("mode") == "execute", "Burnside input is not an execute artifact")
    _require(settings.get("fresh_process_per_side") is True, "Burnside side isolation changed")
    _require(
        settings.get("parent_loads_brec_object_array") is False,
        "Burnside dataset-access contract changed",
    )
    _require(document.get("status") == "ok", "Burnside input is not successful")
    _require(document.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "dataset binding changed")
    manifest_file = document.get("manifest_file_sha256")
    manifest_content = document.get("manifest_content_sha256")
    _require(_is_sha256(manifest_file), "Burnside manifest file digest is invalid")
    _require(_is_sha256(manifest_content), "Burnside manifest content digest is invalid")
    controls = document.get("controls")
    required_controls = (
        "complete",
        "same_L4_size",
        "expected_L4_size_both_sides",
        "expected_root_size_both_sides",
        "full_automorphism_group_order_both_sides",
        "full_target_point_orbits_directly_checked_both_sides",
        "full_point_partition_exported_both_sides",
    )
    _require(
        isinstance(controls, dict) and all(controls.get(key) is True for key in required_controls),
        "Burnside exact controls are incomplete",
    )
    promoted = document.get("orbit_artifacts")
    side_documents = document.get("sides")
    _require(
        isinstance(promoted, dict)
        and set(promoted) == {"left", "right"}
        and isinstance(side_documents, dict)
        and set(side_documents) == {"left", "right"},
        "Burnside side artifacts are incomplete",
    )

    inputs: list[OrbitInput] = []
    for side, override in (("left", left_npz), ("right", right_npz)):
        side_document = side_documents[side]
        _require(isinstance(side_document, dict), f"{side} side record is invalid")
        _require(side_document.get("schema") == BURNSIDE_SIDE_SCHEMA, f"{side} schema changed")
        _require(
            side_document.get("content_sha256") == content_sha256(side_document),
            f"{side} side content changed",
        )
        _require(side_document.get("status") == "ok", f"{side} side is not successful")
        _require(side_document.get("side") == side, f"{side} side label changed")
        _require(
            side_document.get("source_sha256") == document["source_sha256"]
            and side_document.get("config_sha256") == document["config_sha256"],
            f"{side} source/config binding changed",
        )
        _require(
            side_document.get("manifest_file_sha256") == manifest_file
            and side_document.get("manifest_content_sha256") == manifest_content,
            f"{side} manifest binding changed",
        )
        result = side_document.get("result")
        _require(isinstance(result, dict), f"{side} result is missing")
        descriptor = result.get("full_automorphism_orbit_artifact")
        _require(isinstance(descriptor, dict), f"{side} orbit descriptor is missing")
        metadata = descriptor.get("metadata")
        _require(isinstance(metadata, dict), f"{side} orbit metadata is missing")
        promoted_record = promoted[side]
        _require(isinstance(promoted_record, dict), f"{side} promotion record is invalid")
        _require(
            promoted_record.get("file_sha256") == descriptor.get("file_sha256")
            and promoted_record.get("bytes") == descriptor.get("bytes"),
            f"{side} promoted NPZ does not match its side descriptor",
        )
        npz_path = _resolve_npz_path(document, side=side, override=override)
        _require(npz_path.is_file(), f"{side} orbit NPZ is missing")
        _require(file_sha256(npz_path) == descriptor.get("file_sha256"), f"{side} NPZ changed")
        _require(npz_path.stat().st_size == descriptor.get("bytes"), f"{side} NPZ size changed")
        if validate_npz_payloads and npz_payload_side in {None, side}:
            _validate_orbit_npz(npz_path, descriptor)
            _require(
                _orbit_artifact_matches_result(
                    npz_path,
                    descriptor,
                    result,
                    side=side,
                    run_nonce=side_document["run_nonce"],
                    config_sha256=document["config_sha256"],
                    source_sha256=document["source_sha256"],
                    manifest_content_sha256=manifest_content,
                ),
                f"{side} NPZ is not cross-bound to its exact Burnside result",
            )
            gc.collect()
        for field in (
            "canonical_certificate_sha256",
            "coordinate_mapping_sha256",
            "coordinate_sha256",
            "target_graph_sha256",
            "partition_sha256",
            "l3_generator_actions_array_sha256",
            "l4_vertex_endpoints_sha256",
        ):
            _require(_is_sha256(metadata.get(field)), f"{side} {field} is invalid")
        _require(metadata.get("schema") == ORBIT_NPZ_SCHEMA, f"{side} orbit schema changed")
        _require(metadata.get("side") == side, f"{side} orbit label changed")
        _require(metadata.get("run_nonce") == side_document["run_nonce"], f"{side} nonce changed")
        _require(
            metadata.get("source_sha256") == document["source_sha256"]
            and metadata.get("config_sha256") == document["config_sha256"],
            f"{side} orbit source/config binding changed",
        )
        _require(
            metadata.get("manifest_content_sha256") == manifest_content,
            f"{side} orbit manifest binding changed",
        )
        _require(metadata.get("group_order") == FULL_AUT_ORDER, f"{side} group order changed")
        _require(metadata.get("target_depth") == DEPTH, f"{side} target depth changed")
        _require(metadata.get("l3_order") == expected_l3_order, f"{side} L3 order changed")
        _require(metadata.get("target_order") == expected_l4_order, f"{side} L4 order changed")
        _require(
            metadata.get("orbit_count") == expected_point_orbits,
            f"{side} full-Aut point-orbit count changed",
        )
        full_action = result.get("full_automorphism_action")
        _require(isinstance(full_action, dict), f"{side} full-Aut result is missing")
        _require(full_action.get("group_order") == FULL_AUT_ORDER, f"{side} full-Aut order changed")
        _require(
            full_action.get("point_orbits")
            == full_action.get("direct_point_orbits")
            == metadata["orbit_count"],
            f"{side} point-orbit counts disagree",
        )
        inputs.append(OrbitInput(side, npz_path, descriptor, metadata))
    return BurnsideInput(top_path, document, file_sha256(top_path), tuple(inputs))  # type: ignore[arg-type]


def validate_pinned_production_input(burnside: BurnsideInput) -> None:
    """Require the exact independently audited artifacts frozen for pair 354."""

    _require(
        burnside.file_sha256 == PINNED_BURNSIDE_TOP_FILE_SHA256,
        "Burnside top file is not the pinned production artifact",
    )
    _require(
        burnside.document.get("content_sha256") == PINNED_BURNSIDE_TOP_CONTENT_SHA256,
        "Burnside top content is not the pinned production artifact",
    )
    for side in ("left", "right"):
        value = burnside.side(side)
        observed = {
            "file_sha256": value.descriptor["file_sha256"],
            "orbit_count": value.metadata["orbit_count"],
            "partition_sha256": value.metadata["partition_sha256"],
            "coordinate_sha256": value.metadata["coordinate_sha256"],
            "target_graph_sha256": value.metadata["target_graph_sha256"],
            "l4_vertex_endpoints_sha256": value.metadata["l4_vertex_endpoints_sha256"],
        }
        _require(observed == PINNED_ORBIT_BINDINGS[side], f"{side} orbit input is not pinned")


def _load_orbit_problem(orbit: OrbitInput) -> tuple[IndexedGraph, LinePointOrbits]:
    """Load only the L3 endpoint table and exact L4 point partition."""

    with np.load(orbit.path, allow_pickle=False) as archive:
        endpoints = np.asarray(archive["l4_vertex_endpoints_in_L3"], dtype=np.int64)
        labels = np.asarray(archive["l4_orbit_labels"])
        representatives = np.asarray(archive["l4_orbit_representatives"])
        sizes = np.asarray(archive["l4_orbit_sizes"])
    root = IndexedGraph(int(orbit.metadata["l3_order"]), endpoints)
    point_orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )
    _require(root.edge_count == orbit.metadata["target_order"], "runtime target order changed")
    _require(
        point_orbits.orbit_count == orbit.metadata["orbit_count"],
        "runtime orbit count changed",
    )
    return root, point_orbits


def _load_problem_from_binding(binding: dict[str, Any]) -> tuple[IndexedGraph, LinePointOrbits]:
    path = Path(str(binding["path"]))
    _require(
        path.is_file()
        and file_sha256(path) == binding["file_sha256"]
        and path.stat().st_size == binding["bytes"],
        "bound orbit NPZ changed",
    )
    with np.load(path, allow_pickle=False) as archive:
        endpoints = np.asarray(archive["l4_vertex_endpoints_in_L3"], dtype=np.int64)
        labels = np.asarray(archive["l4_orbit_labels"])
        representatives = np.asarray(archive["l4_orbit_representatives"])
        sizes = np.asarray(archive["l4_orbit_sizes"])
    root = IndexedGraph(int(binding["l3_order"]), endpoints)
    orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )
    _require(
        root.edge_count == binding["target_order"] and orbits.orbit_count == binding["orbit_count"],
        "bound orbit dimensions changed",
    )
    return root, orbits


@dataclass
class RSSWatchdog:
    """Terminate a worker as soon as its peak RSS reaches the declared cap."""

    cap_bytes: int
    emergency_path: Path
    request: dict[str, Any]

    def __post_init__(self) -> None:
        if not 0 < self.cap_bytes <= ABSOLUTE_RSS_CAP_BYTES:
            raise Pair354FirstRoundError(
                f"RSS cap must be positive and at most {ABSOLUTE_RSS_CAP_BYTES:,} bytes"
            )
        self._stop = threading.Event()
        self._stage = "starting"
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def update(self, stage: str) -> None:
        with self._lock:
            self._stage = stage

    def check(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.cap_bytes:
            raise Pair354FirstRoundError(
                f"peak RSS {observed:,} reached hard cap {self.cap_bytes:,}"
            )

    def _monitor(self) -> None:
        while not self._stop.wait(0.05):
            observed = _peak_rss_bytes()
            if observed < self.cap_bytes:
                continue
            with self._lock:
                stage = self._stage
            with suppress(Exception):
                atomic_write_json(
                    self.emergency_path,
                    {
                        "schema": SIDE_SCHEMA,
                        "status": "rss_watchdog_terminated",
                        "side": self.request.get("side"),
                        "run_nonce": self.request.get("run_nonce"),
                        "config_sha256": self.request.get("config_sha256"),
                        "source_sha256": self.request.get("source_sha256"),
                        "candidate_sha256": self.request.get("candidate_sha256"),
                        "burnside_top_file_sha256": self.request.get("burnside_top_file_sha256"),
                        "orbit_npz_file_sha256": self.request.get("orbit_npz_file_sha256"),
                        "stage": stage,
                        "observed_peak_rss_bytes": observed,
                        "rss_cap_bytes": self.cap_bytes,
                    },
                )
            os._exit(97)

    def __enter__(self) -> RSSWatchdog:
        self.check()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def _limits(settings: dict[str, Any]) -> LinePairRoundLimits:
    return LinePairRoundLimits(
        memory_bytes=int(settings["max_payload_bytes"]),
        disk_bytes=int(settings["max_artifact_disk_bytes"]),
        update_chunk_records=int(settings["target_chunk_records"]),
        event_buffer_records=int(settings["target_chunk_records"]),
        max_orbit_row_evaluations=int(settings["max_orbit_row_evaluations"]),
    )


def _resource_admission(
    plan: dict[str, Any], settings: dict[str, Any], *, observed_rss_bytes: int
) -> dict[str, object]:
    estimated_launch = (
        observed_rss_bytes
        + int(plan["estimated_peak_memory_bytes"])
        + int(settings["rss_headroom_bytes"])
    )
    admitted = bool(
        plan["route"] == "orbits"
        and int(plan["row_evaluations"]) <= int(settings["max_orbit_row_evaluations"])
        and int(plan["estimated_peak_memory_bytes"]) <= int(settings["max_payload_bytes"])
        and estimated_launch < int(settings["max_rss_bytes"])
    )
    return {
        "observed_preflight_peak_rss_bytes": observed_rss_bytes,
        "rss_headroom_bytes": int(settings["rss_headroom_bytes"]),
        "estimated_launch_rss_bytes": estimated_launch,
        "strict_rss_cap_bytes": int(settings["max_rss_bytes"]),
        "admitted": admitted,
    }


def _histogram_descriptor(
    path: Path,
    histogram: LinePairRoundHistogram,
    *,
    request: dict[str, Any],
) -> dict[str, object]:
    digest = file_sha256(path)
    return {
        "schema": HISTOGRAM_DESCRIPTOR_SCHEMA,
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "candidate_sha256": request["candidate_sha256"],
        "burnside_top_file_sha256": request["burnside_top_file_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "artifact_format": "ilg-tower/line-pair-round/v1",
        "representation": "lexicographically sorted literal signature rows with multiplicity",
        "columns": list(HISTOGRAM_COLUMNS),
        "route": histogram.route,
        "root_order": histogram.root_order,
        "line_order": histogram.line_order,
        "orbit_count": histogram.orbit_count,
        "cross_records": histogram.cross_records,
        "signature_count": histogram.signature_count,
        "ordered_pair_multiplicity": histogram.line_order**2,
        "histogram_sha256": histogram.digest,
        "file_sha256": digest,
        "bytes": path.stat().st_size,
    }


def _side_result(request: dict[str, Any], watchdog: RSSWatchdog) -> dict[str, object]:
    started = time.perf_counter()
    settings = request["settings"]
    config = request["config"]
    _require(isinstance(config, dict), "worker config is missing")
    _require(request["config_sha256"] == canonical_sha256(config), "worker config changed")
    _require(config.get("settings") == settings, "worker settings are not config-bound")
    bindings = config.get("bindings")
    _require(isinstance(bindings, dict), "worker bindings are missing")
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source["sha256"] == request["source_sha256"], "worker source changed")
    candidate = _pair_round_candidate_certificate()
    _require(canonical_sha256(candidate) == request["candidate_sha256"], "candidate changed")
    _require(bindings.get("candidate") == candidate, "candidate is not config-bound")

    watchdog.update("validate-full-aut-input")
    burnside = validate_burnside_input(
        Path(request["burnside_top_path"]),
        left_npz=Path(request["left_npz_path"]),
        right_npz=Path(request["right_npz_path"]),
        validate_npz_payloads=True,
        npz_payload_side=request["side"],
    )
    validate_pinned_production_input(burnside)
    _require(burnside.file_sha256 == request["burnside_top_file_sha256"], "top input changed")
    _require(bindings.get("burnside_top") == burnside.binding(), "top input is not config-bound")
    _require(
        bindings.get("orbit_npzs")
        == {side: burnside.side(side).binding() for side in ("left", "right")},
        "orbit inputs are not config-bound",
    )
    orbit = burnside.side(request["side"])
    _require(
        orbit.descriptor["file_sha256"] == request["orbit_npz_file_sha256"],
        "side orbit input changed",
    )
    watchdog.check()

    watchdog.update("load-L3-endpoints-and-L4-point-orbits")
    root, point_orbits = _load_orbit_problem(orbit)
    _require(root.order == EXPECTED_L3_ORDER, "L3 order changed at runtime")
    _require(root.edge_count == EXPECTED_L4_ORDER, "L4 order changed at runtime")
    _require(point_orbits.orbit_count == EXPECTED_POINT_ORBITS, "expected 1,061 point orbits")
    limits = _limits(settings)
    watchdog.update("exact-resource-preflight")
    try:
        plan_value = preflight_line_pair_round(root, limits=limits, point_orbits=point_orbits)
        plan = plan_value.to_dict()
        admission = _resource_admission(plan, settings, observed_rss_bytes=_peak_rss_bytes())
    except LinePairRoundResourceError as error:
        return {
            "mode": settings["mode"],
            "admitted": False,
            "evaluated": False,
            "orbit_input": orbit.binding(),
            "error": f"{type(error).__name__}: {error}",
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
    record: dict[str, object] = {
        "mode": settings["mode"],
        "route": plan["route"],
        "admitted": admission["admitted"],
        "evaluated": False,
        "orbit_input": orbit.binding(),
        "root": {
            "vertices": root.order,
            "edges": root.edge_count,
            "endpoints_sha256": _endpoint_digest(root),
        },
        "point_orbits": point_orbits.orbit_count,
        "preflight": plan,
        "resource_admission": admission,
    }
    if settings["mode"] == "evaluate":
        _require(bool(admission["admitted"]), "exact first-round route failed admission")
        watchdog.update("evaluate-exact-orbit-weighted-first-round")
        histogram = line_pair_round_histogram(
            root,
            limits=limits,
            point_orbits=point_orbits,
        )
        output = Path(request["histogram_output_path"])
        histogram.save(output)
        restored = load_line_pair_round_histogram(output)
        _require(
            restored.digest == histogram.digest
            and np.array_equal(restored.records, histogram.records),
            "saved exact histogram failed immediate round-trip validation",
        )
        record.update(
            {
                "evaluated": True,
                "histogram_artifact": _histogram_descriptor(output, histogram, request=request),
            }
        )
    watchdog.check()
    record["elapsed_seconds"] = time.perf_counter() - started
    record["peak_rss_bytes"] = _peak_rss_bytes()
    return record


def _worker_entry(request: dict[str, Any], output_path: str) -> None:
    destination = Path(output_path)
    try:
        with RSSWatchdog(
            cap_bytes=int(request["settings"]["max_rss_bytes"]),
            emergency_path=destination,
            request=request,
        ) as watchdog:
            result = _side_result(request, watchdog)
        status = "ok" if result.get("admitted") is True else "resource-refused"
        record: dict[str, object] = {
            "schema": SIDE_SCHEMA,
            "status": status,
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "candidate_sha256": request["candidate_sha256"],
            "burnside_top_file_sha256": request["burnside_top_file_sha256"],
            "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
            "result": result,
            "runtime": runtime_metadata(),
        }
    except BaseException as error:
        record = {
            "schema": SIDE_SCHEMA,
            "status": "error",
            "side": request.get("side"),
            "run_nonce": request.get("run_nonce"),
            "config_sha256": request.get("config_sha256"),
            "source_sha256": request.get("source_sha256"),
            "candidate_sha256": request.get("candidate_sha256"),
            "burnside_top_file_sha256": request.get("burnside_top_file_sha256"),
            "orbit_npz_file_sha256": request.get("orbit_npz_file_sha256"),
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "peak_rss_bytes": _peak_rss_bytes(),
        }
    atomic_write_json(destination, record)


def _valid_side_output(document: dict[str, Any], request: dict[str, Any]) -> bool:
    return bool(
        document.get("schema") == SIDE_SCHEMA
        and document.get("content_sha256") == content_sha256(document)
        and document.get("side") == request["side"]
        and document.get("run_nonce") == request["run_nonce"]
        and document.get("config_sha256") == request["config_sha256"]
        and document.get("source_sha256") == request["source_sha256"]
        and document.get("candidate_sha256") == request["candidate_sha256"]
        and document.get("burnside_top_file_sha256") == request["burnside_top_file_sha256"]
        and document.get("orbit_npz_file_sha256") == request["orbit_npz_file_sha256"]
    )


def _atomic_side_failure(
    output_path: Path,
    request: dict[str, Any],
    *,
    status: str,
    error: str,
    **extra: object,
) -> dict[str, Any]:
    record = {
        "schema": SIDE_SCHEMA,
        "status": status,
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "candidate_sha256": request["candidate_sha256"],
        "burnside_top_file_sha256": request["burnside_top_file_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "error": error,
        "runtime": runtime_metadata(),
        **extra,
    }
    atomic_write_json(output_path, record)
    return json.loads(output_path.read_text(encoding="utf-8"))


def _finished_worker(
    process: mp.Process,
    request: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    if not output_path.is_file():
        return _atomic_side_failure(
            output_path,
            request,
            status="worker-exit",
            error=f"child exited {process.exitcode} without an artifact",
            exitcode=process.exitcode,
        )
    try:
        document = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return _atomic_side_failure(
            output_path,
            request,
            status="invalid-worker-artifact",
            error=f"{type(error).__name__}: {error}",
        )
    if not _valid_side_output(document, request):
        return _atomic_side_failure(
            output_path,
            request,
            status="invalid-worker-artifact",
            error="side output failed content/source/config/candidate/input binding",
        )
    if document.get("status") == "ok":
        peak = document.get("result", {}).get("peak_rss_bytes")
        if type(peak) is not int or not 0 <= peak < request["settings"]["max_rss_bytes"]:
            return _atomic_side_failure(
                output_path,
                request,
                status="invalid-worker-artifact",
                error="successful side did not finish strictly below its RSS cap",
            )
    return document


def run_fresh_sides(
    requests: dict[str, dict[str, Any]],
    *,
    output_paths: dict[str, Path],
    timeout_seconds: int,
) -> dict[str, dict[str, Any]]:
    """Run exactly one isolated side child at a time, left then right."""

    _require(set(requests) == set(output_paths) == {"left", "right"}, "side set changed")
    context = mp.get_context("spawn")
    results: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        settings = requests[side]["settings"]
        parent_before = _peak_rss_bytes()
        _require(
            parent_before < settings["max_rss_bytes"],
            "parent reached the declared RSS cap before side launch",
        )
        _require(
            parent_before + settings["max_rss_bytes"] < WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "parent plus one configured child does not fit the strict one-GiB job envelope",
        )
        process = context.Process(
            target=_worker_entry,
            args=(requests[side], str(output_paths[side])),
            name=f"pair354-first-round-{side}",
        )
        process.start()
        started = time.monotonic()
        while process.is_alive() and time.monotonic() - started < timeout_seconds:
            process.join(timeout=0.25)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            results[side] = _atomic_side_failure(
                output_paths[side],
                requests[side],
                status="timeout",
                error=f"fresh side child exceeded {timeout_seconds:,} seconds",
            )
        else:
            results[side] = _finished_worker(process, requests[side], output_paths[side])
        _require(
            _peak_rss_bytes() < settings["max_rss_bytes"],
            "parent reached the declared RSS cap after side completion",
        )
    return results


def _promote_content_addressed_file(
    worker_path: Path, *, artifact_dir: Path, suffix: str
) -> dict[str, object]:
    _require(worker_path.is_file(), f"worker {suffix} artifact is missing")
    digest = file_sha256(worker_path)
    size = worker_path.stat().st_size
    artifact_dir.mkdir(parents=True, exist_ok=True)
    destination = artifact_dir / f"{digest}.{suffix}"
    if destination.is_file():
        _require(file_sha256(destination) == digest, f"stored {suffix} artifact is corrupted")
        _require(destination.stat().st_size == size, f"stored {suffix} size changed")
        worker_path.unlink()
    else:
        worker_path.replace(destination)
    return {"path": str(destination.resolve()), "file_sha256": digest, "bytes": size}


def promote_side_receipt(
    worker_path: Path, document: dict[str, Any], *, artifact_dir: Path
) -> dict[str, object]:
    on_disk = json.loads(worker_path.read_text(encoding="utf-8"))
    _require(on_disk == document, "side receipt changed before promotion")
    promoted = _promote_content_addressed_file(
        worker_path, artifact_dir=artifact_dir, suffix="json"
    )
    promoted.update({"schema": SIDE_SCHEMA, "content_sha256": document["content_sha256"]})
    return promoted


def promote_histogram_receipt(
    worker_path: Path, descriptor: dict[str, Any], *, artifact_dir: Path
) -> dict[str, object]:
    _require(
        worker_path.is_file()
        and file_sha256(worker_path) == descriptor.get("file_sha256")
        and worker_path.stat().st_size == descriptor.get("bytes"),
        "worker histogram changed before promotion",
    )
    restored = load_line_pair_round_histogram(worker_path)
    _require(restored.digest == descriptor.get("histogram_sha256"), "histogram digest changed")
    promoted = _promote_content_addressed_file(worker_path, artifact_dir=artifact_dir, suffix="npz")
    promoted.update(
        {
            "schema": HISTOGRAM_RECEIPT_SCHEMA,
            "histogram_sha256": descriptor["histogram_sha256"],
        }
    )
    return promoted


def _literal_row(row: tuple[int, ...] | None) -> dict[str, object] | None:
    if row is None:
        return None
    return {
        "signature": {
            "atomic": row[0],
            "left_degree": row[1],
            "right_degree": row[2],
            "common_neighbors": row[3],
        },
        "multiplicity": row[4],
    }


def exact_literal_comparison(
    left: LinePairRoundHistogram,
    right: LinePairRoundHistogram,
    *,
    candidate_sha256: str,
) -> dict[str, object]:
    """Compare canonical literal rows, explicitly excluding local colour IDs."""

    comparison = compare_line_pair_round_histograms(left, right)
    first = comparison.first_difference
    return {
        "method": "joint literal signature-and-multiplicity comparison",
        "uses_local_colour_identifiers": False,
        "candidate_sha256": candidate_sha256,
        "distinguished": comparison.distinguished,
        "reason": comparison.reason,
        "left_histogram_sha256": comparison.left_digest,
        "right_histogram_sha256": comparison.right_digest,
        "first_literal_difference": (
            None
            if first is None
            else {"left": _literal_row(first[0]), "right": _literal_row(first[1])}
        ),
        "conclusion": (
            "exact first-round pair-refinement separation"
            if comparison.distinguished
            else "no separation in the first exact pair-refinement round"
        ),
        "scope": (
            "positive separation certificate"
            if comparison.distinguished
            else "equal first-round histograms only; later rounds remain open"
        ),
    }


def _valid_runtime(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    required = {"python", "implementation", "platform", "machine", "hostname", "pid"}
    return set(value) == required and type(value.get("pid")) is int and value["pid"] > 0


def _valid_side_receipt(receipt: object, embedded: dict[str, Any]) -> bool:
    try:
        if not isinstance(receipt, dict) or set(receipt) != {
            "schema",
            "path",
            "file_sha256",
            "content_sha256",
            "bytes",
        }:
            return False
        digest = receipt["file_sha256"]
        path = Path(str(receipt["path"]))
        if (
            receipt["schema"] != SIDE_SCHEMA
            or not _is_sha256(digest)
            or receipt["content_sha256"] != embedded.get("content_sha256")
            or type(receipt["bytes"]) is not int
            or receipt["bytes"] <= 0
            or path.name != f"{digest}.json"
            or not path.is_file()
        ):
            return False
        payload = path.read_bytes()
        if len(payload) != receipt["bytes"] or sha256(payload).hexdigest() != digest:
            return False
        physical = json.loads(payload.decode("utf-8"))
        return physical == embedded and physical.get("content_sha256") == content_sha256(physical)
    except (KeyError, OSError, TypeError, UnicodeDecodeError, ValueError):
        return False


def _validated_histogram(
    receipt: object,
    descriptor: object,
    *,
    side: str,
    side_document: dict[str, Any],
    orbit_binding: dict[str, Any],
) -> LinePairRoundHistogram | None:
    try:
        descriptor_keys = {
            "schema",
            "side",
            "run_nonce",
            "config_sha256",
            "source_sha256",
            "candidate_sha256",
            "burnside_top_file_sha256",
            "orbit_npz_file_sha256",
            "artifact_format",
            "representation",
            "columns",
            "route",
            "root_order",
            "line_order",
            "orbit_count",
            "cross_records",
            "signature_count",
            "ordered_pair_multiplicity",
            "histogram_sha256",
            "file_sha256",
            "bytes",
        }
        receipt_keys = {
            "schema",
            "path",
            "file_sha256",
            "histogram_sha256",
            "bytes",
        }
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != descriptor_keys
            or not isinstance(receipt, dict)
            or set(receipt) != receipt_keys
        ):
            return None
        digest = descriptor["file_sha256"]
        path = Path(str(receipt["path"]))
        if (
            descriptor["schema"] != HISTOGRAM_DESCRIPTOR_SCHEMA
            or descriptor["side"] != side
            or descriptor["run_nonce"] != side_document["run_nonce"]
            or descriptor["config_sha256"] != side_document["config_sha256"]
            or descriptor["source_sha256"] != side_document["source_sha256"]
            or descriptor["candidate_sha256"] != side_document["candidate_sha256"]
            or descriptor["burnside_top_file_sha256"] != side_document["burnside_top_file_sha256"]
            or descriptor["orbit_npz_file_sha256"] != orbit_binding["file_sha256"]
            or descriptor["artifact_format"] != "ilg-tower/line-pair-round/v1"
            or descriptor["representation"]
            != "lexicographically sorted literal signature rows with multiplicity"
            or descriptor["columns"] != list(HISTOGRAM_COLUMNS)
            or descriptor["route"] != "orbits"
            or descriptor["root_order"] != orbit_binding["l3_order"]
            or descriptor["line_order"] != orbit_binding["target_order"]
            or descriptor["orbit_count"] != orbit_binding["orbit_count"]
            or descriptor["cross_records"] != 0
            or descriptor["ordered_pair_multiplicity"] != orbit_binding["target_order"] ** 2
            or not _is_sha256(descriptor["histogram_sha256"])
            or not _is_sha256(digest)
            or type(descriptor["bytes"]) is not int
            or descriptor["bytes"] <= 0
            or receipt["schema"] != HISTOGRAM_RECEIPT_SCHEMA
            or receipt["file_sha256"] != digest
            or receipt["histogram_sha256"] != descriptor["histogram_sha256"]
            or receipt["bytes"] != descriptor["bytes"]
            or path.name != f"{digest}.npz"
            or not path.is_file()
            or path.stat().st_size != descriptor["bytes"]
            or file_sha256(path) != digest
        ):
            return None
        histogram = load_line_pair_round_histogram(path)
        if (
            histogram.route != "orbits"
            or histogram.root_order != descriptor["root_order"]
            or histogram.line_order != descriptor["line_order"]
            or histogram.orbit_count != descriptor["orbit_count"]
            or histogram.cross_records != 0
            or histogram.signature_count != descriptor["signature_count"]
            or histogram.digest != descriptor["histogram_sha256"]
        ):
            return None
        return histogram
    except (KeyError, OSError, TypeError, ValueError):
        return None


def _valid_resource_admission(
    value: object, *, plan: dict[str, Any], settings: dict[str, Any]
) -> bool:
    if not isinstance(value, dict) or set(value) != {
        "observed_preflight_peak_rss_bytes",
        "rss_headroom_bytes",
        "estimated_launch_rss_bytes",
        "strict_rss_cap_bytes",
        "admitted",
    }:
        return False
    observed = value["observed_preflight_peak_rss_bytes"]
    if type(observed) is not int or observed < 0:
        return False
    return value == _resource_admission(plan, settings, observed_rss_bytes=observed)


def _valid_live_inputs(bindings: dict[str, Any]) -> bool:
    try:
        top = bindings["burnside_top"]
        path = Path(str(top["path"]))
        if (
            not path.is_file()
            or file_sha256(path) != top["file_sha256"]
            or json.loads(path.read_text(encoding="utf-8")).get("content_sha256")
            != top["content_sha256"]
        ):
            return False
        for side in ("left", "right"):
            orbit = bindings["orbit_npzs"][side]
            orbit_path = Path(str(orbit["path"]))
            if (
                not orbit_path.is_file()
                or file_sha256(orbit_path) != orbit["file_sha256"]
                or orbit_path.stat().st_size != orbit["bytes"]
            ):
                return False
        return True
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _terminal_sides_valid(
    sides: object,
    *,
    side_receipts: object,
    histogram_receipts: object,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source_sha256: str,
    candidate_sha256: str,
) -> tuple[bool, dict[str, LinePairRoundHistogram]]:
    histograms: dict[str, LinePairRoundHistogram] = {}
    try:
        if (
            not isinstance(sides, dict)
            or set(sides) != {"left", "right"}
            or not isinstance(side_receipts, dict)
            or set(side_receipts) != {"left", "right"}
            or not isinstance(histogram_receipts, dict)
            or set(histogram_receipts)
            != ({"left", "right"} if settings["mode"] == "evaluate" else set())
        ):
            return False, {}
        for side in ("left", "right"):
            document = sides[side]
            expected_keys = {
                "schema",
                "status",
                "side",
                "run_nonce",
                "config_sha256",
                "source_sha256",
                "candidate_sha256",
                "burnside_top_file_sha256",
                "orbit_npz_file_sha256",
                "result",
                "runtime",
                "content_sha256",
            }
            orbit_binding = bindings["orbit_npzs"][side]
            if (
                not isinstance(document, dict)
                or set(document) != expected_keys
                or document["schema"] != SIDE_SCHEMA
                or document["content_sha256"] != content_sha256(document)
                or document["status"] != "ok"
                or document["side"] != side
                or not isinstance(document["run_nonce"], str)
                or len(document["run_nonce"]) != 32
                or document["config_sha256"] != config_sha256
                or document["source_sha256"] != source_sha256
                or document["candidate_sha256"] != candidate_sha256
                or document["burnside_top_file_sha256"] != bindings["burnside_top"]["file_sha256"]
                or document["orbit_npz_file_sha256"] != orbit_binding["file_sha256"]
                or not _valid_runtime(document["runtime"])
                or not _valid_side_receipt(side_receipts[side], document)
            ):
                return False, {}
            result = document["result"]
            result_keys = {
                "mode",
                "route",
                "admitted",
                "evaluated",
                "orbit_input",
                "root",
                "point_orbits",
                "preflight",
                "resource_admission",
                "elapsed_seconds",
                "peak_rss_bytes",
            }
            if settings["mode"] == "evaluate":
                result_keys.add("histogram_artifact")
            if not isinstance(result, dict) or set(result) != result_keys:
                return False, {}
            root, orbits = _load_problem_from_binding(orbit_binding)
            plan = preflight_line_pair_round(
                root,
                limits=_limits(settings),
                point_orbits=orbits,
            ).to_dict()
            elapsed = result["elapsed_seconds"]
            peak = result["peak_rss_bytes"]
            if (
                result["mode"] != settings["mode"]
                or result["route"] != "orbits"
                or result["admitted"] is not True
                or result["evaluated"] is not (settings["mode"] == "evaluate")
                or result["orbit_input"] != orbit_binding
                or result["root"]
                != {
                    "vertices": root.order,
                    "edges": root.edge_count,
                    "endpoints_sha256": _endpoint_digest(root),
                }
                or result["point_orbits"] != orbits.orbit_count
                or result["preflight"] != plan
                or not _valid_resource_admission(
                    result["resource_admission"], plan=plan, settings=settings
                )
                or type(elapsed) not in {int, float}
                or not math.isfinite(float(elapsed))
                or not 0 <= elapsed < settings["timeout_seconds"]
                or type(peak) is not int
                or not 0 <= peak < settings["max_rss_bytes"]
            ):
                return False, {}
            if settings["mode"] == "evaluate":
                histogram = _validated_histogram(
                    histogram_receipts[side],
                    result["histogram_artifact"],
                    side=side,
                    side_document=document,
                    orbit_binding=orbit_binding,
                )
                if histogram is None:
                    return False, {}
                histograms[side] = histogram
        return True, histograms
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        LinePairRoundResourceError,
        Pair354FirstRoundError,
    ):
        return False, {}


def _exactness_record() -> dict[str, object]:
    return {
        "arithmetic": "integer counts only; no hashing or modular arithmetic",
        "pair_states_materialized": False,
        "symmetry_use": "one exact representative row weighted by each full-Aut orbit size",
        "signature_namespace": "joint literal tuple",
        "local_colour_identifiers_compared": False,
        "ordered_pair_coverage": "multiplicities sum to |V(L4)|^2 on each side",
    }


def _resource_envelope_record(
    sides: dict[str, Any],
    *,
    settings: dict[str, Any],
    parent_peak_rss_bytes: int,
) -> dict[str, object]:
    child_peaks = {side: int(sides[side]["result"]["peak_rss_bytes"]) for side in ("left", "right")}
    maximum_child_peak = max(child_peaks.values())
    combined_upper_bound = parent_peak_rss_bytes + maximum_child_peak
    return {
        "side_execution": "strictly sequential; at most one live side child",
        "maximum_live_side_children": 1,
        "declared_per_process_rss_cap_bytes": settings["max_rss_bytes"],
        "absolute_configurable_rss_cap_bytes": ABSOLUTE_RSS_CAP_BYTES,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "parent_final_peak_rss_bytes": parent_peak_rss_bytes,
        "child_final_peak_rss_bytes": child_peaks,
        "maximum_child_peak_rss_bytes": maximum_child_peak,
        "conservative_parent_plus_child_peak_bytes": combined_upper_bound,
        "parent_below_declared_cap": parent_peak_rss_bytes < settings["max_rss_bytes"],
        "children_below_declared_cap": all(
            value < settings["max_rss_bytes"] for value in child_peaks.values()
        ),
        "whole_job_envelope_passed": combined_upper_bound < WHOLE_JOB_RSS_BOUNDARY_BYTES,
    }


def _valid_resource_envelope(
    value: object,
    *,
    sides: dict[str, Any],
    settings: dict[str, Any],
) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "side_execution",
            "maximum_live_side_children",
            "declared_per_process_rss_cap_bytes",
            "absolute_configurable_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
            "parent_final_peak_rss_bytes",
            "child_final_peak_rss_bytes",
            "maximum_child_peak_rss_bytes",
            "conservative_parent_plus_child_peak_bytes",
            "parent_below_declared_cap",
            "children_below_declared_cap",
            "whole_job_envelope_passed",
        }:
            return False
        parent_peak = value["parent_final_peak_rss_bytes"]
        if type(parent_peak) is not int or parent_peak < 0:
            return False
        return value == _resource_envelope_record(
            sides,
            settings=settings,
            parent_peak_rss_bytes=parent_peak,
        ) and all(
            value[key] is True
            for key in (
                "parent_below_declared_cap",
                "children_below_declared_cap",
                "whole_job_envelope_passed",
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _cached_result_valid(
    document: dict[str, Any],
    *,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    candidate_sha256: str,
) -> bool:
    """Reopen every receipt and recompute all deterministic terminal semantics."""

    try:
        if (
            set(document)
            != {
                "schema",
                "status",
                "source",
                "source_sha256",
                "settings",
                "bindings",
                "config_sha256",
                "candidate_sha256",
                "sides",
                "side_receipts",
                "histogram_receipts",
                "comparison",
                "exactness",
                "resource_envelope",
                "runtime",
                "content_sha256",
            }
            or document.get("schema") != SCHEMA
            or document.get("content_sha256") != content_sha256(document)
            or document.get("status") != "ok"
            or document.get("source") != source
            or document.get("source_sha256") != source["sha256"]
            or document.get("settings") != settings
            or document.get("bindings") != bindings
            or document.get("config_sha256") != config_sha256
            or document.get("candidate_sha256") != candidate_sha256
            or document.get("exactness") != _exactness_record()
            or not _valid_runtime(document.get("runtime"))
            or not _valid_resource_envelope(
                document.get("resource_envelope"),
                sides=document.get("sides"),
                settings=settings,
            )
            or bindings.get("candidate") != _pair_round_candidate_certificate()
            or canonical_sha256(bindings["candidate"]) != candidate_sha256
            or canonical_sha256({"settings": settings, "bindings": bindings}) != config_sha256
            or not _valid_live_inputs(bindings)
        ):
            return False
        valid, histograms = _terminal_sides_valid(
            document.get("sides"),
            side_receipts=document.get("side_receipts"),
            histogram_receipts=document.get("histogram_receipts"),
            settings=settings,
            bindings=bindings,
            config_sha256=config_sha256,
            source_sha256=source["sha256"],
            candidate_sha256=candidate_sha256,
        )
        if not valid:
            return False
        comparison = (
            exact_literal_comparison(
                histograms["left"], histograms["right"], candidate_sha256=candidate_sha256
            )
            if settings["mode"] == "evaluate"
            else None
        )
        return document.get("comparison") == comparison
    except (KeyError, TypeError, ValueError, Pair354FirstRoundError):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--left-npz", type=Path)
    parser.add_argument("--right-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--max-rss-mb", type=int, default=DEFAULT_RSS_CAP_BYTES // 1024**2)
    parser.add_argument(
        "--rss-headroom-mb", type=int, default=DEFAULT_RSS_HEADROOM_BYTES // 1024**2
    )
    parser.add_argument("--max-payload-mb", type=int, default=DEFAULT_PAYLOAD_CAP_BYTES // 1024**2)
    parser.add_argument("--max-artifact-disk-mb", type=int, default=256)
    parser.add_argument(
        "--max-orbit-row-evaluations",
        type=int,
        default=DEFAULT_MAX_ORBIT_ROW_EVALUATIONS,
    )
    parser.add_argument("--target-chunk-records", type=int, default=262_144)
    parser.add_argument("--timeout-seconds", type=int, default=10_800)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive = (
        args.max_rss_mb,
        args.max_payload_mb,
        args.max_artifact_disk_mb,
        args.max_orbit_row_evaluations,
        args.target_chunk_records,
        args.timeout_seconds,
    )
    if any(value < 1 for value in positive) or args.rss_headroom_mb < 0:
        parser.error("resource limits must be positive; RSS headroom may be zero")
    if args.max_rss_mb * 1024**2 > ABSOLUTE_RSS_CAP_BYTES:
        parser.error("--max-rss-mb must be at most 960 MiB")
    if args.max_payload_mb * 1024**2 >= args.max_rss_mb * 1024**2:
        parser.error("--max-payload-mb must be below --max-rss-mb")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    # Parent validation avoids loading large arrays.  Each side child repeats
    # full coordinate/action/reachability validation for its selected NPZ.
    burnside = validate_burnside_input(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    candidate = _pair_round_candidate_certificate()
    candidate_sha256 = canonical_sha256(candidate)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "round": 1,
        "mode": "evaluate" if args.evaluate else "preflight",
        "side_execution": "sequential",
        "maximum_live_side_children": 1,
        "max_rss_bytes": args.max_rss_mb * 1024**2,
        "rss_headroom_bytes": args.rss_headroom_mb * 1024**2,
        "max_payload_bytes": args.max_payload_mb * 1024**2,
        "max_artifact_disk_bytes": args.max_artifact_disk_mb * 1024**2,
        "max_orbit_row_evaluations": args.max_orbit_row_evaluations,
        "target_chunk_records": args.target_chunk_records,
        "timeout_seconds": args.timeout_seconds,
        "expected_point_orbits": EXPECTED_POINT_ORBITS,
        "expected_row_evaluations": EXPECTED_ROW_EVALUATIONS,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
        "side_children_may_run_concurrently": False,
    }
    bindings = {
        "burnside_top": burnside.binding(),
        "orbit_npzs": {side: burnside.side(side).binding() for side in ("left", "right")},
        "candidate": candidate,
    }
    config = {"settings": settings, "bindings": bindings}
    config_sha256 = canonical_sha256(config)
    destination = args.output_dir / settings["mode"] / f"pair_{PAIR_INDEX:06d}.json"
    if destination.is_file() and not args.rerun:
        try:
            cached = json.loads(destination.read_text(encoding="utf-8"))
            if _cached_result_valid(
                cached,
                settings=settings,
                bindings=bindings,
                config_sha256=config_sha256,
                source=source,
                candidate_sha256=candidate_sha256,
            ):
                print(json.dumps({"status": "cached", "path": str(destination)}, sort_keys=True))
                return
        except (OSError, ValueError):
            pass

    worker_dir = args.output_dir / ".workers" / config_sha256
    requests: dict[str, dict[str, Any]] = {}
    output_paths: dict[str, Path] = {}
    histogram_worker_paths: dict[str, Path] = {}
    for side in ("left", "right"):
        nonce = uuid.uuid4().hex
        output_paths[side] = worker_dir / f"{side}-{nonce}.json"
        histogram_worker_paths[side] = worker_dir / f"{side}-{nonce}.histogram.npz"
        requests[side] = {
            "side": side,
            "run_nonce": nonce,
            "settings": settings,
            "config": config,
            "config_sha256": config_sha256,
            "source_sha256": source["sha256"],
            "candidate_sha256": candidate_sha256,
            "burnside_top_path": str(burnside.path),
            "burnside_top_file_sha256": burnside.file_sha256,
            "left_npz_path": str(burnside.side("left").path),
            "right_npz_path": str(burnside.side("right").path),
            "orbit_npz_file_sha256": burnside.side(side).descriptor["file_sha256"],
            "histogram_output_path": str(histogram_worker_paths[side].resolve()),
        }
    side_outputs = run_fresh_sides(
        requests,
        output_paths=output_paths,
        timeout_seconds=args.timeout_seconds,
    )
    side_receipts: dict[str, dict[str, object]] = {}
    histogram_receipts: dict[str, dict[str, object]] = {}
    for side in ("left", "right"):
        side_receipts[side] = promote_side_receipt(
            output_paths[side],
            side_outputs[side],
            artifact_dir=args.output_dir / "side_receipts",
        )
        result = side_outputs[side].get("result")
        descriptor = result.get("histogram_artifact") if isinstance(result, dict) else None
        if settings["mode"] == "evaluate" and isinstance(descriptor, dict):
            with suppress(OSError, Pair354FirstRoundError, ValueError):
                histogram_receipts[side] = promote_histogram_receipt(
                    histogram_worker_paths[side],
                    descriptor,
                    artifact_dir=args.output_dir / "histograms",
                )

    complete, histograms = _terminal_sides_valid(
        side_outputs,
        side_receipts=side_receipts,
        histogram_receipts=histogram_receipts,
        settings=settings,
        bindings=bindings,
        config_sha256=config_sha256,
        source_sha256=source["sha256"],
        candidate_sha256=candidate_sha256,
    )
    comparison = (
        exact_literal_comparison(
            histograms["left"], histograms["right"], candidate_sha256=candidate_sha256
        )
        if complete and settings["mode"] == "evaluate"
        else None
    )
    resource_envelope = None
    if complete:
        resource_envelope = _resource_envelope_record(
            side_outputs,
            settings=settings,
            parent_peak_rss_bytes=_peak_rss_bytes(),
        )
        complete = _valid_resource_envelope(
            resource_envelope,
            sides=side_outputs,
            settings=settings,
        )
    status = "ok" if complete else "error"
    report: dict[str, object] = {
        "schema": SCHEMA,
        "status": status,
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "bindings": bindings,
        "config_sha256": config_sha256,
        "candidate_sha256": candidate_sha256,
        "sides": side_outputs,
        "side_receipts": side_receipts,
        "histogram_receipts": histogram_receipts,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "resource_envelope": resource_envelope,
        "runtime": runtime_metadata(),
    }
    atomic_write_json(destination, report)
    print(json.dumps({"status": status, "path": str(destination)}, sort_keys=True))
    if status != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
