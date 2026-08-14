"""Production, artifact-only Q4 evaluator for BREC pair 354 at depth four.

Inputs are the audited full-automorphism Burnside top-level JSON and its two
content-addressed orbit NPZs.  Each NPZ directly supplies the L3 graph's edge
table (the L4 vertex coordinates) and the exact full-Aut labels,
representatives, and sizes.  This runner never loads the BREC object array and
never rebuilds the CFI graph or line tower.

The default mode is preflight.  ``--evaluate`` is explicit and evaluates each
mate in a fresh spawned child under a hard RSS watchdog and parent timeout.
The optional radius-six ball pass is diagnostic and fail-fast; it selects the
local evaluator only when every representative ball is uncensored, otherwise
the exact batched global evaluator is selected deterministically.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import resource
import sys
import tempfile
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
from experiments.brec.audit_pair354_beta9_candidate import (
    DEFAULT_OUTPUT as CANDIDATE_OUTPUT,
)
from experiments.brec.audit_pair354_beta9_candidate import (
    audit as audit_q4_candidate,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    FULL_AUT_ORDER,
    ORBIT_NPZ_SCHEMA,
    _validate_orbit_npz,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SCHEMA as BURNSIDE_SCHEMA,
)
from experiments.brec.audit_pair354_full_aut_burnside import (
    SIDE_SCHEMA as BURNSIDE_SIDE_SCHEMA,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256
from ilg_tower.graphs import IndexedGraph
from ilg_tower.line_hom_column import (
    Q4_CIRCUIT_SHA256,
    LineHomColumnLimits,
    LineHomColumnResourceError,
    _contribution_digest,
    _endpoint_digest,
    _validate_modulus,
    evaluate_line_hom_columns,
    preflight_line_hom_columns,
)
from ilg_tower.line_hom_local import (
    LineBallLimits,
    LineBallProfile,
    _validate_profile,
    evaluate_line_hom_columns_local,
    preflight_line_radius_six_balls,
)
from ilg_tower.line_pair_round import LinePointOrbits

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
EXPECTED_L3_ORDER = 19_926
EXPECTED_L4_ORDER = 400_110
SCHEMA = "ilg-tower-brec-pair354-q4-full-aut-evaluation-v2"
SIDE_SCHEMA = "ilg-tower-brec-pair354-q4-full-aut-side-v2"
CONTRIBUTION_SCHEMA = "ilg-tower-brec-pair354-q4-orbit-contributions-v1"
R3_SCHEMA = "ilg-tower-brec-exact-aligned-stability-v1"
DEFAULT_BURNSIDE_TOP = Path("results/brec_pair354_full_aut_burnside/execute/pair_000354.json")
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_q4_full_aut")
DEFAULT_MODULUS = 524_287
ABSOLUTE_RSS_CAP_BYTES = 960 * 1024**2
DEFAULT_RSS_CAP_BYTES = 896 * 1024**2
PINNED_BURNSIDE_TOP_FILE_SHA256 = "7f601f5fe4f6b039e762c3c2a5d76c0b0f11d96cdcc430b182879e1d99a2dcd0"
PINNED_BURNSIDE_TOP_CONTENT_SHA256 = (
    "4f7435b727b0ae95675024b664a9dd9ff9c358ca7f4c1ad899dbff14c514b5da"
)
PINNED_ORBIT_BINDINGS = {
    "left": {
        "file_sha256": "d31198c29d9c85026e69ad8b0ac4e71bdabf1147af36f6ec65f90d3d6ec5d2a5",
        "orbit_count": 1_061,
        "partition_sha256": "ff92e816fd6a04728e8a92c9b84074217b663b8f3e8ea6be782c7d4bdf956f98",
        "coordinate_sha256": "309ff7650cf6a2959b58cd7a9b71a16440cc574c27d5a284e65308546859f163",
        "target_graph_sha256": "fd5461d2530ebd173739006539afc89c7e8efe06602c7faedbf6e844da4f8258",
        "l4_vertex_endpoints_sha256": (
            "9b1148aa8b4b48c04851286880bfed1497086fcb18a4b942461e5109c611c717"
        ),
    },
    "right": {
        "file_sha256": "14ea703486598207cdd1da74cfcfe8611d390372b07782a936bed2099a99a374",
        "orbit_count": 1_061,
        "partition_sha256": "b7c8cb29f81ee24d1b80c5e56747b0d3cf0e5a6d196199662396691c0f464d1e",
        "coordinate_sha256": "d35ed9cc79519de3b7d042236e0ad1d7fa403fbd21e298486b597cb17b28fcb7",
        "target_graph_sha256": "0f04260e400924be08af5573f6f8276ab76ff19c851f216a5659a29551704de0",
        "l4_vertex_endpoints_sha256": (
            "2487def9b742edc73c855be6aaa08afa663886d0f4e3887fc57037a1e07dbe13"
        ),
    },
}
PINNED_R3_FILE_SHA256 = "896d79caca2fa0aedb19c8de0e87e231d42605e9222fd5c7cb0822ac15f67c62"
PINNED_R3_CONTENT_SHA256 = "e7cb3db74a5e2506cf47d4ec9245c6fc912d60dbd34a890d877b9eca6ba9afc9"
PINNED_R3_SOURCE_SHA256 = "5aa2be9e2266c2cb60980985dd7cee09e72b42f0fa2fc71e4ef02dc9a78c04c8"
PINNED_R3_CONFIG_SHA256 = "b0d6cb1cc5bf5d9cc3e55625c14c18cdc9cf582b5f00ed2986eb50ee98889c7d"
PINNED_R3_PLAN_SHA256 = "92c377e9e2b5807780a40459b2df52a7009cc8faaa4139dcd1c4468d76265a3b"
PINNED_R3_NESTED_SHA256 = {
    "settings": "e614fc1dae96cf6c2919a6eb32d705b4967b825988f46df0c9721b7c4cb4e161",
    "plans": "2822d8866ee681c904ed0e08537526775a3e3a5a63c705e5133974ebc07e1516",
    "candidate_colors": "dace4ac88d78bee4409c39fccae1443af3fb33d315d69b581185fff02f6edf86",
    "roots": "5f772c587084c06727933c6f1cd18242b0fc1dcffb1b5a42980d1610ccfe6f55",
    "preflight": "327e9a3302771bef8dae60e99d320311c7ecadbfe1f80b331acfed03e0e12808",
    "comparison": "d0e85313b525128375705216fb786742d51494f5c69193cbc78c9545ace597a0",
}
PINNED_R3_CHECKPOINT_JSON = Path(
    "results/brec_exact_aligned_stability_pair354_r3/checkpoints/pair_000354/colors_round_006.json"
)
PINNED_R3_CHECKPOINT_JSON_FILE_SHA256 = (
    "eed4b6ae0c3c6948edb88ba80093448366df1ee5501c981ea7933ceb046ed63b"
)
PINNED_R3_CHECKPOINT_CONTENT_SHA256 = (
    "30329ea84ad41de041bf576f24dd406c563786e2cd94a0a4dbfbb7056599e7ae"
)
PINNED_R3_CHECKPOINT_NPZ_FILE_SHA256 = (
    "0a1d5fe133f28197bb4c2c219397f8b0a247c8f88da5b865c9df2dfd4e76684c"
)
PINNED_R3_PROGRESS_JSON_FILE_SHA256 = (
    "c6c570f0e2461037869e2e47dedbb753af1e835e6e696219e963408e6f4752b6"
)
PINNED_R3_PROGRESS_CONTENT_SHA256 = (
    "350fc16dcfad86f2ae8f83127f8e94f35e767f1e40d135a084e3a6c18e8d52d6"
)
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_local.py",
)
GLOBAL_PREFLIGHT_KEYS = frozenset(
    {
        "root_vertices",
        "root_edges",
        "line_vertices",
        "point_orbits",
        "modulus",
        "backend",
        "workers",
        "batch_size",
        "column_batches",
        "q_block_matvecs_per_batch",
        "q_block_matvecs",
        "scalar_equivalent_q_matvecs",
        "full_edge_scans_per_batch",
        "full_edge_scans",
        "scanned_edge_records",
        "edge_column_updates",
        "input_payload_bytes",
        "sparse_operator_retained_bytes",
        "sparse_build_peak_extra_bytes",
        "worker_workspace_bytes",
        "contribution_payload_bytes",
        "estimated_additional_peak_payload_bytes",
        "estimated_peak_payload_bytes",
        "observed_process_peak_rss_bytes",
        "estimated_launch_rss_bytes",
        "admitted",
        "rejection_reasons",
        "circuit_sha256",
    }
)


class Pair354Q4EvaluationError(RuntimeError):
    """A source, artifact, resource, worker, or exactness contract failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354Q4EvaluationError(message)


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_contribution_vector(
    path: Path,
    contributions: np.ndarray,
    *,
    request: dict[str, Any],
    modulus: int,
) -> dict[str, object]:
    values = np.asarray(contributions)
    _require(values.ndim == 1 and values.dtype.kind in {"i", "u"}, "bad contribution vector")
    if values.dtype.kind == "i":
        _require(not values.size or int(values.min()) >= 0, "negative contribution")
    normalized = np.asarray(values, dtype="<u8", order="C")
    _require(
        not normalized.size or int(normalized.max()) < modulus,
        "contribution is not reduced modulo the declared prime",
    )
    payload = normalized.tobytes(order="C")
    _atomic_write_bytes(path, payload)
    digest = sha256(payload).hexdigest()
    return {
        "schema": CONTRIBUTION_SCHEMA,
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "candidate_sha256": request["candidate_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "circuit_sha256": Q4_CIRCUIT_SHA256,
        "modulus": modulus,
        "representation": "raw representative contributions in orbit order",
        "dtype": "<u8",
        "length": len(normalized),
        "bytes": len(payload),
        "file_sha256": digest,
        "content_sha256": digest,
    }


def _q4_candidate_certificate() -> dict[str, object]:
    candidate_audit = audit_q4_candidate()
    candidate = candidate_audit["candidate"]
    final_state = candidate["states"][-1]
    decomposition = candidate["final_tree_decomposition"]
    circuit = candidate["final_matrix_circuit"]
    audit_digest = canonical_sha256(candidate_audit)
    artifact_path = REPO_ROOT / CANDIDATE_OUTPUT
    persisted = json.loads(artifact_path.read_text(encoding="utf-8"))
    _require(
        persisted.get("content_sha256") == content_sha256(persisted) == audit_digest,
        "persisted Q4 candidate does not match its live exact audit",
    )
    _require(decomposition.get("width") == 2, "Q4 candidate decomposition is not width two")
    _require(
        final_state.get("edge_list_sha256")
        == canonical_sha256(tuple(tuple(edge) for edge in final_state["edge_list"])),
        "Q4 edge-list digest changed",
    )
    _require(
        final_state.get("edges") == len(final_state["edge_list"]),
        "Q4 edge count disagrees with its explicit edge list",
    )
    _require(
        _is_sha256(decomposition.get("certificate_sha256")),
        "Q4 decomposition certificate digest is invalid",
    )
    pullback = circuit.get("predecessor_power_pullback")
    _require(isinstance(pullback, dict), "Q4 predecessor circuit is missing")
    _require(
        pullback.get("needed_polynomials")
        == {
            "P2": "t-4",
            "P6": "t^5-12t^4+60t^3-160t^2+240t-192",
        },
        "Q4 predecessor polynomials changed",
    )
    return {
        "candidate_schema": candidate_audit["schema"],
        "candidate_artifact_path": str(CANDIDATE_OUTPUT),
        "candidate_artifact_file_sha256": file_sha256(artifact_path),
        "candidate_audit_content_sha256": audit_digest,
        "q4_edge_list_sha256": final_state["edge_list_sha256"],
        "q4_vertices": final_state["vertices"],
        "q4_edges": final_state["edges"],
        "q4_edge_list": final_state["edge_list"],
        "treewidth_upper_bound": decomposition["width"],
        "tree_decomposition_certificate_sha256": decomposition["certificate_sha256"],
        "candidate_circuit_record_sha256": canonical_sha256(circuit),
        "core_circuit_sha256": Q4_CIRCUIT_SHA256,
    }


def _validate_source_record(document: dict[str, Any], *, label: str) -> None:
    source = document.get("source")
    _require(isinstance(source, dict), f"{label} source manifest is missing")
    files = source.get("files")
    _require(isinstance(files, dict), f"{label} source file map is missing")
    _require(
        bool(files)
        and all(
            isinstance(name, str) and name and _is_sha256(digest) for name, digest in files.items()
        ),
        f"{label} source file bindings are invalid",
    )
    _require(source.get("sha256") == canonical_sha256(files), f"{label} source digest is invalid")
    _require(document.get("source_sha256") == source["sha256"], f"{label} source binding changed")


def validate_r3_lower_bound(path: Path) -> dict[str, object]:
    """Validate and summarize an optional exact depth-three nonseparation record."""

    document = json.loads(path.read_text(encoding="utf-8"))
    _require(file_sha256(path) == PINNED_R3_FILE_SHA256, "r3 pinned file digest changed")
    _require(
        set(document)
        == {
            "schema",
            "dataset_sha256",
            "source",
            "source_sha256",
            "config_sha256",
            "plan_coordinate_sha256",
            "settings",
            "result",
            "exactness",
            "content_sha256",
        },
        "r3 top-level structure changed",
    )
    _require(document.get("schema") == R3_SCHEMA, "r3 lower-bound schema changed")
    _require(
        document.get("content_sha256") == content_sha256(document) == PINNED_R3_CONTENT_SHA256,
        "r3 content digest changed",
    )
    _validate_source_record(document, label="r3 lower-bound")
    _require(
        document["source_sha256"] == PINNED_R3_SOURCE_SHA256,
        "r3 historical source binding changed",
    )
    settings = document.get("settings")
    _require(isinstance(settings, dict), "r3 settings are missing")
    _require(
        canonical_sha256(settings) == PINNED_R3_NESTED_SHA256["settings"],
        "r3 settings changed",
    )
    _require(
        document.get("config_sha256")
        == canonical_sha256(
            {
                "schema": R3_SCHEMA,
                "dataset_sha256": BREC_ARTIFACT_SHA256,
                "source_sha256": document["source_sha256"],
                "settings": settings,
            }
        ),
        "r3 config digest changed",
    )
    _require(
        document["config_sha256"] == PINNED_R3_CONFIG_SHA256,
        "r3 pinned config changed",
    )
    _require(settings.get("index") == PAIR_INDEX, "r3 settings are not for pair 354")
    _require(settings.get("depth") == 3, "r3 settings are not for depth three")
    _require(document.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "r3 dataset digest changed")
    result = document.get("result")
    _require(isinstance(result, dict), "r3 result is missing")
    _require(
        set(result)
        == {
            "index",
            "category",
            "subcategory",
            "depth",
            "plan_coordinate_sha256",
            "left_root",
            "right_root",
            "plans",
            "preflight",
            "candidate_colors",
            "comparison",
            "peak_rss_bytes",
            "elapsed_seconds",
            "runtime",
        },
        "r3 result structure changed",
    )
    comparison = result.get("comparison")
    _require(isinstance(comparison, dict), "r3 comparison is missing")
    _require(result.get("index") == PAIR_INDEX, "r3 record is not pair 354")
    _require(result.get("depth") == 3, "lower-bound record is not depth three")
    _require(
        result.get("category") == "CFI" and result.get("subcategory") == "CFI_4WL",
        "r3 category changed",
    )
    plan_digest = document.get("plan_coordinate_sha256")
    _require(plan_digest == PINNED_R3_PLAN_SHA256, "r3 plan-coordinate digest changed")
    _require(
        result.get("plan_coordinate_sha256") == plan_digest,
        "r3 result is not bound to the declared plan coordinates",
    )
    roots = {"left": result.get("left_root"), "right": result.get("right_root")}
    _require(
        canonical_sha256(roots) == PINNED_R3_NESTED_SHA256["roots"],
        "r3 roots changed",
    )
    _require(
        roots
        == {
            "left": {
                "vertices": 136,
                "edges": 378,
                "endpoints_sha256": (
                    "c40a8ffa90429779458f6bd9101e51301c82512916d8b70d24bf8379d662e964"
                ),
            },
            "right": {
                "vertices": 136,
                "edges": 378,
                "endpoints_sha256": (
                    "bf2fe159bdd7b78b874c8c2aaef75757f4ef7af57cc2287b88bd790494d19169"
                ),
            },
        },
        "r3 root coordinates changed",
    )
    plans = result.get("plans")
    _require(
        isinstance(plans, dict)
        and set(plans) == {"left", "right"}
        and canonical_sha256(plans) == PINNED_R3_NESTED_SHA256["plans"],
        "r3 orbital plans changed",
    )
    for side in ("left", "right"):
        plan = plans[side]
        _require(
            isinstance(plan, dict)
            and set(plan)
            == {
                "predecessor_vertices",
                "carrier_vertices",
                "automorphism_group_order",
                "carrier_vertex_orbits",
                "ordered_pair_orbitals",
                "ordered_pair_weight_sum",
                "preflight_seconds",
            }
            and plan["predecessor_vertices"] == 1_974
            and plan["carrier_vertices"] == 19_926
            and plan["automorphism_group_order"] == 18_432
            and plan["carrier_vertex_orbits"] == 86
            and plan["ordered_pair_orbitals"] == 282_746
            and plan["ordered_pair_weight_sum"] == 19_926**2
            and type(plan["preflight_seconds"]) in {int, float}
            and np.isfinite(plan["preflight_seconds"])
            and plan["preflight_seconds"] >= 0,
            f"r3 {side} orbital plan is invalid",
        )
    preflight = result.get("preflight")
    _require(
        isinstance(preflight, dict)
        and canonical_sha256(preflight) == PINNED_R3_NESTED_SHA256["preflight"],
        "r3 preflight changed",
    )
    streamed = preflight.get("streamed")
    _require(
        isinstance(streamed, dict)
        and set(streamed)
        == {
            "joint_orbitals",
            "joint_replacement_cells_per_pass",
            "orbital_metadata_bytes",
            "transporter_bytes",
            "stream_relation_bytes",
            "fingerprint_workspace_bytes",
            "signature_cache_cap_bytes",
            "batch_workspace_bytes",
            "estimated_working_set_bytes",
        }
        and streamed["joint_orbitals"] == 2 * 282_746
        and streamed["joint_replacement_cells_per_pass"] == 565_492 * 19_926
        and streamed["estimated_working_set_bytes"]
        == sum(
            streamed[key]
            for key in (
                "orbital_metadata_bytes",
                "transporter_bytes",
                "stream_relation_bytes",
                "fingerprint_workspace_bytes",
                "signature_cache_cap_bytes",
                "batch_workspace_bytes",
            )
        )
        and preflight["estimated_peak_with_headroom_bytes"]
        == streamed["estimated_working_set_bytes"]
        + preflight["exact_sort_scratch_bytes"]
        + preflight["fixed_rss_headroom_bytes"]
        and preflight["rss_cap_bytes"] == settings["rss_cap_bytes"]
        and preflight["within_cap"] is True
        and preflight["estimated_peak_with_headroom_bytes"] < preflight["rss_cap_bytes"],
        "r3 preflight arithmetic is invalid",
    )
    candidate = result.get("candidate_colors")
    _require(
        isinstance(candidate, dict)
        and set(candidate)
        == {
            "color_count",
            "refinements",
            "checkpoint_content_sha256",
            "left_sha256",
            "right_sha256",
        }
        and canonical_sha256(candidate) == PINNED_R3_NESTED_SHA256["candidate_colors"]
        and candidate["color_count"] == 282_746
        and candidate["refinements"] == 6
        and candidate["checkpoint_content_sha256"] == PINNED_R3_CHECKPOINT_CONTENT_SHA256,
        "r3 candidate-color evidence changed",
    )
    _require(
        comparison.get("status") == "exact_nonseparation", "r3 status is not exact nonseparation"
    )
    _require(comparison.get("stable") is True, "r3 exact partition is not stable")
    _require(comparison.get("distinguished") is False, "r3 record distinguishes the pair")
    _require(
        comparison.get("exact_positive_certificate") is False,
        "r3 record contains a contradictory positive certificate",
    )
    _require(
        set(comparison)
        == {
            "status",
            "stable",
            "distinguished",
            "exact_positive_certificate",
            "colors_compared",
            "signature_chain_sha256",
            "elapsed_seconds",
        }
        and canonical_sha256(comparison) == PINNED_R3_NESTED_SHA256["comparison"]
        and comparison["colors_compared"] == candidate["color_count"]
        and comparison["signature_chain_sha256"]
        == "48ad708a48a89f034c749b24ff2bcbe12c6d6f6907d68dc3ef26cb2626ab3537"
        and type(comparison["elapsed_seconds"]) in {int, float}
        and np.isfinite(comparison["elapsed_seconds"])
        and comparison["elapsed_seconds"] >= 0,
        "r3 comparison evidence changed",
    )
    _require(
        _valid_runtime(result.get("runtime"))
        and type(result.get("elapsed_seconds")) in {int, float}
        and np.isfinite(result["elapsed_seconds"])
        and result["elapsed_seconds"] >= comparison["elapsed_seconds"]
        and type(result.get("peak_rss_bytes")) is int
        and 0 <= result["peak_rss_bytes"] < settings["rss_cap_bytes"],
        "r3 runtime envelope is invalid",
    )
    checkpoint_path = REPO_ROOT / PINNED_R3_CHECKPOINT_JSON
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    _require(
        file_sha256(checkpoint_path) == PINNED_R3_CHECKPOINT_JSON_FILE_SHA256
        and checkpoint.get("content_sha256")
        == content_sha256(checkpoint)
        == PINNED_R3_CHECKPOINT_CONTENT_SHA256,
        "r3 terminal checkpoint JSON changed",
    )
    _require(
        set(checkpoint)
        == {
            "schema",
            "dataset_sha256",
            "source_sha256",
            "config_sha256",
            "plan_coordinate_sha256",
            "refinements",
            "color_count",
            "candidate_stable",
            "left_shape",
            "right_shape",
            "left_sha256",
            "right_sha256",
            "npz_path",
            "npz_sha256",
            "trace",
            "content_sha256",
        }
        and checkpoint["schema"] == "ilg-tower-brec-aligned-colors-checkpoint-v1"
        and checkpoint["dataset_sha256"] == BREC_ARTIFACT_SHA256
        and checkpoint["source_sha256"] == PINNED_R3_SOURCE_SHA256
        and checkpoint["config_sha256"] == PINNED_R3_CONFIG_SHA256
        and checkpoint["plan_coordinate_sha256"] == PINNED_R3_PLAN_SHA256
        and checkpoint["refinements"] == 6
        and checkpoint["color_count"] == 282_746
        and checkpoint["candidate_stable"] is True
        and checkpoint["left_shape"] == checkpoint["right_shape"] == [282_746]
        and checkpoint["left_sha256"] == candidate["left_sha256"]
        and checkpoint["right_sha256"] == candidate["right_sha256"]
        and checkpoint["npz_path"] == "colors_round_006.npz"
        and checkpoint["npz_sha256"] == PINNED_R3_CHECKPOINT_NPZ_FILE_SHA256,
        "r3 terminal checkpoint structure changed",
    )
    trace = checkpoint["trace"]
    expected_counts = (3, 428, 55_791, 276_605, 282_744, 282_746, 282_746)
    _require(isinstance(trace, list) and len(trace) == 6, "r3 refinement trace changed")
    for index, item in enumerate(trace, start=1):
        _require(
            isinstance(item, dict)
            and set(item)
            == {
                "candidate_stable",
                "fingerprint_singletons",
                "input_colors",
                "left_histogram",
                "output_colors",
                "refinements_applied",
                "right_histogram",
                "seconds",
            }
            and item["refinements_applied"] == index
            and item["input_colors"] == expected_counts[index - 1]
            and item["output_colors"] == expected_counts[index]
            and item["candidate_stable"] is (index == 6)
            and item["fingerprint_singletons"] == 0
            and item["left_histogram"] == item["right_histogram"]
            and item["left_histogram"]["nonzero_colors"] == expected_counts[index - 1]
            and item["left_histogram"]["ordered_pairs"] == 19_926**2
            and _is_sha256(item["left_histogram"].get("sha256"))
            and type(item["seconds"]) in {int, float}
            and np.isfinite(item["seconds"])
            and item["seconds"] >= 0,
            "r3 refinement trace is invalid",
        )
    checkpoint_npz = checkpoint_path.with_suffix(".npz")
    _require(
        file_sha256(checkpoint_npz) == PINNED_R3_CHECKPOINT_NPZ_FILE_SHA256,
        "r3 checkpoint NPZ changed",
    )
    with np.load(checkpoint_npz, allow_pickle=False) as archive:
        _require(set(archive.files) == {"left", "right"}, "r3 checkpoint arrays changed")
        left = np.asarray(archive["left"])
        right = np.asarray(archive["right"])
    _require(
        left.dtype == right.dtype == np.dtype(np.uint32)
        and left.shape == right.shape == (282_746,)
        and np.array_equal(np.sort(left), np.arange(282_746, dtype=np.uint32))
        and np.array_equal(np.sort(right), np.arange(282_746, dtype=np.uint32)),
        "r3 checkpoint colors are not exact permutations",
    )
    progress_path = checkpoint_path.parent / "exact_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    _require(
        file_sha256(progress_path) == PINNED_R3_PROGRESS_JSON_FILE_SHA256
        and progress.get("content_sha256")
        == content_sha256(progress)
        == PINNED_R3_PROGRESS_CONTENT_SHA256
        and set(progress)
        == {
            "schema",
            "dataset_sha256",
            "source_sha256",
            "config_sha256",
            "plan_coordinate_sha256",
            "colors_record_sha256",
            "next_color",
            "signature_chain_sha256",
            "peak_rss_bytes",
            "elapsed_seconds",
            "content_sha256",
        }
        and progress["schema"] == "ilg-tower-brec-aligned-stability-progress-v1"
        and progress["dataset_sha256"] == BREC_ARTIFACT_SHA256
        and progress["source_sha256"] == PINNED_R3_SOURCE_SHA256
        and progress["config_sha256"] == PINNED_R3_CONFIG_SHA256
        and progress["plan_coordinate_sha256"] == PINNED_R3_PLAN_SHA256
        and progress["colors_record_sha256"] == PINNED_R3_CHECKPOINT_CONTENT_SHA256
        and progress["next_color"] == 282_746
        and progress["signature_chain_sha256"] == comparison["signature_chain_sha256"]
        and progress["peak_rss_bytes"] == result["peak_rss_bytes"]
        and type(progress["elapsed_seconds"]) in {int, float}
        and np.isfinite(progress["elapsed_seconds"])
        and progress["elapsed_seconds"] >= 0,
        "r3 exact-progress binding changed",
    )
    return {
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "content_sha256": document["content_sha256"],
        "source_sha256": document["source_sha256"],
        "config_sha256": document["config_sha256"],
        "dataset_sha256": document["dataset_sha256"],
        "plan_coordinate_sha256": plan_digest,
        "status": comparison["status"],
        "stable": True,
        "depth": 3,
        "index": PAIR_INDEX,
    }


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
        return next(item for item in self.sides if item.side == name)

    def binding(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "file_sha256": self.file_sha256,
            "content_sha256": self.document["content_sha256"],
            "source_sha256": self.document["source_sha256"],
            "config_sha256": self.document["config_sha256"],
            "dataset_sha256": self.document["dataset_sha256"],
        }


def _resolve_npz_path(
    top: dict[str, Any],
    *,
    side: str,
    override: Path | None,
) -> Path:
    if override is not None:
        return override.resolve()
    record = top["orbit_artifacts"][side]
    return Path(str(record["path"])).resolve()


def validate_burnside_input(
    path: Path,
    *,
    left_npz: Path | None = None,
    right_npz: Path | None = None,
    expected_l3_order: int = EXPECTED_L3_ORDER,
    expected_l4_order: int = EXPECTED_L4_ORDER,
    validate_npz_payloads: bool = True,
    npz_payload_side: str | None = None,
) -> BurnsideInput:
    """Validate the top artifact and both promoted full-Aut NPZ contracts."""

    _require(
        npz_payload_side in {None, "left", "right"},
        "NPZ payload validation side must be left, right, or omitted",
    )

    document = json.loads(path.read_text(encoding="utf-8"))
    _require(document.get("schema") == BURNSIDE_SCHEMA, "Burnside top schema changed")
    _require(
        document.get("content_sha256") == content_sha256(document), "Burnside top content changed"
    )
    _validate_source_record(document, label="Burnside top")
    settings = document.get("settings")
    _require(isinstance(settings, dict), "Burnside settings are missing")
    _require(document.get("config_sha256") == canonical_sha256(settings), "Burnside config changed")
    _require(settings.get("pair_index") == PAIR_INDEX, "Burnside top is not pair 354")
    _require(settings.get("depth") == DEPTH, "Burnside top is not depth four")
    _require(settings.get("mode") == "execute", "Burnside top is not an execute artifact")
    _require(
        settings.get("parent_loads_brec_object_array") is False,
        "Burnside parent dataset-access contract changed",
    )
    _require(
        settings.get("fresh_process_per_side") is True,
        "Burnside fresh-process contract changed",
    )
    _require(document.get("status") == "ok", "Burnside execute artifact is not successful")
    _require(
        document.get("dataset_sha256") == BREC_ARTIFACT_SHA256, "Burnside dataset binding changed"
    )
    manifest_file_sha256 = document.get("manifest_file_sha256")
    manifest_content_sha256 = document.get("manifest_content_sha256")
    _require(_is_sha256(manifest_file_sha256), "Burnside manifest file digest is invalid")
    _require(_is_sha256(manifest_content_sha256), "Burnside manifest content digest is invalid")
    controls = document.get("controls")
    required_controls = (
        "complete",
        "same_L4_size",
        "expected_L4_size_both_sides",
        "expected_root_size_both_sides",
        "full_automorphism_group_order_both_sides",
        "cycle_group_order_both_sides",
        "full_target_point_orbits_directly_checked_both_sides",
        "full_point_partition_exported_both_sides",
        "cycle_target_point_orbits_both_sides",
        "cycle_target_pair_orbits_both_sides",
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
        _require(isinstance(side_document, dict), f"{side} Burnside side record is invalid")
        _require(
            side_document.get("schema") == BURNSIDE_SIDE_SCHEMA,
            f"{side} Burnside side schema changed",
        )
        _require(
            side_document.get("content_sha256") == content_sha256(side_document),
            f"{side} Burnside side content changed",
        )
        _require(side_document.get("status") == "ok", f"{side} Burnside side is not successful")
        _require(side_document.get("side") == side, f"{side} Burnside side label changed")
        _require(
            side_document.get("source_sha256") == document["source_sha256"]
            and side_document.get("config_sha256") == document["config_sha256"],
            f"{side} Burnside source/config binding changed",
        )
        _require(
            side_document.get("manifest_file_sha256") == manifest_file_sha256
            and side_document.get("manifest_content_sha256") == manifest_content_sha256,
            f"{side} Burnside manifest binding changed",
        )
        result = side_document.get("result")
        _require(isinstance(result, dict), f"{side} Burnside result is missing")
        descriptor = result.get("full_automorphism_orbit_artifact")
        _require(isinstance(descriptor, dict), f"{side} orbit descriptor is missing")
        metadata = descriptor.get("metadata")
        _require(isinstance(metadata, dict), f"{side} orbit metadata is missing")
        promoted_record = promoted[side]
        _require(isinstance(promoted_record, dict), f"{side} promoted artifact is invalid")
        _require(
            promoted_record.get("file_sha256") == descriptor.get("file_sha256")
            and promoted_record.get("bytes") == descriptor.get("bytes"),
            f"{side} promoted NPZ does not match its side descriptor",
        )
        npz_path = _resolve_npz_path(document, side=side, override=override)
        _require(npz_path.is_file(), f"{side} orbit NPZ is missing")
        _require(
            file_sha256(npz_path) == descriptor.get("file_sha256"), f"{side} NPZ digest changed"
        )
        _require(npz_path.stat().st_size == descriptor.get("bytes"), f"{side} NPZ size changed")
        if validate_npz_payloads and npz_payload_side in {None, side}:
            _validate_orbit_npz(npz_path, descriptor)
            gc.collect()
        _require(metadata.get("schema") == ORBIT_NPZ_SCHEMA, f"{side} orbit schema changed")
        _require(metadata.get("side") == side, f"{side} orbit metadata label changed")
        _require(
            metadata.get("run_nonce") == side_document.get("run_nonce"), f"{side} run nonce changed"
        )
        _require(
            metadata.get("source_sha256") == document["source_sha256"]
            and metadata.get("config_sha256") == document["config_sha256"],
            f"{side} orbit source/config binding changed",
        )
        _require(
            metadata.get("manifest_content_sha256") == manifest_content_sha256,
            f"{side} orbit manifest binding changed",
        )
        for field in (
            "canonical_certificate_sha256",
            "coordinate_mapping_sha256",
            "coordinate_sha256",
            "target_graph_sha256",
            "partition_sha256",
            "l3_generator_action_sha256",
            "l3_generator_actions_array_sha256",
            "l4_vertex_endpoints_sha256",
        ):
            _require(_is_sha256(metadata.get(field)), f"{side} orbit {field} is invalid")
        _require(metadata.get("group_order") == FULL_AUT_ORDER, f"{side} group order changed")
        _require(metadata.get("target_depth") == DEPTH, f"{side} target depth changed")
        _require(metadata.get("l3_order") == expected_l3_order, f"{side} L3 order changed")
        _require(metadata.get("target_order") == expected_l4_order, f"{side} L4 order changed")
        full_action = result.get("full_automorphism_action")
        _require(isinstance(full_action, dict), f"{side} full-Aut action is missing")
        _require(full_action.get("group_order") == FULL_AUT_ORDER, f"{side} full-Aut order changed")
        _require(
            full_action.get("point_orbits")
            == full_action.get("direct_point_orbits")
            == metadata.get("orbit_count"),
            f"{side} Burnside point-orbit count disagrees with the NPZ",
        )
        inputs.append(OrbitInput(side, npz_path, descriptor, metadata))
    return BurnsideInput(path.resolve(), document, file_sha256(path), tuple(inputs))  # type: ignore[arg-type]


def validate_pinned_production_input(burnside: BurnsideInput) -> None:
    """Require the independently audited full-Aut artifacts frozen for production."""

    _require(
        burnside.file_sha256 == PINNED_BURNSIDE_TOP_FILE_SHA256,
        "production Burnside top file is not the pinned audited artifact",
    )
    _require(
        burnside.document.get("content_sha256") == PINNED_BURNSIDE_TOP_CONTENT_SHA256,
        "production Burnside top content is not the pinned audited artifact",
    )
    for side in ("left", "right"):
        orbit = burnside.side(side)
        expected = PINNED_ORBIT_BINDINGS[side]
        observed = {
            "file_sha256": orbit.descriptor["file_sha256"],
            "orbit_count": orbit.metadata["orbit_count"],
            "partition_sha256": orbit.metadata["partition_sha256"],
            "coordinate_sha256": orbit.metadata["coordinate_sha256"],
            "target_graph_sha256": orbit.metadata["target_graph_sha256"],
            "l4_vertex_endpoints_sha256": orbit.metadata["l4_vertex_endpoints_sha256"],
        }
        _require(observed == expected, f"production {side} orbit artifact is not pinned")


def _load_orbit_problem(orbit_input: OrbitInput) -> tuple[IndexedGraph, LinePointOrbits]:
    """Load only H endpoints and the exact point partition from one NPZ."""

    _validate_orbit_npz(orbit_input.path, orbit_input.descriptor)
    with np.load(orbit_input.path, allow_pickle=False) as archive:
        endpoints = np.asarray(archive["l4_vertex_endpoints_in_L3"], dtype=np.int64)
        labels = np.asarray(archive["l4_orbit_labels"])
        representatives = np.asarray(archive["l4_orbit_representatives"])
        sizes = np.asarray(archive["l4_orbit_sizes"])
    root = IndexedGraph(int(orbit_input.metadata["l3_order"]), endpoints)
    point_orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )
    _require(
        point_orbits.orbit_count == orbit_input.metadata["orbit_count"],
        "runtime orbit count changed after loading",
    )
    return root, point_orbits


def _load_problem_from_binding(binding: dict[str, Any]) -> tuple[IndexedGraph, LinePointOrbits]:
    path = Path(binding["path"])
    _require(
        path.is_file() and file_sha256(path) == binding["file_sha256"],
        "bound orbit NPZ changed while validating terminal evidence",
    )
    with np.load(path, allow_pickle=False) as archive:
        endpoints = np.asarray(archive["l4_vertex_endpoints_in_L3"], dtype=np.int64)
        labels = np.asarray(archive["l4_orbit_labels"])
        representatives = np.asarray(archive["l4_orbit_representatives"])
        sizes = np.asarray(archive["l4_orbit_sizes"])
    root = IndexedGraph(int(binding["l3_order"]), endpoints)
    point_orbits = LinePointOrbits(
        root_order=root.order,
        line_order=root.edge_count,
        root_endpoints_sha256=_endpoint_digest(root),
        labels=labels,
        representatives=representatives,
        sizes=sizes,
    )
    _require(
        root.edge_count == binding["target_order"]
        and point_orbits.orbit_count == binding["orbit_count"],
        "bound orbit NPZ carrier dimensions changed",
    )
    return root, point_orbits


@dataclass
class RSSWatchdog:
    cap_bytes: int
    emergency_path: Path
    request: dict[str, Any]

    def __post_init__(self) -> None:
        if not 0 < self.cap_bytes <= ABSOLUTE_RSS_CAP_BYTES:
            raise Pair354Q4EvaluationError(
                f"RSS cap must be positive and at most {ABSOLUTE_RSS_CAP_BYTES:,} bytes"
            )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "starting"
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def update(self, stage: str) -> None:
        with self._lock:
            self._stage = stage

    def check(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.cap_bytes:
            raise Pair354Q4EvaluationError(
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
                        "side": self.request["side"],
                        "run_nonce": self.request["run_nonce"],
                        "config_sha256": self.request["config_sha256"],
                        "source_sha256": self.request["source_sha256"],
                        "candidate_sha256": self.request["candidate_sha256"],
                        "burnside_top_file_sha256": self.request["burnside_top_file_sha256"],
                        "orbit_npz_file_sha256": self.request["orbit_npz_file_sha256"],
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


def _column_limits(settings: dict[str, Any]) -> LineHomColumnLimits:
    return LineHomColumnLimits(
        max_workers=int(settings["workers"]),
        edge_chunk_size=int(settings["edge_chunk_size"]),
        blocks_per_worker_wave=int(settings["blocks_per_worker_wave"]),
        max_q_matvecs=int(settings["max_q_matvecs"]),
        max_scanned_edge_records=int(settings["max_scanned_edge_records"]),
        max_edge_column_updates=int(settings["max_edge_column_updates"]),
        max_estimated_peak_payload_bytes=int(settings["max_payload_bytes"]),
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=int(settings["rss_headroom_bytes"]),
    )


def _ball_limits(settings: dict[str, Any]) -> LineBallLimits:
    return LineBallLimits(
        max_representatives=int(settings["max_ball_representatives"]),
        max_incidence_entries_visited=int(settings["max_ball_incidence_visits"]),
        max_estimated_peak_payload_bytes=int(settings["max_ball_payload_bytes"]),
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=int(settings["rss_headroom_bytes"]),
    )


def _local_profile_record(profile: LineBallProfile) -> dict[str, object]:
    record = profile.to_dict()
    record["evidence"] = {
        "size_lower_bounds": [int(value) for value in profile.size_lower_bounds],
        "censored": [bool(value) for value in profile.censored],
        "incidence_entries_visited": [int(value) for value in profile.incidence_entries_visited],
    }
    return record


def _side_result(request: dict[str, Any], watchdog: RSSWatchdog) -> dict[str, object]:
    started = time.perf_counter()
    settings = request["settings"]
    config = request["config"]
    _require(isinstance(config, dict), "worker config is missing")
    _require(request["config_sha256"] == canonical_sha256(config), "worker config changed")
    _require(config.get("settings") == settings, "worker settings are not config-bound")
    bindings = config.get("bindings")
    _require(isinstance(bindings, dict), "worker input bindings are missing")
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source["sha256"] == request["source_sha256"], "worker source changed")
    candidate = _q4_candidate_certificate()
    _require(
        canonical_sha256(candidate) == request["candidate_sha256"],
        "worker Q4 candidate certificate changed",
    )
    _require(bindings.get("candidate") == candidate, "worker candidate is not config-bound")
    watchdog.update("validate-burnside-and-orbit-artifacts")
    burnside = validate_burnside_input(
        Path(request["burnside_top_path"]),
        left_npz=Path(request["left_npz_path"]),
        right_npz=Path(request["right_npz_path"]),
        expected_l3_order=int(request["expected_l3_order"]),
        expected_l4_order=int(request["expected_l4_order"]),
        validate_npz_payloads=True,
        npz_payload_side=request["side"],
    )
    _require(burnside.file_sha256 == request["burnside_top_file_sha256"], "Burnside file changed")
    _require(bindings.get("burnside_top") == burnside.binding(), "Burnside top is not config-bound")
    _require(
        bindings.get("orbit_npzs")
        == {side: burnside.side(side).binding() for side in ("left", "right")},
        "orbit NPZs are not config-bound",
    )
    orbit_input = burnside.side(request["side"])
    _require(
        orbit_input.descriptor["file_sha256"] == request["orbit_npz_file_sha256"],
        "side NPZ changed",
    )
    watchdog.check()

    watchdog.update("load-H-endpoints-and-full-Aut-point-orbits")
    root, point_orbits = _load_orbit_problem(orbit_input)
    watchdog.check()
    limits = _column_limits(settings)
    global_plan = preflight_line_hom_columns(
        root,
        point_orbits,
        modulus=int(settings["modulus"]),
        backend=settings["backend"],
        workers=int(settings["workers"]),
        batch_size=int(settings["batch_size"]),
        limits=limits,
    )

    local_record: dict[str, object] = {
        "requested": bool(settings["local_diagnostic"]),
        "status": "not-requested",
    }
    local_profile = None
    route = "batched-global"
    if settings["local_diagnostic"]:
        watchdog.update("censored-radius-six-local-preflight")
        try:
            local_profile = preflight_line_radius_six_balls(
                root,
                point_orbits,
                local_ball_vertex_cap=int(settings["local_ball_vertex_cap"]),
                limits=_ball_limits(settings),
            )
            local_record = {
                "requested": True,
                "status": "ok",
                "profile": _local_profile_record(local_profile),
            }
            route = "radius-six-local" if local_profile.fallback_orbits == 0 else "batched-global"
        except LineHomColumnResourceError as error:
            local_record = {
                "requested": True,
                "status": "resource-refused",
                "error": str(error),
            }
            route = "batched-global"

    admitted = route == "radius-six-local" or global_plan.admitted
    record: dict[str, object] = {
        "mode": settings["mode"],
        "route": route,
        "admitted": admitted,
        "global_preflight": global_plan.to_dict(),
        "local_diagnostic": local_record,
        "orbit_input": orbit_input.binding(),
        "root": {
            "vertices": root.order,
            "edges": root.edge_count,
            "endpoints_sha256": _endpoint_digest(root),
        },
        "point_orbits": point_orbits.orbit_count,
        "evaluated": False,
    }
    if settings["mode"] == "evaluate":
        _require(admitted, "selected exact route failed resource admission")
        watchdog.update(f"evaluate-{route}")
        if route == "radius-six-local":
            _require(local_profile is not None, "local route lacks its exact profile")
            result = evaluate_line_hom_columns_local(
                root,
                point_orbits,
                local_profile,
                modulus=int(settings["modulus"]),
                workers=int(settings["workers"]),
                max_rss_bytes=int(settings["max_rss_bytes"]),
            )
        else:
            result = evaluate_line_hom_columns(
                root,
                point_orbits,
                modulus=int(settings["modulus"]),
                backend=settings["backend"],
                workers=int(settings["workers"]),
                batch_size=int(settings["batch_size"]),
                limits=limits,
            )
        record.update(
            {
                "evaluated": True,
                "residue": result.value,
                "result": result.to_dict(),
                "contribution_artifact": _write_contribution_vector(
                    Path(request["contribution_output_path"]),
                    result.representative_contributions,
                    request=request,
                    modulus=int(settings["modulus"]),
                ),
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
        record: dict[str, object] = {
            "schema": SIDE_SCHEMA,
            "status": "ok" if result["admitted"] else "resource-refused",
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


def _promote_content_addressed_file(
    worker_path: Path,
    *,
    artifact_dir: Path,
    suffix: str,
) -> dict[str, object]:
    _require(worker_path.is_file(), f"worker {suffix} artifact is missing")
    digest = file_sha256(worker_path)
    size = worker_path.stat().st_size
    artifact_dir.mkdir(parents=True, exist_ok=True)
    destination = artifact_dir / f"{digest}.{suffix}"
    if destination.is_file():
        _require(file_sha256(destination) == digest, f"stored {suffix} receipt is corrupted")
        _require(destination.stat().st_size == size, f"stored {suffix} receipt size changed")
        worker_path.unlink()
    else:
        worker_path.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": size,
    }


def promote_side_receipt(
    worker_path: Path,
    document: dict[str, Any],
    *,
    artifact_dir: Path,
) -> dict[str, object]:
    on_disk = json.loads(worker_path.read_text(encoding="utf-8"))
    _require(on_disk == document, "side worker receipt disagrees with its in-memory record")
    promoted = _promote_content_addressed_file(
        worker_path,
        artifact_dir=artifact_dir,
        suffix="json",
    )
    promoted.update(
        {
            "schema": SIDE_SCHEMA,
            "content_sha256": document["content_sha256"],
        }
    )
    return promoted


def promote_contribution_receipt(
    worker_path: Path,
    descriptor: dict[str, Any],
    *,
    artifact_dir: Path,
) -> dict[str, object]:
    _require(
        worker_path.is_file()
        and file_sha256(worker_path) == descriptor.get("file_sha256")
        and worker_path.stat().st_size == descriptor.get("bytes"),
        "worker contribution artifact changed before promotion",
    )
    promoted = _promote_content_addressed_file(
        worker_path,
        artifact_dir=artifact_dir,
        suffix="u64",
    )
    promoted.update(
        {
            "schema": CONTRIBUTION_SCHEMA,
            "content_sha256": descriptor["content_sha256"],
        }
    )
    return promoted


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
        digest = receipt.get("file_sha256")
        path = Path(str(receipt.get("path", "")))
        if (
            receipt.get("schema") != SIDE_SCHEMA
            or not _is_sha256(digest)
            or receipt.get("content_sha256") != embedded.get("content_sha256")
            or type(receipt.get("bytes")) is not int
            or receipt["bytes"] <= 0
            or path.name != f"{digest}.json"
            or not path.is_file()
        ):
            return False
        payload = path.read_bytes()
        if len(payload) != receipt["bytes"] or sha256(payload).hexdigest() != digest:
            return False
        physical = json.loads(payload.decode("utf-8"))
        return (
            isinstance(physical, dict)
            and physical == embedded
            and physical.get("content_sha256") == content_sha256(physical)
        )
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return False


def _valid_contribution_receipt(
    receipt: object,
    descriptor: object,
    *,
    side: str,
    request_bindings: dict[str, str],
    modulus: int,
    point_orbits: LinePointOrbits,
    evaluation: dict[str, Any],
    residue: int,
) -> bool:
    try:
        descriptor_keys = {
            "schema",
            "side",
            "run_nonce",
            "config_sha256",
            "source_sha256",
            "candidate_sha256",
            "orbit_npz_file_sha256",
            "circuit_sha256",
            "modulus",
            "representation",
            "dtype",
            "length",
            "bytes",
            "file_sha256",
            "content_sha256",
        }
        receipt_keys = {
            "schema",
            "path",
            "file_sha256",
            "content_sha256",
            "bytes",
        }
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != descriptor_keys
            or not isinstance(receipt, dict)
            or set(receipt) != receipt_keys
        ):
            return False
        length = point_orbits.orbit_count
        expected_bytes = length * np.dtype("<u8").itemsize
        digest = descriptor.get("file_sha256")
        path = Path(str(receipt.get("path", "")))
        if (
            descriptor.get("schema") != CONTRIBUTION_SCHEMA
            or descriptor.get("side") != side
            or descriptor.get("run_nonce") != request_bindings["run_nonce"]
            or descriptor.get("config_sha256") != request_bindings["config_sha256"]
            or descriptor.get("source_sha256") != request_bindings["source_sha256"]
            or descriptor.get("candidate_sha256") != request_bindings["candidate_sha256"]
            or descriptor.get("orbit_npz_file_sha256") != request_bindings["orbit_npz_file_sha256"]
            or descriptor.get("circuit_sha256") != Q4_CIRCUIT_SHA256
            or descriptor.get("modulus") != modulus
            or descriptor.get("representation") != "raw representative contributions in orbit order"
            or descriptor.get("dtype") != "<u8"
            or descriptor.get("length") != length
            or descriptor.get("bytes") != expected_bytes
            or not _is_sha256(digest)
            or descriptor.get("content_sha256") != digest
            or receipt.get("schema") != CONTRIBUTION_SCHEMA
            or receipt.get("file_sha256") != digest
            or receipt.get("content_sha256") != digest
            or receipt.get("bytes") != expected_bytes
            or path.name != f"{digest}.u64"
            or not path.is_file()
        ):
            return False
        payload = path.read_bytes()
        if len(payload) != expected_bytes or sha256(payload).hexdigest() != digest:
            return False
        contributions = np.frombuffer(payload, dtype="<u8")
        if contributions.size and int(contributions.max()) >= modulus:
            return False
        if _contribution_digest(point_orbits, contributions, modulus) != evaluation.get(
            "contribution_sha256"
        ):
            return False
        recomputed = 0
        for contribution, size in zip(contributions, point_orbits.sizes, strict=True):
            recomputed = (recomputed + int(contribution) * int(size)) % modulus
        return recomputed == residue == evaluation.get("value")
    except (KeyError, OSError, TypeError, ValueError):
        return False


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


def run_fresh_side(
    request: dict[str, Any],
    *,
    output_path: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run one side in a spawned child with a parent-enforced timeout."""

    context = mp.get_context("spawn")
    process = context.Process(
        target=_worker_entry,
        args=(request, str(output_path)),
        name=f"pair354-q4-{request['side']}",
    )
    process.start()
    deadline = time.monotonic() + timeout_seconds
    while process.is_alive() and time.monotonic() < deadline:
        process.join(timeout=0.5)
    if process.is_alive():
        process.terminate()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        return _atomic_side_failure(
            output_path,
            request,
            status="timeout",
            error=f"fresh side child exceeded {timeout_seconds:,} seconds",
        )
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
    return document


def exact_residue_comparison(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    modulus: int,
    candidate: dict[str, object],
) -> dict[str, object]:
    """Return an explicit positive witness iff the exact residues differ."""

    left_residue = left.get("result", {}).get("residue")
    right_residue = right.get("result", {}).get("residue")
    _require(
        type(left_residue) is int
        and type(right_residue) is int
        and 0 <= left_residue < modulus
        and 0 <= right_residue < modulus,
        "side residues are missing or not reduced",
    )
    separated = left_residue != right_residue
    return {
        "separated": separated,
        "claim": "positive-r4-witness" if separated else "no-positive-witness-at-this-prime",
        "witness_graph_edge_list_sha256": candidate["q4_edge_list_sha256"],
        "witness_graph_vertices": candidate["q4_vertices"],
        "witness_graph_edges": candidate["q4_edges"],
        "witness_graph_edge_list": candidate["q4_edge_list"],
        "candidate_audit_content_sha256": candidate["candidate_audit_content_sha256"],
        "tree_decomposition_certificate_sha256": candidate["tree_decomposition_certificate_sha256"],
        "candidate_circuit_record_sha256": candidate["candidate_circuit_record_sha256"],
        "core_circuit_sha256": candidate["core_circuit_sha256"],
        "modulus": modulus,
        "left_residue": left_residue,
        "right_residue": right_residue,
        "hashes_decide_equality": False,
    }


def _minimum_depth_claim(
    comparison: dict[str, object] | None,
    lower_bound: dict[str, object] | None,
) -> dict[str, object]:
    if comparison is None:
        return {
            "claimed": False,
            "minimum_depth": None,
            "reason": "exact depth-four evaluation was not completed",
        }
    if comparison["separated"] is not True:
        return {
            "claimed": False,
            "minimum_depth": None,
            "reason": "the declared modulus produced no positive depth-four witness",
        }
    if lower_bound is None:
        return {
            "claimed": False,
            "minimum_depth": None,
            "reason": (
                "a positive depth-four witness exists, but no validated exact depth-three "
                "nonseparation artifact was supplied"
            ),
            "positive_witness": comparison,
        }
    return {
        "claimed": True,
        "minimum_depth": 4,
        "positive_witness": comparison,
        "lower_bound": lower_bound,
    }


def _exactness_record() -> dict[str, str]:
    return {
        "arithmetic": "exact modulo the declared prime; hashes never decide equality",
        "positive_semantics": (
            "unequal residues certify unequal integer hom counts for the explicit Q4 graph"
        ),
        "equal_semantics": "equal residues are not a nonseparation certificate",
        "minimum_semantics": (
            "minimum r=4 is emitted only with both a positive r4 residue witness and the "
            "separately validated exact stable r3 nonseparation record"
        ),
        "input_semantics": (
            "artifact-only H endpoints/full-Aut point partition; no BREC load or tower rebuild"
        ),
        "runtime_semantics": "runtime fields are validated metadata, not mathematical evidence",
    }


def _valid_runtime(record: object) -> bool:
    return bool(
        isinstance(record, dict)
        and set(record) == {"python", "implementation", "platform", "machine", "hostname", "pid"}
        and all(
            isinstance(record[field], str) and bool(record[field])
            for field in ("python", "implementation", "platform", "machine", "hostname")
        )
        and type(record["pid"]) is int
        and record["pid"] > 0
    )


def _valid_global_preflight(
    record: object,
    *,
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    settings: dict[str, Any],
) -> bool:
    try:
        if not isinstance(record, dict) or set(record) != GLOBAL_PREFLIGHT_KEYS:
            return False
        reference = preflight_line_hom_columns(
            root,
            point_orbits,
            modulus=int(settings["modulus"]),
            backend=settings["backend"],
            workers=int(settings["workers"]),
            batch_size=int(settings["batch_size"]),
            limits=_column_limits(settings),
        ).to_dict()
        if set(reference) != GLOBAL_PREFLIGHT_KEYS:
            return False
        dynamic = {
            "observed_process_peak_rss_bytes",
            "estimated_launch_rss_bytes",
            "admitted",
            "rejection_reasons",
        }
        if any(record[field] != reference[field] for field in set(reference) - dynamic):
            return False
        observed = record["observed_process_peak_rss_bytes"]
        launch = record["estimated_launch_rss_bytes"]
        if (
            type(observed) is not int
            or not 0 <= observed < settings["max_rss_bytes"]
            or type(launch) is not int
            or launch
            != max(
                record["estimated_peak_payload_bytes"] + settings["rss_headroom_bytes"],
                observed + record["estimated_additional_peak_payload_bytes"],
            )
        ):
            return False
        reasons = [
            reason
            for reason in reference["rejection_reasons"]
            if not reason.startswith("estimated launch RSS ")
        ]
        if launch > settings["max_rss_bytes"]:
            reasons.append(
                f"estimated launch RSS {launch:,} bytes exceeds the cap "
                f"{settings['max_rss_bytes']:,}"
            )
        return record["rejection_reasons"] == reasons and record["admitted"] is (not reasons)
    except (KeyError, TypeError, ValueError, LineHomColumnResourceError):
        return False


def _same_deterministic_preflight(left: dict[str, Any], right: dict[str, Any]) -> bool:
    dynamic = {
        "observed_process_peak_rss_bytes",
        "estimated_launch_rss_bytes",
        "admitted",
        "rejection_reasons",
    }
    return all(left[field] == right[field] for field in set(left) - dynamic)


def _valid_local_profile(
    profile: object,
    *,
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
    settings: dict[str, Any],
) -> bool:
    try:
        scalar_keys = {
            "root_order",
            "line_order",
            "root_endpoints_sha256",
            "orbit_representatives_sha256",
            "radius",
            "local_ball_vertex_cap",
            "point_orbits",
            "minimum_size_lower_bound",
            "maximum_size_lower_bound",
            "sum_size_lower_bounds",
            "censored_orbits",
            "sizes_are_exact_for_uncensored_orbits",
            "incidence_entries_visited",
            "local_orbits",
            "fallback_orbits",
            "local_weighted_points",
            "fallback_weighted_points",
            "recommended_backend",
            "estimated_peak_payload_bytes",
            "peak_rss_bytes",
            "elapsed_seconds",
            "profile_sha256",
        }
        if not isinstance(profile, dict) or set(profile) != scalar_keys | {"evidence"}:
            return False
        evidence = profile["evidence"]
        if not isinstance(evidence, dict) or set(evidence) != {
            "size_lower_bounds",
            "censored",
            "incidence_entries_visited",
        }:
            return False
        sizes_raw = evidence["size_lower_bounds"]
        censored_raw = evidence["censored"]
        visits_raw = evidence["incidence_entries_visited"]
        orbit_count = point_orbits.orbit_count
        if (
            not isinstance(sizes_raw, list)
            or not isinstance(censored_raw, list)
            or not isinstance(visits_raw, list)
            or len(sizes_raw) != orbit_count
            or len(censored_raw) != orbit_count
            or len(visits_raw) != orbit_count
            or any(type(value) is not int or value < 0 for value in sizes_raw)
            or any(type(value) is not bool for value in censored_raw)
            or any(type(value) is not int or value < 0 for value in visits_raw)
        ):
            return False
        size_values = np.asarray(sizes_raw, dtype="<u8")
        censored_values = np.asarray(censored_raw, dtype=np.bool_)
        visit_values = np.asarray(visits_raw, dtype="<u8")
        reconstructed = LineBallProfile(
            root_order=profile["root_order"],
            line_order=profile["line_order"],
            root_endpoints_sha256=profile["root_endpoints_sha256"],
            orbit_representatives_sha256=profile["orbit_representatives_sha256"],
            radius=profile["radius"],
            local_ball_vertex_cap=profile["local_ball_vertex_cap"],
            size_lower_bounds=size_values,
            censored=censored_values,
            incidence_entries_visited=visit_values,
            maximum_size_lower_bound=profile["maximum_size_lower_bound"],
            local_orbits=profile["local_orbits"],
            fallback_orbits=profile["fallback_orbits"],
            local_weighted_points=profile["local_weighted_points"],
            fallback_weighted_points=profile["fallback_weighted_points"],
            recommended_backend=profile["recommended_backend"],
            estimated_peak_payload_bytes=profile["estimated_peak_payload_bytes"],
            peak_rss_bytes=profile["peak_rss_bytes"],
            elapsed_seconds=profile["elapsed_seconds"],
            profile_sha256=profile["profile_sha256"],
        )
        _validate_profile(root, point_orbits, reconstructed)
        if np.any(size_values[~censored_values] < 1):
            return False
        if reconstructed.to_dict() != {key: profile[key] for key in scalar_keys}:
            return False
        index_bytes = 4 if root.edge_count <= np.iinfo(np.uint32).max else 8
        retained = (
            root.endpoints.nbytes
            + (root.order + 1) * 8
            + 2 * root.edge_count * index_bytes
            + root.edge_count
            + root.edge_count * index_bytes
            + orbit_count * 17
        )
        build = (
            root.endpoints.nbytes
            + (root.order + 1) * 8
            + 4 * root.edge_count * index_bytes
            + 2 * root.edge_count * 8
            + root.order * 8
            + orbit_count * 17
        )
        estimated_peak = max(retained, build)
        return bool(
            reconstructed.estimated_peak_payload_bytes == estimated_peak
            and orbit_count <= settings["max_ball_representatives"]
            and int(visit_values.astype(object).sum()) <= settings["max_ball_incidence_visits"]
            and estimated_peak <= settings["max_ball_payload_bytes"]
            and estimated_peak + settings["rss_headroom_bytes"] <= settings["max_rss_bytes"]
            and type(reconstructed.peak_rss_bytes) is int
            and 0 <= reconstructed.peak_rss_bytes < settings["max_rss_bytes"]
            and type(reconstructed.elapsed_seconds) in {int, float}
            and 0 <= reconstructed.elapsed_seconds <= settings["timeout_seconds"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def _side_route_is_valid(
    result: dict[str, Any],
    settings: dict[str, Any],
    *,
    root: IndexedGraph,
    point_orbits: LinePointOrbits,
) -> bool:
    local = result.get("local_diagnostic")
    if not isinstance(local, dict):
        return False
    if settings["local_diagnostic"] is False:
        return (
            local == {"requested": False, "status": "not-requested"}
            and result.get("route") == "batched-global"
        )
    if local.get("requested") is not True:
        return False
    if local.get("status") == "resource-refused":
        return (
            set(local) == {"requested", "status", "error"}
            and isinstance(local.get("error"), str)
            and result.get("route") == "batched-global"
        )
    if local.get("status") != "ok" or not isinstance(local.get("profile"), dict):
        return False
    profile = local["profile"]
    if set(local) != {"requested", "status", "profile"} or not _valid_local_profile(
        profile,
        root=root,
        point_orbits=point_orbits,
        settings=settings,
    ):
        return False
    fallback = profile.get("fallback_orbits")
    if (
        type(fallback) is not int
        or fallback < 0
        or profile.get("radius") != 6
        or profile.get("local_ball_vertex_cap") != settings["local_ball_vertex_cap"]
        or not _is_sha256(profile.get("profile_sha256"))
    ):
        return False
    expected = "radius-six-local" if fallback == 0 else "batched-global"
    return result.get("route") == expected


def _valid_terminal_side(
    document: dict[str, Any],
    *,
    side: str,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source_sha256: str,
    candidate_sha256: str,
    contribution_receipt: object = None,
) -> bool:
    try:
        orbit_binding = bindings["orbit_npzs"][side]
        if (
            set(document)
            != {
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
            or document.get("schema") != SIDE_SCHEMA
            or document.get("content_sha256") != content_sha256(document)
            or document.get("status") != "ok"
            or document.get("side") != side
            or not isinstance(document.get("run_nonce"), str)
            or not document["run_nonce"]
            or document.get("config_sha256") != config_sha256
            or document.get("source_sha256") != source_sha256
            or document.get("candidate_sha256") != candidate_sha256
            or document.get("burnside_top_file_sha256") != bindings["burnside_top"]["file_sha256"]
            or document.get("orbit_npz_file_sha256") != orbit_binding["file_sha256"]
            or not _valid_runtime(document.get("runtime"))
        ):
            return False
        root_graph, point_orbits = _load_problem_from_binding(orbit_binding)
        result = document.get("result")
        evaluated = settings["mode"] == "evaluate"
        expected_result_keys = {
            "mode",
            "route",
            "admitted",
            "global_preflight",
            "local_diagnostic",
            "orbit_input",
            "root",
            "point_orbits",
            "evaluated",
            "elapsed_seconds",
            "peak_rss_bytes",
        }
        if evaluated:
            expected_result_keys.update(("residue", "result", "contribution_artifact"))
        if (
            not isinstance(result, dict)
            or set(result) != expected_result_keys
            or result.get("mode") != settings["mode"]
            or result.get("admitted") is not True
            or result.get("orbit_input") != orbit_binding
            or result.get("point_orbits") != orbit_binding["orbit_count"]
            or type(result.get("elapsed_seconds")) not in {int, float}
            or not 0 <= result["elapsed_seconds"] <= settings["timeout_seconds"]
            or type(result.get("peak_rss_bytes")) is not int
            or not 0 <= result["peak_rss_bytes"] < settings["max_rss_bytes"]
        ):
            return False
        root = result.get("root")
        global_preflight = result.get("global_preflight")
        if (
            not isinstance(root, dict)
            or set(root) != {"vertices", "edges", "endpoints_sha256"}
            or root.get("vertices") != orbit_binding["l3_order"]
            or root.get("edges") != orbit_binding["target_order"]
            or root.get("endpoints_sha256") != _endpoint_digest(root_graph)
            or not _valid_global_preflight(
                global_preflight,
                root=root_graph,
                point_orbits=point_orbits,
                settings=settings,
            )
            or not _side_route_is_valid(
                result,
                settings,
                root=root_graph,
                point_orbits=point_orbits,
            )
        ):
            return False
        local = result["local_diagnostic"]
        expected_admitted = (
            result["route"] == "radius-six-local" or global_preflight["admitted"] is True
        )
        if result["admitted"] is not expected_admitted or not expected_admitted:
            return False
        if result.get("evaluated") is not evaluated:
            return False
        if not evaluated:
            return contribution_receipt is None
        residue = result.get("residue")
        evaluation = result.get("result")
        if (
            type(residue) is not int
            or not 0 <= residue < settings["modulus"]
            or not isinstance(evaluation, dict)
            or evaluation.get("value") != residue
            or evaluation.get("modulus") != settings["modulus"]
            or evaluation.get("workers") != settings["workers"]
            or evaluation.get("point_orbits") != orbit_binding["orbit_count"]
            or evaluation.get("circuit_sha256") != Q4_CIRCUIT_SHA256
            or not _is_sha256(evaluation.get("contribution_sha256"))
            or type(evaluation.get("elapsed_seconds")) not in {int, float}
            or not 0 <= evaluation["elapsed_seconds"] <= result["elapsed_seconds"]
            or type(evaluation.get("peak_rss_bytes")) is not int
            or not 0 <= evaluation["peak_rss_bytes"] <= result["peak_rss_bytes"]
        ):
            return False
        if result["route"] == "radius-six-local":
            valid_nested = bool(
                set(evaluation)
                == {
                    "value",
                    "modulus",
                    "workers",
                    "point_orbits",
                    "radius",
                    "local_adjacency_matvecs",
                    "contribution_sha256",
                    "profile_sha256",
                    "elapsed_seconds",
                    "peak_rss_bytes",
                    "circuit_sha256",
                }
                and evaluation.get("radius") == 6
                and evaluation.get("local_adjacency_matvecs") == 12 * point_orbits.orbit_count
                and evaluation.get("profile_sha256")
                == result["local_diagnostic"]["profile"].get("profile_sha256")
            )
        else:
            valid_nested = bool(
                set(evaluation)
                == {
                    "value",
                    "modulus",
                    "backend",
                    "workers",
                    "batch_size",
                    "column_batches",
                    "point_orbits",
                    "q_block_matvecs",
                    "scalar_equivalent_q_matvecs",
                    "contribution_sha256",
                    "elapsed_seconds",
                    "peak_rss_bytes",
                    "preflight",
                    "circuit_sha256",
                }
                and evaluation.get("backend") == settings["backend"]
                and evaluation.get("batch_size") == settings["batch_size"]
                and evaluation.get("column_batches") == global_preflight["column_batches"]
                and evaluation.get("q_block_matvecs") == global_preflight["q_block_matvecs"]
                and evaluation.get("scalar_equivalent_q_matvecs")
                == global_preflight["scalar_equivalent_q_matvecs"]
                and isinstance(evaluation.get("preflight"), dict)
                and _valid_global_preflight(
                    evaluation["preflight"],
                    root=root_graph,
                    point_orbits=point_orbits,
                    settings=settings,
                )
                and evaluation["preflight"].get("admitted") is True
                and _same_deterministic_preflight(evaluation["preflight"], global_preflight)
                and evaluation["preflight"]["observed_process_peak_rss_bytes"]
                <= evaluation["peak_rss_bytes"]
            )
        if not valid_nested:
            return False
        profile_peak = 0
        profile_elapsed = 0.0
        if local.get("status") == "ok":
            profile_peak = local["profile"]["peak_rss_bytes"]
            profile_elapsed = local["profile"]["elapsed_seconds"]
        if (
            result["peak_rss_bytes"]
            < max(
                evaluation["peak_rss_bytes"],
                global_preflight["observed_process_peak_rss_bytes"],
                profile_peak,
            )
            or result["elapsed_seconds"] < evaluation["elapsed_seconds"] + profile_elapsed
        ):
            return False
        request_bindings = {
            "run_nonce": document["run_nonce"],
            "config_sha256": config_sha256,
            "source_sha256": source_sha256,
            "candidate_sha256": candidate_sha256,
            "orbit_npz_file_sha256": orbit_binding["file_sha256"],
        }
        return _valid_contribution_receipt(
            contribution_receipt,
            result.get("contribution_artifact"),
            side=side,
            request_bindings=request_bindings,
            modulus=settings["modulus"],
            point_orbits=point_orbits,
            evaluation=evaluation,
            residue=residue,
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354Q4EvaluationError):
        return False


def _terminal_sides_valid(
    sides: object,
    *,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source_sha256: str,
    candidate_sha256: str,
    contribution_receipts: object,
) -> bool:
    if not isinstance(sides, dict) or set(sides) != {"left", "right"}:
        return False
    expected_contribution_sides = {"left", "right"} if settings["mode"] == "evaluate" else set()
    if (
        not isinstance(contribution_receipts, dict)
        or set(contribution_receipts) != expected_contribution_sides
    ):
        return False
    return all(
        _valid_terminal_side(
            sides[side],
            side=side,
            settings=settings,
            bindings=bindings,
            config_sha256=config_sha256,
            source_sha256=source_sha256,
            candidate_sha256=candidate_sha256,
            contribution_receipt=contribution_receipts.get(side),
        )
        for side in ("left", "right")
    )


def _cached_result_valid(
    document: dict[str, Any],
    *,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    candidate_sha256: str,
) -> bool:
    """Fail closed on partial, stale, or semantically inconsistent top results."""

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
                "contribution_receipts",
                "comparison",
                "minimum_depth_claim",
                "exactness",
                "runtime",
                "content_sha256",
            }
            or document.get("schema") != SCHEMA
            or document.get("content_sha256") != content_sha256(document)
            or document.get("status") != "ok"
            or document.get("settings") != settings
            or document.get("bindings") != bindings
            or document.get("config_sha256") != config_sha256
            or document.get("source") != source
            or document.get("source_sha256") != source["sha256"]
            or document.get("candidate_sha256") != candidate_sha256
            or document.get("exactness") != _exactness_record()
            or not _valid_runtime(document.get("runtime"))
        ):
            return False
        sides = document.get("sides")
        side_receipts = document.get("side_receipts")
        contribution_receipts = document.get("contribution_receipts")
        if (
            not isinstance(sides, dict)
            or set(sides) != {"left", "right"}
            or not isinstance(side_receipts, dict)
            or set(side_receipts) != {"left", "right"}
            or not all(_valid_side_receipt(side_receipts[side], sides[side]) for side in sides)
        ):
            return False
        if not _terminal_sides_valid(
            sides,
            settings=settings,
            bindings=bindings,
            config_sha256=config_sha256,
            source_sha256=source["sha256"],
            candidate_sha256=candidate_sha256,
            contribution_receipts=contribution_receipts,
        ):
            return False
        if settings["mode"] == "preflight":
            comparison = None
        else:
            comparison = exact_residue_comparison(
                sides["left"],
                sides["right"],
                modulus=settings["modulus"],
                candidate=bindings["candidate"],
            )
        return document.get("comparison") == comparison and document.get(
            "minimum_depth_claim"
        ) == _minimum_depth_claim(comparison, bindings["r3_lower_bound"])
    except (KeyError, TypeError, ValueError, Pair354Q4EvaluationError):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--left-npz", type=Path)
    parser.add_argument("--right-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--backend", choices=("numpy", "scipy"), default="scipy")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--batch-size", type=int, choices=(1, 4, 8, 16), default=16)
    parser.add_argument("--modulus", type=int, default=DEFAULT_MODULUS)
    parser.add_argument("--max-rss-mb", type=int, default=DEFAULT_RSS_CAP_BYTES // 1024**2)
    parser.add_argument("--rss-headroom-mb", type=int, default=128)
    parser.add_argument("--max-payload-mb", type=int, default=768)
    parser.add_argument("--max-q-matvecs", type=int, default=10_000_000)
    parser.add_argument("--max-scanned-edge-records", type=int, default=20_000_000_000)
    parser.add_argument("--max-edge-column-updates", type=int, default=200_000_000_000)
    parser.add_argument("--edge-chunk-size", type=int, default=262_144)
    parser.add_argument("--blocks-per-worker-wave", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=21_600)
    parser.add_argument("--local-diagnostic", action="store_true")
    parser.add_argument("--local-ball-vertex-cap", type=int, default=50_000)
    parser.add_argument("--max-ball-representatives", type=int, default=100_000)
    parser.add_argument("--max-ball-incidence-visits", type=int, default=1_000_000_000)
    parser.add_argument("--max-ball-payload-mb", type=int, default=256)
    parser.add_argument("--r3-lower-bound", type=Path)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive = (
        args.max_rss_mb,
        args.max_payload_mb,
        args.max_q_matvecs,
        args.max_scanned_edge_records,
        args.max_edge_column_updates,
        args.edge_chunk_size,
        args.blocks_per_worker_wave,
        args.timeout_seconds,
        args.local_ball_vertex_cap,
        args.max_ball_representatives,
        args.max_ball_incidence_visits,
        args.max_ball_payload_mb,
    )
    if any(value < 1 for value in positive) or args.rss_headroom_mb < 0:
        parser.error("resource limits must be positive; RSS headroom may be zero")
    if args.max_rss_mb * 1024**2 > ABSOLUTE_RSS_CAP_BYTES:
        parser.error("--max-rss-mb must be at most 960 MiB")
    try:
        _validate_modulus(args.modulus)
    except ValueError as error:
        parser.error(str(error))


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    # Parent validation is metadata/content only; fresh children repeat the
    # complete NPZ coordinate/action validation before touching arithmetic.
    burnside = validate_burnside_input(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    candidate = _q4_candidate_certificate()
    lower_bound = (
        validate_r3_lower_bound(args.r3_lower_bound) if args.r3_lower_bound is not None else None
    )
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "evaluate" if args.evaluate else "preflight",
        "backend": args.backend,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "modulus": args.modulus,
        "max_rss_bytes": args.max_rss_mb * 1024**2,
        "rss_headroom_bytes": args.rss_headroom_mb * 1024**2,
        "max_payload_bytes": args.max_payload_mb * 1024**2,
        "max_q_matvecs": args.max_q_matvecs,
        "max_scanned_edge_records": args.max_scanned_edge_records,
        "max_edge_column_updates": args.max_edge_column_updates,
        "edge_chunk_size": args.edge_chunk_size,
        "blocks_per_worker_wave": args.blocks_per_worker_wave,
        "timeout_seconds": args.timeout_seconds,
        "local_diagnostic": args.local_diagnostic,
        "local_ball_vertex_cap": args.local_ball_vertex_cap,
        "max_ball_representatives": args.max_ball_representatives,
        "max_ball_incidence_visits": args.max_ball_incidence_visits,
        "max_ball_payload_bytes": args.max_ball_payload_mb * 1024**2,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
    }
    bindings = {
        "burnside_top": burnside.binding(),
        "orbit_npzs": {side: burnside.side(side).binding() for side in ("left", "right")},
        "candidate": candidate,
        "r3_lower_bound": lower_bound,
    }
    config = {"settings": settings, "bindings": bindings}
    config_sha256 = canonical_sha256(config)
    candidate_sha256 = canonical_sha256(candidate)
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
    side_outputs: dict[str, dict[str, Any]] = {}
    side_receipts: dict[str, dict[str, object]] = {}
    contribution_receipts: dict[str, dict[str, object]] = {}
    for side in ("left", "right"):
        orbit = burnside.side(side)
        run_nonce = uuid.uuid4().hex
        worker_path = worker_dir / f"{side}-{run_nonce}.json"
        contribution_worker_path = worker_dir / f"{side}-{run_nonce}.contributions.u64"
        request = {
            "side": side,
            "run_nonce": run_nonce,
            "settings": settings,
            "config": config,
            "config_sha256": config_sha256,
            "source_sha256": source["sha256"],
            "candidate_sha256": candidate_sha256,
            "burnside_top_path": str(burnside.path),
            "burnside_top_file_sha256": burnside.file_sha256,
            "left_npz_path": str(burnside.side("left").path),
            "right_npz_path": str(burnside.side("right").path),
            "orbit_npz_file_sha256": orbit.descriptor["file_sha256"],
            "contribution_output_path": str(contribution_worker_path.resolve()),
            "expected_l3_order": EXPECTED_L3_ORDER,
            "expected_l4_order": EXPECTED_L4_ORDER,
        }
        side_outputs[side] = run_fresh_side(
            request,
            output_path=worker_path,
            timeout_seconds=args.timeout_seconds,
        )
        side_receipts[side] = promote_side_receipt(
            worker_path,
            side_outputs[side],
            artifact_dir=args.output_dir / "side_receipts",
        )
        side_result = side_outputs[side].get("result")
        descriptor = (
            side_result.get("contribution_artifact") if isinstance(side_result, dict) else None
        )
        if settings["mode"] == "evaluate" and isinstance(descriptor, dict):
            with suppress(OSError, Pair354Q4EvaluationError):
                contribution_receipts[side] = promote_contribution_receipt(
                    contribution_worker_path,
                    descriptor,
                    artifact_dir=args.output_dir / "contribution_receipts",
                )

    complete = all(
        _valid_side_receipt(side_receipts.get(side), side_outputs[side])
        for side in ("left", "right")
    ) and _terminal_sides_valid(
        side_outputs,
        settings=settings,
        bindings=bindings,
        config_sha256=config_sha256,
        source_sha256=source["sha256"],
        candidate_sha256=candidate_sha256,
        contribution_receipts=contribution_receipts,
    )
    comparison = None
    if complete and args.evaluate:
        comparison = exact_residue_comparison(
            side_outputs["left"],
            side_outputs["right"],
            modulus=args.modulus,
            candidate=candidate,
        )
    minimum_claim = _minimum_depth_claim(comparison, lower_bound)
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
        "contribution_receipts": contribution_receipts,
        "comparison": comparison,
        "minimum_depth_claim": minimum_claim,
        "exactness": _exactness_record(),
        "runtime": runtime_metadata(),
    }
    atomic_write_json(destination, report)
    print(json.dumps({"status": status, "path": str(destination)}, sort_keys=True))
    if status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
