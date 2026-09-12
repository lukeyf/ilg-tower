#!/usr/bin/env python3
"""Collision-free terminal literal-c2 comparison for BREC pair 354.

The runner first recomputes the exact factorised cross-mate route.  Every
omitted aligned state is therefore proved to have an identical literal key
with an identical orbit weight.  It then compares the remaining states by
complete canonical bytes inside recomputed three-residue fingerprint fibres.
Fingerprint values only partition work; literal byte equality decides every
terminal bucket.

Execution occurs in a fresh child process watched by the parent.  The sampled
parent-plus-child RSS watchdog covers construction of both native evaluator
caches, before their internal numeric-memory accounting is available.
Execution is supported on little-endian macOS or Linux POSIX hosts and uses a
strict-warning Clang C++20 build in a private per-run directory.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import suppress
from hashlib import sha256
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
from experiments.brec.evaluate_pair354_q4_full_aut import (
    DEFAULT_BURNSIDE_TOP,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)
from ilg_tower.line_pair_exact_delta import (
    decode_canonical_literal_second_key,
    route_factorized_second_signature_delta,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "experiments/benchmarks/line_pair_exact_delta_literal_native.cpp"
PRODUCTION_SOURCE = REPO_ROOT / "experiments/benchmarks/line_pair_second_moment_native.cpp"
PRODUCTION_HEADER = REPO_ROOT / "experiments/benchmarks/line_pair_second_moment_native_api.hpp"
PYTHON_CODEC = REPO_ROOT / "src/ilg_tower/line_pair_exact_delta.py"
GRAPH_SOURCE = REPO_ROOT / "src/ilg_tower/graphs.py"
ORBIT_SOURCE = REPO_ROOT / "src/ilg_tower/line_pair_round.py"
PROVENANCE_SOURCE = REPO_ROOT / "experiments/_provenance.py"
PINNED_LOADER_SOURCE = REPO_ROOT / "experiments/brec/evaluate_pair354_q4_full_aut.py"
FULL_AUT_AUDIT_SOURCE = (
    REPO_ROOT / "experiments/brec/audit_pair354_full_aut_burnside.py"
)
DRIVER = Path(__file__).resolve()

DEFAULT_ROUTING = REPO_ROOT / "results/brec_pair354_exact_delta_routing/routing_v1.npz"
DEFAULT_ROUTING_JSON = REPO_ROOT / "results/brec_pair354_exact_delta_routing/routing_v1.json"
DEFAULT_JOINT = (
    REPO_ROOT / "results/brec_pair354_exact_delta_routing/selected_joint_keys_v1.npz"
)
DEFAULT_JOINT_JSON = (
    REPO_ROOT / "results/brec_pair354_exact_delta_routing/selected_joint_keys_v1.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results/brec_pair354_exact_delta_literal"

SCHEMA = "ilg-tower-pair354-exact-delta-literal-v3"
WORKER_SCHEMA = "ilg-tower-pair354-exact-delta-literal-worker-v3"
REQUEST_SCHEMA = "ilg-tower-pair354-exact-literal-request-v3"
EXPECTED_LINE_VERTICES = 400_110
EXPECTED_POINT_ORBITS = 1_061
EXPECTED_ROUTED_REFERENCES = 374_396
EXPECTED_ALIGNED_STATES = 424_516_710
EXPECTED_COMPLEMENT_STATES = 424_142_314
EXPECTED_ROUTING_SHA256 = (
    "ab4f750efdc4eae720a6fc55f29a4dab12a75c344849bd1beb171cc846831b29"
)
EXPECTED_JOINT_SHA256 = (
    "4db78b1338f186ac4fa90817151aa7d80d5f8f0eb77e91ee987041ca4a55a5bd"
)
ABSOLUTE_RSS_CAP = 1024**3
DEFAULT_RSS_CAP = 960 * 1024**2
DEFAULT_NATIVE_MEMORY_CAP = 768 * 1024**2
DEFAULT_LIVE_KEY_CAP = 384 * 1024**2
DEFAULT_MAXIMUM_KEY_BYTES = 512 * 1024
DEFAULT_CACHED_DEVIATIONS = 20_000_000
DEFAULT_CORRECTION_WORK_CAP = 2_000_000_000
DEFAULT_TIMEOUT_SECONDS = 1_200
DEFAULT_TOOL_TIMEOUT_SECONDS = 180
METRIC_NAMES = (
    "distinguished",
    "line_vertices",
    "point_orbits",
    "routed_references",
    "aligned_representative_states",
    "literal_cancelled_complement_states",
    "processed_fingerprint_fibres",
    "maximum_combined_fibre_states",
    "processed_left_references",
    "processed_right_references",
    "left_literal_key_bytes",
    "right_literal_key_bytes",
    "maximum_literal_key_bytes",
    "left_baseline_records",
    "right_baseline_records",
    "left_correction_records",
    "right_correction_records",
    "left_correction_lookups",
    "right_correction_lookups",
    "maximum_live_literal_key_bytes",
    "maximum_charged_fibre_bytes",
    "maximum_representative_support",
    "maximum_target_support",
    "cached_deviations_both_sides",
    "processed_left_routed_weight",
    "processed_right_routed_weight",
    "terminal_fingerprint_key",
    "literal_codec_version",
    "all_fibres_completed",
    "literal_delta_bins_found",
    "base_numeric_payload_bytes",
    "admitted_correction_lookups_both_sides",
)

SOURCE_PATHS = (
    REPO_ROOT / "experiments/__init__.py",
    SOURCE,
    PRODUCTION_SOURCE,
    PRODUCTION_HEADER,
    REPO_ROOT / "experiments/brec/__init__.py",
    REPO_ROOT / "experiments/brec/audit_cfi_backbones.py",
    REPO_ROOT / "experiments/brec/audit_cfi_cycle_wht.py",
    REPO_ROOT / "experiments/brec/audit_orbital_depth.py",
    REPO_ROOT / "experiments/brec/audit_pair354_beta9_candidate.py",
    REPO_ROOT / "experiments/brec/audit_streamed_orbital_depth.py",
    REPO_ROOT / "experiments/brec/common.py",
    PYTHON_CODEC,
    GRAPH_SOURCE,
    ORBIT_SOURCE,
    REPO_ROOT / "src/ilg_tower/__init__.py",
    REPO_ROOT / "src/ilg_tower/burnside.py",
    REPO_ROOT / "src/ilg_tower/coherent.py",
    REPO_ROOT / "src/ilg_tower/exact.py",
    REPO_ROOT / "src/ilg_tower/growth.py",
    REPO_ROOT / "src/ilg_tower/line_hom_column.py",
    REPO_ROOT / "src/ilg_tower/line_hom_local.py",
    PROVENANCE_SOURCE,
    PINNED_LOADER_SOURCE,
    FULL_AUT_AUDIT_SOURCE,
    DRIVER,
)

_U8P = ctypes.POINTER(ctypes.c_uint8)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_I64P = ctypes.POINTER(ctypes.c_int64)


class Pair354LiteralError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354LiteralError(message)


def _require_supported_platform() -> None:
    _require(os.name == "posix", "literal evaluator requires a POSIX host")
    _require(
        sys.platform == "darwin" or sys.platform.startswith("linux"),
        "literal evaluator supports only macOS or Linux",
    )
    _require(sys.byteorder == "little", "literal evaluator requires a little-endian host")
    _require(hasattr(os, "killpg"), "literal evaluator requires POSIX process groups")


def _live_source_manifest() -> dict[str, Any]:
    """Hash every project source that can affect this execution path."""

    return source_manifest(SOURCE_PATHS, root=REPO_ROOT)


def _request_config_sha256(request: dict[str, Any]) -> str:
    """Hash request semantics, excluding the two self-referential digests."""

    return canonical_sha256(
        {
            key: value
            for key, value in request.items()
            if key not in {"config_sha256", "content_sha256"}
        }
    )


def _request_binding(request: dict[str, Any]) -> dict[str, str]:
    return {
        "content_sha256": str(request["content_sha256"]),
        "config_sha256": str(request["config_sha256"]),
        "source_sha256": str(request["source_sha256"]),
    }


def _load_verified_request(request_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    _require(request.get("schema") == REQUEST_SCHEMA, "literal request schema changed")
    _require(
        request.get("content_sha256") == content_sha256(request),
        "literal request content digest changed",
    )
    _require(
        request.get("config_sha256") == _request_config_sha256(request),
        "literal request config digest changed",
    )
    manifest = request.get("source_manifest")
    _require(isinstance(manifest, dict), "literal request source manifest is missing")
    _require(
        request.get("source_sha256") == manifest.get("sha256"),
        "literal request source digest disagrees with its manifest",
    )
    _require(
        manifest == _live_source_manifest(),
        "live literal evaluator source differs from the bound request source",
    )
    return request, _request_binding(request)


def _private_run_directory(output_dir: Path) -> Path:
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    runs_dir.chmod(0o700)
    run_dir = Path(tempfile.mkdtemp(prefix="pair354-literal-", dir=runs_dir))
    run_dir.chmod(0o700)
    _require(
        stat.S_IMODE(run_dir.stat().st_mode) & 0o077 == 0,
        "private literal run directory has group or world permissions",
    )
    return run_dir


def _run_tool(
    command: list[str], *, phase: str, timeout_seconds: int
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise Pair354LiteralError(
            f"{phase} reached timeout {timeout_seconds}s"
        ) from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "").strip()
        suffix = "" if not detail else f": {detail}"
        raise Pair354LiteralError(f"{phase} failed{suffix}") from error


def _np_u32(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype="<u4", order="C")
    _require(result.ndim == 1, "uint32 native input is not one-dimensional")
    return result


def _np_u64(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype="<u8", order="C")
    _require(result.ndim == 1, "uint64 native input is not one-dimensional")
    return result


def _configure(library: ctypes.CDLL) -> None:
    library.ilg_pair2_last_error.argtypes = []
    library.ilg_pair2_last_error.restype = ctypes.c_char_p
    library.ilg_pair2_exact_literal_compare.argtypes = [
        ctypes.c_uint32,
        _U32P,
        ctypes.c_uint32,
        _U32P,
        ctypes.c_uint64,
        _U32P,
        _U32P,
        _U64P,
        ctypes.c_uint32,
        _U32P,
        _U64P,
        _U64P,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        _U32P,
        _U8P,
        ctypes.c_uint64,
        _U64P,
        _I64P,
        _U64P,
        ctypes.c_uint64,
    ]
    library.ilg_pair2_exact_literal_compare.restype = ctypes.c_int


def _compile(
    compiler: str,
    output_dir: Path,
    *,
    timeout_seconds: int,
) -> tuple[Path, dict[str, Any]]:
    resolved = shutil.which(compiler)
    if resolved is None:
        raise FileNotFoundError(f"compiler was not found: {compiler}")
    compiler_path = Path(resolved).resolve(strict=True)
    version_command = [str(compiler_path), "--version"]
    version = _run_tool(
        version_command,
        phase="Clang version probe",
        timeout_seconds=timeout_seconds,
    ).stdout.strip()
    _require(bool(version), "compiler returned no version")
    _require("clang" in version.casefold(), "literal evaluator requires Clang C++")
    build_dir = output_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    copied = {
        path.name: path.read_bytes()
        for path in (SOURCE, PRODUCTION_SOURCE, PRODUCTION_HEADER)
    }
    for name, payload in copied.items():
        target = build_dir / name
        target.write_bytes(payload)
        _require(target.read_bytes() == payload, "private build source copy changed")
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    binary = build_dir / f"line_pair_exact_delta_literal{suffix}"
    analyzer = build_dir / "line_pair_exact_delta_literal.plist"
    warning_flags = [
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wconversion",
        "-Wsign-conversion",
        "-Werror",
    ]
    thread_flags = ["-pthread"] if sys.platform.startswith("linux") else []
    compile_flags = [
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-shared",
        *thread_flags,
        *warning_flags,
    ]
    compile_command = [
        str(compiler_path),
        *compile_flags,
        str(build_dir / SOURCE.name),
        "-o",
        str(binary),
    ]
    _run_tool(
        compile_command,
        phase="literal native compilation",
        timeout_seconds=timeout_seconds,
    )
    analyze_command = [
        str(compiler_path),
        "--analyze",
        "-std=c++20",
        "-DNDEBUG",
        *thread_flags,
        *warning_flags,
        str(build_dir / SOURCE.name),
        "-o",
        str(analyzer),
    ]
    _run_tool(
        analyze_command,
        phase="literal native static analysis",
        timeout_seconds=timeout_seconds,
    )
    for name, payload in copied.items():
        _require(
            (build_dir / name).read_bytes() == payload,
            "private build source changed during compilation",
        )
    _require(binary.is_file() and binary.stat().st_size > 0, "native build is empty")
    _require(
        analyzer.is_file() and analyzer.stat().st_size > 0,
        "static analyzer produced no plist",
    )
    return binary, {
        "compiler_path": str(compiler_path),
        "compiler_sha256": file_sha256(compiler_path),
        "compiler_version": version,
        "version_command": version_command,
        "compile_command": compile_command,
        "analyze_command": analyze_command,
        "tool_timeout_seconds": timeout_seconds,
        "strict_warnings": True,
        "static_analyzer_exit_zero": True,
        "static_analyzer_sha256": file_sha256(analyzer),
        "binary_path": str(binary),
        "binary_sha256": file_sha256(binary),
        "copied_sources": {
            name: file_sha256(build_dir / name) for name in sorted(copied)
        },
    }


def _weighted_joint_histogram(
    references: np.ndarray,
    keys: np.ndarray,
    weights: np.ndarray,
    line_vertices: int,
) -> Counter[int]:
    result: Counter[int] = Counter()
    for reference, key in zip(references, keys, strict=True):
        orbit = int(reference) // line_vertices
        result[int(key)] += int(weights[orbit])
    return result


def _require_complete_native_coverage(
    metric_record: dict[str, int], routed_weighted_mass: int
) -> None:
    _require(
        metric_record["all_fibres_completed"] == 1
        and metric_record["processed_left_references"]
        == metric_record["processed_right_references"]
        == EXPECTED_ROUTED_REFERENCES
        and metric_record["processed_left_routed_weight"]
        == metric_record["processed_right_routed_weight"]
        == routed_weighted_mass,
        "literal comparison did not consume the complete routed histogram",
    )


def _progress(path: Path, percent: int, stage: str) -> None:
    atomic_write_json(
        path,
        {
            "schema": "ilg-tower-pair354-exact-literal-progress-v1",
            "percent": percent,
            "stage": stage,
            "timestamp": time.time(),
        },
    )


def _worker(request_path: Path, output_path: Path) -> None:
    _require_supported_platform()
    request, request_binding = _load_verified_request(request_path)
    progress_path = Path(request["progress_path"])
    started = time.perf_counter()
    _progress(progress_path, 5, "validating pinned inputs")
    burnside = validate_burnside_input(Path(request["burnside_top"]))
    validate_pinned_production_input(burnside)
    left_root, left_orbits = _load_orbit_problem(burnside.side("left"))
    right_root, right_orbits = _load_orbit_problem(burnside.side("right"))
    _require(
        left_root.edge_count == right_root.edge_count == EXPECTED_LINE_VERTICES,
        "pair carrier order changed",
    )
    _require(
        left_orbits.orbit_count
        == right_orbits.orbit_count
        == EXPECTED_POINT_ORBITS,
        "pair point-orbit count changed",
    )
    _require(
        np.array_equal(left_orbits.representatives, right_orbits.representatives)
        and np.array_equal(left_orbits.sizes, right_orbits.sizes),
        "aligned representative coordinates or weights changed",
    )
    _progress(progress_path, 15, "recomputing collision-free complement route")
    routing_started = time.perf_counter()
    recomputed = route_factorized_second_signature_delta(
        left_root, right_root, left_orbits, right_orbits
    )
    routing_seconds = time.perf_counter() - routing_started
    _require(
        recomputed.profile.aligned_states_per_side == EXPECTED_ALIGNED_STATES
        and recomputed.profile.aligned_literal_equalities == EXPECTED_COMPLEMENT_STATES
        and recomputed.profile.aligned_literal_disagreements
        == EXPECTED_ROUTED_REFERENCES,
        "recomputed exact routing counts changed",
    )

    routing_path = Path(request["routing_npz"])
    joint_path = Path(request["joint_npz"])
    _require(
        file_sha256(routing_path) == request["routing_sha256"],
        "routing NPZ changed after parent validation",
    )
    with np.load(routing_path, allow_pickle=False) as archive:
        stored_references = _np_u32(archive["disagreement_references"])
        stored_targets = _np_u32(archive["base_changed_targets"])
        stored_exceptions = np.asarray(archive["corrected_exceptions"], dtype="<i8")
    expected_exceptions = np.asarray(recomputed.corrected_exceptions, dtype="<i8")
    if expected_exceptions.size == 0:
        expected_exceptions = expected_exceptions.reshape(0, 3)
    _require(
        np.array_equal(stored_references, recomputed.disagreement_references)
        and np.array_equal(
            stored_targets, np.asarray(recomputed.base_changed_targets, dtype="<u4")
        )
        and np.array_equal(stored_exceptions, expected_exceptions),
        "stored route is not the recomputed collision-free route",
    )

    _require(
        file_sha256(joint_path) == request["joint_sha256"],
        "joint-key NPZ changed after parent validation",
    )
    with np.load(joint_path, allow_pickle=False) as archive:
        joint_references = _np_u32(archive["references"])
        left_joint = _np_u64(archive["left_joint_keys"])
        right_joint = _np_u64(archive["right_joint_keys"])
        stored_weights = _np_u64(archive["orbit_weights"])
    weights = _np_u64(left_orbits.sizes)
    _require(
        np.array_equal(joint_references, stored_references)
        and np.array_equal(stored_weights, weights)
        and np.array_equal(weights, _np_u64(right_orbits.sizes)),
        "joint-key evidence references or weights changed",
    )
    left_joint_histogram = _weighted_joint_histogram(
        stored_references, left_joint, weights, EXPECTED_LINE_VERTICES
    )
    right_joint_histogram = _weighted_joint_histogram(
        stored_references, right_joint, weights, EXPECTED_LINE_VERTICES
    )
    _require(
        left_joint_histogram == right_joint_histogram,
        "weighted joint-fingerprint histogram unexpectedly distinguishes",
    )
    _progress(progress_path, 48, "exact route and fingerprint fibers validated")

    library_path = Path(request["binary_path"])
    _require(
        file_sha256(library_path) == request["binary_sha256"],
        "native literal binary changed after compilation",
    )
    library = ctypes.CDLL(str(library_path))
    _configure(library)
    left_endpoints = _np_u32(left_root.endpoints.reshape(-1))
    right_endpoints = _np_u32(right_root.endpoints.reshape(-1))
    left_representatives = _np_u32(left_orbits.representatives)
    right_representatives = _np_u32(right_orbits.representatives)
    distinguished = np.zeros(1, dtype="<u4")
    witness = np.zeros(int(request["maximum_key_bytes"]), dtype=np.uint8)
    witness_size = np.zeros(1, dtype="<u8")
    witness_delta = np.zeros(1, dtype="<i8")
    metrics = np.zeros(len(METRIC_NAMES), dtype="<u8")
    _progress(progress_path, 52, "comparing collision-free literal bytes")
    native_started = time.perf_counter()
    code = library.ilg_pair2_exact_literal_compare(
        left_root.order,
        left_endpoints.ctypes.data_as(_U32P),
        right_root.order,
        right_endpoints.ctypes.data_as(_U32P),
        EXPECTED_LINE_VERTICES,
        left_representatives.ctypes.data_as(_U32P),
        right_representatives.ctypes.data_as(_U32P),
        weights.ctypes.data_as(_U64P),
        EXPECTED_POINT_ORBITS,
        stored_references.ctypes.data_as(_U32P),
        left_joint.ctypes.data_as(_U64P),
        right_joint.ctypes.data_as(_U64P),
        len(stored_references),
        int(request["workers"]),
        int(request["maximum_cached_deviations"]),
        int(request["maximum_key_bytes"]),
        int(request["maximum_live_key_bytes"]),
        int(request["maximum_correction_updates"]),
        int(request["native_memory_bytes"]),
        distinguished.ctypes.data_as(_U32P),
        witness.ctypes.data_as(_U8P),
        len(witness),
        witness_size.ctypes.data_as(_U64P),
        witness_delta.ctypes.data_as(_I64P),
        metrics.ctypes.data_as(_U64P),
        len(metrics),
    )
    if code != 0:
        raw_error = library.ilg_pair2_last_error()
        error = "unknown native error" if raw_error is None else raw_error.decode("utf-8")
        raise Pair354LiteralError(f"native literal comparison failed: {error}")
    native_seconds = time.perf_counter() - native_started
    metric_record = {
        name: int(value) for name, value in zip(METRIC_NAMES, metrics, strict=True)
    }
    _require(
        metric_record["line_vertices"] == EXPECTED_LINE_VERTICES
        and metric_record["point_orbits"] == EXPECTED_POINT_ORBITS
        and metric_record["routed_references"] == EXPECTED_ROUTED_REFERENCES
        and metric_record["aligned_representative_states"] == EXPECTED_ALIGNED_STATES
        and metric_record["literal_cancelled_complement_states"]
        == EXPECTED_COMPLEMENT_STATES
        and metric_record["literal_codec_version"] == 2,
        "native literal completeness metrics changed",
    )
    full_weighted_mass = EXPECTED_LINE_VERTICES**2
    routed_weighted_mass = sum(
        int(weights[int(reference) // EXPECTED_LINE_VERTICES])
        for reference in stored_references
    )
    complement_weighted_mass = full_weighted_mass - routed_weighted_mass
    witness_bytes = bytes(witness[: int(witness_size[0])])
    _require_complete_native_coverage(metric_record, routed_weighted_mass)
    if distinguished[0]:
        _require(
            bool(witness_bytes) and int(witness_delta[0]) != 0,
            "literal distinction lacks an exact weighted-key witness",
        )
        decode_canonical_literal_second_key(witness_bytes)
        conclusion = "literal-c2-histogram-distinguished"
        separates = True
        coverage = (
            "one exact nonzero literal-key run inside a validated fingerprint "
            "fiber cannot cancel in any other fiber"
        )
    else:
        conclusion = "literal-c2-histogram-equal"
        separates = False
        coverage = (
            "all routed weighted literal keys cancel exactly; every omitted "
            "aligned key cancels literally with the same orbit weight"
        )
    _progress(progress_path, 100, conclusion)
    document: dict[str, Any] = {
        "schema": WORKER_SCHEMA,
        "status": "ok",
        "conclusion": conclusion,
        "separates": separates,
        "coverage": {
            "argument": coverage,
            "full_weighted_states_per_side": full_weighted_mass,
            "routed_weighted_states_per_side": routed_weighted_mass,
            "literal_cancelled_complement_weighted_states_per_side": (
                complement_weighted_mass
            ),
            "weighted_partition_sum": routed_weighted_mass + complement_weighted_mass,
            "full_representative_states_per_side": EXPECTED_ALIGNED_STATES,
            "routed_representative_states_per_side": EXPECTED_ROUTED_REFERENCES,
            "literal_cancelled_complement_representative_states_per_side": (
                EXPECTED_COMPLEMENT_STATES
            ),
            "identical_representative_coordinates": True,
            "identical_orbit_weights": True,
            "stored_route_exactly_recomputed": True,
        },
        "joint_fingerprint_partition": {
            "weighted_histograms_equal": True,
            "fibres": len(left_joint_histogram),
            "role": "routing only; every key was recomputed from literal data",
        },
        "native_metrics": metric_record,
        "witness": None
        if not witness_bytes
        else {
            "bytes": len(witness_bytes),
            "sha256": sha256(witness_bytes).hexdigest(),
            "weighted_delta": int(witness_delta[0]),
            "hex": witness_bytes.hex(),
        },
        "timing_seconds": {
            "routing_recomputation": routing_seconds,
            "native_literal_comparison": native_seconds,
            "worker_total": time.perf_counter() - started,
        },
        "request_binding": request_binding,
        "runtime": runtime_metadata(),
    }
    atomic_write_json(output_path, document)


def _rss_tree(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    total = 0
    for process in processes:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            total += int(process.memory_info().rss)
    return total


def _kill_group(process: subprocess.Popen[str]) -> None:
    """Terminate and reap one isolated worker process group, idempotently."""

    if process.poll() is not None:
        process.wait()
        return
    for group_signal in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, group_signal)
        try:
            process.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            continue
    with suppress(ProcessLookupError):
        process.kill()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired as error:
        raise Pair354LiteralError("literal worker process group could not be reaped") from error


def _verify_worker_receipt(
    worker: dict[str, Any], expected_request_binding: dict[str, str]
) -> None:
    _require(worker.get("schema") == WORKER_SCHEMA, "literal worker schema changed")
    _require(worker.get("status") == "ok", "literal worker did not report success")
    _require(worker.get("content_sha256") == content_sha256(worker), "worker receipt changed")
    _require(
        worker.get("request_binding") == expected_request_binding,
        "literal worker receipt is not bound to the launched request",
    )


def _run_monitored(
    request_path: Path,
    worker_output: Path,
    progress_path: Path,
    *,
    max_rss_bytes: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    _, expected_request_binding = _load_verified_request(request_path)
    command = [
        sys.executable,
        "-m",
        "experiments.brec.evaluate_pair354_exact_delta_literal",
        "--worker-request",
        str(request_path),
        "--worker-output",
        str(worker_output),
    ]
    stdout_path = request_path.parent / "worker.stdout.log"
    stderr_path = request_path.parent / "worker.stderr.log"
    parent = psutil.Process(os.getpid())
    started = time.monotonic()
    peak_child = 0
    peak_total = 0
    last_progress: tuple[int, str] | None = None
    failure: str | None = None
    process: subprocess.Popen[str] | None = None
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_handle:
            process = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                text=True,
                stdout=stdout_handle,
                stderr=stderr_handle,
                start_new_session=True,
            )
            while process.poll() is None:
                child_rss = _rss_tree(process.pid)
                parent_rss = 0
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    parent_rss = int(parent.memory_info().rss)
                total_rss = child_rss + parent_rss
                peak_child = max(peak_child, child_rss)
                peak_total = max(peak_total, total_rss)
                if total_rss >= max_rss_bytes:
                    failure = f"parent-plus-child RSS reached strict cap {max_rss_bytes:,}"
                    break
                if time.monotonic() - started >= timeout_seconds:
                    failure = f"literal worker reached timeout {timeout_seconds}s"
                    break
                if progress_path.is_file():
                    with suppress(OSError, ValueError, KeyError):
                        progress = json.loads(progress_path.read_text(encoding="utf-8"))
                        current = int(progress["percent"]), str(progress["stage"])
                        if current != last_progress:
                            print(f"literal progress {current[0]}%: {current[1]}", flush=True)
                            last_progress = current
                time.sleep(0.1)
            if failure is not None:
                raise Pair354LiteralError(failure)
            process.wait()
    except BaseException:
        if process is not None:
            _kill_group(process)
        raise
    if process is None:
        raise Pair354LiteralError("literal worker process was not started")
    stdout = stdout_path.read_text(encoding="utf-8")
    stderr = stderr_path.read_text(encoding="utf-8")
    if process.returncode != 0:
        raise Pair354LiteralError(
            f"literal worker failed ({process.returncode}): {stderr.strip() or stdout.strip()}"
        )
    _require(worker_output.is_file(), "literal worker produced no receipt")
    worker = json.loads(worker_output.read_text(encoding="utf-8"))
    _verify_worker_receipt(worker, expected_request_binding)
    return {
        "worker": worker,
        "execution": {
            "command": command,
            "monitor": "sampled parent plus recursive live child RSS; kill at cap",
            "max_rss_bytes": max_rss_bytes,
            "peak_child_tree_rss_bytes": peak_child,
            "peak_parent_plus_child_rss_bytes": peak_total,
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "exit_code": process.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
        },
    }


def _main(args: argparse.Namespace) -> None:
    _require_supported_platform()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _require(
        1 <= args.workers <= 64
        and 1 <= args.native_memory_bytes < args.max_rss_bytes < ABSOLUTE_RSS_CAP
        and 1 <= args.maximum_live_key_bytes < args.native_memory_bytes
        and args.maximum_key_bytes >= 1
        and args.maximum_cached_deviations >= 1
        and args.maximum_correction_updates >= 1
        and args.timeout_seconds >= 1
        and args.tool_timeout_seconds >= 1,
        "resource caps are invalid",
    )
    run_dir = _private_run_directory(output_dir)
    sources_before = _live_source_manifest()
    burnside = validate_burnside_input(args.burnside_top.resolve())
    validate_pinned_production_input(burnside)
    routing_path = args.routing_npz.resolve()
    routing_json_path = args.routing_json.resolve()
    joint_path = args.joint_npz.resolve()
    joint_json_path = args.joint_json.resolve()
    routing_sha256 = file_sha256(routing_path)
    joint_sha256 = file_sha256(joint_path)
    _require(routing_sha256 == EXPECTED_ROUTING_SHA256, "routing NPZ is not pinned")
    _require(joint_sha256 == EXPECTED_JOINT_SHA256, "joint-key NPZ is not pinned")
    routing_json_payload = routing_json_path.read_bytes()
    joint_json_payload = joint_json_path.read_bytes()
    routing_json_sha256 = sha256(routing_json_payload).hexdigest()
    joint_json_sha256 = sha256(joint_json_payload).hexdigest()
    routing_document = json.loads(routing_json_payload.decode("utf-8"))
    joint_document = json.loads(joint_json_payload.decode("utf-8"))
    _require(
        routing_document["routing"]["npz_sha256"] == routing_sha256
        and joint_document["raw_npz_sha256"] == joint_sha256
        and joint_document["routing_npz_sha256"] == routing_sha256,
        "routing/joint JSON bindings disagree",
    )
    binary, build = _compile(
        args.compiler,
        run_dir,
        timeout_seconds=args.tool_timeout_seconds,
    )
    sources = _live_source_manifest()
    _require(sources == sources_before, "literal evaluator source changed during compilation")
    for copied_source in (SOURCE, PRODUCTION_SOURCE, PRODUCTION_HEADER):
        relative = str(copied_source.resolve().relative_to(REPO_ROOT))
        _require(
            build["copied_sources"][copied_source.name] == sources["files"][relative],
            f"compiled source does not match live manifest: {relative}",
        )
    request = {
        "schema": REQUEST_SCHEMA,
        "burnside_top": str(args.burnside_top.resolve()),
        "routing_npz": str(routing_path),
        "routing_sha256": routing_sha256,
        "routing_json_sha256": routing_json_sha256,
        "joint_npz": str(joint_path),
        "joint_sha256": joint_sha256,
        "joint_json_sha256": joint_json_sha256,
        "binary_path": str(binary),
        "binary_sha256": build["binary_sha256"],
        "workers": args.workers,
        "maximum_cached_deviations": args.maximum_cached_deviations,
        "maximum_key_bytes": args.maximum_key_bytes,
        "maximum_live_key_bytes": args.maximum_live_key_bytes,
        "maximum_correction_updates": args.maximum_correction_updates,
        "native_memory_bytes": args.native_memory_bytes,
        "progress_path": str(run_dir / "progress.json"),
        "source_manifest": sources,
        "source_sha256": sources["sha256"],
    }
    request["config_sha256"] = _request_config_sha256(request)
    request_path = run_dir / "request.json"
    atomic_write_json(request_path, request)
    request_document, request_binding = _load_verified_request(request_path)
    worker_output = run_dir / "worker.json"
    progress_path = run_dir / "progress.json"
    run = _run_monitored(
        request_path,
        worker_output,
        progress_path,
        max_rss_bytes=args.max_rss_bytes,
        timeout_seconds=args.timeout_seconds,
    )
    worker = run["worker"]
    _require(
        worker["request_binding"] == request_binding,
        "literal worker binding changed after monitored validation",
    )
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "conclusion": worker["conclusion"],
        "separates": worker["separates"],
        "scope": (
            "complete collision-free literal c2 histogram comparison: routed "
            "states plus literally cancelled aligned complement"
        ),
        "inputs": {
            "burnside": burnside.binding(),
            "orbit_npzs": {
                side: burnside.side(side).binding() for side in ("left", "right")
            },
            "routing_npz": {
                "path": str(routing_path),
                "file_sha256": routing_sha256,
            },
            "routing_json": {
                "path": str(routing_json_path),
                "file_sha256": routing_json_sha256,
            },
            "joint_npz": {
                "path": str(joint_path),
                "file_sha256": joint_sha256,
            },
            "joint_json": {
                "path": str(joint_json_path),
                "file_sha256": joint_json_sha256,
            },
        },
        "source": sources,
        "source_sha256": sources["sha256"],
        "build": build,
        "run": {
            "id": run_dir.name,
            "directory": str(run_dir),
            "private_mode": "0700",
        },
        "request": request_document,
        "request_file_sha256": file_sha256(request_path),
        "worker": worker,
        "worker_file_sha256": file_sha256(worker_output),
        "execution": run["execution"],
        "runtime": runtime_metadata(),
    }
    receipt["config_sha256"] = canonical_sha256(
        {
            "source_sha256": sources["sha256"],
            "build_sha256": build["binary_sha256"],
            "request_config_sha256": request_document["config_sha256"],
        }
    )
    run_output = run_dir / "pair_000354.json"
    atomic_write_json(run_output, receipt)
    completed_receipt = json.loads(run_output.read_text(encoding="utf-8"))
    output = output_dir / "pair_000354.json"
    atomic_write_json(output, completed_receipt)
    print(json.dumps(json.loads(output.read_text(encoding="utf-8")), indent=2, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--routing-npz", type=Path, default=DEFAULT_ROUTING)
    parser.add_argument("--routing-json", type=Path, default=DEFAULT_ROUTING_JSON)
    parser.add_argument("--joint-npz", type=Path, default=DEFAULT_JOINT)
    parser.add_argument("--joint-json", type=Path, default=DEFAULT_JOINT_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--compiler", default="clang++", help="Clang C++ compiler executable")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-rss-bytes", type=int, default=DEFAULT_RSS_CAP)
    parser.add_argument(
        "--native-memory-bytes", type=int, default=DEFAULT_NATIVE_MEMORY_CAP
    )
    parser.add_argument(
        "--maximum-live-key-bytes", type=int, default=DEFAULT_LIVE_KEY_CAP
    )
    parser.add_argument(
        "--maximum-key-bytes", type=int, default=DEFAULT_MAXIMUM_KEY_BYTES
    )
    parser.add_argument(
        "--maximum-cached-deviations", type=int, default=DEFAULT_CACHED_DEVIATIONS
    )
    parser.add_argument(
        "--maximum-correction-updates", type=int, default=DEFAULT_CORRECTION_WORK_CAP
    )
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--tool-timeout-seconds", type=int, default=DEFAULT_TOOL_TIMEOUT_SECONDS
    )
    parser.add_argument("--worker-request", type=Path)
    parser.add_argument("--worker-output", type=Path)
    return parser


if __name__ == "__main__":
    parsed = _parser().parse_args()
    if parsed.worker_request is not None:
        if parsed.worker_output is None:
            raise SystemExit("--worker-output is required with --worker-request")
        _worker(parsed.worker_request.resolve(), parsed.worker_output.resolve())
    else:
        _main(parsed)
