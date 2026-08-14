#!/usr/bin/env python3
"""Artifact-only production evaluator for the pair-354 PHC witness bank.

The default mode is preflight.  ``--evaluate`` is explicit.  Both modes run
the two audited full-automorphism orbit inputs sequentially in separate
spawned processes under a hard RSS watchdog and parent timeout.  Evaluation
stores a durable candidate-by-orbit residue matrix for each side; terminal
validation reloads that matrix, recomputes every orbit-weighted total, and
never uses a hash to decide mathematical equality.

No BREC object array is loaded and no graph or line tower is rebuilt.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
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
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MAX_NATIVE_COLUMNS,
    NATIVE_BUILD_SCHEMA,
    NATIVE_COMPILE_FLAGS,
    CompiledNativeBank,
    NativeBankLimits,
    NativeBuildReceipt,
    circulant_root,
    evaluate_native_bank,
    preflight_native_bank,
    synthetic_bank,
    synthetic_orbits,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    MODULUS as NATIVE_MODULUS,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    SOURCE as NATIVE_CPP_SOURCE,
)
from experiments.brec.audit_pair354_phc_witness_bank import (
    DEFAULT_OUTPUT as DEFAULT_BANK_ARTIFACT,
)
from experiments.brec.audit_pair354_phc_witness_bank import (
    SCHEMA as BANK_ARTIFACT_SCHEMA,
)
from experiments.brec.audit_pair354_phc_witness_bank import audit as audit_bank
from experiments.brec.audit_pair354_phc_witness_bank import build_bank
from experiments.brec.evaluate_pair354_q4_full_aut import (
    DEFAULT_BURNSIDE_TOP,
    EXPECTED_L3_ORDER,
    EXPECTED_L4_ORDER,
    BurnsideInput,
    OrbitInput,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)
from ilg_tower.line_hom_bank import (
    LineHomBankLimits,
    PathHadamardBank,
    _contribution_digest,
    evaluate_line_hom_bank,
    preflight_line_hom_bank,
)
from ilg_tower.line_hom_column import _validate_modulus

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
SCHEMA = "ilg-tower-brec-pair354-phc-bank-evaluation-v1"
SIDE_SCHEMA = "ilg-tower-brec-pair354-phc-bank-side-v1"
CONTRIBUTION_SCHEMA = "ilg-tower-brec-pair354-phc-bank-contributions-v1"
NATIVE_BINARY_SCHEMA = "ilg-tower-brec-pair354-phc-bank-native-binary-v1"
NATIVE_BUILD_ARTIFACT_SCHEMA = "ilg-tower-brec-pair354-phc-bank-native-build-artifact-v1"
NATIVE_BUILD_RECIPE_SCHEMA = "ilg-tower-brec-pair354-phc-bank-native-build-recipe-v1"
BACKEND_PROFILE_SCHEMA = "ilg-tower-brec-pair354-phc-bank-backend-profile-v1"
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_phc_witness_bank_eval")
DEFAULT_MODULUS = 524_287
WHOLE_JOB_RSS_BOUNDARY_BYTES = 1024**3
ABSOLUTE_RSS_CAP_BYTES = 960 * 1024**2
DEFAULT_RSS_CAP_BYTES = 896 * 1024**2
CONTRIBUTION_REPRESENTATION = (
    "candidate-major exact modular rooted-hom matrix; row i is candidate priority i, "
    "column j fixes explicit candidate vertex 1 at full-automorphism point orbit j "
    "and sums explicit candidate vertex 0 and every internal pattern vertex"
)
NATIVE_BINARY_REPRESENTATION = (
    "content-addressed exact shared library compiled once in a data-free isolated "
    "build process group from the verified audited C++ source copy"
)
NATIVE_BACKEND = "native-m19"
NATIVE_PROFILE_NAME = "native-m19-production-v1"
PRODUCTION_BANK_SHA256 = "15b004544ae532d9fb7fb23d5e4afdb860da071ed0af70ef812767b34f1d944c"
AUDITED_NATIVE_WRAPPER_SHA256 = "1c6a1917ae6c090ebb69c710386e53ed02368fb25bc9696038c0ed48647fca78"
AUDITED_NATIVE_CPP_SHA256 = "5bbef8e18fdd1fb187d82537b756f00b2e5f9d8e6de408baebc1327e6df75e59"
NATIVE_WRAPPER_PATH = REPO_ROOT / "experiments/benchmarks/benchmark_line_hom_bank_native.py"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/benchmarks/benchmark_line_hom_bank_native.py",
    "experiments/benchmarks/line_hom_bank_native.cpp",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "experiments/brec/evaluate_pair354_phc_witness_bank.py",
    "src/ilg_tower/burnside.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_bank.py",
)


class Pair354PHCEvaluationError(RuntimeError):
    """An artifact, source, worker, resource, or terminal invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354PHCEvaluationError(message)


def _is_sha256(value: object) -> bool:
    try:
        return isinstance(value, str) and len(value) == 64 and len(bytes.fromhex(value)) == 32
    except ValueError:
        return False


def _native_compiler_binding(compiler: object) -> dict[str, Any]:
    _require(
        isinstance(compiler, str) and bool(compiler) and "\0" not in compiler,
        "native compiler must be a nonempty executable name",
    )
    resolved = shutil.which(compiler)
    _require(resolved is not None, f"native compiler executable was not found: {compiler}")
    compiler_path = Path(resolved).resolve(strict=True)
    version_run = subprocess.run(
        [str(compiler_path), "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    version = (version_run.stdout + version_run.stderr).strip()
    _require(bool(version), "native compiler returned an empty version descriptor")
    record = {
        "compiler_requested": compiler,
        "compiler_path": str(compiler_path),
        "compiler_sha256": file_sha256(compiler_path),
        "compiler_version": version,
        "flags": list(NATIVE_COMPILE_FLAGS),
    }
    record["binding_sha256"] = canonical_sha256(record)
    return record


def _backend_profile(settings: dict[str, Any], bank: PathHadamardBank) -> dict[str, Any]:
    backend = settings["backend"]
    if backend != NATIVE_BACKEND:
        record: dict[str, Any] = {
            "schema": BACKEND_PROFILE_SCHEMA,
            "profile": f"{backend}-oracle-v1",
            "backend": backend,
            "production": False,
            "bank_sha256": bank.bank_sha256,
            "modulus": settings["modulus"],
            "batch_size": settings["batch_size"],
        }
        record["content_sha256"] = content_sha256(record)
        return record

    _require(bank.bank_sha256 == PRODUCTION_BANK_SHA256, "native profile bank digest changed")
    _require(
        settings["candidate_count"] == 32
        and settings["modulus"] == NATIVE_MODULUS
        and settings["batch_size"] == 8
        and settings["workers"] == 4
        and settings["series_group_size"] == 4
        and settings["max_series_recurrences"] == 32,
        "native-m19 production profile parameters changed",
    )
    wrapper_sha256 = file_sha256(NATIVE_WRAPPER_PATH)
    cpp_sha256 = file_sha256(NATIVE_CPP_SOURCE)
    _require(
        wrapper_sha256 == AUDITED_NATIVE_WRAPPER_SHA256,
        "audited native Python wrapper source changed",
    )
    _require(cpp_sha256 == AUDITED_NATIVE_CPP_SHA256, "audited native C++ source changed")
    record = {
        "schema": BACKEND_PROFILE_SCHEMA,
        "profile": NATIVE_PROFILE_NAME,
        "backend": NATIVE_BACKEND,
        "production": True,
        "modulus": NATIVE_MODULUS,
        "batch_size": 8,
        "workers": 4,
        "series_group_size": 4,
        "max_series_recurrences": 32,
        "max_native_columns": MAX_NATIVE_COLUMNS,
        "bank_sha256": PRODUCTION_BANK_SHA256,
        "native_wrapper": {
            "path": str(NATIVE_WRAPPER_PATH.resolve()),
            "bytes": NATIVE_WRAPPER_PATH.stat().st_size,
            "file_sha256": wrapper_sha256,
        },
        "native_cpp": {
            "path": str(NATIVE_CPP_SOURCE.resolve()),
            "bytes": NATIVE_CPP_SOURCE.stat().st_size,
            "file_sha256": cpp_sha256,
        },
        "compiler": _native_compiler_binding(settings["compiler"]),
        "process_tree_monitor": {
            "implementation": "psutil recursive RSS sampling",
            "psutil_version": psutil.__version__,
        },
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _valid_backend_profile(
    value: object,
    *,
    settings: dict[str, Any],
    bank: PathHadamardBank,
) -> bool:
    try:
        return isinstance(value, dict) and value == _backend_profile(settings, bank)
    except (OSError, subprocess.SubprocessError, Pair354PHCEvaluationError):
        return False


def _valid_backend_profile_without_subprocess(
    value: object,
    *,
    settings: dict[str, Any],
    bank: PathHadamardBank,
) -> bool:
    """Validate an admitted profile in a side without invoking any subprocess."""

    try:
        if not isinstance(value, dict) or value.get("content_sha256") != content_sha256(value):
            return False
        if settings["backend"] != NATIVE_BACKEND:
            expected = {
                "schema": BACKEND_PROFILE_SCHEMA,
                "profile": f"{settings['backend']}-oracle-v1",
                "backend": settings["backend"],
                "production": False,
                "bank_sha256": bank.bank_sha256,
                "modulus": settings["modulus"],
                "batch_size": settings["batch_size"],
            }
            expected["content_sha256"] = content_sha256(expected)
            return value == expected
        if set(value) != {
            "schema",
            "profile",
            "backend",
            "production",
            "modulus",
            "batch_size",
            "workers",
            "series_group_size",
            "max_series_recurrences",
            "max_native_columns",
            "bank_sha256",
            "native_wrapper",
            "native_cpp",
            "compiler",
            "process_tree_monitor",
            "content_sha256",
        }:
            return False
        compiler = value["compiler"]
        wrapper = value["native_wrapper"]
        cpp = value["native_cpp"]
        return (
            value["schema"] == BACKEND_PROFILE_SCHEMA
            and value["profile"] == NATIVE_PROFILE_NAME
            and value["backend"] == NATIVE_BACKEND
            and value["production"] is True
            and value["modulus"] == settings["modulus"] == NATIVE_MODULUS
            and value["batch_size"] == settings["batch_size"] == 8
            and value["workers"] == settings["workers"] == 4
            and value["series_group_size"] == settings["series_group_size"] == 4
            and value["max_series_recurrences"] == settings["max_series_recurrences"] == 32
            and value["max_native_columns"] == MAX_NATIVE_COLUMNS
            and value["bank_sha256"] == bank.bank_sha256 == PRODUCTION_BANK_SHA256
            and wrapper
            == {
                "path": str(NATIVE_WRAPPER_PATH.resolve()),
                "bytes": NATIVE_WRAPPER_PATH.stat().st_size,
                "file_sha256": AUDITED_NATIVE_WRAPPER_SHA256,
            }
            and cpp
            == {
                "path": str(NATIVE_CPP_SOURCE.resolve()),
                "bytes": NATIVE_CPP_SOURCE.stat().st_size,
                "file_sha256": AUDITED_NATIVE_CPP_SHA256,
            }
            and file_sha256(NATIVE_WRAPPER_PATH) == AUDITED_NATIVE_WRAPPER_SHA256
            and file_sha256(NATIVE_CPP_SOURCE) == AUDITED_NATIVE_CPP_SHA256
            and isinstance(compiler, dict)
            and set(compiler)
            == {
                "compiler_requested",
                "compiler_path",
                "compiler_sha256",
                "compiler_version",
                "flags",
                "binding_sha256",
            }
            and compiler["compiler_requested"] == settings["compiler"]
            and Path(compiler["compiler_path"]).is_file()
            and file_sha256(compiler["compiler_path"]) == compiler["compiler_sha256"]
            and compiler["flags"] == list(NATIVE_COMPILE_FLAGS)
            and compiler["binding_sha256"]
            == canonical_sha256(
                {key: item for key, item in compiler.items() if key != "binding_sha256"}
            )
            and value["process_tree_monitor"]
            == {
                "implementation": "psutil recursive RSS sampling",
                "psutil_version": psutil.__version__,
            }
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _native_build_recipe(
    settings: dict[str, Any],
    source: dict[str, Any],
    backend_profile: dict[str, Any],
) -> dict[str, Any]:
    """Bind every input that can affect compilation or its admission envelope."""

    record = {
        "schema": NATIVE_BUILD_RECIPE_SCHEMA,
        "settings_sha256": canonical_sha256(settings),
        "source_sha256": source["sha256"],
        "backend_profile_sha256": backend_profile["content_sha256"],
        "compiler_binding_sha256": backend_profile["compiler"]["binding_sha256"],
        "native_cpp_sha256": backend_profile["native_cpp"]["file_sha256"],
        "native_wrapper_sha256": backend_profile["native_wrapper"]["file_sha256"],
        "native_build_schema": NATIVE_BUILD_SCHEMA,
        "compile_flags": list(NATIVE_COMPILE_FLAGS),
        "abi": {
            "sys_platform": sys.platform,
            "machine": os.uname().machine,
            "byteorder": sys.byteorder,
            "pointer_bytes": ctypes.sizeof(ctypes.c_void_p),
            "uint32_bytes": ctypes.sizeof(ctypes.c_uint32),
            "uint64_bytes": ctypes.sizeof(ctypes.c_uint64),
        },
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _valid_native_build_request(
    value: object,
    *,
    settings: dict[str, Any],
    source: dict[str, Any],
    backend_profile: dict[str, Any],
) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "run_nonce",
            "settings",
            "source",
            "source_sha256",
            "backend_profile",
            "build_recipe",
            "parent_launch_peak_rss_bytes",
        }:
            return False
        nonce = value["run_nonce"]
        parent_peak = value["parent_launch_peak_rss_bytes"]
        return (
            isinstance(nonce, str)
            and len(nonce) == 32
            and len(bytes.fromhex(nonce)) == 16
            and value["settings"] == settings
            and value["source"] == source
            and value["source_sha256"] == source["sha256"]
            and value["backend_profile"] == backend_profile
            and value["build_recipe"] == _native_build_recipe(settings, source, backend_profile)
            and type(parent_peak) is int
            and 0 <= parent_peak < settings["max_rss_bytes"]
            and parent_peak + settings["max_rss_bytes"] < WHOLE_JOB_RSS_BOUNDARY_BYTES
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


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


def _bank_certificate(path: Path, candidate_count: int) -> tuple[PathHadamardBank, dict[str, Any]]:
    live = audit_bank()
    persisted = json.loads(path.read_text(encoding="utf-8"))
    _require(persisted.get("schema") == BANK_ARTIFACT_SCHEMA, "bank artifact schema changed")
    _require(
        persisted.get("content_sha256") == content_sha256(persisted) == live["content_sha256"],
        "bank artifact does not match its live structural audit",
    )
    full_bank = build_bank()[0]
    _require(
        persisted["bank"]["bank_sha256"] == full_bank.bank_sha256,
        "bank artifact circuit digest changed",
    )
    root_semantics = persisted["bank"].get("root_gluing_semantics")
    _require(isinstance(root_semantics, dict), "bank root-gluing semantics are missing")
    candidate_records = persisted["bank"].get("candidate_records")
    _require(
        isinstance(candidate_records, list)
        and len(candidate_records) == len(full_bank.candidates)
        and all(
            record.get("rooted_hom_semantics", {}).get("fixed_right_root_vertex") == 1
            and record.get("rooted_hom_semantics", {}).get("summed_left_terminal_vertex") == 0
            for record in candidate_records
        ),
        "candidate rooted semantics changed",
    )
    bank = full_bank.prefix(candidate_count)
    return bank, {
        "path": str(path.resolve()),
        "schema": persisted["schema"],
        "file_sha256": file_sha256(path),
        "content_sha256": persisted["content_sha256"],
        "full_bank_sha256": full_bank.bank_sha256,
        "evaluated_bank_sha256": bank.bank_sha256,
        "full_candidates": len(full_bank.candidates),
        "evaluated_candidates": len(bank.candidates),
        "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
        "candidate_graph_sha256": [candidate.graph_sha256 for candidate in bank.candidates],
        "candidate_decomposition_sha256": [
            candidate.decomposition_sha256 for candidate in bank.candidates
        ],
        "root_gluing_semantics": root_semantics,
        "root_gluing_semantics_sha256": canonical_sha256(root_semantics),
    }


def _limits(settings: dict[str, Any]) -> LineHomBankLimits:
    return LineHomBankLimits(
        edge_chunk_size=int(settings["edge_chunk_size"]),
        series_group_size=int(settings["series_group_size"]),
        max_series_recurrences=int(settings["max_series_recurrences"]),
        max_q_scalar_matvecs=int(settings["max_q_scalar_matvecs"]),
        max_edge_column_updates=int(settings["max_edge_column_updates"]),
        max_candidate_row_updates=int(settings["max_candidate_row_updates"]),
        max_estimated_peak_payload_bytes=int(settings["max_payload_bytes"]),
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=int(settings["rss_headroom_bytes"]),
    )


def _native_limits(settings: dict[str, Any]) -> NativeBankLimits:
    return NativeBankLimits(
        series_group_size=int(settings["series_group_size"]),
        max_series_recurrences=int(settings["max_series_recurrences"]),
        max_q_scalar_matvecs=int(settings["max_q_scalar_matvecs"]),
        max_edge_column_updates=int(settings["max_edge_column_updates"]),
        max_candidate_row_updates=int(settings["max_candidate_row_updates"]),
        max_estimated_payload_bytes=int(settings["max_payload_bytes"]),
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=int(settings["rss_headroom_bytes"]),
    )


class _RSSWatchdog:
    def __init__(self, cap_bytes: int, emergency_path: Path, request: dict[str, Any]) -> None:
        _require(
            0 < cap_bytes <= ABSOLUTE_RSS_CAP_BYTES,
            "worker RSS cap must be positive and at most 960 MiB",
        )
        self.cap_bytes = cap_bytes
        self.emergency_path = emergency_path
        self.request = request
        self.stage = "starting"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def update(self, stage: str) -> None:
        self.stage = stage

    def check(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.cap_bytes:
            raise Pair354PHCEvaluationError(f"peak RSS {observed:,} reached cap {self.cap_bytes:,}")

    def _monitor(self) -> None:
        while not self.stop.wait(0.05):
            observed = _peak_rss_bytes()
            if observed < self.cap_bytes:
                continue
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
                        "bank_sha256": self.request["bank_sha256"],
                        "orbit_npz_file_sha256": self.request["orbit_npz_file_sha256"],
                        "stage": self.stage,
                        "observed_peak_rss_bytes": observed,
                        "rss_cap_bytes": self.cap_bytes,
                    },
                )
            os._exit(97)

    def __enter__(self) -> _RSSWatchdog:
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


class _BuildTreeWatchdog:
    """Enforce and record a conservative native-build process-tree envelope."""

    def __init__(self, request: dict[str, Any], emergency_path: Path) -> None:
        self.request = request
        self.emergency_path = emergency_path
        self.stop = threading.Event()
        self.max_live_tree_rss_bytes = 0
        self.max_live_descendant_rss_bytes = 0
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def _sample(self) -> tuple[int, int]:
        process = psutil.Process(os.getpid())
        self_rss = int(process.memory_info().rss)
        descendant_rss = 0
        for child in process.children(recursive=True):
            with suppress(psutil.Error):
                descendant_rss += int(child.memory_info().rss)
        tree_rss = self_rss + descendant_rss
        self.max_live_tree_rss_bytes = max(self.max_live_tree_rss_bytes, tree_rss)
        self.max_live_descendant_rss_bytes = max(
            self.max_live_descendant_rss_bytes,
            descendant_rss,
        )
        return tree_rss, descendant_rss

    def _monitor(self) -> None:
        while not self.stop.wait(0.025):
            tree_rss, descendant_rss = self._sample()
            parent_peak = int(self.request["parent_launch_peak_rss_bytes"])
            configured_cap = int(self.request["settings"]["max_rss_bytes"])
            if tree_rss < configured_cap and parent_peak + tree_rss < WHOLE_JOB_RSS_BOUNDARY_BYTES:
                continue
            with suppress(Exception):
                atomic_write_json(
                    self.emergency_path,
                    {
                        "schema": NATIVE_BUILD_ARTIFACT_SCHEMA,
                        "status": "rss_watchdog_terminated",
                        "run_nonce": self.request["run_nonce"],
                        "source_sha256": self.request["source_sha256"],
                        "backend_profile_sha256": self.request["backend_profile"]["content_sha256"],
                        "parent_launch_peak_rss_bytes": parent_peak,
                        "observed_build_tree_rss_bytes": tree_rss,
                        "observed_descendant_rss_bytes": descendant_rss,
                        "rss_cap_bytes": configured_cap,
                        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
                    },
                )
            with suppress(OSError):
                os.killpg(os.getpgrp(), signal.SIGKILL)
            os._exit(97)

    def check(self) -> None:
        tree_rss, _descendant_rss = self._sample()
        _require(
            tree_rss < self.request["settings"]["max_rss_bytes"],
            "native build tree reached the declared RSS cap",
        )
        _require(
            self.request["parent_launch_peak_rss_bytes"] + tree_rss < WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "parent plus native build tree reached the strict one-GiB envelope",
        )

    def __enter__(self) -> _BuildTreeWatchdog:
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()
        self.check()

    def resource_record(self) -> dict[str, Any]:
        self_peak = _peak_rss_bytes()
        raw_children_peak = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        children_peak = raw_children_peak if sys.platform == "darwin" else raw_children_peak * 1024
        conservative_tree_peak = max(
            self.max_live_tree_rss_bytes,
            self_peak + max(self.max_live_descendant_rss_bytes, children_peak),
        )
        parent_peak = int(self.request["parent_launch_peak_rss_bytes"])
        return {
            "monitor": "recursive live process-tree RSS plus conservative peak sum",
            "build_worker_pid": os.getpid(),
            "build_process_group_id": os.getpgrp(),
            "parent_launch_peak_rss_bytes": parent_peak,
            "build_worker_peak_rss_bytes": self_peak,
            "maximum_live_descendant_rss_bytes": self.max_live_descendant_rss_bytes,
            "rusage_children_peak_rss_bytes": children_peak,
            "maximum_live_tree_rss_bytes": self.max_live_tree_rss_bytes,
            "conservative_build_tree_peak_rss_bytes": conservative_tree_peak,
            "declared_rss_cap_bytes": self.request["settings"]["max_rss_bytes"],
            "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "build_tree_below_declared_cap": conservative_tree_peak
            < self.request["settings"]["max_rss_bytes"],
            "parent_plus_build_tree_below_one_gib": parent_peak + conservative_tree_peak
            < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        }


def _native_build_binary_descriptor(
    path: Path,
    *,
    request: dict[str, Any],
    build_receipt: dict[str, Any],
) -> dict[str, Any]:
    payload = path.read_bytes()
    _require(
        len(payload) == build_receipt["binary_bytes"]
        and sha256(payload).hexdigest() == build_receipt["binary_sha256"],
        "durable native build binary changed",
    )
    descriptor = {
        "schema": NATIVE_BINARY_SCHEMA,
        "run_nonce": request["run_nonce"],
        "source_sha256": request["source_sha256"],
        "backend_profile_sha256": request["backend_profile"]["content_sha256"],
        "build_recipe_sha256": request["build_recipe"]["content_sha256"],
        "native_build_sha256": build_receipt["binding_sha256"],
        "representation": NATIVE_BINARY_REPRESENTATION,
        "bytes": len(payload),
        "file_sha256": sha256(payload).hexdigest(),
    }
    descriptor["content_sha256"] = content_sha256(descriptor)
    return descriptor


def _native_build_self_test(
    compiled: CompiledNativeBank,
    *,
    max_rss_bytes: int,
) -> dict[str, Any]:
    root = circulant_root(17, 4)
    point_orbits = synthetic_orbits(root, 7)
    bank = synthetic_bank()
    oracle_limits = LineHomBankLimits(
        series_group_size=4,
        max_series_recurrences=32,
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=10_000_000_000,
        max_candidate_row_updates=10_000_000_000,
        max_estimated_peak_payload_bytes=128 * 1024**2,
        max_rss_bytes=max_rss_bytes,
        rss_headroom_bytes=1,
    )
    native_limits = NativeBankLimits(
        max_q_scalar_matvecs=1_000_000,
        max_edge_column_updates=10_000_000_000,
        max_candidate_row_updates=10_000_000_000,
        max_estimated_payload_bytes=128 * 1024**2,
        max_rss_bytes=max_rss_bytes,
        rss_headroom_bytes=1,
    )
    oracle = evaluate_line_hom_bank(
        root,
        point_orbits,
        bank,
        modulus=NATIVE_MODULUS,
        backend="numpy",
        batch_size=4,
        limits=oracle_limits,
    )
    native = evaluate_native_bank(
        root,
        point_orbits,
        bank,
        compiled=compiled,
        batch_size=4,
        workers=1,
        limits=native_limits,
    )
    _require(
        np.array_equal(native.values.astype("<u8"), oracle.values)
        and np.array_equal(native.contributions.astype("<u8"), oracle.orbit_contributions),
        "native build failed its exact deterministic kernel self-test",
    )
    record: dict[str, Any] = {
        "carrier": {"vertices": root.order, "edges": root.edge_count, "orbits": 7},
        "modulus": NATIVE_MODULUS,
        "native_batch_size": 4,
        "native_workers": 1,
        "values": [int(value) for value in oracle.values],
        "canonical_contribution_sha256": oracle.contribution_sha256,
        "passed": True,
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _expected_native_self_test() -> dict[str, Any]:
    """Recompute the deterministic build-probe certificate without native code."""

    root = circulant_root(17, 4)
    point_orbits = synthetic_orbits(root, 7)
    bank = synthetic_bank()
    oracle = evaluate_line_hom_bank(
        root,
        point_orbits,
        bank,
        modulus=NATIVE_MODULUS,
        backend="numpy",
        batch_size=4,
        limits=LineHomBankLimits(
            series_group_size=4,
            max_series_recurrences=32,
            max_q_scalar_matvecs=1_000_000,
            max_edge_column_updates=10_000_000_000,
            max_candidate_row_updates=10_000_000_000,
            max_estimated_peak_payload_bytes=128 * 1024**2,
            max_rss_bytes=ABSOLUTE_RSS_CAP_BYTES,
            rss_headroom_bytes=1,
        ),
    )
    record: dict[str, Any] = {
        "carrier": {"vertices": root.order, "edges": root.edge_count, "orbits": 7},
        "modulus": NATIVE_MODULUS,
        "native_batch_size": 4,
        "native_workers": 1,
        "values": [int(value) for value in oracle.values],
        "canonical_contribution_sha256": oracle.contribution_sha256,
        "passed": True,
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _native_build_worker_entry(
    request: dict[str, Any],
    output_path: str,
    binary_path: str,
    handshake: Any | None = None,
) -> None:
    destination = Path(output_path)
    binary_destination = Path(binary_path)
    started = time.perf_counter()
    try:
        _require(hasattr(os, "setsid"), "native build requires POSIX process-group isolation")
        os.setsid()
        if handshake is not None:
            handshake.send({"pid": os.getpid(), "process_group_id": os.getpgrp()})
            handshake.close()
        _require(
            _valid_native_build_request(
                request,
                settings=request["settings"],
                source=request["source"],
                backend_profile=request["backend_profile"],
            ),
            "native build request failed exact admission",
        )
        with _BuildTreeWatchdog(request, destination) as watchdog:
            live_source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
            _require(
                live_source == request["source"]
                and live_source["sha256"] == request["source_sha256"],
                "native build worker source manifest changed",
            )
            _require(
                request.get("build_recipe")
                == _native_build_recipe(
                    request["settings"],
                    live_source,
                    request["backend_profile"],
                ),
                "native build recipe changed",
            )
            bank = build_bank()[0]
            _require(
                request["backend_profile"] == _backend_profile(request["settings"], bank),
                "native build worker profile changed",
            )
            with CompiledNativeBank(request["settings"]["compiler"]) as compiled:
                receipt = compiled.build_receipt.to_dict()
                _require(
                    _valid_native_build_receipt(receipt, profile=request["backend_profile"]),
                    "native build worker receipt failed profile binding",
                )
                _atomic_write_bytes(binary_destination, compiled.library_path.read_bytes())
                binary_descriptor = _native_build_binary_descriptor(
                    binary_destination,
                    request=request,
                    build_receipt=receipt,
                )
                self_test = _native_build_self_test(
                    compiled,
                    max_rss_bytes=request["settings"]["max_rss_bytes"],
                )
                _require(
                    self_test == _expected_native_self_test(),
                    "native build self-test certificate changed",
                )
                watchdog.check()
        document: dict[str, Any] = {
            "schema": NATIVE_BUILD_ARTIFACT_SCHEMA,
            "status": "ok",
            "run_nonce": request["run_nonce"],
            "source_sha256": request["source_sha256"],
            "backend_profile_sha256": request["backend_profile"]["content_sha256"],
            "build_recipe_sha256": request["build_recipe"]["content_sha256"],
            "build_receipt": receipt,
            "binary_artifact": binary_descriptor,
            "abi_probe": {
                "reported_modulus": NATIVE_MODULUS,
                "configured_c_abi": True,
            },
            "kernel_self_test": self_test,
            "resource": watchdog.resource_record(),
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }
    except Exception as error:  # noqa: BLE001 - durable isolated-build failure
        document = {
            "schema": NATIVE_BUILD_ARTIFACT_SCHEMA,
            "status": "error",
            "run_nonce": request["run_nonce"],
            "source_sha256": request["source_sha256"],
            "backend_profile_sha256": request["backend_profile"]["content_sha256"],
            "build_recipe_sha256": request.get("build_recipe", {}).get("content_sha256"),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "runtime": runtime_metadata(),
        }
    atomic_write_json(destination, document)


def _write_contributions(
    path: Path,
    values: np.ndarray,
    request: dict[str, Any],
    contribution_sha256: str,
) -> dict[str, Any]:
    normalized = np.asarray(values, dtype="<u8", order="C")
    _require(normalized.ndim == 2, "contribution receipt must be a matrix")
    payload = normalized.tobytes(order="C")
    _atomic_write_bytes(path, payload)
    digest = sha256(payload).hexdigest()
    descriptor = {
        "schema": CONTRIBUTION_SCHEMA,
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "bank_sha256": request["bank_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "candidate_identifiers_sha256": canonical_sha256(request["candidate_identifiers"]),
        "root_gluing_semantics_sha256": request["bank_certificate"]["root_gluing_semantics_sha256"],
        "modulus": request["settings"]["modulus"],
        "representation": CONTRIBUTION_REPRESENTATION,
        "dtype": "<u8",
        "shape": list(normalized.shape),
        "bytes": len(payload),
        "file_sha256": digest,
        "contribution_sha256": contribution_sha256,
    }
    descriptor["content_sha256"] = content_sha256(descriptor)
    return descriptor


def _native_build_receipt_from_dict(value: object) -> NativeBuildReceipt:
    _require(isinstance(value, dict), "native build receipt is not a record")
    expected = {
        "schema",
        "source_name",
        "source_bytes",
        "source_sha256",
        "verified_source_sha256",
        "compiler_requested",
        "compiler_path",
        "compiler_sha256",
        "compiler_version",
        "flags",
        "binary_bytes",
        "binary_sha256",
        "binding_sha256",
    }
    _require(set(value) == expected, "native build receipt fields changed")
    record = dict(value)
    _require(isinstance(record["flags"], list), "native build flags are not a list")
    record["flags"] = tuple(record["flags"])
    try:
        return NativeBuildReceipt(**record)
    except (TypeError, ValueError) as error:
        raise Pair354PHCEvaluationError(f"invalid native build receipt: {error}") from error


def _valid_native_build_receipt(
    value: object,
    *,
    profile: dict[str, Any],
) -> bool:
    try:
        receipt = _native_build_receipt_from_dict(value)
        compiler = profile["compiler"]
        source = profile["native_cpp"]
        return (
            profile["backend"] == NATIVE_BACKEND
            and profile["content_sha256"] == content_sha256(profile)
            and receipt.schema == NATIVE_BUILD_SCHEMA
            and receipt.source_name == NATIVE_CPP_SOURCE.name
            and receipt.source_bytes == source["bytes"]
            and receipt.source_sha256 == source["file_sha256"]
            and receipt.verified_source_sha256 == source["file_sha256"]
            and receipt.compiler_requested == compiler["compiler_requested"]
            and receipt.compiler_path == compiler["compiler_path"]
            and receipt.compiler_sha256 == compiler["compiler_sha256"]
            and receipt.compiler_version == compiler["compiler_version"]
            and list(receipt.flags) == compiler["flags"]
            and Path(receipt.compiler_path).is_file()
            and file_sha256(receipt.compiler_path) == receipt.compiler_sha256
            and file_sha256(NATIVE_CPP_SOURCE) == receipt.source_sha256
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _canonicalize_native_result(
    native: object,
    *,
    bank: PathHadamardBank,
    point_orbits: Any,
    build_receipt: dict[str, Any],
) -> tuple[np.ndarray, list[int], str, dict[str, Any]]:
    try:
        raw = np.asarray(native.contributions)
        values = np.asarray(native.values)
        _require(raw.dtype.str == "<u4", "native contribution output is not canonical <u4")
        _require(values.dtype.str == "<u4", "native total output is not canonical <u4")
        _require(
            raw.flags.c_contiguous
            and raw.shape == (len(bank.candidates), point_orbits.orbit_count),
            "native contribution output has the wrong layout",
        )
        _require(
            values.shape == (len(bank.candidates),),
            "native total output has the wrong shape",
        )
        _require(
            (not raw.size or int(raw.max()) < NATIVE_MODULUS)
            and (not values.size or int(values.max()) < NATIVE_MODULUS),
            "native output is not reduced modulo 524287",
        )
        canonical = np.asarray(raw, dtype="<u8", order="C")
        _require(
            canonical.flags.c_contiguous
            and np.array_equal(canonical.astype("<u4"), raw)
            and np.array_equal(canonical.astype("<u4").astype("<u8"), canonical),
            "native <u4 to canonical <u8 normalization did not round-trip",
        )
        totals = np.zeros(len(bank.candidates), dtype=np.uint64)
        modulus_word = np.uint64(NATIVE_MODULUS)
        for orbit_index, orbit_size in enumerate(point_orbits.sizes):
            scaled = canonical[:, orbit_index] * np.uint64(int(orbit_size) % NATIVE_MODULUS)
            scaled %= modulus_word
            totals += scaled
            totals %= modulus_word
        _require(
            np.array_equal(totals, values.astype("<u8", copy=False)),
            "native totals disagree with canonical orbit-weighted contributions",
        )
        _require(
            native.native_build_sha256 == build_receipt["binding_sha256"],
            "native result build binding changed",
        )
        digest = _contribution_digest(bank, point_orbits, canonical, NATIVE_MODULUS)
        native_source = {
            "representation": "C-order candidate-major modular residue matrix",
            "dtype": "<u4",
            "shape": list(raw.shape),
            "bytes": int(raw.nbytes),
            "file_sha256": sha256(raw.tobytes(order="C")).hexdigest(),
        }
        native_source["content_sha256"] = content_sha256(native_source)
        canonicalization = {
            "operation": "lossless zero-extension from <u4 to <u8",
            "round_trip_equal": True,
            "weighted_totals_recomputed": True,
            "canonical_contribution_sha256": digest,
        }
        canonicalization["content_sha256"] = content_sha256(canonicalization)
        normalized = {
            "values": [int(value) for value in totals],
            "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
            "contribution_sha256": digest,
            "modulus": NATIVE_MODULUS,
            "backend": NATIVE_BACKEND,
            "batch_size": int(native.plan.batch_size),
            "workers": int(native.plan.workers),
            "elapsed_seconds": float(native.elapsed_seconds),
            "peak_rss_bytes": int(native.peak_rss_bytes),
            "preflight": native.plan.to_dict(),
            "bank_sha256": bank.bank_sha256,
            "native_source_dtype": "<u4",
            "canonical_receipt_dtype": "<u8",
            "native_source_contributions": native_source,
            "canonicalization": canonicalization,
            "native_build_sha256": native.native_build_sha256,
        }
        return canonical, normalized["values"], digest, normalized
    except (AttributeError, TypeError, ValueError) as error:
        if isinstance(error, Pair354PHCEvaluationError):
            raise
        raise Pair354PHCEvaluationError(f"invalid native evaluator output: {error}") from error


def _side_result(request: dict[str, Any], watchdog: _RSSWatchdog) -> dict[str, Any]:
    settings = request["settings"]
    watchdog.update("validating_worker_source_manifest")
    live_source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(
        live_source == request.get("source")
        and live_source["sha256"] == request.get("source_sha256"),
        "worker source manifest changed after parent admission",
    )
    watchdog.update("validating_audited_inputs")
    burnside = validate_burnside_input(
        Path(request["burnside_top_path"]),
        left_npz=Path(request["left_npz_path"]),
        right_npz=Path(request["right_npz_path"]),
        expected_l3_order=EXPECTED_L3_ORDER,
        expected_l4_order=EXPECTED_L4_ORDER,
        validate_npz_payloads=True,
        npz_payload_side=request["side"],
    )
    validate_pinned_production_input(burnside)
    full_bank, certificate = _bank_certificate(
        Path(request["bank_artifact_path"]),
        int(settings["candidate_count"]),
    )
    _require(full_bank.bank_sha256 == request["bank_sha256"], "worker bank digest changed")
    _require(certificate == request["bank_certificate"], "worker bank certificate changed")
    _require(
        _valid_backend_profile_without_subprocess(
            request.get("backend_profile"),
            settings=settings,
            bank=full_bank,
        ),
        "worker backend profile changed",
    )
    if settings["backend"] == NATIVE_BACKEND:
        _require(
            _valid_native_build_binding(
                request.get("native_build"),
                settings=settings,
                source=live_source,
                backend_profile=request["backend_profile"],
            ),
            "worker native build binding changed",
        )
    orbit = burnside.side(request["side"])
    _require(
        orbit.descriptor["file_sha256"] == request["orbit_npz_file_sha256"],
        "worker orbit input changed",
    )
    root, point_orbits = _load_orbit_problem(orbit)
    watchdog.check()
    watchdog.update("exact_preflight")
    if settings["backend"] != NATIVE_BACKEND:
        plan = preflight_line_hom_bank(
            root,
            point_orbits,
            full_bank,
            modulus=int(settings["modulus"]),
            backend=settings["backend"],
            batch_size=int(settings["batch_size"]),
            limits=_limits(settings),
        )
        _require(plan.admitted, "; ".join(plan.rejection_reasons))
        output: dict[str, Any] = {
            "mode": settings["mode"],
            "preflight": plan.to_dict(),
            "candidate_identifiers": request["candidate_identifiers"],
        }
        if settings["mode"] == "evaluate":
            watchdog.update("exact_bank_evaluation")
            result = evaluate_line_hom_bank(
                root,
                point_orbits,
                full_bank,
                modulus=int(settings["modulus"]),
                backend=settings["backend"],
                batch_size=int(settings["batch_size"]),
                limits=_limits(settings),
            )
            watchdog.check()
            contribution_path = Path(request["contribution_output_path"])
            descriptor = _write_contributions(
                contribution_path,
                result.orbit_contributions,
                request,
                result.contribution_sha256,
            )
            output.update(
                {
                    "values": [int(value) for value in result.values],
                    "result": result.to_dict(),
                    "contribution_artifact": descriptor,
                }
            )
        watchdog.update("finished")
        return output

    plan = preflight_native_bank(
        root,
        point_orbits,
        full_bank,
        batch_size=int(settings["batch_size"]),
        workers=int(settings["workers"]),
        limits=_native_limits(settings),
    )
    _require(plan.admitted, "; ".join(plan.rejection_reasons))
    _require(
        plan.max_native_columns <= MAX_NATIVE_COLUMNS,
        "native preflight exceeds the audited 64-column kernel width",
    )
    _require(
        plan.estimated_launch_rss_bytes < settings["max_rss_bytes"],
        "native estimated launch RSS did not finish strictly below its cap",
    )
    watchdog.update("load_verified_native_backend")
    native_build = request["native_build"]
    build_receipt = native_build["document"]["build_receipt"]
    with _LoadedNativeBank(native_build) as compiled:
        watchdog.check()
        loaded_kernel_self_test = _native_build_self_test(
            compiled,
            max_rss_bytes=settings["max_rss_bytes"],
        )
        _require(
            loaded_kernel_self_test
            == native_build["document"]["kernel_self_test"]
            == _expected_native_self_test(),
            "loaded native binary failed its deterministic kernel probe",
        )
        output = {
            "mode": settings["mode"],
            "preflight": plan.to_dict(),
            "candidate_identifiers": request["candidate_identifiers"],
            "native_build_receipt": build_receipt,
            "native_build_binding_sha256": native_build["content_sha256"],
            "backend_profile_sha256": request["backend_profile"]["content_sha256"],
            "native_kernel_self_test": loaded_kernel_self_test,
        }
        if settings["mode"] == "evaluate":
            watchdog.update("exact_native_bank_evaluation")
            native = evaluate_native_bank(
                root,
                point_orbits,
                full_bank,
                compiled=compiled,
                batch_size=int(settings["batch_size"]),
                workers=int(settings["workers"]),
                limits=_native_limits(settings),
            )
            canonical, values, digest, normalized = _canonicalize_native_result(
                native,
                bank=full_bank,
                point_orbits=point_orbits,
                build_receipt=build_receipt,
            )
            watchdog.check()
            contribution_descriptor = _write_contributions(
                Path(request["contribution_output_path"]),
                canonical,
                request,
                digest,
            )
            output.update(
                {
                    "values": values,
                    "result": normalized,
                    "contribution_artifact": contribution_descriptor,
                }
            )
    watchdog.update("finished")
    return output


def _worker_entry(request: dict[str, Any], output_path: str) -> None:
    destination = Path(output_path)
    started = time.perf_counter()
    try:
        with _RSSWatchdog(
            int(request["settings"]["max_rss_bytes"]),
            destination,
            request,
        ) as watchdog:
            result = _side_result(request, watchdog)
        document: dict[str, Any] = {
            "schema": SIDE_SCHEMA,
            "status": "ok",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "bank_sha256": request["bank_sha256"],
            "burnside_top_file_sha256": request["burnside_top_file_sha256"],
            "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
            "result": result,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "runtime": runtime_metadata(),
        }
    except Exception as error:  # noqa: BLE001 - durable worker failure record
        document = {
            "schema": SIDE_SCHEMA,
            "status": "error",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "bank_sha256": request["bank_sha256"],
            "burnside_top_file_sha256": request["burnside_top_file_sha256"],
            "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "runtime": runtime_metadata(),
        }
    atomic_write_json(destination, document)


def _failure_document(request: dict[str, Any], status: str, detail: str) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": SIDE_SCHEMA,
        "status": status,
        "side": request["side"],
        "run_nonce": request["run_nonce"],
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "bank_sha256": request["bank_sha256"],
        "burnside_top_file_sha256": request["burnside_top_file_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "error": detail,
    }
    document["content_sha256"] = content_sha256(document)
    return document


def _process_group_members(process_group_id: int) -> list[psutil.Process]:
    members: list[psutil.Process] = []
    for candidate in psutil.process_iter(["pid", "status"]):
        with suppress(psutil.Error, OSError):
            if (
                os.getpgid(candidate.pid) == process_group_id
                and candidate.status() != psutil.STATUS_ZOMBIE
            ):
                members.append(candidate)
    return members


def _terminate_process_tree(
    process: Any,
    *,
    process_group_id: int | None = None,
) -> None:
    """Terminate, escalate, join, and prove no spawned process remains live."""

    pid = getattr(process, "pid", None)
    descendants: list[psutil.Process] = []
    if type(pid) is int and pid > 0:
        with suppress(psutil.Error):
            descendants = psutil.Process(pid).children(recursive=True)
        with suppress(OSError):
            group = process_group_id
            if group is None and os.getpgid(pid) == pid:
                group = pid
            if group is not None:
                os.killpg(group, signal.SIGTERM)
    for descendant in descendants:
        with suppress(psutil.Error):
            descendant.terminate()
    if process.is_alive():
        process.terminate()
    process.join(timeout=10)
    surviving: list[psutil.Process] = []
    for descendant in descendants:
        with suppress(psutil.Error):
            if descendant.is_running():
                surviving.append(descendant)
    group_members = _process_group_members(process_group_id) if process_group_id is not None else []
    if process.is_alive() or surviving or group_members:
        with suppress(OSError):
            group = process_group_id
            if group is None and type(pid) is int and pid > 0 and os.getpgid(pid) == pid:
                group = pid
            if group is not None:
                os.killpg(group, signal.SIGKILL)
        for descendant in [*surviving, *group_members]:
            with suppress(psutil.Error):
                descendant.kill()
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        psutil.wait_procs([*surviving, *group_members], timeout=5)
    _require(not process.is_alive(), "child remained live after terminate/kill/join")
    for descendant in descendants:
        with suppress(psutil.Error):
            _require(not descendant.is_running(), "descendant remained live after tree kill")
    if process_group_id is not None:
        _require(
            not _process_group_members(process_group_id),
            "process-group member remained live after terminate/kill/join",
        )


def _valid_native_build_resource(value: object, request: dict[str, Any]) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "monitor",
            "build_worker_pid",
            "build_process_group_id",
            "parent_launch_peak_rss_bytes",
            "build_worker_peak_rss_bytes",
            "maximum_live_descendant_rss_bytes",
            "rusage_children_peak_rss_bytes",
            "maximum_live_tree_rss_bytes",
            "conservative_build_tree_peak_rss_bytes",
            "declared_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
            "build_tree_below_declared_cap",
            "parent_plus_build_tree_below_one_gib",
        }:
            return False
        numeric = {
            key: value[key]
            for key in value
            if key
            not in {
                "monitor",
                "build_tree_below_declared_cap",
                "parent_plus_build_tree_below_one_gib",
            }
        }
        if any(type(item) is not int or item < 0 for item in numeric.values()):
            return False
        conservative = max(
            value["maximum_live_tree_rss_bytes"],
            value["build_worker_peak_rss_bytes"]
            + max(
                value["maximum_live_descendant_rss_bytes"],
                value["rusage_children_peak_rss_bytes"],
            ),
        )
        configured_cap = request["settings"]["max_rss_bytes"]
        return (
            value["monitor"] == "recursive live process-tree RSS plus conservative peak sum"
            and value["build_worker_pid"] > 0
            and value["build_process_group_id"] == value["build_worker_pid"]
            and value["parent_launch_peak_rss_bytes"] == request["parent_launch_peak_rss_bytes"]
            and type(configured_cap) is int
            and 0 < configured_cap <= ABSOLUTE_RSS_CAP_BYTES
            and value["declared_rss_cap_bytes"] == configured_cap
            and value["whole_job_rss_boundary_bytes"] == WHOLE_JOB_RSS_BOUNDARY_BYTES
            and value["conservative_build_tree_peak_rss_bytes"] == conservative
            and value["maximum_live_tree_rss_bytes"] >= value["build_worker_peak_rss_bytes"]
            and value["maximum_live_tree_rss_bytes"] >= value["maximum_live_descendant_rss_bytes"]
            and value["build_tree_below_declared_cap"] is (conservative < configured_cap)
            and value["parent_plus_build_tree_below_one_gib"]
            is (
                request["parent_launch_peak_rss_bytes"] + conservative
                < WHOLE_JOB_RSS_BOUNDARY_BYTES
            )
            and value["build_tree_below_declared_cap"] is True
            and value["parent_plus_build_tree_below_one_gib"] is True
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _valid_native_build_binary(
    descriptor: object,
    receipt: object,
    *,
    request: dict[str, Any],
    build_receipt: dict[str, Any],
) -> bool:
    try:
        if not isinstance(descriptor, dict) or not isinstance(receipt, dict):
            return False
        path = Path(receipt["path"])
        return (
            set(descriptor)
            == {
                "schema",
                "run_nonce",
                "source_sha256",
                "backend_profile_sha256",
                "build_recipe_sha256",
                "native_build_sha256",
                "representation",
                "bytes",
                "file_sha256",
                "content_sha256",
            }
            and set(receipt) == {"path", "file_sha256", "bytes"}
            and descriptor["schema"] == NATIVE_BINARY_SCHEMA
            and descriptor["run_nonce"] == request["run_nonce"]
            and descriptor["source_sha256"] == request["source_sha256"]
            and descriptor["backend_profile_sha256"] == request["backend_profile"]["content_sha256"]
            and descriptor["build_recipe_sha256"] == request["build_recipe"]["content_sha256"]
            and descriptor["native_build_sha256"] == build_receipt["binding_sha256"]
            and descriptor["representation"] == NATIVE_BINARY_REPRESENTATION
            and descriptor["content_sha256"] == content_sha256(descriptor)
            and descriptor["bytes"] == build_receipt["binary_bytes"]
            and descriptor["file_sha256"] == build_receipt["binary_sha256"]
            and receipt["bytes"] == descriptor["bytes"]
            and receipt["file_sha256"] == descriptor["file_sha256"]
            and path.name == f"{descriptor['file_sha256']}.native"
            and path.is_file()
            and path.stat().st_size == descriptor["bytes"]
            and file_sha256(path) == descriptor["file_sha256"]
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _valid_native_build_document(
    document: object,
    *,
    request: dict[str, Any],
    binary_receipt: dict[str, Any],
) -> bool:
    try:
        if not isinstance(document, dict) or set(document) != {
            "schema",
            "status",
            "run_nonce",
            "source_sha256",
            "backend_profile_sha256",
            "build_recipe_sha256",
            "build_receipt",
            "binary_artifact",
            "abi_probe",
            "kernel_self_test",
            "resource",
            "elapsed_seconds",
            "runtime",
            "content_sha256",
        }:
            return False
        build_receipt = document["build_receipt"]
        self_test = document["kernel_self_test"]
        current_runtime = runtime_metadata()
        return (
            _valid_native_build_request(
                request,
                settings=request["settings"],
                source=request["source"],
                backend_profile=request["backend_profile"],
            )
            and document["schema"] == NATIVE_BUILD_ARTIFACT_SCHEMA
            and document["status"] == "ok"
            and document["run_nonce"] == request["run_nonce"]
            and document["source_sha256"] == request["source_sha256"]
            and document["backend_profile_sha256"] == request["backend_profile"]["content_sha256"]
            and document["build_recipe_sha256"] == request["build_recipe"]["content_sha256"]
            and document["content_sha256"] == content_sha256(document)
            and type(document["elapsed_seconds"]) in {int, float}
            and np.isfinite(document["elapsed_seconds"])
            and document["elapsed_seconds"] >= 0
            and _valid_runtime(document["runtime"])
            and all(
                document["runtime"][key] == current_runtime[key]
                for key in {
                    "python",
                    "implementation",
                    "platform",
                    "machine",
                    "hostname",
                }
            )
            and document["runtime"]["pid"] == document["resource"]["build_worker_pid"]
            and _valid_native_build_receipt(
                build_receipt,
                profile=request["backend_profile"],
            )
            and _valid_native_build_binary(
                document["binary_artifact"],
                binary_receipt,
                request=request,
                build_receipt=build_receipt,
            )
            and document["abi_probe"]
            == {"reported_modulus": NATIVE_MODULUS, "configured_c_abi": True}
            and self_test == _expected_native_self_test()
            and _valid_native_build_resource(document["resource"], request)
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _run_fresh_native_build(
    request: dict[str, Any],
    *,
    output_path: Path,
    binary_path: Path,
    timeout_seconds: int,
) -> tuple[dict[str, Any], int, int]:
    parent_before = _peak_rss_bytes()
    request["parent_launch_peak_rss_bytes"] = parent_before
    configured_cap = request["settings"]["max_rss_bytes"]
    _require(
        parent_before < configured_cap
        and parent_before + configured_cap < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "native build does not fit the strict parent-plus-subtree envelope",
    )
    context = mp.get_context("spawn")
    handshake_reader, handshake_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_native_build_worker_entry,
        args=(request, str(output_path), str(binary_path), handshake_writer),
        name="pair354-phc-native-build",
    )
    process.start()
    handshake_writer.close()
    started = time.monotonic()
    handshake_deadline = started + min(float(timeout_seconds), 10.0)
    while (
        process.is_alive()
        and not handshake_reader.poll(0.05)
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
        raise Pair354PHCEvaluationError(
            "native build worker did not establish its isolated process group"
        )
    parent_observed_tree_peak = 0
    parent_observed_peak = parent_before
    breached = False
    while process.is_alive() and time.monotonic() - started < timeout_seconds:
        current_parent_peak = _peak_rss_bytes()
        parent_observed_peak = max(parent_observed_peak, current_parent_peak)
        with suppress(psutil.Error):
            worker = psutil.Process(process.pid)
            tree_rss = int(worker.memory_info().rss) + sum(
                int(child.memory_info().rss) for child in worker.children(recursive=True)
            )
            parent_observed_tree_peak = max(parent_observed_tree_peak, tree_rss)
            if (
                tree_rss >= configured_cap
                or current_parent_peak + tree_rss >= WHOLE_JOB_RSS_BOUNDARY_BYTES
            ):
                breached = True
                break
        process.join(timeout=0.05)
    process.join(timeout=0)
    timed_out = process.is_alive() and time.monotonic() - started >= timeout_seconds
    if process.is_alive() and (timed_out or breached):
        _terminate_process_tree(process, process_group_id=process_group_id)
        raise Pair354PHCEvaluationError(
            "native build timed out" if timed_out else "native build exceeded its RSS envelope"
        )
    lingering_group = _process_group_members(process_group_id)
    if (
        process.exitcode != 0
        or not output_path.is_file()
        or not binary_path.is_file()
        or lingering_group
    ):
        if lingering_group:
            _terminate_process_tree(process, process_group_id=process_group_id)
        raise Pair354PHCEvaluationError(
            f"native build worker failed with status {process.exitcode}"
        )
    document = json.loads(output_path.read_text(encoding="utf-8"))
    _require(
        document.get("resource", {}).get("build_process_group_id") == process_group_id,
        "native build receipt process group disagrees with its launch handshake",
    )
    parent_observed_peak = max(parent_observed_peak, _peak_rss_bytes())
    return document, parent_observed_tree_peak, parent_observed_peak


def _native_build_binding(
    *,
    request: dict[str, Any],
    document: dict[str, Any],
    document_receipt: dict[str, Any],
    binary_receipt: dict[str, Any],
    parent_observed_tree_peak_rss_bytes: int,
    parent_observed_peak_rss_bytes: int,
) -> dict[str, Any]:
    conservative_build_tree_peak = max(
        parent_observed_tree_peak_rss_bytes,
        int(document["resource"]["conservative_build_tree_peak_rss_bytes"]),
    )
    binding = {
        "request": request,
        "document": document,
        "document_receipt": document_receipt,
        "binary_receipt": binary_receipt,
        "parent_observed_tree_peak_rss_bytes": parent_observed_tree_peak_rss_bytes,
        "parent_observed_peak_rss_bytes": parent_observed_peak_rss_bytes,
        "conservative_build_tree_peak_rss_bytes": conservative_build_tree_peak,
    }
    binding["content_sha256"] = content_sha256(binding)
    return binding


def _valid_native_build_binding(
    value: object,
    *,
    settings: dict[str, Any],
    source: dict[str, Any],
    backend_profile: dict[str, Any],
) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "request",
            "document",
            "document_receipt",
            "binary_receipt",
            "parent_observed_tree_peak_rss_bytes",
            "parent_observed_peak_rss_bytes",
            "conservative_build_tree_peak_rss_bytes",
            "content_sha256",
        }:
            return False
        request = value["request"]
        document = value["document"]
        observed = value["parent_observed_tree_peak_rss_bytes"]
        parent_observed = value["parent_observed_peak_rss_bytes"]
        resource_record = document["resource"]
        conservative_tree_peak = max(
            observed,
            resource_record["conservative_build_tree_peak_rss_bytes"],
        )
        return (
            value["content_sha256"] == content_sha256(value)
            and _valid_native_build_request(
                request,
                settings=settings,
                source=source,
                backend_profile=backend_profile,
            )
            and type(observed) is int
            and observed >= 0
            and value["conservative_build_tree_peak_rss_bytes"] == conservative_tree_peak
            and conservative_tree_peak < settings["max_rss_bytes"]
            and type(parent_observed) is int
            and request["parent_launch_peak_rss_bytes"] <= parent_observed
            and parent_observed < settings["max_rss_bytes"]
            and parent_observed + conservative_tree_peak < WHOLE_JOB_RSS_BOUNDARY_BYTES
            and _valid_native_build_document(
                document,
                request=request,
                binary_receipt=value["binary_receipt"],
            )
            and _valid_side_receipt(value["document_receipt"], document)
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


class _LoadedNativeBank:
    """Private verified copy of one admitted promoted native binary."""

    def __init__(self, binding: dict[str, Any]) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="ilg_phc_native_load_")
        try:
            document = binding["document"]
            receipt = _native_build_receipt_from_dict(document["build_receipt"])
            promoted = binding["binary_receipt"]
            promoted_path = Path(promoted["path"])
            payload = promoted_path.read_bytes()
            _require(
                len(payload) == receipt.binary_bytes
                and sha256(payload).hexdigest() == receipt.binary_sha256,
                "promoted native binary changed before private load",
            )
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            self.library_path = Path(self._temporary.name) / f"verified_native{suffix}"
            _atomic_write_bytes(self.library_path, payload)
            _require(
                self.library_path.read_bytes() == payload,
                "private native binary copy changed",
            )
            self.build_receipt = receipt
            self.library = ctypes.CDLL(str(self.library_path))
            CompiledNativeBank._configure(self)
            _require(
                file_sha256(self.library_path) == receipt.binary_sha256,
                "private native binary changed after loading",
            )
        except BaseException:
            self._temporary.cleanup()
            raise

    def close(self) -> None:
        self._temporary.cleanup()

    def __enter__(self) -> _LoadedNativeBank:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _run_fresh_side(
    request: dict[str, Any],
    output_path: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    configured_cap = int(request["settings"]["max_rss_bytes"])
    parent_before = _peak_rss_bytes()
    _require(
        parent_before < configured_cap,
        "parent reached the declared RSS cap before side launch",
    )
    _require(
        parent_before + configured_cap < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "parent plus one configured child does not fit the strict one-GiB job envelope",
    )
    context = mp.get_context("spawn")
    process = context.Process(
        target=_worker_entry,
        args=(request, str(output_path)),
        name=f"pair354-phc-bank-{request['side']}",
    )
    process.start()
    started = time.monotonic()
    while process.is_alive() and time.monotonic() - started < timeout_seconds:
        process.join(timeout=0.25)
    timed_out = process.is_alive()
    if timed_out:
        _terminate_process_tree(process)
    _require(
        _peak_rss_bytes() < configured_cap,
        "parent reached the declared RSS cap after side completion",
    )
    if timed_out:
        return _failure_document(request, "timeout", f"worker exceeded {timeout_seconds}s")
    if process.exitcode != 0:
        return _failure_document(
            request,
            "worker_failed",
            f"worker exited with status {process.exitcode}",
        )
    if not output_path.is_file():
        return _failure_document(
            request,
            "missing_worker_output",
            f"worker exited {process.exitcode} without a receipt",
        )
    try:
        document = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return _failure_document(request, "invalid_worker_output", str(error))
    return document


def _promote_file(source: Path, directory: Path) -> dict[str, Any]:
    digest = file_sha256(source)
    destination = directory / f"{digest}{source.suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        _require(file_sha256(destination) == digest, "existing promoted artifact changed")
    else:
        temporary = directory / f".{digest}.{uuid.uuid4().hex}.tmp"
        shutil.copyfile(source, temporary)
        _require(file_sha256(temporary) == digest, "promoted artifact copy changed")
        temporary.replace(destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": destination.stat().st_size,
    }


def _valid_side_receipt(receipt: object, embedded: dict[str, Any]) -> bool:
    try:
        if not isinstance(receipt, dict) or set(receipt) != {"path", "file_sha256", "bytes"}:
            return False
        path = Path(receipt["path"])
        if (
            not _is_sha256(receipt.get("file_sha256"))
            or type(receipt.get("bytes")) is not int
            or receipt["bytes"] <= 0
            or path.name != f"{receipt.get('file_sha256')}.json"
            or not path.is_file()
            or path.stat().st_size != receipt.get("bytes")
            or file_sha256(path) != receipt.get("file_sha256")
        ):
            return False
        persisted = json.loads(path.read_text(encoding="utf-8"))
        return persisted == embedded and persisted.get("content_sha256") == content_sha256(
            persisted
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _valid_request(
    request: object,
    *,
    side: str,
    settings: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    bank: PathHadamardBank,
    bank_certificate: dict[str, Any],
    backend_profile: dict[str, Any],
    native_build: dict[str, Any] | None,
    bank_artifact_path: Path,
    burnside: BurnsideInput,
) -> bool:
    if not isinstance(request, dict):
        return False
    orbit = burnside.side(side)
    nonce = request.get("run_nonce")
    try:
        return (
            set(request)
            == {
                "side",
                "run_nonce",
                "settings",
                "config_sha256",
                "source",
                "source_sha256",
                "backend_profile",
                "native_build",
                "bank_sha256",
                "bank_certificate",
                "candidate_identifiers",
                "bank_artifact_path",
                "burnside_top_path",
                "burnside_top_file_sha256",
                "left_npz_path",
                "right_npz_path",
                "orbit_npz_file_sha256",
                "contribution_output_path",
            }
            and request.get("side") == side
            and isinstance(nonce, str)
            and len(nonce) == 32
            and bytes.fromhex(nonce) is not None
            and request.get("settings") == settings
            and request.get("config_sha256") == config_sha256
            and request.get("source") == source
            and request.get("source_sha256") == source["sha256"]
            and request.get("backend_profile") == backend_profile
            and request.get("native_build") == native_build
            and request.get("bank_sha256") == bank.bank_sha256
            and request.get("bank_certificate") == bank_certificate
            and request.get("candidate_identifiers")
            == [candidate.identifier for candidate in bank.candidates]
            and Path(request["bank_artifact_path"]).resolve() == bank_artifact_path.resolve()
            and Path(request["burnside_top_path"]).resolve() == burnside.path.resolve()
            and request.get("burnside_top_file_sha256") == burnside.file_sha256
            and Path(request["left_npz_path"]).resolve() == burnside.side("left").path.resolve()
            and Path(request["right_npz_path"]).resolve() == burnside.side("right").path.resolve()
            and request.get("orbit_npz_file_sha256") == orbit.descriptor["file_sha256"]
            and isinstance(request.get("contribution_output_path"), str)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _valid_runtime(value: object) -> bool:
    required = {"python", "implementation", "platform", "machine", "hostname", "pid"}
    return (
        isinstance(value, dict)
        and set(value) == required
        and type(value.get("pid")) is int
        and value["pid"] > 0
        and all(isinstance(value.get(key), str) and bool(value[key]) for key in required - {"pid"})
    )


def _expected_rejection_reasons(preflight: dict[str, Any], settings: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if preflight["q_scalar_matvecs"] > settings["max_q_scalar_matvecs"]:
        reasons.append(
            f"{preflight['q_scalar_matvecs']:,} scalar Q matvecs exceed cap "
            f"{settings['max_q_scalar_matvecs']:,}"
        )
    if preflight["edge_column_updates"] > settings["max_edge_column_updates"]:
        reasons.append(
            f"{preflight['edge_column_updates']:,} edge-column updates exceed cap "
            f"{settings['max_edge_column_updates']:,}"
        )
    if preflight["candidate_row_updates"] > settings["max_candidate_row_updates"]:
        reasons.append(
            f"{preflight['candidate_row_updates']:,} candidate-row updates exceed cap "
            f"{settings['max_candidate_row_updates']:,}"
        )
    if preflight["estimated_peak_payload_bytes"] > settings["max_payload_bytes"]:
        reasons.append(
            f"estimated peak payload {preflight['estimated_peak_payload_bytes']:,} bytes "
            f"exceeds cap {settings['max_payload_bytes']:,}"
        )
    if preflight["estimated_launch_rss_bytes"] >= settings["max_rss_bytes"]:
        reasons.append(
            f"estimated launch RSS {preflight['estimated_launch_rss_bytes']:,} bytes "
            f"reaches or exceeds cap {settings['max_rss_bytes']:,}"
        )
    return reasons


def _valid_resource_preflight(
    observed: dict[str, Any],
    expected: dict[str, Any],
    settings: dict[str, Any],
) -> bool:
    try:
        variable = {
            "observed_process_peak_rss_bytes",
            "estimated_launch_rss_bytes",
            "admitted",
            "rejection_reasons",
        }
        if (
            not isinstance(observed, dict)
            or set(observed) != set(expected)
            or any(observed[key] != expected[key] for key in observed if key not in variable)
        ):
            return False
        integer_fields = set(observed) - {
            "path_powers",
            "backend",
            "admitted",
            "rejection_reasons",
            "bank_sha256",
        }
        if any(type(observed[key]) is not int or observed[key] < 0 for key in integer_fields):
            return False
        if (
            not isinstance(observed["path_powers"], list)
            or any(type(value) is not int or value < 1 for value in observed["path_powers"])
            or type(observed["admitted"]) is not bool
            or not isinstance(observed["rejection_reasons"], list)
            or any(
                not isinstance(reason, str) or not reason
                for reason in observed["rejection_reasons"]
            )
            or not _is_sha256(observed["bank_sha256"])
        ):
            return False
        evaluation_extra = (
            observed["sparse_operator_retained_bytes"]
            + observed["retained_node_payload_bytes"]
            + observed["worker_workspace_bytes"]
            + observed["contribution_payload_bytes"]
        )
        expected_launch = max(
            observed["estimated_peak_payload_bytes"] + settings["rss_headroom_bytes"],
            observed["observed_process_peak_rss_bytes"] + evaluation_extra,
        )
        reasons = _expected_rejection_reasons(observed, settings)
        return (
            observed["estimated_launch_rss_bytes"] == expected_launch
            and observed["rejection_reasons"] == reasons
            and observed["admitted"] is (not reasons)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _valid_native_resource_preflight(
    observed: object,
    *,
    root: Any,
    point_orbits: Any,
    bank: PathHadamardBank,
    settings: dict[str, Any],
) -> bool:
    try:
        if not isinstance(observed, dict):
            return False
        observed_peak = observed["observed_peak_rss_bytes"]
        if type(observed_peak) is not int or observed_peak < 0:
            return False
        expected = preflight_native_bank(
            root,
            point_orbits,
            bank,
            batch_size=int(settings["batch_size"]),
            workers=int(settings["workers"]),
            limits=_native_limits(settings),
            observed_peak_rss_bytes=observed_peak,
        ).to_dict()
        return (
            observed == expected
            and observed["admitted"] is True
            and observed["kernel_width_safe"] is True
            and observed["arithmetic_safe"] is True
            and observed["work_safe"] is True
            and observed["memory_safe"] is True
            and observed["max_native_columns"] <= MAX_NATIVE_COLUMNS
            and observed["estimated_launch_rss_bytes"] < settings["max_rss_bytes"]
            and observed["bank_sha256"] == PRODUCTION_BANK_SHA256
            and observed["batch_size"] == 8
            and observed["workers"] == 4
        )
    except (KeyError, TypeError, ValueError):
        return False


def _validate_contribution_receipt(
    descriptor: dict[str, Any],
    receipt: dict[str, Any],
    *,
    request: dict[str, Any],
    bank: PathHadamardBank,
    orbit: OrbitInput,
    expected_values: list[int],
    expected_native_source_sha256: str | None = None,
) -> bool:
    try:
        path = Path(receipt["path"])
        if (
            not isinstance(receipt, dict)
            or set(receipt) != {"path", "file_sha256", "bytes"}
            or set(descriptor)
            != {
                "schema",
                "side",
                "run_nonce",
                "config_sha256",
                "source_sha256",
                "bank_sha256",
                "orbit_npz_file_sha256",
                "candidate_identifiers_sha256",
                "root_gluing_semantics_sha256",
                "modulus",
                "representation",
                "dtype",
                "shape",
                "bytes",
                "file_sha256",
                "content_sha256",
                "contribution_sha256",
            }
            or path.name != f"{receipt.get('file_sha256')}.u64"
            or descriptor.get("schema") != CONTRIBUTION_SCHEMA
            or descriptor.get("content_sha256") != content_sha256(descriptor)
            or descriptor.get("side") != request["side"]
            or descriptor.get("run_nonce") != request["run_nonce"]
            or descriptor.get("config_sha256") != request["config_sha256"]
            or descriptor.get("source_sha256") != request["source_sha256"]
            or descriptor.get("bank_sha256") != bank.bank_sha256
            or descriptor.get("orbit_npz_file_sha256") != orbit.descriptor["file_sha256"]
            or descriptor.get("candidate_identifiers_sha256")
            != canonical_sha256(request["candidate_identifiers"])
            or descriptor.get("root_gluing_semantics_sha256")
            != request["bank_certificate"]["root_gluing_semantics_sha256"]
            or descriptor.get("modulus") != request["settings"]["modulus"]
            or descriptor.get("representation") != CONTRIBUTION_REPRESENTATION
            or descriptor.get("dtype") != "<u8"
            or descriptor.get("shape") != [len(bank.candidates), int(orbit.metadata["orbit_count"])]
            or type(descriptor.get("bytes")) is not int
            or descriptor.get("bytes")
            != 8 * len(bank.candidates) * int(orbit.metadata["orbit_count"])
            or not _is_sha256(descriptor.get("file_sha256"))
            or not _is_sha256(descriptor.get("content_sha256"))
            or not _is_sha256(descriptor.get("contribution_sha256"))
            or type(receipt.get("bytes")) is not int
            or not _is_sha256(receipt.get("file_sha256"))
            or receipt.get("file_sha256") != descriptor.get("file_sha256")
            or receipt.get("bytes") != descriptor.get("bytes")
            or not path.is_file()
            or file_sha256(path) != descriptor.get("file_sha256")
            or path.stat().st_size != descriptor.get("bytes")
        ):
            return False
        array = np.fromfile(path, dtype="<u8").reshape(tuple(descriptor["shape"]))
        root, point_orbits = _load_orbit_problem(orbit)
        if array.size and int(array.max()) >= request["settings"]["modulus"]:
            return False
        if expected_native_source_sha256 is not None:
            if not _is_sha256(expected_native_source_sha256):
                return False
            narrowed = np.asarray(array, dtype="<u4", order="C")
            if (
                not np.array_equal(narrowed.astype("<u8"), array)
                or sha256(narrowed.tobytes(order="C")).hexdigest() != expected_native_source_sha256
            ):
                return False
        modulus = int(request["settings"]["modulus"])
        totals = np.zeros(len(bank.candidates), dtype=np.uint64)
        word = np.uint64(modulus)
        for index, size in enumerate(point_orbits.sizes):
            scaled = array[:, index] * np.uint64(int(size) % modulus)
            scaled %= word
            totals += scaled
            totals %= word
        digest = _contribution_digest(bank, point_orbits, array, modulus)
        del root
        return [int(value) for value in totals] == expected_values and descriptor.get(
            "contribution_sha256"
        ) == digest
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _valid_side(
    document: dict[str, Any],
    request: dict[str, Any],
    *,
    bank: PathHadamardBank,
    orbit: OrbitInput,
    contribution_receipt: dict[str, Any] | None,
) -> bool:
    try:
        settings = request["settings"]
        native_backend = settings["backend"] == NATIVE_BACKEND
        if (
            set(document)
            != {
                "schema",
                "status",
                "side",
                "run_nonce",
                "config_sha256",
                "source_sha256",
                "bank_sha256",
                "burnside_top_file_sha256",
                "orbit_npz_file_sha256",
                "result",
                "elapsed_seconds",
                "peak_rss_bytes",
                "runtime",
                "content_sha256",
            }
            or type(document.get("elapsed_seconds")) not in {int, float}
            or not np.isfinite(document["elapsed_seconds"])
            or document["elapsed_seconds"] < 0
            or document.get("content_sha256") != content_sha256(document)
            or document.get("schema") != SIDE_SCHEMA
            or document.get("status") != "ok"
            or document.get("side") != request["side"]
            or document.get("run_nonce") != request["run_nonce"]
            or document.get("config_sha256") != request["config_sha256"]
            or document.get("source_sha256") != request["source_sha256"]
            or document.get("bank_sha256") != bank.bank_sha256
            or document.get("burnside_top_file_sha256") != request["burnside_top_file_sha256"]
            or document.get("orbit_npz_file_sha256") != orbit.descriptor["file_sha256"]
            or type(document.get("peak_rss_bytes")) is not int
            or not 0 <= document["peak_rss_bytes"] < settings["max_rss_bytes"]
            or not _valid_runtime(document.get("runtime"))
        ):
            return False
        result = document.get("result")
        if not isinstance(result, dict) or result.get("mode") != settings["mode"]:
            return False
        if result.get("candidate_identifiers") != request["candidate_identifiers"]:
            return False
        if not _valid_backend_profile(
            request.get("backend_profile"),
            settings=settings,
            bank=bank,
        ):
            return False
        root, point_orbits = _load_orbit_problem(orbit)
        preflight = result.get("preflight")
        if not isinstance(preflight, dict):
            return False
        build_receipt: dict[str, Any] | None = None
        if native_backend:
            build_receipt = result.get("native_build_receipt")
            if (
                not isinstance(build_receipt, dict)
                or not _valid_native_build_binding(
                    request.get("native_build"),
                    settings=settings,
                    source=request["source"],
                    backend_profile=request["backend_profile"],
                )
                or build_receipt != request["native_build"]["document"]["build_receipt"]
                or result.get("native_build_binding_sha256")
                != request["native_build"]["content_sha256"]
                or result.get("backend_profile_sha256")
                != request["backend_profile"]["content_sha256"]
                or result.get("native_kernel_self_test")
                != request["native_build"]["document"]["kernel_self_test"]
                or result.get("native_kernel_self_test") != _expected_native_self_test()
                or not _valid_native_build_receipt(
                    build_receipt,
                    profile=request["backend_profile"],
                )
                or preflight.get("vertices") != orbit.metadata["l3_order"]
                or preflight.get("edges") != orbit.metadata["target_order"]
                or preflight.get("point_orbits") != orbit.metadata["orbit_count"]
                or preflight.get("candidates") != len(bank.candidates)
                or preflight.get("observed_peak_rss_bytes", document["peak_rss_bytes"] + 1)
                > document["peak_rss_bytes"]
                or not _valid_native_resource_preflight(
                    preflight,
                    root=root,
                    point_orbits=point_orbits,
                    bank=bank,
                    settings=settings,
                )
            ):
                return False
        else:
            if request.get("native_build") is not None:
                return False
            if (
                preflight.get("admitted") is not True
                or preflight.get("bank_sha256") != bank.bank_sha256
                or preflight.get("candidates") != len(bank.candidates)
                or preflight.get("point_orbits") != orbit.metadata["orbit_count"]
                or preflight.get("root_vertices") != orbit.metadata["l3_order"]
                or preflight.get("root_edges") != orbit.metadata["target_order"]
                or preflight.get("modulus") != settings["modulus"]
                or preflight.get("batch_size") != settings["batch_size"]
                or preflight.get("backend") != settings["backend"]
                or type(preflight.get("observed_process_peak_rss_bytes")) is not int
                or preflight["observed_process_peak_rss_bytes"] > document["peak_rss_bytes"]
            ):
                return False
            expected_preflight = preflight_line_hom_bank(
                root,
                point_orbits,
                bank,
                modulus=int(settings["modulus"]),
                backend=settings["backend"],
                batch_size=int(settings["batch_size"]),
                limits=_limits(settings),
            ).to_dict()
            if not _valid_resource_preflight(preflight, expected_preflight, settings):
                return False
        if settings["mode"] == "preflight":
            expected_keys = {"mode", "preflight", "candidate_identifiers"}
            if native_backend:
                expected_keys |= {
                    "native_build_receipt",
                    "native_build_binding_sha256",
                    "backend_profile_sha256",
                    "native_kernel_self_test",
                }
            return set(result) == expected_keys and contribution_receipt is None
        values = result.get("values")
        nested = result.get("result")
        descriptor = result.get("contribution_artifact")
        expected_result_keys = {
            "mode",
            "preflight",
            "candidate_identifiers",
            "values",
            "result",
            "contribution_artifact",
        }
        expected_nested_keys = {
            "values",
            "candidate_identifiers",
            "contribution_sha256",
            "modulus",
            "backend",
            "batch_size",
            "elapsed_seconds",
            "peak_rss_bytes",
            "preflight",
            "bank_sha256",
        }
        if native_backend:
            expected_result_keys |= {
                "native_build_receipt",
                "native_build_binding_sha256",
                "backend_profile_sha256",
                "native_kernel_self_test",
            }
            expected_nested_keys |= {
                "workers",
                "native_source_dtype",
                "canonical_receipt_dtype",
                "native_source_contributions",
                "canonicalization",
                "native_build_sha256",
            }
        if (
            not isinstance(values, list)
            or len(values) != len(bank.candidates)
            or any(
                type(value) is not int or not 0 <= value < settings["modulus"] for value in values
            )
            or not isinstance(nested, dict)
            or set(result) != expected_result_keys
            or set(nested) != expected_nested_keys
            or nested.get("values") != values
            or nested.get("candidate_identifiers") != request["candidate_identifiers"]
            or nested.get("bank_sha256") != bank.bank_sha256
            or nested.get("modulus") != settings["modulus"]
            or nested.get("backend") != settings["backend"]
            or nested.get("batch_size") != settings["batch_size"]
            or type(nested.get("elapsed_seconds")) not in {int, float}
            or not np.isfinite(nested["elapsed_seconds"])
            or not 0 <= nested["elapsed_seconds"] <= document["elapsed_seconds"]
            or type(nested.get("peak_rss_bytes")) is not int
            or not 0 <= nested["peak_rss_bytes"] <= document["peak_rss_bytes"]
            or not isinstance(descriptor, dict)
            or contribution_receipt is None
        ):
            return False
        nested_preflight = nested.get("preflight")
        if not isinstance(nested_preflight, dict):
            return False
        if native_backend:
            native_source = nested.get("native_source_contributions")
            canonicalization = nested.get("canonicalization")
            if (
                nested.get("workers") != settings["workers"]
                or nested.get("native_source_dtype") != "<u4"
                or nested.get("canonical_receipt_dtype") != "<u8"
                or not isinstance(native_source, dict)
                or set(native_source)
                != {
                    "representation",
                    "dtype",
                    "shape",
                    "bytes",
                    "file_sha256",
                    "content_sha256",
                }
                or native_source.get("representation")
                != "C-order candidate-major modular residue matrix"
                or native_source.get("dtype") != "<u4"
                or native_source.get("shape") != [len(bank.candidates), point_orbits.orbit_count]
                or native_source.get("bytes") != 4 * len(bank.candidates) * point_orbits.orbit_count
                or not _is_sha256(native_source.get("file_sha256"))
                or native_source.get("content_sha256") != content_sha256(native_source)
                or not isinstance(canonicalization, dict)
                or set(canonicalization)
                != {
                    "operation",
                    "round_trip_equal",
                    "weighted_totals_recomputed",
                    "canonical_contribution_sha256",
                    "content_sha256",
                }
                or canonicalization.get("operation") != "lossless zero-extension from <u4 to <u8"
                or canonicalization.get("round_trip_equal") is not True
                or canonicalization.get("weighted_totals_recomputed") is not True
                or canonicalization.get("canonical_contribution_sha256")
                != nested.get("contribution_sha256")
                or canonicalization.get("content_sha256") != content_sha256(canonicalization)
                or nested.get("native_build_sha256") != build_receipt["binding_sha256"]
                or nested_preflight.get("observed_peak_rss_bytes", -1)
                < preflight["observed_peak_rss_bytes"]
                or nested_preflight.get("observed_peak_rss_bytes", nested["peak_rss_bytes"] + 1)
                > nested["peak_rss_bytes"]
                or not _valid_native_resource_preflight(
                    nested_preflight,
                    root=root,
                    point_orbits=point_orbits,
                    bank=bank,
                    settings=settings,
                )
            ):
                return False
        elif (
            nested_preflight.get("admitted") is not True
            or nested_preflight.get("observed_process_peak_rss_bytes", -1)
            < preflight["observed_process_peak_rss_bytes"]
            or nested_preflight.get(
                "observed_process_peak_rss_bytes", document["peak_rss_bytes"] + 1
            )
            > nested["peak_rss_bytes"]
            or not _valid_resource_preflight(nested_preflight, expected_preflight, settings)
        ):
            return False
        if descriptor.get("contribution_sha256") != nested.get("contribution_sha256"):
            return False
        return _validate_contribution_receipt(
            descriptor,
            contribution_receipt,
            request=request,
            bank=bank,
            orbit=orbit,
            expected_values=values,
            expected_native_source_sha256=(
                nested["native_source_contributions"]["file_sha256"] if native_backend else None
            ),
        )
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _comparison(
    left: dict[str, Any],
    right: dict[str, Any],
    bank: PathHadamardBank,
    modulus: int,
) -> dict[str, Any]:
    left_values = left["result"]["values"]
    right_values = right["result"]["values"]
    mismatches = [
        {
            "priority": index,
            "candidate_identifier": bank.candidates[index].identifier,
            "candidate_graph_sha256": bank.candidates[index].graph_sha256,
            "tree_decomposition_sha256": bank.candidates[index].decomposition_sha256,
            "left_residue": left_value,
            "right_residue": right_value,
        }
        for index, (left_value, right_value) in enumerate(
            zip(left_values, right_values, strict=True)
        )
        if left_value != right_value
    ]
    return {
        "modulus": modulus,
        "left_residues": left_values,
        "right_residues": right_values,
        "mismatches": mismatches,
        "separated": bool(mismatches),
        "first_positive_witness": mismatches[0] if mismatches else None,
        "claim": "exact-positive-witness" if mismatches else "no-positive-witness-in-bank-at-prime",
        "positive_semantics": (
            "one unequal modular residue proves unequal integer homomorphism counts for "
            "the corresponding explicit width-two graph"
        ),
        "equal_semantics": "equal residues are inconclusive",
        "hashes_decide_equality": False,
    }


def _exactness_record() -> dict[str, str]:
    return {
        "arithmetic": "exact modulo the declared prime",
        "positive": "an unequal residue is a rigorous integer hom-count witness",
        "equal": "equal residues are inconclusive",
        "hashes": "content/provenance binding only; never mathematical equality",
        "native_digest": (
            "the benchmark-specific <u4> digest is excluded; production widens to <u8> "
            "and recomputes the canonical core contribution digest"
        ),
    }


def _valid_live_inputs(
    bindings: object,
    *,
    settings: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
    evaluated_bank: PathHadamardBank | None = None,
) -> bool:
    """Re-hash every external artifact used by a cached terminal result."""

    try:
        if not isinstance(bindings, dict):
            return False
        top = bindings["burnside_top"]
        top_path = Path(top["path"])
        if (
            not top_path.is_file()
            or file_sha256(top_path) != top["file_sha256"]
            or json.loads(top_path.read_text(encoding="utf-8")).get("content_sha256")
            != top["content_sha256"]
        ):
            return False
        for side in ("left", "right"):
            orbit = bindings["orbit_npzs"][side]
            orbit_path = Path(orbit["path"])
            if (
                not orbit_path.is_file()
                or type(orbit["bytes"]) is not int
                or orbit["bytes"] <= 0
                or orbit_path.stat().st_size != orbit["bytes"]
                or file_sha256(orbit_path) != orbit["file_sha256"]
            ):
                return False
        bank = bindings["bank"]
        bank_path = Path(bank["path"])
        persisted = json.loads(bank_path.read_text(encoding="utf-8"))
        base_valid = (
            bank_path.is_file()
            and file_sha256(bank_path) == bank["file_sha256"]
            and persisted.get("content_sha256") == bank["content_sha256"]
            and persisted.get("content_sha256") == content_sha256(persisted)
        )
        if not base_valid or settings is None or source is None or evaluated_bank is None:
            return base_valid
        profile = bindings["backend_profile"]
        if not _valid_backend_profile(profile, settings=settings, bank=evaluated_bank):
            return False
        native_build = bindings.get("native_build")
        return (
            _valid_native_build_binding(
                native_build,
                settings=settings,
                source=source,
                backend_profile=profile,
            )
            if settings["backend"] == NATIVE_BACKEND
            else native_build is None
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _resource_envelope_record(
    sides: dict[str, Any],
    *,
    settings: dict[str, Any],
    parent_peak_rss_bytes: int,
    native_build: dict[str, Any] | None = None,
) -> dict[str, Any]:
    child_peaks = {side: int(sides[side]["peak_rss_bytes"]) for side in ("left", "right")}
    maximum_child_peak = max(child_peaks.values())
    native_build_peak = (
        0 if native_build is None else int(native_build["conservative_build_tree_peak_rss_bytes"])
    )
    maximum_stage_child_peak = max(maximum_child_peak, native_build_peak)
    combined_upper_bound = parent_peak_rss_bytes + maximum_stage_child_peak
    return {
        "side_execution": "strictly sequential; at most one live side child",
        "maximum_live_side_children": 1,
        "declared_per_process_rss_cap_bytes": settings["max_rss_bytes"],
        "absolute_configurable_rss_cap_bytes": ABSOLUTE_RSS_CAP_BYTES,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "parent_final_peak_rss_bytes": parent_peak_rss_bytes,
        "child_final_peak_rss_bytes": child_peaks,
        "maximum_child_peak_rss_bytes": maximum_child_peak,
        "native_build_tree_peak_rss_bytes": native_build_peak,
        "maximum_stage_child_peak_rss_bytes": maximum_stage_child_peak,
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
    native_build: dict[str, Any] | None = None,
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
            "native_build_tree_peak_rss_bytes",
            "maximum_stage_child_peak_rss_bytes",
            "conservative_parent_plus_child_peak_bytes",
            "parent_below_declared_cap",
            "children_below_declared_cap",
            "whole_job_envelope_passed",
        }:
            return False
        parent_peak = value["parent_final_peak_rss_bytes"]
        return (
            type(parent_peak) is int
            and parent_peak >= 0
            and value
            == _resource_envelope_record(
                sides,
                settings=settings,
                parent_peak_rss_bytes=parent_peak,
                native_build=native_build,
            )
            and value["parent_below_declared_cap"] is True
            and value["children_below_declared_cap"] is True
            and value["whole_job_envelope_passed"] is True
        )
    except (KeyError, TypeError, ValueError):
        return False


def _cached_result_valid(
    document: object,
    *,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    config_sha256: str,
    source: dict[str, Any],
    bank: PathHadamardBank,
    bank_certificate: dict[str, Any],
    bank_artifact_path: Path,
    burnside: BurnsideInput,
) -> bool:
    try:
        if not isinstance(document, dict):
            return False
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
                "bank_sha256",
                "requests",
                "sides",
                "side_receipts",
                "contribution_receipts",
                "comparison",
                "exactness",
                "resource_envelope",
                "runtime",
                "content_sha256",
            }
            or document.get("schema") != SCHEMA
            or document.get("status") != "ok"
            or document.get("content_sha256") != content_sha256(document)
            or document.get("source") != source
            or document.get("source_sha256") != source["sha256"]
            or document.get("settings") != settings
            or document.get("bindings") != bindings
            or document.get("config_sha256") != config_sha256
            or document.get("bank_sha256") != bank.bank_sha256
            or document.get("exactness") != _exactness_record()
            or not _valid_runtime(document.get("runtime"))
            or canonical_sha256({"settings": settings, "bindings": bindings}) != config_sha256
            or not _valid_live_inputs(
                bindings,
                settings=settings,
                source=source,
                evaluated_bank=bank,
            )
        ):
            return False
        requests = document.get("requests")
        sides = document.get("sides")
        side_receipts = document.get("side_receipts")
        contribution_receipts = document.get("contribution_receipts")
        if not all(
            isinstance(item, dict)
            for item in (requests, sides, side_receipts, contribution_receipts)
        ):
            return False
        expected_contribution_keys = {"left", "right"} if settings["mode"] == "evaluate" else set()
        if (
            set(requests) != {"left", "right"}
            or set(sides) != {"left", "right"}
            or set(side_receipts) != {"left", "right"}
            or set(contribution_receipts) != expected_contribution_keys
        ):
            return False
        for side in ("left", "right"):
            if (
                not _valid_request(
                    requests[side],
                    side=side,
                    settings=settings,
                    config_sha256=config_sha256,
                    source=source,
                    bank=bank,
                    bank_certificate=bank_certificate,
                    backend_profile=bindings["backend_profile"],
                    native_build=bindings.get("native_build"),
                    bank_artifact_path=bank_artifact_path,
                    burnside=burnside,
                )
                or not _valid_side_receipt(side_receipts[side], sides[side])
                or not _valid_side(
                    sides[side],
                    requests[side],
                    bank=bank,
                    orbit=burnside.side(side),
                    contribution_receipt=contribution_receipts.get(side),
                )
            ):
                return False
        if not _valid_resource_envelope(
            document.get("resource_envelope"),
            sides=sides,
            settings=settings,
            native_build=bindings.get("native_build"),
        ):
            return False
        expected_comparison = (
            _comparison(sides["left"], sides["right"], bank, int(settings["modulus"]))
            if settings["mode"] == "evaluate"
            else None
        )
        return document.get("comparison") == expected_comparison
    except (KeyError, OSError, TypeError, ValueError, Pair354PHCEvaluationError):
        return False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--left-npz", type=Path)
    parser.add_argument("--right-npz", type=Path)
    parser.add_argument("--bank-artifact", type=Path, default=DEFAULT_BANK_ARTIFACT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=32)
    parser.add_argument(
        "--backend",
        choices=(NATIVE_BACKEND, "numpy", "scipy"),
        default=NATIVE_BACKEND,
    )
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16), default=8)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--modulus", type=int, default=DEFAULT_MODULUS)
    parser.add_argument("--series-group-size", type=int, default=4)
    parser.add_argument("--max-series-recurrences", type=int, default=32)
    parser.add_argument("--edge-chunk-size", type=int, default=262_144)
    parser.add_argument("--max-rss-mb", type=int, default=DEFAULT_RSS_CAP_BYTES // 1024**2)
    parser.add_argument("--rss-headroom-mb", type=int, default=96)
    parser.add_argument("--max-payload-mb", type=int, default=704)
    parser.add_argument("--max-q-scalar-matvecs", type=int, default=2_000_000)
    parser.add_argument("--max-edge-column-updates", type=int, default=200_000_000_000)
    parser.add_argument("--max-candidate-row-updates", type=int, default=100_000_000_000)
    parser.add_argument("--timeout-seconds", type=int, default=21_600)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive = (
        args.candidate_count,
        args.series_group_size,
        args.max_series_recurrences,
        args.edge_chunk_size,
        args.max_rss_mb,
        args.max_payload_mb,
        args.max_q_scalar_matvecs,
        args.max_edge_column_updates,
        args.max_candidate_row_updates,
        args.timeout_seconds,
    )
    if any(value < 1 for value in positive) or args.rss_headroom_mb < 0:
        parser.error("resource limits must be positive; RSS headroom may be zero")
    if args.candidate_count > 32:
        parser.error("--candidate-count must be at most 32")
    if args.max_rss_mb * 1024**2 > ABSOLUTE_RSS_CAP_BYTES:
        parser.error("--max-rss-mb must be at most 960 MiB")
    if args.backend == NATIVE_BACKEND and (
        args.candidate_count != 32
        or args.modulus != NATIVE_MODULUS
        or args.batch_size != 8
        or args.workers != 4
        or args.series_group_size != 4
        or args.max_series_recurrences != 32
    ):
        parser.error(
            "native-m19 requires candidate-count=32, modulus=524287, batch-size=8, "
            "workers=4, series-group-size=4, and max-series-recurrences=32"
        )
    if args.backend != NATIVE_BACKEND and args.batch_size == 16:
        parser.error("NumPy/SciPy oracle modes support batch-size at most 8")
    if not isinstance(args.compiler, str) or not args.compiler or "\0" in args.compiler:
        parser.error("--compiler must be a nonempty executable name")
    try:
        _validate_modulus(args.modulus)
    except ValueError as error:
        parser.error(str(error))


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    burnside = validate_burnside_input(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    bank, bank_certificate = _bank_certificate(args.bank_artifact, args.candidate_count)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "evaluate" if args.evaluate else "preflight",
        "candidate_count": args.candidate_count,
        "backend": args.backend,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "compiler": args.compiler,
        "modulus": args.modulus,
        "series_group_size": args.series_group_size,
        "max_series_recurrences": args.max_series_recurrences,
        "edge_chunk_size": args.edge_chunk_size,
        "max_rss_bytes": args.max_rss_mb * 1024**2,
        "rss_headroom_bytes": args.rss_headroom_mb * 1024**2,
        "max_payload_bytes": args.max_payload_mb * 1024**2,
        "max_q_scalar_matvecs": args.max_q_scalar_matvecs,
        "max_edge_column_updates": args.max_edge_column_updates,
        "max_candidate_row_updates": args.max_candidate_row_updates,
        "timeout_seconds": args.timeout_seconds,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "fresh_child_per_side": True,
        "sequential_sides": True,
    }
    backend_profile = _backend_profile(settings, bank)
    native_build = None
    if settings["backend"] == NATIVE_BACKEND:
        build_recipe = _native_build_recipe(settings, source, backend_profile)
        build_recipe_sha256 = build_recipe["content_sha256"]
        build_binding_path = (
            args.output_dir / "native_build_bindings" / f"{build_recipe_sha256}.json"
        )
        if build_binding_path.is_file():
            with suppress(OSError, ValueError):
                candidate_build = json.loads(build_binding_path.read_text(encoding="utf-8"))
                if _valid_native_build_binding(
                    candidate_build,
                    settings=settings,
                    source=source,
                    backend_profile=backend_profile,
                ):
                    native_build = candidate_build
        if native_build is None:
            build_nonce = uuid.uuid4().hex
            build_worker_dir = (
                args.output_dir / ".native_build_workers" / backend_profile["content_sha256"]
            )
            build_output_path = build_worker_dir / f"{build_nonce}.json"
            build_binary_path = build_worker_dir / f"{build_nonce}.native"
            build_request = {
                "run_nonce": build_nonce,
                "settings": settings,
                "source": source,
                "source_sha256": source["sha256"],
                "backend_profile": backend_profile,
                "build_recipe": build_recipe,
                "parent_launch_peak_rss_bytes": 0,
            }
            (
                build_document,
                parent_observed_tree_peak,
                parent_observed_peak,
            ) = _run_fresh_native_build(
                build_request,
                output_path=build_output_path,
                binary_path=build_binary_path,
                timeout_seconds=args.timeout_seconds,
            )
            build_binary_receipt = _promote_file(
                build_binary_path,
                args.output_dir / "native_binaries",
            )
            _require(
                _valid_native_build_document(
                    build_document,
                    request=build_request,
                    binary_receipt=build_binary_receipt,
                ),
                "fresh native build failed terminal validation",
            )
            build_document_receipt = _promote_file(
                build_output_path,
                args.output_dir / "native_build_receipts",
            )
            native_build = _native_build_binding(
                request=build_request,
                document=build_document,
                document_receipt=build_document_receipt,
                binary_receipt=build_binary_receipt,
                parent_observed_tree_peak_rss_bytes=parent_observed_tree_peak,
                parent_observed_peak_rss_bytes=parent_observed_peak,
            )
            _require(
                _valid_native_build_binding(
                    native_build,
                    settings=settings,
                    source=source,
                    backend_profile=backend_profile,
                ),
                "promoted native build binding failed terminal validation",
            )
            atomic_write_json(build_binding_path, native_build)
    bindings = {
        "burnside_top": burnside.binding(),
        "orbit_npzs": {side: burnside.side(side).binding() for side in ("left", "right")},
        "bank": bank_certificate,
        "backend_profile": backend_profile,
        "native_build": native_build,
    }
    config = {"settings": settings, "bindings": bindings}
    config_sha256 = canonical_sha256(config)
    destination = args.output_dir / settings["mode"] / f"pair_{PAIR_INDEX:06d}.json"
    # A cache is accepted only after the same terminal validator below has
    # re-read all promoted side and contribution receipts.  To keep this path
    # fail-closed, malformed or stale records are simply recomputed.
    cached = None
    if destination.is_file() and not args.rerun:
        with suppress(OSError, ValueError):
            candidate = json.loads(destination.read_text(encoding="utf-8"))
            if _cached_result_valid(
                candidate,
                settings=settings,
                bindings=bindings,
                config_sha256=config_sha256,
                source=source,
                bank=bank,
                bank_certificate=bank_certificate,
                bank_artifact_path=args.bank_artifact,
                burnside=burnside,
            ):
                cached = candidate
    if cached is not None:
        print(json.dumps({"status": "cached", "path": str(destination)}, sort_keys=True))
        return

    worker_dir = args.output_dir / ".workers" / config_sha256
    side_outputs: dict[str, dict[str, Any]] = {}
    side_receipts: dict[str, dict[str, Any]] = {}
    contribution_receipts: dict[str, dict[str, Any]] = {}
    requests: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        orbit = burnside.side(side)
        nonce = uuid.uuid4().hex
        worker_path = worker_dir / f"{side}-{nonce}.json"
        contribution_path = worker_dir / f"{side}-{nonce}.u64"
        request = {
            "side": side,
            "run_nonce": nonce,
            "settings": settings,
            "config_sha256": config_sha256,
            "source": source,
            "source_sha256": source["sha256"],
            "backend_profile": backend_profile,
            "native_build": native_build,
            "bank_sha256": bank.bank_sha256,
            "bank_certificate": bank_certificate,
            "candidate_identifiers": [candidate.identifier for candidate in bank.candidates],
            "bank_artifact_path": str(args.bank_artifact.resolve()),
            "burnside_top_path": str(burnside.path),
            "burnside_top_file_sha256": burnside.file_sha256,
            "left_npz_path": str(burnside.side("left").path),
            "right_npz_path": str(burnside.side("right").path),
            "orbit_npz_file_sha256": orbit.descriptor["file_sha256"],
            "contribution_output_path": str(contribution_path.resolve()),
        }
        requests[side] = request
        side_outputs[side] = _run_fresh_side(request, worker_path, args.timeout_seconds)
        if worker_path.is_file():
            side_receipts[side] = _promote_file(worker_path, args.output_dir / "side_receipts")
        result = side_outputs[side].get("result")
        descriptor = result.get("contribution_artifact") if isinstance(result, dict) else None
        if isinstance(descriptor, dict) and contribution_path.is_file():
            contribution_receipts[side] = _promote_file(
                contribution_path,
                args.output_dir / "contribution_receipts",
            )

    complete = all(
        _valid_request(
            requests[side],
            side=side,
            settings=settings,
            config_sha256=config_sha256,
            source=source,
            bank=bank,
            bank_certificate=bank_certificate,
            backend_profile=backend_profile,
            native_build=native_build,
            bank_artifact_path=args.bank_artifact,
            burnside=burnside,
        )
        and _valid_side_receipt(side_receipts.get(side), side_outputs[side])
        and _valid_side(
            side_outputs[side],
            requests[side],
            bank=bank,
            orbit=burnside.side(side),
            contribution_receipt=contribution_receipts.get(side),
        )
        for side in ("left", "right")
    ) and _valid_live_inputs(
        bindings,
        settings=settings,
        source=source,
        evaluated_bank=bank,
    )
    resource_envelope = None
    if complete:
        resource_envelope = _resource_envelope_record(
            side_outputs,
            settings=settings,
            parent_peak_rss_bytes=_peak_rss_bytes(),
            native_build=native_build,
        )
        complete = _valid_resource_envelope(
            resource_envelope,
            sides=side_outputs,
            settings=settings,
            native_build=native_build,
        )
    comparison = (
        _comparison(side_outputs["left"], side_outputs["right"], bank, args.modulus)
        if complete and args.evaluate
        else None
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok" if complete else "error",
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "bindings": bindings,
        "config_sha256": config_sha256,
        "bank_sha256": bank.bank_sha256,
        "requests": requests,
        "sides": side_outputs,
        "side_receipts": side_receipts,
        "contribution_receipts": contribution_receipts,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "resource_envelope": resource_envelope,
        "runtime": runtime_metadata(),
    }
    atomic_write_json(destination, report)
    print(json.dumps({"status": report["status"], "path": str(destination)}, sort_keys=True))
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
