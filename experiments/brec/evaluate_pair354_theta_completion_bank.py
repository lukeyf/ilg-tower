#!/usr/bin/env python3
"""Production evaluator for the exact pair-354 theta completion and reroot.

The runner evaluates all 164 four-round theta patterns omitted from the first
PHC bank.  One beta-eight core pass feeds two exact closures of the same
explicit beta-nine graph: the original cycle-attachment root and the genuinely
new adjacent vertex on its six-cycle.  Both sides run sequentially in fresh
spawned processes under a hard RSS watchdog and a three-minute side timeout.

The default mode is preflight.  Evaluation requires ``--evaluate``.  No BREC
object array is loaded and no graph or line tower is rebuilt.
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
    MODULUS,
    NATIVE_BUILD_SCHEMA,
    NATIVE_COMPILE_FLAGS,
    CompiledNativeBank,
    NativeBankLimits,
    NativeBuildReceipt,
    evaluate_native_bank,
    preflight_native_bank,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    SOURCE as NATIVE_CPP_SOURCE,
)
from experiments.benchmarks.benchmark_line_hom_bank_native import (
    _contribution_sha256 as _native_contribution_sha256,
)
from experiments.benchmarks.line_hom_cycle_reroot import (
    CycleNeighborLimits,
    evaluate_six_cycle_roots,
    preflight_six_cycle_roots,
)
from experiments.benchmarks.line_hom_cycle_reroot import (
    _contribution_sha256 as _cycle_contribution_sha256,
)
from experiments.brec.audit_pair354_theta_completion_bank import (
    COMPLETION_COUNT,
    build_bank,
    build_cycle_neighbor_core_bank,
)
from experiments.brec.audit_pair354_theta_completion_bank import (
    DEFAULT_OUTPUT as DEFAULT_BANK_ARTIFACT,
)
from experiments.brec.audit_pair354_theta_completion_bank import (
    SCHEMA as BANK_SCHEMA,
)
from experiments.brec.audit_pair354_theta_completion_bank import (
    audit as audit_bank,
)
from experiments.brec.evaluate_pair354_phc_witness_bank import (
    _expected_native_self_test,
    _LoadedNativeBank,
    _native_build_self_test,
)
from experiments.brec.evaluate_pair354_q4_full_aut import (
    DEFAULT_BURNSIDE_TOP,
    EXPECTED_L3_ORDER,
    EXPECTED_L4_ORDER,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_INDEX = 354
DEPTH = 4
SCHEMA = "ilg-tower-brec-pair354-theta-completion-evaluation-v1"
SIDE_SCHEMA = "ilg-tower-brec-pair354-theta-completion-side-v1"
SIDE_REQUEST_SCHEMA = "ilg-tower-brec-pair354-theta-completion-side-request-v1"
CONTRIBUTION_SCHEMA = "ilg-tower-brec-pair354-theta-completion-contributions-v1"
NATIVE_BUILD_DOCUMENT_SCHEMA = "ilg-tower-brec-pair354-theta-native-build-v1"
NATIVE_BUILD_BINDING_SCHEMA = "ilg-tower-brec-pair354-theta-native-binding-v1"
NATIVE_BUILD_RECIPE_SCHEMA = "ilg-tower-brec-pair354-theta-native-recipe-v1"
NATIVE_BINARY_SCHEMA = "ilg-tower-brec-pair354-theta-native-binary-v1"
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_theta_completion_eval")
DEFAULT_RSS_CAP_BYTES = 896 * 1024**2
ABSOLUTE_RSS_CAP_BYTES = 960 * 1024**2
DEFAULT_SIDE_TIMEOUT_SECONDS = 180
WHOLE_JOB_RSS_BOUNDARY_BYTES = 1024**3
SIDE_ORDER = ("left", "right")
TOP_FIELDS = {
    "schema",
    "status",
    "config_sha256",
    "source",
    "source_sha256",
    "settings",
    "burnside",
    "bank_certificate",
    "backend_profile",
    "native_build",
    "requests",
    "sides",
    "side_receipts",
    "launch_envelopes",
    "controls",
    "comparison",
    "exactness",
    "runtime",
    "content_sha256",
}
SETTINGS_FIELDS = {
    "pair_index",
    "depth",
    "mode",
    "modulus",
    "candidates",
    "backend",
    "batch_size",
    "workers",
    "compiler",
    "series_group_size",
    "max_series_recurrences",
    "max_rss_bytes",
    "timeout_seconds",
    "parent_loads_brec_object_array",
    "rebuilds_graph_or_line_tower",
    "sequential_sides",
    "fresh_child_per_side",
    "maximum_live_side_children",
    "whole_job_rss_boundary_bytes",
}
SIDE_REQUEST_FIELDS = {
    "schema",
    "side",
    "run_nonce",
    "settings",
    "config_sha256",
    "source",
    "source_sha256",
    "backend_profile",
    "native_build",
    "burnside_top_path",
    "left_npz_path",
    "right_npz_path",
    "orbit_npz_file_sha256",
    "bank_artifact_path",
    "bank_certificate",
    "full_bank_sha256",
    "core_bank_sha256",
    "contribution_output_path",
    "parent_launch_peak_rss_bytes",
    "content_sha256",
}
NATIVE_BINARY_REPRESENTATION = (
    "content-addressed exact native shared library compiled once in an isolated "
    "process group, then privately copied, verified, loaded, and self-tested per side"
)
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/benchmarks/benchmark_line_hom_bank_native.py",
    "experiments/benchmarks/line_hom_bank_native.cpp",
    "experiments/benchmarks/line_hom_cycle_reroot.py",
    "experiments/brec/audit_cfi_backbones.py",
    "experiments/brec/audit_cfi_cycle_wht.py",
    "experiments/brec/audit_orbital_depth.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "experiments/brec/audit_pair354_beta9_candidate.py",
    "experiments/brec/audit_pair354_full_aut_burnside.py",
    "experiments/brec/audit_pair354_phc_witness_bank.py",
    "experiments/brec/audit_pair354_theta_completion_bank.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "experiments/brec/evaluate_pair354_phc_witness_bank.py",
    "experiments/brec/evaluate_pair354_theta_completion_bank.py",
    "src/ilg_tower/burnside.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/line_pair_round.py",
    "src/ilg_tower/line_hom_column.py",
    "src/ilg_tower/line_hom_local.py",
    "src/ilg_tower/line_hom_bank.py",
)


class ThetaCompletionEvaluationError(RuntimeError):
    """A production input, exactness, resource, or receipt invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ThetaCompletionEvaluationError(message)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_settings(value: object) -> bool:
    try:
        compiler = value["compiler"]
        return (
            isinstance(value, dict)
            and set(value) == SETTINGS_FIELDS
            and value["pair_index"] == PAIR_INDEX
            and value["depth"] == DEPTH
            and value["mode"] in {"preflight", "evaluate"}
            and value["modulus"] == MODULUS
            and value["candidates"] == COMPLETION_COUNT
            and value["backend"] == "native-m19"
            and value["batch_size"] == 8
            and value["workers"] == 4
            and value["series_group_size"] == 4
            and value["max_series_recurrences"] == 20
            and type(value["max_rss_bytes"]) is int
            and 0 < value["max_rss_bytes"] <= ABSOLUTE_RSS_CAP_BYTES
            and type(value["timeout_seconds"]) is int
            and 0 < value["timeout_seconds"] <= DEFAULT_SIDE_TIMEOUT_SECONDS
            and value["parent_loads_brec_object_array"] is False
            and value["rebuilds_graph_or_line_tower"] is False
            and value["sequential_sides"] is True
            and value["fresh_child_per_side"] is True
            and value["maximum_live_side_children"] == 1
            and value["whole_job_rss_boundary_bytes"] == WHOLE_JOB_RSS_BOUNDARY_BYTES
            and isinstance(compiler, dict)
            and set(compiler) == {"requested", "path", "file_sha256", "version", "binding_sha256"}
            and _is_sha256(compiler["file_sha256"])
            and compiler["binding_sha256"]
            == canonical_sha256(
                {key: item for key, item in compiler.items() if key != "binding_sha256"}
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _valid_runtime(value: object, *, expected_pid: int | None = None) -> bool:
    try:
        current = runtime_metadata()
        return (
            isinstance(value, dict)
            and set(value) == set(current)
            and all(
                value[key] == current[key]
                for key in {"python", "implementation", "platform", "machine", "hostname"}
            )
            and type(value["pid"]) is int
            and value["pid"] > 0
            and (expected_pid is None or value["pid"] == expected_pid)
        )
    except (KeyError, TypeError):
        return False


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _compiler_binding(requested: str) -> dict[str, str]:
    resolved = shutil.which(requested)
    _require(resolved is not None, "native compiler was not found")
    path = Path(resolved).resolve(strict=True)
    completed = subprocess.run([str(path), "--version"], check=True, capture_output=True, text=True)
    version = (completed.stdout + completed.stderr).strip()
    _require(bool(version), "native compiler returned an empty version")
    record = {
        "requested": requested,
        "path": str(path),
        "file_sha256": file_sha256(path),
        "version": version,
    }
    record["binding_sha256"] = canonical_sha256(record)
    return record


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


def _backend_profile(settings: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    wrapper = (
        Path(__file__).resolve().parents[1] / "benchmarks" / ("benchmark_line_hom_bank_native.py")
    )
    record: dict[str, Any] = {
        "schema": "ilg-tower-brec-pair354-theta-native-profile-v1",
        "backend": "native-m19",
        "modulus": MODULUS,
        "batch_size": 8,
        "workers": 4,
        "series_group_size": 4,
        "max_series_recurrences": 20,
        "source_sha256": source["sha256"],
        "compiler": settings["compiler"],
        "compile_flags": list(NATIVE_COMPILE_FLAGS),
        "native_build_schema": NATIVE_BUILD_SCHEMA,
        "native_cpp": {
            "path": str(NATIVE_CPP_SOURCE.resolve()),
            "bytes": NATIVE_CPP_SOURCE.stat().st_size,
            "file_sha256": file_sha256(NATIVE_CPP_SOURCE),
        },
        "native_wrapper": {
            "path": str(wrapper),
            "bytes": wrapper.stat().st_size,
            "file_sha256": file_sha256(wrapper),
        },
        "abi": {
            "sys_platform": sys.platform,
            "machine": os.uname().machine,
            "byteorder": sys.byteorder,
            "pointer_bytes": ctypes.sizeof(ctypes.c_void_p),
            "uint32_bytes": ctypes.sizeof(ctypes.c_uint32),
            "uint64_bytes": ctypes.sizeof(ctypes.c_uint64),
        },
        "process_tree_monitor": {
            "implementation": "setsid plus recursive psutil RSS and whole-group TERM/KILL",
            "psutil_version": psutil.__version__,
        },
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _build_recipe(
    settings: dict[str, Any], source: dict[str, Any], profile: dict[str, Any]
) -> dict[str, Any]:
    record = {
        "schema": NATIVE_BUILD_RECIPE_SCHEMA,
        "settings_sha256": canonical_sha256(settings),
        "source_sha256": source["sha256"],
        "profile_sha256": profile["content_sha256"],
        "compiler_binding_sha256": settings["compiler"]["binding_sha256"],
        "native_cpp_sha256": profile["native_cpp"]["file_sha256"],
        "native_wrapper_sha256": profile["native_wrapper"]["file_sha256"],
        "compile_flags": list(NATIVE_COMPILE_FLAGS),
        "abi": profile["abi"],
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _receipt_from_dict(value: object) -> NativeBuildReceipt:
    _require(isinstance(value, dict), "native build receipt is not a mapping")
    record = dict(value)
    flags = record.get("flags")
    _require(isinstance(flags, list), "native build receipt flags are not a list")
    record["flags"] = tuple(flags)
    try:
        return NativeBuildReceipt(**record)
    except (TypeError, ValueError) as error:
        raise ThetaCompletionEvaluationError(f"invalid native build receipt: {error}") from error


def _valid_build_receipt(value: object, profile: dict[str, Any]) -> bool:
    try:
        receipt = _receipt_from_dict(value)
        compiler = profile["compiler"]
        return (
            receipt.source_sha256 == profile["native_cpp"]["file_sha256"]
            and receipt.source_bytes == profile["native_cpp"]["bytes"]
            and receipt.compiler_requested == compiler["requested"]
            and receipt.compiler_path == compiler["path"]
            and receipt.compiler_sha256 == compiler["file_sha256"]
            and receipt.compiler_version == compiler["version"]
            and receipt.flags == tuple(profile["compile_flags"])
        )
    except (KeyError, OSError, TypeError, ValueError, ThetaCompletionEvaluationError):
        return False


def _bank_certificate(path: Path) -> tuple[object, object, dict[str, Any]]:
    live = audit_bank()
    persisted = json.loads(path.read_text(encoding="utf-8"))
    _require(persisted.get("schema") == BANK_SCHEMA, "completion bank schema changed")
    _require(
        persisted.get("content_sha256") == content_sha256(persisted) == live["content_sha256"],
        "persisted completion bank does not match its live structural audit",
    )
    full_bank = build_bank()[0]
    core_bank = build_cycle_neighbor_core_bank()
    _require(len(full_bank.candidates) == COMPLETION_COUNT, "completion size changed")
    _require(
        persisted["bank"]["bank_sha256"] == full_bank.bank_sha256,
        "completion bank circuit digest changed",
    )
    _require(
        persisted["cycle_neighbor_reroot"]["core_bank_sha256"] == core_bank.bank_sha256,
        "cycle-neighbor core bank digest changed",
    )
    records = persisted["bank"]["candidate_records"]
    _require(
        len(records) == COMPLETION_COUNT
        and all(
            record["cycle_neighbor_reroot"]["genuinely_new_root_orbit"] is True
            and record["tree_decomposition"]["width"] <= 2
            for record in records
        ),
        "completion graph or reroot certificates changed",
    )
    certificate = {
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "bank_audit_content_sha256": persisted["content_sha256"],
        "full_bank_sha256": full_bank.bank_sha256,
        "core_bank_sha256": core_bank.bank_sha256,
        "candidate_identifiers": [candidate.identifier for candidate in full_bank.candidates],
        "candidate_graph_sha256": [candidate.graph_sha256 for candidate in full_bank.candidates],
        "candidate_decomposition_sha256": [
            candidate.decomposition_sha256 for candidate in full_bank.candidates
        ],
        "cycle_neighbor_vertices": [
            record["cycle_neighbor_reroot"]["fixed_root_vertex"] for record in records
        ],
    }
    certificate["content_sha256"] = canonical_sha256(certificate)
    return full_bank, core_bank, certificate


def _native_limits(settings: dict[str, Any]) -> NativeBankLimits:
    return NativeBankLimits(
        series_group_size=4,
        max_series_recurrences=20,
        max_q_scalar_matvecs=2_000_000,
        max_edge_column_updates=300_000_000_000,
        max_candidate_row_updates=100_000_000_000,
        max_estimated_payload_bytes=704 * 1024**2,
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=96 * 1024**2,
    )


def _reroot_limits(settings: dict[str, Any]) -> CycleNeighborLimits:
    return CycleNeighborLimits(
        max_support_updates=100_000_000,
        max_edge_column_updates=10_000_000_000,
        max_estimated_payload_bytes=256 * 1024**2,
        max_rss_bytes=int(settings["max_rss_bytes"]),
        rss_headroom_bytes=96 * 1024**2,
    )


def _array_digest(prefix: bytes, binding_sha256: str, values: np.ndarray) -> str:
    import hashlib

    normalized = np.asarray(values, dtype="<u4", order="C")
    digest = hashlib.sha256(prefix)
    digest.update(bytes.fromhex(binding_sha256))
    digest.update(np.asarray(normalized.shape, dtype="<u8").tobytes())
    digest.update(normalized.tobytes(order="C"))
    return digest.hexdigest()


def _write_contributions(
    path: Path,
    *,
    request: dict[str, Any],
    core: np.ndarray,
    attachment: np.ndarray,
    neighbor: np.ndarray,
) -> dict[str, Any]:
    arrays = {
        "core": np.asarray(core, dtype="<u4", order="C"),
        "attachment": np.asarray(attachment, dtype="<u4", order="C"),
        "cycle_neighbor": np.asarray(neighbor, dtype="<u4", order="C"),
    }
    _require(
        len({value.shape for value in arrays.values()}) == 1
        and next(iter(arrays.values())).shape[0] == COMPLETION_COUNT,
        "contribution arrays have inconsistent shapes",
    )
    digests = {
        name: _array_digest(
            f"ilg-tower/{name}-contributions/v1\0".encode("ascii"),
            request["config_sha256"],
            value,
        )
        for name, value in arrays.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            schema=np.asarray([CONTRIBUTION_SCHEMA]),
            config_sha256=np.asarray([request["config_sha256"]]),
            source_sha256=np.asarray([request["source_sha256"]]),
            orbit_npz_file_sha256=np.asarray([request["orbit_npz_file_sha256"]]),
            core_bank_sha256=np.asarray([request["core_bank_sha256"]]),
            full_bank_sha256=np.asarray([request["full_bank_sha256"]]),
            core=arrays["core"],
            attachment=arrays["attachment"],
            cycle_neighbor=arrays["cycle_neighbor"],
            core_sha256=np.asarray([digests["core"]]),
            attachment_sha256=np.asarray([digests["attachment"]]),
            cycle_neighbor_sha256=np.asarray([digests["cycle_neighbor"]]),
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as loaded:
        for name, expected in arrays.items():
            _require(np.array_equal(loaded[name], expected), f"persisted {name} array changed")
        _require(
            str(loaded["schema"][0]) == CONTRIBUTION_SCHEMA,
            "persisted contribution schema changed",
        )
    return {
        "schema": CONTRIBUTION_SCHEMA,
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "file_sha256": file_sha256(path),
        "shape": list(arrays["core"].shape),
        "dtype": "<u4",
        "array_sha256": digests,
    }


class _ProcessTreeWatchdog:
    """Enforce and record a recursive child-tree and whole-job RSS envelope."""

    def __init__(self, role: str, emergency: Path, request: dict[str, Any]) -> None:
        self.role = role
        self.cap = int(request["settings"]["max_rss_bytes"])
        self.emergency = emergency
        self.request = request
        self.stage = "starting"
        self.stop = threading.Event()
        self.maximum_live_tree_rss_bytes = 0
        self.maximum_live_descendant_rss_bytes = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def update(self, stage: str) -> None:
        self.stage = stage

    def _sample(self) -> tuple[int, int]:
        process = psutil.Process(os.getpid())
        self_rss = int(process.memory_info().rss)
        descendants = 0
        with suppress(psutil.Error):
            for child in process.children(recursive=True):
                with suppress(psutil.Error):
                    descendants += int(child.memory_info().rss)
        tree = self_rss + descendants
        self.maximum_live_tree_rss_bytes = max(self.maximum_live_tree_rss_bytes, tree)
        self.maximum_live_descendant_rss_bytes = max(
            self.maximum_live_descendant_rss_bytes, descendants
        )
        return tree, descendants

    def check(self) -> None:
        tree, _descendants = self._sample()
        parent = int(self.request["parent_launch_peak_rss_bytes"])
        _require(tree < self.cap, f"{self.role} process tree reached its RSS cap")
        _require(
            parent + tree < WHOLE_JOB_RSS_BOUNDARY_BYTES,
            f"parent plus {self.role} process tree reached one GiB",
        )

    def _run(self) -> None:
        while not self.stop.wait(0.05):
            tree, descendants = self._sample()
            parent = int(self.request["parent_launch_peak_rss_bytes"])
            if tree < self.cap and parent + tree < WHOLE_JOB_RSS_BOUNDARY_BYTES:
                continue
            with suppress(Exception):
                atomic_write_json(
                    self.emergency,
                    {
                        "schema": (
                            NATIVE_BUILD_DOCUMENT_SCHEMA
                            if self.role == "native_build"
                            else SIDE_SCHEMA
                        ),
                        "status": "rss_watchdog_terminated",
                        "role": self.role,
                        "side": self.request.get("side"),
                        "stage": self.stage,
                        "observed_tree_rss_bytes": tree,
                        "observed_descendant_rss_bytes": descendants,
                        "parent_launch_peak_rss_bytes": parent,
                        "rss_cap_bytes": self.cap,
                        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
                        "config_sha256": self.request["config_sha256"],
                    },
                )
            with suppress(OSError):
                os.killpg(os.getpgrp(), signal.SIGKILL)
            os._exit(97)

    def __enter__(self) -> _ProcessTreeWatchdog:
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()
        self.check()

    def resource_record(self) -> dict[str, Any]:
        self_peak = _peak_rss_bytes()
        raw_children = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        children_peak = raw_children if sys.platform == "darwin" else raw_children * 1024
        live_tree_peak = max(
            self.maximum_live_tree_rss_bytes,
            self_peak + self.maximum_live_descendant_rss_bytes,
        )
        conservative = max(
            live_tree_peak,
            self_peak + max(self.maximum_live_descendant_rss_bytes, children_peak),
        )
        parent = int(self.request["parent_launch_peak_rss_bytes"])
        return {
            "monitor": "recursive live process-tree RSS plus conservative child peak",
            "role": self.role,
            "worker_pid": os.getpid(),
            "process_group_id": os.getpgrp(),
            "parent_launch_peak_rss_bytes": parent,
            "worker_peak_rss_bytes": self_peak,
            "maximum_live_descendant_rss_bytes": self.maximum_live_descendant_rss_bytes,
            "rusage_children_peak_rss_bytes": children_peak,
            "maximum_live_tree_rss_bytes": live_tree_peak,
            "conservative_tree_peak_rss_bytes": conservative,
            "declared_rss_cap_bytes": self.cap,
            "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "tree_below_declared_cap": conservative < self.cap,
            "parent_plus_tree_below_one_gib": (
                parent + conservative < WHOLE_JOB_RSS_BOUNDARY_BYTES
            ),
        }


def _resource_admission_record(
    core_plan: dict[str, Any],
    reroot_plan: dict[str, Any],
    request: dict[str, Any],
) -> dict[str, Any]:
    point_orbits = int(core_plan["point_orbits"])
    second_output_bytes = 4 * COMPLETION_COUNT * point_orbits
    transient_gather_bytes = (
        4 * COMPLETION_COUNT * int(reroot_plan["maximum_line_degree_at_representative"])
    )
    _require(
        core_plan["admitted"] is True and reroot_plan["admitted"] is True,
        "one exact side preflight is not admitted",
    )
    _require(
        reroot_plan["output_payload_bytes"] == 2 * second_output_bytes,
        "fused preflight does not retain both contribution outputs",
    )
    maximum_estimated_child = max(
        int(core_plan["estimated_launch_rss_bytes"]),
        int(reroot_plan["estimated_launch_rss_bytes"]),
    )
    _require(
        maximum_estimated_child < request["settings"]["max_rss_bytes"],
        "maximum estimated child launch reaches its cap",
    )
    combined = int(request["parent_launch_peak_rss_bytes"]) + maximum_estimated_child
    _require(combined < WHOLE_JOB_RSS_BOUNDARY_BYTES, "estimated whole-job RSS reaches one GiB")
    return {
        "maximum_estimated_child_launch_rss_bytes": maximum_estimated_child,
        "parent_launch_peak_rss_bytes": request["parent_launch_peak_rss_bytes"],
        "parent_plus_maximum_estimated_child_launch_rss_bytes": combined,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "strictly_below_one_gib": True,
        "fused_second_output_bytes": second_output_bytes,
        "fused_transient_u32_gather_bytes": transient_gather_bytes,
        "fused_previously_missing_bytes": second_output_bytes + transient_gather_bytes,
    }


def _side_result(request: dict[str, Any], watchdog: _ProcessTreeWatchdog) -> dict[str, Any]:
    _require(_valid_side_request_record(request), "worker side request changed")
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source == request["source"], "worker source manifest changed")
    _require(
        request["backend_profile"] == _backend_profile(request["settings"], source),
        "worker backend profile changed",
    )
    watchdog.update("validating_inputs")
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
    full_bank, core_bank, certificate = _bank_certificate(Path(request["bank_artifact_path"]))
    _require(certificate == request["bank_certificate"], "worker bank certificate changed")
    orbit = burnside.side(request["side"])
    _require(
        orbit.descriptor["file_sha256"] == request["orbit_npz_file_sha256"],
        "worker orbit artifact changed",
    )
    root, point_orbits = _load_orbit_problem(orbit)
    watchdog.update("exact_preflight")
    dummy = np.zeros((COMPLETION_COUNT, point_orbits.orbit_count), dtype=np.uint32)
    core_plan = preflight_native_bank(
        root,
        point_orbits,
        core_bank,
        batch_size=8,
        workers=4,
        limits=_native_limits(request["settings"]),
    )
    reroot_plan = preflight_six_cycle_roots(
        root,
        point_orbits,
        dummy,
        binding_sha256=full_bank.bank_sha256,
        batch_size=8,
        workers=4,
        limits=_reroot_limits(request["settings"]),
    )
    _require(core_plan.admitted, "; ".join(core_plan.rejection_reasons))
    _require(reroot_plan.admitted, "; ".join(reroot_plan.rejection_reasons))
    core_plan_record = core_plan.to_dict()
    reroot_plan_record = reroot_plan.to_dict()
    output: dict[str, Any] = {
        "mode": request["settings"]["mode"],
        "core_preflight": core_plan_record,
        "reroot_preflight": reroot_plan_record,
        "resource_admission": _resource_admission_record(
            core_plan_record, reroot_plan_record, request
        ),
    }
    if request["settings"]["mode"] == "evaluate":
        watchdog.update("validate_promoted_native_backend")
        _require(
            _valid_native_build_binding(
                request.get("native_build"),
                settings=request["settings"],
                source=source,
                profile=request["backend_profile"],
            ),
            "worker native build binding changed",
        )
        with _LoadedNativeBank(request["native_build"]) as compiled:
            _require(
                compiled.build_receipt.compiler_path == request["settings"]["compiler"]["path"]
                and compiled.build_receipt.compiler_sha256
                == request["settings"]["compiler"]["file_sha256"]
                and compiled.build_receipt.compiler_version
                == request["settings"]["compiler"]["version"],
                "compiled backend does not match the admitted compiler binding",
            )
            watchdog.update("self_test_private_native_backend")
            self_test = _native_build_self_test(
                compiled, max_rss_bytes=request["settings"]["max_rss_bytes"]
            )
            _require(
                self_test
                == request["native_build"]["document"]["kernel_self_test"]
                == _expected_native_self_test(),
                "private native binary failed its exact deterministic self-test",
            )
            watchdog.update("evaluate_beta_eight_cores")
            core = evaluate_native_bank(
                root,
                point_orbits,
                core_bank,
                compiled=compiled,
                batch_size=8,
                workers=4,
                limits=_native_limits(request["settings"]),
            )
            watchdog.update("evaluate_two_six_cycle_roots")
            closures = evaluate_six_cycle_roots(
                root,
                point_orbits,
                core.contributions,
                binding_sha256=full_bank.bank_sha256,
                compiled=compiled,
                batch_size=8,
                workers=4,
                limits=_reroot_limits(request["settings"]),
            )
            _require(
                np.array_equal(closures.attachment_values, closures.neighbor_values),
                "summing the two roots of the same explicit patterns disagrees",
            )
            watchdog.update("persist_contributions")
            descriptor = _write_contributions(
                Path(request["contribution_output_path"]),
                request=request,
                core=core.contributions,
                attachment=closures.attachment_contributions,
                neighbor=closures.neighbor_contributions,
            )
            output["values"] = [int(value) for value in closures.attachment_values]
            output["root_sum_invariant"] = True
            output["core"] = {
                "elapsed_seconds": core.elapsed_seconds,
                "peak_rss_bytes": core.peak_rss_bytes,
                "contribution_sha256": core.contribution_sha256,
                "native_build_sha256": core.native_build_sha256,
            }
            output["six_cycle_closures"] = {
                "elapsed_seconds": closures.elapsed_seconds,
                "peak_rss_bytes": closures.peak_rss_bytes,
                "attachment_contribution_sha256": (closures.attachment_contribution_sha256),
                "cycle_neighbor_contribution_sha256": (closures.neighbor_contribution_sha256),
                "native_build_sha256": closures.native_build_sha256,
            }
            output["native_build_receipt"] = compiled.build_receipt.to_dict()
            output["native_build_binding_sha256"] = request["native_build"]["content_sha256"]
            output["native_kernel_self_test"] = self_test
            output["contribution_artifact"] = descriptor
    watchdog.update("finished")
    return output


def _worker_entry(request: dict[str, Any], output_path: str, handshake: Any | None = None) -> None:
    destination = Path(output_path)
    started = time.perf_counter()
    try:
        _require(hasattr(os, "setsid"), "side worker requires POSIX process isolation")
        os.setsid()
        if handshake is not None:
            handshake.send({"pid": os.getpid(), "process_group_id": os.getpgrp()})
            handshake.close()
        _require(
            request["parent_launch_peak_rss_bytes"] + request["settings"]["max_rss_bytes"]
            < WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "side launch does not fit the strict parent-plus-child envelope",
        )
        with _ProcessTreeWatchdog("side", destination, request) as dog:
            result = _side_result(request, dog)
        resource_record = dog.resource_record()
        document = {
            "schema": SIDE_SCHEMA,
            "status": "ok",
            "side": request["side"],
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "full_bank_sha256": request["full_bank_sha256"],
            "core_bank_sha256": request["core_bank_sha256"],
            "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
            "resource": resource_record,
            "result": result,
            "runtime": runtime_metadata(),
        }
    except BaseException as error:
        document = {
            "schema": SIDE_SCHEMA,
            "status": "failed",
            "side": request.get("side"),
            "run_nonce": request.get("run_nonce"),
            "config_sha256": request.get("config_sha256"),
            "source_sha256": request.get("source_sha256"),
            "detail": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
    document["content_sha256"] = content_sha256(document)
    atomic_write_json(destination, document)


def _tree_rss(process: psutil.Process) -> int:
    total = 0
    members = [process]
    with suppress(psutil.Error):
        members.extend(process.children(recursive=True))
    for member in members:
        with suppress(psutil.Error):
            total += member.memory_info().rss
    return total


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


def _terminate_process_tree(process: Any, *, process_group_id: int | None = None) -> None:
    """TERM, escalate to KILL, join, and prove no process-group member remains."""

    pid = getattr(process, "pid", None)
    descendants: list[psutil.Process] = []
    if type(pid) is int and pid > 0:
        with suppress(psutil.Error):
            descendants = psutil.Process(pid).children(recursive=True)
    group = process_group_id
    if group is None and type(pid) is int and pid > 0:
        with suppress(OSError):
            if os.getpgid(pid) == pid:
                group = pid
    if group is not None:
        with suppress(OSError):
            os.killpg(group, signal.SIGTERM)
    for descendant in descendants:
        with suppress(psutil.Error):
            descendant.terminate()
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    group_members = _process_group_members(group) if group is not None else []
    surviving = []
    for descendant in descendants:
        with suppress(psutil.Error):
            if descendant.is_running():
                surviving.append(descendant)
    if process.is_alive() or group_members or surviving:
        if group is not None:
            with suppress(OSError):
                os.killpg(group, signal.SIGKILL)
        for descendant in [*group_members, *surviving]:
            with suppress(psutil.Error):
                descendant.kill()
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        psutil.wait_procs([*group_members, *surviving], timeout=5)
    _require(not process.is_alive(), "isolated worker remained live after TERM/KILL/join")
    if group is not None:
        _require(
            not _process_group_members(group),
            "isolated process-group member remained live after cleanup",
        )


def _launch_isolated(
    *,
    target: Any,
    target_args: tuple[Any, ...],
    request: dict[str, Any],
    name: str,
    timeout_seconds: int,
) -> tuple[int, int, int, int]:
    """Launch one setsid worker and enforce recursive and whole-job limits."""

    parent_before = _peak_rss_bytes()
    configured_cap = int(request["settings"]["max_rss_bytes"])
    _require(
        parent_before < configured_cap
        and parent_before + configured_cap < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "isolated launch does not fit strict parent-plus-configured-child one-GiB envelope",
    )
    request["parent_launch_peak_rss_bytes"] = parent_before
    if request.get("schema") == SIDE_REQUEST_SCHEMA:
        request["content_sha256"] = content_sha256(request)
    context = mp.get_context("spawn")
    handshake_reader, handshake_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=target,
        args=(*target_args, handshake_writer),
        name=name,
    )
    process.start()
    handshake_writer.close()
    started = time.monotonic()
    deadline = started + min(10.0, float(timeout_seconds))
    while process.is_alive() and not handshake_reader.poll(0.05) and time.monotonic() < deadline:
        pass
    handshake: object = None
    if handshake_reader.poll():
        with suppress(EOFError, OSError):
            handshake = handshake_reader.recv()
    handshake_reader.close()
    group = handshake.get("process_group_id") if isinstance(handshake, dict) else None
    if (
        not isinstance(handshake, dict)
        or set(handshake) != {"pid", "process_group_id"}
        or handshake["pid"] != process.pid
        or type(group) is not int
        or group != process.pid
    ):
        _terminate_process_tree(process, process_group_id=group if type(group) is int else None)
        raise ThetaCompletionEvaluationError(
            "worker did not establish its dedicated POSIX process group"
        )

    tree_peak = 0
    parent_peak = parent_before
    breached = False
    while process.is_alive() and time.monotonic() - started < timeout_seconds:
        parent_peak = max(parent_peak, _peak_rss_bytes())
        with suppress(psutil.Error):
            tree = _tree_rss(psutil.Process(process.pid))
            tree_peak = max(tree_peak, tree)
            if tree >= configured_cap or parent_peak + tree >= WHOLE_JOB_RSS_BOUNDARY_BYTES:
                breached = True
                break
        process.join(0.05)
    timed_out = process.is_alive() and time.monotonic() - started >= timeout_seconds
    if process.is_alive() and (timed_out or breached):
        _terminate_process_tree(process, process_group_id=group)
        reason = "timeout" if timed_out else "RSS envelope"
        raise ThetaCompletionEvaluationError(f"{name} reached its {reason}")
    process.join(timeout=0)
    lingering = _process_group_members(group)
    if lingering:
        _terminate_process_tree(process, process_group_id=group)
        raise ThetaCompletionEvaluationError(f"{name} left a lingering process-group member")
    parent_peak = max(parent_peak, _peak_rss_bytes())
    _require(
        parent_peak + tree_peak < WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "terminal observed parent-plus-child envelope reached one GiB",
    )
    return int(process.exitcode or 0), tree_peak, parent_peak, group


def _valid_resource_record(value: object, *, request: dict[str, Any], role: str) -> bool:
    try:
        if not isinstance(value, dict) or set(value) != {
            "monitor",
            "role",
            "worker_pid",
            "process_group_id",
            "parent_launch_peak_rss_bytes",
            "worker_peak_rss_bytes",
            "maximum_live_descendant_rss_bytes",
            "rusage_children_peak_rss_bytes",
            "maximum_live_tree_rss_bytes",
            "conservative_tree_peak_rss_bytes",
            "declared_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
            "tree_below_declared_cap",
            "parent_plus_tree_below_one_gib",
        }:
            return False
        numeric_keys = {
            "worker_pid",
            "process_group_id",
            "parent_launch_peak_rss_bytes",
            "worker_peak_rss_bytes",
            "maximum_live_descendant_rss_bytes",
            "rusage_children_peak_rss_bytes",
            "maximum_live_tree_rss_bytes",
            "conservative_tree_peak_rss_bytes",
            "declared_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
        }
        if any(type(value[key]) is not int or value[key] < 0 for key in numeric_keys):
            return False
        conservative = max(
            value["maximum_live_tree_rss_bytes"],
            value["worker_peak_rss_bytes"]
            + max(
                value["maximum_live_descendant_rss_bytes"],
                value["rusage_children_peak_rss_bytes"],
            ),
        )
        cap = int(request["settings"]["max_rss_bytes"])
        parent = int(request["parent_launch_peak_rss_bytes"])
        return (
            value["monitor"] == "recursive live process-tree RSS plus conservative child peak"
            and value["role"] == role
            and value["worker_pid"] > 0
            and value["process_group_id"] > 0
            and value["worker_pid"] == value["process_group_id"]
            and value["parent_launch_peak_rss_bytes"] == parent
            and value["declared_rss_cap_bytes"] == cap
            and value["whole_job_rss_boundary_bytes"] == WHOLE_JOB_RSS_BOUNDARY_BYTES
            and value["maximum_live_tree_rss_bytes"]
            >= value["worker_peak_rss_bytes"] + value["maximum_live_descendant_rss_bytes"]
            and value["conservative_tree_peak_rss_bytes"] == conservative
            and value["tree_below_declared_cap"] is (conservative < cap)
            and value["parent_plus_tree_below_one_gib"]
            is (parent + conservative < WHOLE_JOB_RSS_BOUNDARY_BYTES)
            and value["tree_below_declared_cap"] is True
            and value["parent_plus_tree_below_one_gib"] is True
        )
    except (KeyError, TypeError, ValueError):
        return False


def _launch_envelope(
    *,
    request: dict[str, Any],
    resource_record: dict[str, Any],
    observed_tree_peak: int,
    observed_parent_peak: int,
) -> dict[str, Any]:
    child_peak = max(observed_tree_peak, int(resource_record["conservative_tree_peak_rss_bytes"]))
    parent_peak = max(observed_parent_peak, int(request["parent_launch_peak_rss_bytes"]))
    record = {
        "parent_launch_peak_rss_bytes": request["parent_launch_peak_rss_bytes"],
        "parent_observed_peak_rss_bytes": parent_peak,
        "parent_observed_child_tree_peak_rss_bytes": observed_tree_peak,
        "child_conservative_peak_rss_bytes": resource_record["conservative_tree_peak_rss_bytes"],
        "maximum_child_peak_rss_bytes": child_peak,
        "parent_plus_maximum_child_peak_rss_bytes": parent_peak + child_peak,
        "declared_child_rss_cap_bytes": request["settings"]["max_rss_bytes"],
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
        "strictly_below_one_gib": parent_peak + child_peak < WHOLE_JOB_RSS_BOUNDARY_BYTES,
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _valid_launch_envelope(
    value: object,
    request: dict[str, Any],
    resource_record: dict[str, Any],
) -> bool:
    try:
        if (
            not isinstance(value, dict)
            or set(value)
            != {
                "parent_launch_peak_rss_bytes",
                "parent_observed_peak_rss_bytes",
                "parent_observed_child_tree_peak_rss_bytes",
                "child_conservative_peak_rss_bytes",
                "maximum_child_peak_rss_bytes",
                "parent_plus_maximum_child_peak_rss_bytes",
                "declared_child_rss_cap_bytes",
                "whole_job_rss_boundary_bytes",
                "strictly_below_one_gib",
                "content_sha256",
            }
            or value.get("content_sha256") != content_sha256(value)
        ):
            return False
        numeric_keys = {
            "parent_launch_peak_rss_bytes",
            "parent_observed_peak_rss_bytes",
            "parent_observed_child_tree_peak_rss_bytes",
            "child_conservative_peak_rss_bytes",
            "maximum_child_peak_rss_bytes",
            "parent_plus_maximum_child_peak_rss_bytes",
            "declared_child_rss_cap_bytes",
            "whole_job_rss_boundary_bytes",
        }
        if any(type(value[key]) is not int or value[key] < 0 for key in numeric_keys):
            return False
        if type(value["strictly_below_one_gib"]) is not bool:
            return False
        resource_child = resource_record["conservative_tree_peak_rss_bytes"]
        if type(resource_child) is not int or resource_child < 0:
            return False
        child = max(
            value["parent_observed_child_tree_peak_rss_bytes"],
            value["child_conservative_peak_rss_bytes"],
        )
        parent = max(
            value["parent_launch_peak_rss_bytes"],
            value["parent_observed_peak_rss_bytes"],
        )
        return (
            value["parent_launch_peak_rss_bytes"] == request["parent_launch_peak_rss_bytes"]
            and value["child_conservative_peak_rss_bytes"] == resource_child
            and value["maximum_child_peak_rss_bytes"] == child
            and value["parent_observed_peak_rss_bytes"] == parent
            and value["parent_plus_maximum_child_peak_rss_bytes"] == parent + child
            and value["declared_child_rss_cap_bytes"] == request["settings"]["max_rss_bytes"]
            and value["whole_job_rss_boundary_bytes"] == WHOLE_JOB_RSS_BOUNDARY_BYTES
            and value["strictly_below_one_gib"] is True
            and parent + child < WHOLE_JOB_RSS_BOUNDARY_BYTES
        )
    except (KeyError, TypeError, ValueError):
        return False


def _native_binary_descriptor(
    path: Path, *, request: dict[str, Any], receipt: dict[str, Any]
) -> dict[str, Any]:
    payload = path.read_bytes()
    _require(
        len(payload) == receipt["binary_bytes"]
        and sha256(payload).hexdigest() == receipt["binary_sha256"],
        "native binary changed before its build receipt was sealed",
    )
    record = {
        "schema": NATIVE_BINARY_SCHEMA,
        "run_nonce": request["run_nonce"],
        "source_sha256": request["source_sha256"],
        "profile_sha256": request["backend_profile"]["content_sha256"],
        "build_recipe_sha256": request["build_recipe"]["content_sha256"],
        "native_build_sha256": receipt["binding_sha256"],
        "representation": NATIVE_BINARY_REPRESENTATION,
        "bytes": len(payload),
        "file_sha256": sha256(payload).hexdigest(),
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
        _require(hasattr(os, "setsid"), "native build requires POSIX process isolation")
        os.setsid()
        if handshake is not None:
            handshake.send({"pid": os.getpid(), "process_group_id": os.getpgrp()})
            handshake.close()
        _require(
            request["parent_launch_peak_rss_bytes"] + request["settings"]["max_rss_bytes"]
            < WHOLE_JOB_RSS_BOUNDARY_BYTES,
            "native build launch does not fit parent-plus-child one-GiB envelope",
        )
        with _ProcessTreeWatchdog("native_build", destination, request) as watchdog:
            source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
            _require(
                source == request["source"] and source["sha256"] == request["source_sha256"],
                "native build source manifest changed",
            )
            _require(
                request["backend_profile"] == _backend_profile(request["settings"], source),
                "native backend profile changed",
            )
            _require(
                request["build_recipe"]
                == _build_recipe(request["settings"], source, request["backend_profile"]),
                "native build recipe changed",
            )
            _require(
                _compiler_binding(request["settings"]["compiler"]["requested"])
                == request["settings"]["compiler"],
                "native compiler binding changed",
            )
            watchdog.update("compile_verified_native_backend")
            with CompiledNativeBank(request["settings"]["compiler"]["requested"]) as compiled:
                receipt = compiled.build_receipt.to_dict()
                _require(
                    _valid_build_receipt(receipt, request["backend_profile"]),
                    "compiled native receipt does not match its profile",
                )
                _atomic_write_bytes(binary_destination, compiled.library_path.read_bytes())
                binary_descriptor = _native_binary_descriptor(
                    binary_destination, request=request, receipt=receipt
                )
                watchdog.update("exact_native_self_test")
                self_test = _native_build_self_test(
                    compiled, max_rss_bytes=request["settings"]["max_rss_bytes"]
                )
                _require(
                    self_test == _expected_native_self_test(),
                    "compiled native backend failed deterministic self-test",
                )
                watchdog.check()
        resource_record = watchdog.resource_record()
        document: dict[str, Any] = {
            "schema": NATIVE_BUILD_DOCUMENT_SCHEMA,
            "status": "ok",
            "run_nonce": request["run_nonce"],
            "config_sha256": request["config_sha256"],
            "source_sha256": request["source_sha256"],
            "profile_sha256": request["backend_profile"]["content_sha256"],
            "build_recipe_sha256": request["build_recipe"]["content_sha256"],
            "build_receipt": receipt,
            "binary_artifact": binary_descriptor,
            "kernel_self_test": self_test,
            "resource": resource_record,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
        }
    except BaseException as error:
        document = {
            "schema": NATIVE_BUILD_DOCUMENT_SCHEMA,
            "status": "failed",
            "run_nonce": request.get("run_nonce"),
            "config_sha256": request.get("config_sha256"),
            "source_sha256": request.get("source_sha256"),
            "detail": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
    document["content_sha256"] = content_sha256(document)
    atomic_write_json(destination, document)


def _valid_native_build_document(
    document: object,
    *,
    request: dict[str, Any],
    binary_receipt: dict[str, Any],
) -> bool:
    try:
        if (
            not isinstance(document, dict)
            or set(document)
            != {
                "schema",
                "status",
                "run_nonce",
                "config_sha256",
                "source_sha256",
                "profile_sha256",
                "build_recipe_sha256",
                "build_receipt",
                "binary_artifact",
                "kernel_self_test",
                "resource",
                "elapsed_seconds",
                "runtime",
                "launch_envelope",
                "content_sha256",
            }
            or document.get("content_sha256") != content_sha256(document)
        ):
            return False
        build_receipt = document["build_receipt"]
        descriptor = document["binary_artifact"]
        if not isinstance(binary_receipt, dict) or set(binary_receipt) != {
            "path",
            "bytes",
            "file_sha256",
        }:
            return False
        path = Path(binary_receipt["path"])
        runtime = document["runtime"]
        return (
            document["schema"] == NATIVE_BUILD_DOCUMENT_SCHEMA
            and document["status"] == "ok"
            and document["run_nonce"] == request["run_nonce"]
            and document["config_sha256"] == request["config_sha256"]
            and document["source_sha256"] == request["source_sha256"]
            and document["profile_sha256"] == request["backend_profile"]["content_sha256"]
            and document["build_recipe_sha256"] == request["build_recipe"]["content_sha256"]
            and type(document["elapsed_seconds"]) in {int, float}
            and np.isfinite(document["elapsed_seconds"])
            and document["elapsed_seconds"] >= 0
            and _valid_runtime(runtime, expected_pid=document["resource"]["worker_pid"])
            and _valid_build_receipt(build_receipt, request["backend_profile"])
            and set(descriptor)
            == {
                "schema",
                "run_nonce",
                "source_sha256",
                "profile_sha256",
                "build_recipe_sha256",
                "native_build_sha256",
                "representation",
                "bytes",
                "file_sha256",
                "content_sha256",
            }
            and descriptor["schema"] == NATIVE_BINARY_SCHEMA
            and descriptor["content_sha256"] == content_sha256(descriptor)
            and descriptor["run_nonce"] == request["run_nonce"]
            and descriptor["source_sha256"] == request["source_sha256"]
            and descriptor["profile_sha256"] == request["backend_profile"]["content_sha256"]
            and descriptor["build_recipe_sha256"] == request["build_recipe"]["content_sha256"]
            and descriptor["native_build_sha256"] == build_receipt["binding_sha256"]
            and descriptor["representation"] == NATIVE_BINARY_REPRESENTATION
            and descriptor["bytes"] == build_receipt["binary_bytes"]
            and descriptor["file_sha256"] == build_receipt["binary_sha256"]
            and binary_receipt["bytes"] == descriptor["bytes"]
            and binary_receipt["file_sha256"] == descriptor["file_sha256"]
            and path.name == f"{descriptor['file_sha256']}.native"
            and path.is_file()
            and path.stat().st_size == descriptor["bytes"]
            and file_sha256(path) == descriptor["file_sha256"]
            and document["kernel_self_test"] == _expected_native_self_test()
            and _valid_resource_record(document["resource"], request=request, role="native_build")
            and _valid_launch_envelope(document["launch_envelope"], request, document["resource"])
        )
    except (KeyError, OSError, TypeError, ValueError, ThetaCompletionEvaluationError):
        return False


def _valid_promoted_receipt(receipt: object, embedded: dict[str, Any]) -> bool:
    try:
        if not isinstance(receipt, dict) or set(receipt) != {"path", "bytes", "file_sha256"}:
            return False
        path = Path(receipt["path"])
        return (
            path.is_file()
            and path.name == f"{receipt['file_sha256']}.json"
            and path.stat().st_size == receipt["bytes"]
            and file_sha256(path) == receipt["file_sha256"]
            and json.loads(path.read_text(encoding="utf-8")) == embedded
            and embedded.get("content_sha256") == content_sha256(embedded)
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _valid_native_build_request(
    value: object,
    *,
    settings: dict[str, Any],
    source: dict[str, Any],
    profile: dict[str, Any],
    recipe: dict[str, Any],
) -> bool:
    try:
        nonce = value["run_nonce"]
        parent = value["parent_launch_peak_rss_bytes"]
        return (
            isinstance(value, dict)
            and set(value)
            == {
                "run_nonce",
                "settings",
                "config_sha256",
                "source",
                "source_sha256",
                "backend_profile",
                "build_recipe",
                "parent_launch_peak_rss_bytes",
            }
            and isinstance(nonce, str)
            and len(nonce) == 32
            and all(character in "0123456789abcdef" for character in nonce)
            and _is_sha256(value["config_sha256"])
            and value["settings"] == settings
            and value["source"] == source
            and value["source_sha256"] == source["sha256"]
            and value["backend_profile"] == profile
            and value["build_recipe"] == recipe
            and value["build_recipe"].get("content_sha256") == content_sha256(value["build_recipe"])
            and type(parent) is int
            and parent >= 0
            and parent + settings["max_rss_bytes"] < WHOLE_JOB_RSS_BOUNDARY_BYTES
        )
    except (KeyError, TypeError, ValueError):
        return False


def _valid_native_build_binding(
    value: object,
    *,
    settings: dict[str, Any],
    source: dict[str, Any],
    profile: dict[str, Any],
) -> bool:
    try:
        if (
            not isinstance(value, dict)
            or set(value)
            != {
                "schema",
                "settings_sha256",
                "source",
                "profile",
                "build_recipe",
                "request",
                "document",
                "document_receipt",
                "binary_receipt",
                "content_sha256",
            }
            or value.get("content_sha256") != content_sha256(value)
        ):
            return False
        request = value["request"]
        document = value["document"]
        return (
            value["schema"] == NATIVE_BUILD_BINDING_SCHEMA
            and value["settings_sha256"] == canonical_sha256(settings)
            and value["source"] == source
            and value["profile"] == profile == _backend_profile(settings, source)
            and value["build_recipe"] == _build_recipe(settings, source, profile)
            and _valid_native_build_request(
                request,
                settings=settings,
                source=source,
                profile=profile,
                recipe=value["build_recipe"],
            )
            and _valid_native_build_document(
                document,
                request=request,
                binary_receipt=value["binary_receipt"],
            )
            and _valid_promoted_receipt(value["document_receipt"], document)
        )
    except (KeyError, OSError, TypeError, ValueError, ThetaCompletionEvaluationError):
        return False


def _valid_side_request_record(value: object) -> bool:
    try:
        source = value["source"]
        certificate = value["bank_certificate"]
        nonce = value["run_nonce"]
        paths = (
            value["burnside_top_path"],
            value["left_npz_path"],
            value["right_npz_path"],
            value["bank_artifact_path"],
            value["contribution_output_path"],
        )
        return (
            isinstance(value, dict)
            and set(value) == SIDE_REQUEST_FIELDS
            and value["schema"] == SIDE_REQUEST_SCHEMA
            and value["content_sha256"] == content_sha256(value)
            and value["side"] in SIDE_ORDER
            and isinstance(nonce, str)
            and len(nonce) == 32
            and len(bytes.fromhex(nonce)) == 16
            and _valid_settings(value["settings"])
            and _is_sha256(value["config_sha256"])
            and isinstance(source, dict)
            and set(source) == {"files", "sha256"}
            and isinstance(source["files"], dict)
            and source["sha256"] == canonical_sha256(source["files"])
            and value["source_sha256"] == source["sha256"]
            and isinstance(value["backend_profile"], dict)
            and value["backend_profile"].get("content_sha256")
            == content_sha256(value["backend_profile"])
            and (
                (value["settings"]["mode"] == "preflight" and value["native_build"] is None)
                or (
                    value["settings"]["mode"] == "evaluate"
                    and isinstance(value["native_build"], dict)
                )
            )
            and all(isinstance(path, str) and Path(path).is_absolute() for path in paths)
            and Path(value["contribution_output_path"]).suffix == ".npz"
            and isinstance(certificate, dict)
            and certificate.get("content_sha256") == content_sha256(certificate)
            and value["full_bank_sha256"] == certificate.get("full_bank_sha256")
            and value["core_bank_sha256"] == certificate.get("core_bank_sha256")
            and _is_sha256(value["orbit_npz_file_sha256"])
            and type(value["parent_launch_peak_rss_bytes"]) is int
            and value["parent_launch_peak_rss_bytes"] >= 0
            and value["parent_launch_peak_rss_bytes"] + value["settings"]["max_rss_bytes"]
            < WHOLE_JOB_RSS_BOUNDARY_BYTES
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _valid_side_request(
    value: object,
    *,
    side: str,
    top: dict[str, Any],
    context: dict[str, Any],
) -> bool:
    try:
        return (
            _valid_side_request_record(value)
            and value["side"] == side
            and value["settings"] == top["settings"]
            and value["config_sha256"] == top["config_sha256"]
            and value["source"] == top["source"]
            and value["source_sha256"] == top["source_sha256"]
            and value["backend_profile"] == top["backend_profile"]
            and value["native_build"] == top["native_build"]
            and value["burnside_top_path"] == context["burnside_top_path"]
            and value["left_npz_path"] == context["orbit_paths"]["left"]
            and value["right_npz_path"] == context["orbit_paths"]["right"]
            and value["orbit_npz_file_sha256"] == context["orbit_file_sha256"][side]
            and value["bank_artifact_path"] == context["bank_artifact_path"]
            and value["bank_certificate"] == top["bank_certificate"]
            and value["full_bank_sha256"] == context["full_bank_sha256"]
            and value["core_bank_sha256"] == context["core_bank_sha256"]
        )
    except (KeyError, TypeError):
        return False


def _valid_timed_kernel_record(
    value: object,
    *,
    native_build_sha256: str,
    digest_fields: tuple[str, ...],
    max_rss_bytes: int,
) -> bool:
    try:
        expected = {"elapsed_seconds", "peak_rss_bytes", "native_build_sha256", *digest_fields}
        return (
            isinstance(value, dict)
            and set(value) == expected
            and type(value["elapsed_seconds"]) in {int, float}
            and np.isfinite(value["elapsed_seconds"])
            and value["elapsed_seconds"] >= 0
            and type(value["peak_rss_bytes"]) is int
            and 0 <= value["peak_rss_bytes"] < max_rss_bytes
            and value["native_build_sha256"] == native_build_sha256
            and all(_is_sha256(value[field]) for field in digest_fields)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _valid_contribution_descriptor(
    value: object,
    *,
    point_orbits: int,
) -> bool:
    try:
        return (
            isinstance(value, dict)
            and set(value)
            == {"schema", "path", "bytes", "file_sha256", "shape", "dtype", "array_sha256"}
            and value["schema"] == CONTRIBUTION_SCHEMA
            and isinstance(value["path"], str)
            and Path(value["path"]).is_absolute()
            and type(value["bytes"]) is int
            and value["bytes"] > 0
            and _is_sha256(value["file_sha256"])
            and value["shape"] == [COMPLETION_COUNT, point_orbits]
            and value["dtype"] == "<u4"
            and isinstance(value["array_sha256"], dict)
            and set(value["array_sha256"]) == {"core", "attachment", "cycle_neighbor"}
            and all(_is_sha256(item) for item in value["array_sha256"].values())
        )
    except (KeyError, TypeError):
        return False


def _valid_side_document(
    value: object,
    *,
    request: dict[str, Any],
    with_envelope: bool,
    expected_core_plan: dict[str, Any] | None = None,
    expected_reroot_plan: dict[str, Any] | None = None,
) -> bool:
    try:
        expected = {
            "schema",
            "status",
            "side",
            "run_nonce",
            "config_sha256",
            "source_sha256",
            "full_bank_sha256",
            "core_bank_sha256",
            "orbit_npz_file_sha256",
            "elapsed_seconds",
            "peak_rss_bytes",
            "resource",
            "result",
            "runtime",
            "content_sha256",
        }
        if with_envelope:
            expected.add("launch_envelope")
        if (
            not isinstance(value, dict)
            or set(value) != expected
            or value.get("content_sha256") != content_sha256(value)
        ):
            return False
        result = value["result"]
        core_plan = result["core_preflight"]
        reroot_plan = result["reroot_preflight"]
        admission = result["resource_admission"]
        if expected_core_plan is not None and core_plan != expected_core_plan:
            return False
        if expected_reroot_plan is not None and reroot_plan != expected_reroot_plan:
            return False
        valid = (
            value["schema"] == SIDE_SCHEMA
            and value["status"] == "ok"
            and value["side"] == request["side"]
            and value["run_nonce"] == request["run_nonce"]
            and value["config_sha256"] == request["config_sha256"]
            and value["source_sha256"] == request["source_sha256"]
            and value["full_bank_sha256"] == request["full_bank_sha256"]
            and value["core_bank_sha256"] == request["core_bank_sha256"]
            and value["orbit_npz_file_sha256"] == request["orbit_npz_file_sha256"]
            and type(value["elapsed_seconds"]) in {int, float}
            and np.isfinite(value["elapsed_seconds"])
            and value["elapsed_seconds"] >= 0
            and type(value["peak_rss_bytes"]) is int
            and 0 <= value["peak_rss_bytes"] < request["settings"]["max_rss_bytes"]
            and value["peak_rss_bytes"] >= value["resource"]["worker_peak_rss_bytes"]
            and _valid_resource_record(value["resource"], request=request, role="side")
            and _valid_runtime(value["runtime"], expected_pid=value["resource"]["worker_pid"])
            and result["mode"] == request["settings"]["mode"]
            and isinstance(core_plan, dict)
            and core_plan["admitted"] is True
            and core_plan["bank_sha256"] == request["core_bank_sha256"]
            and core_plan["candidates"] == COMPLETION_COUNT
            and type(core_plan["observed_peak_rss_bytes"]) is int
            and 0 <= core_plan["observed_peak_rss_bytes"] <= value["peak_rss_bytes"]
            and isinstance(reroot_plan, dict)
            and reroot_plan["admitted"] is True
            and reroot_plan["binding_sha256"] == request["full_bank_sha256"]
            and reroot_plan["candidates"] == COMPLETION_COUNT
            and type(reroot_plan["observed_peak_rss_bytes"]) is int
            and 0 <= reroot_plan["observed_peak_rss_bytes"] <= value["peak_rss_bytes"]
            and admission == _resource_admission_record(core_plan, reroot_plan, request)
        )
        if not valid:
            return False
        if with_envelope and not _valid_launch_envelope(
            value["launch_envelope"], request, value["resource"]
        ):
            return False
        if request["settings"]["mode"] == "preflight":
            return set(result) == {
                "mode",
                "core_preflight",
                "reroot_preflight",
                "resource_admission",
            }
        if set(result) != {
            "mode",
            "core_preflight",
            "reroot_preflight",
            "resource_admission",
            "values",
            "root_sum_invariant",
            "core",
            "six_cycle_closures",
            "native_build_receipt",
            "native_build_binding_sha256",
            "native_kernel_self_test",
            "contribution_artifact",
        }:
            return False
        binding = request["native_build"]
        native_sha = binding["document"]["build_receipt"]["binding_sha256"]
        point_orbits = int(core_plan["point_orbits"])
        return (
            isinstance(result["values"], list)
            and len(result["values"]) == COMPLETION_COUNT
            and all(type(item) is int and 0 <= item < MODULUS for item in result["values"])
            and result["root_sum_invariant"] is True
            and result["native_build_binding_sha256"] == binding["content_sha256"]
            and result["native_build_receipt"] == binding["document"]["build_receipt"]
            and result["native_kernel_self_test"] == _expected_native_self_test()
            and _valid_timed_kernel_record(
                result["core"],
                native_build_sha256=native_sha,
                digest_fields=("contribution_sha256",),
                max_rss_bytes=request["settings"]["max_rss_bytes"],
            )
            and _valid_timed_kernel_record(
                result["six_cycle_closures"],
                native_build_sha256=native_sha,
                digest_fields=(
                    "attachment_contribution_sha256",
                    "cycle_neighbor_contribution_sha256",
                ),
                max_rss_bytes=request["settings"]["max_rss_bytes"],
            )
            and _valid_contribution_descriptor(
                result["contribution_artifact"], point_orbits=point_orbits
            )
        )
    except (KeyError, OSError, TypeError, ValueError, ThetaCompletionEvaluationError):
        return False


def _run_side(request: dict[str, Any], output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    exitcode, tree_peak, parent_peak, group = _launch_isolated(
        target=_worker_entry,
        target_args=(request, str(output)),
        request=request,
        name=f"pair354-theta-{request['side']}",
        timeout_seconds=int(request["settings"]["timeout_seconds"]),
    )
    _require(output.is_file(), f"{request['side']} worker produced no receipt")
    document = json.loads(output.read_text(encoding="utf-8"))
    _require(
        document.get("content_sha256") == content_sha256(document),
        f"{request['side']} receipt content changed",
    )
    _require(document.get("status") == "ok", f"{request['side']} failed: {document.get('detail')}")
    _require(exitcode == 0, f"{request['side']} exited with {exitcode}")
    _require(
        document.get("resource", {}).get("process_group_id") == group
        and _valid_resource_record(document.get("resource"), request=request, role="side"),
        f"{request['side']} resource receipt changed",
    )
    _require(
        _valid_side_document(document, request=request, with_envelope=False),
        f"{request['side']} exact side document changed",
    )
    envelope = _launch_envelope(
        request=request,
        resource_record=document["resource"],
        observed_tree_peak=tree_peak,
        observed_parent_peak=parent_peak,
    )
    _require(
        _valid_launch_envelope(envelope, request, document["resource"]),
        "side launch envelope changed",
    )
    return document, envelope


def _promote(source: Path, directory: Path) -> dict[str, Any]:
    digest = file_sha256(source)
    target = directory / f"{digest}{source.suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        _require(file_sha256(target) == digest, "promoted artifact digest collision")
        source.unlink()
    else:
        os.replace(source, target)
    return {
        "path": str(target.resolve()),
        "bytes": target.stat().st_size,
        "file_sha256": digest,
    }


def _prepare_native_build(
    *,
    output_dir: Path,
    settings: dict[str, Any],
    source: dict[str, Any],
    profile: dict[str, Any],
    config_sha256: str,
    rerun: bool,
) -> dict[str, Any]:
    """Compile once in a setsid worker, promote, then return a validated binding."""

    recipe = _build_recipe(settings, source, profile)
    binding_path = output_dir / "native_build_bindings" / f"{recipe['content_sha256']}.json"
    if not rerun and binding_path.is_file():
        with suppress(OSError, ValueError):
            cached = json.loads(binding_path.read_text(encoding="utf-8"))
            if _valid_native_build_binding(
                cached, settings=settings, source=source, profile=profile
            ):
                return cached

    nonce = uuid.uuid4().hex
    worker_dir = output_dir / ".native_build_workers" / nonce
    output_path = worker_dir / "build.json"
    binary_path = worker_dir / "build.native"
    worker_dir.mkdir(parents=True, exist_ok=True)
    request = {
        "run_nonce": nonce,
        "settings": settings,
        "config_sha256": config_sha256,
        "source": source,
        "source_sha256": source["sha256"],
        "backend_profile": profile,
        "build_recipe": recipe,
    }
    try:
        exitcode, tree_peak, parent_peak, group = _launch_isolated(
            target=_native_build_worker_entry,
            target_args=(request, str(output_path), str(binary_path)),
            request=request,
            name="pair354-theta-native-build",
            timeout_seconds=min(60, int(settings["timeout_seconds"])),
        )
        _require(exitcode == 0, f"native build exited with {exitcode}")
        _require(output_path.is_file() and binary_path.is_file(), "native build output missing")
        document = json.loads(output_path.read_text(encoding="utf-8"))
        _require(document.get("status") == "ok", f"native build failed: {document.get('detail')}")
        _require(
            document.get("resource", {}).get("process_group_id") == group
            and _valid_resource_record(
                document.get("resource"), request=request, role="native_build"
            ),
            "native build resource receipt changed",
        )
        document["launch_envelope"] = _launch_envelope(
            request=request,
            resource_record=document["resource"],
            observed_tree_peak=tree_peak,
            observed_parent_peak=parent_peak,
        )
        document["content_sha256"] = content_sha256(document)
        atomic_write_json(output_path, document)
        binary_receipt = _promote(binary_path, output_dir / "native_binaries")
        _require(
            binary_receipt["file_sha256"] == document["binary_artifact"]["file_sha256"],
            "promoted native binary changed",
        )
        document_receipt = _promote(output_path, output_dir / "native_build_receipts")
        binding = {
            "schema": NATIVE_BUILD_BINDING_SCHEMA,
            "settings_sha256": canonical_sha256(settings),
            "source": source,
            "profile": profile,
            "build_recipe": recipe,
            "request": request,
            "document": document,
            "document_receipt": document_receipt,
            "binary_receipt": binary_receipt,
        }
        binding["content_sha256"] = content_sha256(binding)
        _require(
            _valid_native_build_binding(binding, settings=settings, source=source, profile=profile),
            "fresh native build binding failed terminal validation",
        )
        atomic_write_json(binding_path, binding)
        persisted = json.loads(binding_path.read_text(encoding="utf-8"))
        _require(
            persisted == binding
            and _valid_native_build_binding(
                persisted, settings=settings, source=source, profile=profile
            ),
            "persisted native build binding changed",
        )
        return binding
    finally:
        with suppress(OSError):
            worker_dir.rmdir()


def _build_terminal_context(
    *,
    burnside: Any,
    full_bank: Any,
    core_bank: Any,
    bank_certificate: dict[str, Any],
    bank_artifact_path: Path,
    settings: dict[str, Any],
    observed_plan_peaks: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    sides: dict[str, Any] = {}
    for side in SIDE_ORDER:
        orbit = burnside.side(side)
        root, point_orbits = _load_orbit_problem(orbit)
        core_observed, reroot_observed = (
            observed_plan_peaks[side] if observed_plan_peaks is not None else (0, 0)
        )
        dummy = np.zeros((COMPLETION_COUNT, point_orbits.orbit_count), dtype=np.uint32)
        core_plan = preflight_native_bank(
            root,
            point_orbits,
            core_bank,
            batch_size=8,
            workers=4,
            limits=_native_limits(settings),
            observed_peak_rss_bytes=core_observed,
        ).to_dict()
        reroot_plan = preflight_six_cycle_roots(
            root,
            point_orbits,
            dummy,
            binding_sha256=full_bank.bank_sha256,
            batch_size=8,
            workers=4,
            limits=_reroot_limits(settings),
            observed_peak_rss_bytes=reroot_observed,
        ).to_dict()
        weights = np.asarray(point_orbits.sizes, dtype="<u8").copy()
        weights.flags.writeable = False
        sides[side] = {
            "core_plan": core_plan,
            "reroot_plan": reroot_plan,
            "orbit_sizes": weights,
            "point_orbits": point_orbits,
        }
    return {
        "burnside_binding": burnside.binding(),
        "burnside_top_path": str(burnside.path.resolve()),
        "orbit_paths": {side: str(burnside.side(side).path.resolve()) for side in SIDE_ORDER},
        "orbit_file_sha256": {
            side: burnside.side(side).descriptor["file_sha256"] for side in SIDE_ORDER
        },
        "bank_artifact_path": str(bank_artifact_path.resolve()),
        "bank_certificate": bank_certificate,
        "full_bank_sha256": full_bank.bank_sha256,
        "core_bank_sha256": core_bank.bank_sha256,
        "core_bank": core_bank,
        "sides": sides,
    }


def _resolve_terminal_context(value: dict[str, Any]) -> dict[str, Any]:
    _require(set(value) == TOP_FIELDS, "terminal top-level fields changed")
    _require(value.get("content_sha256") == content_sha256(value), "terminal content changed")
    requests = value.get("requests")
    _require(
        isinstance(requests, dict)
        and set(requests) == set(SIDE_ORDER)
        and all(_valid_side_request_record(requests[side]) for side in SIDE_ORDER),
        "terminal side requests are incomplete",
    )
    left = requests["left"]
    right = requests["right"]
    for key in (
        "burnside_top_path",
        "left_npz_path",
        "right_npz_path",
        "bank_artifact_path",
    ):
        _require(left[key] == right[key], f"side requests disagree on {key}")
    burnside = validate_burnside_input(
        Path(left["burnside_top_path"]),
        left_npz=Path(left["left_npz_path"]),
        right_npz=Path(left["right_npz_path"]),
        expected_l3_order=EXPECTED_L3_ORDER,
        expected_l4_order=EXPECTED_L4_ORDER,
        validate_npz_payloads=True,
    )
    validate_pinned_production_input(burnside)
    full_bank, core_bank, certificate = _bank_certificate(Path(left["bank_artifact_path"]))
    observed_plan_peaks: dict[str, tuple[int, int]] = {}
    for side in SIDE_ORDER:
        core_observed = value["sides"][side]["result"]["core_preflight"]["observed_peak_rss_bytes"]
        reroot_observed = value["sides"][side]["result"]["reroot_preflight"][
            "observed_peak_rss_bytes"
        ]
        _require(
            type(core_observed) is int
            and core_observed >= 0
            and type(reroot_observed) is int
            and reroot_observed >= 0,
            f"{side} persisted preflight peak is invalid",
        )
        observed_plan_peaks[side] = (core_observed, reroot_observed)
    return _build_terminal_context(
        burnside=burnside,
        full_bank=full_bank,
        core_bank=core_bank,
        bank_certificate=certificate,
        bank_artifact_path=Path(left["bank_artifact_path"]),
        settings=value["settings"],
        observed_plan_peaks=observed_plan_peaks,
    )


def _load_contribution_artifact(
    descriptor: dict[str, Any],
    *,
    request: dict[str, Any],
    point_orbits: int,
) -> dict[str, np.ndarray]:
    _require(
        _valid_contribution_descriptor(descriptor, point_orbits=point_orbits),
        "contribution descriptor changed",
    )
    target = Path(descriptor["path"])
    _require(
        target.is_file()
        and target.name == f"{descriptor['file_sha256']}.npz"
        and target.stat().st_size == descriptor["bytes"]
        and file_sha256(target) == descriptor["file_sha256"],
        "physical contribution artifact changed",
    )
    expected_keys = {
        "schema",
        "config_sha256",
        "source_sha256",
        "orbit_npz_file_sha256",
        "core_bank_sha256",
        "full_bank_sha256",
        "core",
        "attachment",
        "cycle_neighbor",
        "core_sha256",
        "attachment_sha256",
        "cycle_neighbor_sha256",
    }
    metadata = {
        "schema": CONTRIBUTION_SCHEMA,
        "config_sha256": request["config_sha256"],
        "source_sha256": request["source_sha256"],
        "orbit_npz_file_sha256": request["orbit_npz_file_sha256"],
        "core_bank_sha256": request["core_bank_sha256"],
        "full_bank_sha256": request["full_bank_sha256"],
    }
    arrays: dict[str, np.ndarray] = {}
    with np.load(target, allow_pickle=False) as loaded:
        _require(set(loaded.files) == expected_keys, "contribution NPZ members changed")
        for key, expected in metadata.items():
            value = np.asarray(loaded[key])
            _require(
                value.shape == (1,) and str(value[0]) == expected,
                f"contribution NPZ {key} changed",
            )
        for key in ("core", "attachment", "cycle_neighbor"):
            array = np.asarray(loaded[key])
            _require(
                array.shape == (COMPLETION_COUNT, point_orbits)
                and array.dtype.str == "<u4"
                and array.flags.c_contiguous
                and (not array.size or int(array.max()) < MODULUS),
                f"contribution NPZ {key} array changed",
            )
            digest = _array_digest(
                f"ilg-tower/{key}-contributions/v1\0".encode("ascii"),
                request["config_sha256"],
                array,
            )
            stored = np.asarray(loaded[f"{key}_sha256"])
            _require(
                stored.shape == (1,)
                and str(stored[0]) == digest
                and descriptor["array_sha256"][key] == digest,
                f"contribution NPZ {key} digest changed",
            )
            arrays[key] = np.asarray(array, dtype="<u4", order="C").copy()
    return arrays


def _orbit_weighted_values(contributions: np.ndarray, orbit_sizes: np.ndarray) -> list[int]:
    _require(
        contributions.shape == (COMPLETION_COUNT, len(orbit_sizes)),
        "contribution and orbit-weight shapes disagree",
    )
    totals = np.zeros(COMPLETION_COUNT, dtype=np.uint64)
    for orbit_index, orbit_size in enumerate(orbit_sizes):
        totals += (
            contributions[:, orbit_index].astype(np.uint64) * (int(orbit_size) % MODULUS)
        ) % MODULUS
        totals %= MODULUS
    return [int(item) for item in totals]


def _recomputed_side_values(
    result: dict[str, Any],
    arrays: dict[str, np.ndarray],
    orbit_sizes: np.ndarray,
) -> list[int]:
    attachment = _orbit_weighted_values(arrays["attachment"], orbit_sizes)
    neighbor = _orbit_weighted_values(arrays["cycle_neighbor"], orbit_sizes)
    _require(attachment == neighbor, "the two rooted closures have unequal weighted sums")
    _require(
        result.get("root_sum_invariant") is True and result.get("values") == attachment,
        "persisted side values disagree with their physical contribution arrays",
    )
    return attachment


def _physical_contribution_digests(
    arrays: dict[str, np.ndarray],
    *,
    core_bank: Any,
    point_orbits: Any,
    full_bank_sha256: str,
) -> dict[str, str]:
    attachment_binding = sha256(b"attachment-root\0" + bytes.fromhex(full_bank_sha256)).hexdigest()
    neighbor_binding = sha256(
        b"cycle-neighbor-root\0" + bytes.fromhex(full_bank_sha256)
    ).hexdigest()
    return {
        "core": _native_contribution_sha256(core_bank, point_orbits, arrays["core"]),
        "attachment": _cycle_contribution_sha256(
            attachment_binding, point_orbits, arrays["attachment"]
        ),
        "cycle_neighbor": _cycle_contribution_sha256(
            neighbor_binding, point_orbits, arrays["cycle_neighbor"]
        ),
    }


def _valid_result_contribution_digests(
    result: object,
    expected: dict[str, str],
) -> bool:
    try:
        observed = {
            "core": result["core"]["contribution_sha256"],
            "attachment": result["six_cycle_closures"]["attachment_contribution_sha256"],
            "cycle_neighbor": result["six_cycle_closures"]["cycle_neighbor_contribution_sha256"],
        }
        return (
            set(expected) == {"core", "attachment", "cycle_neighbor"}
            and all(_is_sha256(item) for item in observed.values())
            and observed == expected
        )
    except (KeyError, TypeError):
        return False


def _comparison_record(
    mode: str,
    values: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    if mode == "preflight":
        return {"status": "preflight-only", "separation_claim": False}
    _require(values is not None and set(values) == set(SIDE_ORDER), "side values are missing")
    left = values["left"]
    right = values["right"]
    mismatches = [
        index for index, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]
    ]
    return {
        "separated": bool(mismatches),
        "mismatches": mismatches,
        "first_positive_witness": None if not mismatches else mismatches[0],
        "left_residues": left,
        "right_residues": right,
        "modulus": MODULUS,
        "positive_semantics": (
            "an unequal residue proves unequal integer homomorphism counts for the "
            "corresponding explicit width-two beta-nine graph"
        ),
        "equal_semantics": "equal residues are inconclusive",
        "reroot_scope": (
            "cycle-neighbor rows are preserved for later rooted gluing; after summing "
            "the root they equal the attachment-root count of the same graph"
        ),
    }


def _controls_record(
    mode: str,
    sides: dict[str, Any],
    native_build: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "sequential_sides": True,
        "maximum_live_side_children": 1,
        "all_side_envelopes_strictly_below_one_gib": all(
            sides[side]["launch_envelope"]["strictly_below_one_gib"] for side in SIDE_ORDER
        ),
        "single_identical_native_build_binding_both_sides": (
            mode != "evaluate"
            or (
                native_build is not None
                and sides["left"]["result"]["native_build_binding_sha256"]
                == sides["right"]["result"]["native_build_binding_sha256"]
                == native_build["content_sha256"]
            )
        ),
    }


def _exactness_record(mode: str) -> dict[str, Any]:
    return {
        "integer_arithmetic": f"exact modulo prime {MODULUS}",
        "hashes_decide_mathematical_equality": False,
        "attachment_formula": "diag(A_host^6)(m) h(m)",
        "cycle_neighbor_formula": "sum_m A_host[z,m] A_host^5[z,m] h(m)",
        "root_sum_identity_checked_per_side": mode == "evaluate",
    }


def _terminal_valid(
    value: object,
    *,
    config_sha256: str,
    context: dict[str, Any],
) -> bool:
    try:
        if (
            not isinstance(value, dict)
            or set(value) != TOP_FIELDS
            or value.get("schema") != SCHEMA
            or value.get("status") != "ok"
            or value.get("config_sha256") != config_sha256
            or value.get("content_sha256") != content_sha256(value)
            or not _valid_settings(value.get("settings"))
        ):
            return False
        source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
        settings = value["settings"]
        profile = _backend_profile(settings, source)
        config = {
            "schema": SCHEMA,
            "source_sha256": source["sha256"],
            "burnside": context["burnside_binding"],
            "bank_certificate_sha256": context["bank_certificate"]["content_sha256"],
            "backend_profile_sha256": profile["content_sha256"],
            "settings": settings,
        }
        if (
            value["source"] != source
            or value["source_sha256"] != source["sha256"]
            or value["burnside"] != context["burnside_binding"]
            or value["bank_certificate"] != context["bank_certificate"]
            or value["backend_profile"] != profile
            or canonical_sha256(config) != config_sha256
            or not _valid_runtime(value["runtime"])
        ):
            return False
        maps = (
            value["requests"],
            value["sides"],
            value["side_receipts"],
            value["launch_envelopes"],
        )
        if not all(isinstance(item, dict) and set(item) == set(SIDE_ORDER) for item in maps):
            return False
        mode = settings["mode"]
        native_build = value["native_build"]
        if mode == "preflight":
            if native_build is not None:
                return False
        elif not _valid_native_build_binding(
            native_build,
            settings=settings,
            source=source,
            profile=profile,
        ):
            return False
        contribution_paths: set[str] = set()
        side_values: dict[str, list[int]] = {}
        for side in SIDE_ORDER:
            request = value["requests"][side]
            document = value["sides"][side]
            expected = context["sides"][side]
            if (
                not _valid_side_request(request, side=side, top=value, context=context)
                or not _valid_side_document(
                    document,
                    request=request,
                    with_envelope=True,
                    expected_core_plan=expected["core_plan"],
                    expected_reroot_plan=expected["reroot_plan"],
                )
                or value["launch_envelopes"][side] != document["launch_envelope"]
                or not _valid_promoted_receipt(value["side_receipts"][side], document)
            ):
                return False
            contribution_paths.add(request["contribution_output_path"])
            if mode == "evaluate":
                arrays = _load_contribution_artifact(
                    document["result"]["contribution_artifact"],
                    request=request,
                    point_orbits=len(expected["orbit_sizes"]),
                )
                digests = _physical_contribution_digests(
                    arrays,
                    core_bank=context["core_bank"],
                    point_orbits=expected["point_orbits"],
                    full_bank_sha256=context["full_bank_sha256"],
                )
                if not _valid_result_contribution_digests(document["result"], digests):
                    return False
                side_values[side] = _recomputed_side_values(
                    document["result"], arrays, expected["orbit_sizes"]
                )
        if len(contribution_paths) != len(SIDE_ORDER):
            return False
        return (
            value["comparison"]
            == _comparison_record(mode, side_values if mode == "evaluate" else None)
            and value["controls"] == _controls_record(mode, value["sides"], native_build)
            and value["exactness"] == _exactness_record(mode)
        )
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        ThetaCompletionEvaluationError,
    ):
        return False


def _cached_valid(path: Path, config_sha256: str) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        context = _resolve_terminal_context(value)
        return _terminal_valid(value, config_sha256=config_sha256, context=context)
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        ThetaCompletionEvaluationError,
    ):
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
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--max-rss-mb", type=int, default=DEFAULT_RSS_CAP_BYTES // 1024**2)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_SIDE_TIMEOUT_SECONDS)
    return parser


def _validate_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not 1 <= args.max_rss_mb <= ABSOLUTE_RSS_CAP_BYTES // 1024**2:
        parser.error("--max-rss-mb must lie in [1,960]")
    if not 1 <= args.timeout_seconds <= DEFAULT_SIDE_TIMEOUT_SECONDS:
        parser.error("--timeout-seconds must lie in [1,180]")
    if not isinstance(args.compiler, str) or not args.compiler or "\0" in args.compiler:
        parser.error("--compiler must be a nonempty executable name")
    if shutil.which(args.compiler) is None:
        parser.error("--compiler was not found")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    _validate_cli(args, parser)
    output_dir = args.output_dir.resolve()
    burnside = validate_burnside_input(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
        validate_npz_payloads=False,
    )
    validate_pinned_production_input(burnside)
    full_bank, core_bank, bank_certificate = _bank_certificate(args.bank_artifact)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = {
        "pair_index": PAIR_INDEX,
        "depth": DEPTH,
        "mode": "evaluate" if args.evaluate else "preflight",
        "modulus": MODULUS,
        "candidates": COMPLETION_COUNT,
        "backend": "native-m19",
        "batch_size": 8,
        "workers": 4,
        "compiler": _compiler_binding(args.compiler),
        "series_group_size": 4,
        "max_series_recurrences": 20,
        "max_rss_bytes": args.max_rss_mb * 1024**2,
        "timeout_seconds": args.timeout_seconds,
        "parent_loads_brec_object_array": False,
        "rebuilds_graph_or_line_tower": False,
        "sequential_sides": True,
        "fresh_child_per_side": True,
        "maximum_live_side_children": 1,
        "whole_job_rss_boundary_bytes": WHOLE_JOB_RSS_BOUNDARY_BYTES,
    }
    backend_profile = _backend_profile(settings, source)
    config = {
        "schema": SCHEMA,
        "source_sha256": source["sha256"],
        "burnside": burnside.binding(),
        "bank_certificate_sha256": bank_certificate["content_sha256"],
        "backend_profile_sha256": backend_profile["content_sha256"],
        "settings": settings,
    }
    config_sha256 = canonical_sha256(config)
    mode = settings["mode"]
    top_path = output_dir / mode / f"pair_{PAIR_INDEX:06d}.json"
    if not args.rerun and top_path.is_file() and _cached_valid(top_path, config_sha256):
        print(f"cached {top_path}")
        return

    native_build = None
    if mode == "evaluate":
        native_build = _prepare_native_build(
            output_dir=output_dir,
            settings=settings,
            source=source,
            profile=backend_profile,
            config_sha256=config_sha256,
            rerun=args.rerun,
        )

    worker_dir = output_dir / ".workers" / uuid.uuid4().hex
    worker_dir.mkdir(parents=True, exist_ok=True)
    sides: dict[str, Any] = {}
    requests: dict[str, Any] = {}
    receipts: dict[str, Any] = {}
    launch_envelopes: dict[str, Any] = {}
    try:
        for side in ("left", "right"):
            orbit = burnside.side(side)
            nonce = uuid.uuid4().hex
            side_path = worker_dir / f"{side}.json"
            contribution_path = worker_dir / f"{side}.npz"
            request = {
                "schema": SIDE_REQUEST_SCHEMA,
                "side": side,
                "run_nonce": nonce,
                "settings": settings,
                "config_sha256": config_sha256,
                "source": source,
                "source_sha256": source["sha256"],
                "backend_profile": backend_profile,
                "native_build": native_build,
                "burnside_top_path": str(burnside.path.resolve()),
                "left_npz_path": str(burnside.side("left").path.resolve()),
                "right_npz_path": str(burnside.side("right").path.resolve()),
                "orbit_npz_file_sha256": orbit.descriptor["file_sha256"],
                "bank_artifact_path": str(args.bank_artifact.resolve()),
                "bank_certificate": bank_certificate,
                "full_bank_sha256": full_bank.bank_sha256,
                "core_bank_sha256": core_bank.bank_sha256,
                "contribution_output_path": str(contribution_path),
            }
            request["content_sha256"] = content_sha256(request)
            document, envelope = _run_side(request, side_path)
            document["launch_envelope"] = envelope
            if mode == "evaluate":
                promoted = _promote(contribution_path, output_dir / "artifacts")
                document["result"]["contribution_artifact"].update(promoted)
            document["content_sha256"] = content_sha256(document)
            atomic_write_json(side_path, document)
            _require(
                _valid_side_document(document, request=request, with_envelope=True),
                f"{side} terminal side document changed",
            )
            receipt = _promote(side_path, output_dir / "side_receipts")
            sides[side] = document
            receipts[side] = receipt
            launch_envelopes[side] = envelope
            requests[side] = request
    finally:
        with suppress(OSError):
            worker_dir.rmdir()

    side_values = (
        {side: sides[side]["result"]["values"] for side in SIDE_ORDER}
        if mode == "evaluate"
        else None
    )
    comparison = _comparison_record(mode, side_values)

    top = {
        "schema": SCHEMA,
        "status": "ok",
        "config_sha256": config_sha256,
        "source": source,
        "source_sha256": source["sha256"],
        "settings": settings,
        "burnside": burnside.binding(),
        "bank_certificate": bank_certificate,
        "backend_profile": backend_profile,
        "native_build": native_build,
        "requests": requests,
        "sides": sides,
        "side_receipts": receipts,
        "launch_envelopes": launch_envelopes,
        "controls": _controls_record(mode, sides, native_build),
        "comparison": comparison,
        "exactness": _exactness_record(mode),
        "runtime": runtime_metadata(),
    }
    top["content_sha256"] = content_sha256(top)
    observed_plan_peaks = {
        side: (
            sides[side]["result"]["core_preflight"]["observed_peak_rss_bytes"],
            sides[side]["result"]["reroot_preflight"]["observed_peak_rss_bytes"],
        )
        for side in SIDE_ORDER
    }
    terminal_context = _build_terminal_context(
        burnside=burnside,
        full_bank=full_bank,
        core_bank=core_bank,
        bank_certificate=bank_certificate,
        bank_artifact_path=args.bank_artifact,
        settings=settings,
        observed_plan_peaks=observed_plan_peaks,
    )
    _require(
        _terminal_valid(top, config_sha256=config_sha256, context=terminal_context),
        "fresh terminal document failed validation",
    )
    atomic_write_json(top_path, top)
    persisted = json.loads(top_path.read_text(encoding="utf-8"))
    _require(
        persisted == top
        and _terminal_valid(persisted, config_sha256=config_sha256, context=terminal_context),
        "persisted terminal document failed validation",
    )
    print(f"wrote {top_path}")
    print(f"content_sha256={top['content_sha256']}")


if __name__ == "__main__":
    main()
