#!/usr/bin/env python3
"""Bounded production runner for exact second-round fingerprint screens.

The default mode is preflight.  ``--mode evaluate`` is deliberately gated by
a separately validated preflight receipt.  Both modes consume the pinned
artifact-only L3 endpoint/full-Aut orbit payloads; neither loads the BREC
object array nor rebuilds the line-graph tower.

The first public channel retains its complete 524,287-bin fingerprint
histogram, and one or three public channels retain moment orders 1--4.  Any
histogram or moment mismatch is a rigorous literal second-round 2-FWL
separation certificate.  Equality remains inconclusive.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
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
from experiments.benchmarks.benchmark_line_pair_second_moment_native import (
    HEADER,
    MODULI,
    MODULUS,
    MOMENT_ORDERS,
    NATIVE_PLAN_SCHEMA,
    SOURCE,
    TOKEN_MAP_VERSION,
    CompiledNativeSecondMoment,
    NativeBuildReceipt,
    NativeInput,
    NativeSecondMomentLimits,
    NativeSecondMomentPlan,
    configure_native_library,
    evaluate_native_second_moments,
    first_channel_histogram_sha256,
    native_config_record,
    native_config_sha256,
    native_self_test,
    preflight_native_second_moments,
    representative_moment_evidence_sha256,
)
from experiments.brec.evaluate_pair354_q4_full_aut import (
    DEFAULT_BURNSIDE_TOP,
    _load_orbit_problem,
    validate_burnside_input,
    validate_pinned_production_input,
)
from experiments.brec.evaluate_pair354_q4_full_aut import (
    SOURCE_PATHS as INPUT_VALIDATION_SOURCE_PATHS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-pair354-second-round-fingerprints-v2"
SIDE_SCHEMA = "ilg-tower-brec-pair354-second-round-fingerprints-side-v2"
RAW_SCHEMA = "ilg-tower-brec-pair354-second-round-raw-fingerprints-v2"
BUILD_SCHEMA = "ilg-tower-brec-pair354-second-round-native-build-v3"
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_second_round_fingerprints_v2")
HISTOGRAM_SUFFIX = ".histogram.u64le"
HISTOGRAM_BYTES = MODULUS * 8
ABSOLUTE_JOB_RSS_CAP_BYTES = 1024**3
DEFAULT_JOB_RSS_CAP_BYTES = 960 * 1024**2
DEFAULT_NATIVE_RSS_CAP_BYTES = 896 * 1024**2
DEFAULT_TIMEOUT_SECONDS = 600
EXPECTED_ROOT_VERTICES = 19_926
EXPECTED_LINE_VERTICES = 400_110
EXPECTED_POINT_ORBITS = 1_061
EXPECTED_REPRESENTATIVE_DEVIATIONS = 1_809_046
EXPECTED_WEIGHTED_DEVIATIONS = 762_353_646
EXPECTED_NESTED_DEVIATION_UPDATES = 3_469_155_678
EXPECTED_WEIGHTED_NESTED_DEVIATION_UPDATES = 1_508_369_352_330
EXPECTED_RADIUS_FOUR_TARGETS = 69_240_429
EXPECTED_WEIGHTED_RADIUS_FOUR_TARGETS = 29_381_477_814
EXPECTED_LINE_DEGREE_CLASSES = 27
EXPECTED_MAX_DEVIATION_SUPPORT = 2_603
EXPECTED_MAX_RADIUS_FOUR_BALL = 100_997
EXPECTED_INPUT_PAYLOAD_BYTES = 4_814_052
EXPECTED_GRAPH_INCIDENCE_BYTES = 3_360_296
EXPECTED_COLOR_LOOKUP_BYTES = 11_643_588
EXPECTED_PALETTE_UPPER_BOUND = 3_618_821
EXPECTED_SELF_TEST_MOMENTS = [
    339_278,
    97_210,
    299_216,
    365_355,
    7_990,
    29_957,
    104_504,
    52_230,
    28_268,
    18_788,
    56_105,
    46_860,
]
EXPECTED_TOKEN_PROBE = [
    [
        [332_585, 412_103, 364_708],
        [39_848, 300_143, 511_410],
        [290_264, 28_708, 402_177],
    ],
    [
        [124_949, 17_799, 48_396],
        [15_330, 87_961, 107_967],
        [130_198, 40_364, 73_966],
    ],
    [
        [62_975, 39_260, 8_874],
        [24_697, 4_497, 11_487],
        [3_287, 30_491, 64_781],
    ],
]
EXPECTED_SELF_TEST_REPRESENTATIVE_IDS = [0, 1, 2, 3, 4, 5]
EXPECTED_SELF_TEST_REPRESENTATIVE_MOMENTS = [
    [
        483_989,
        475_998,
        433_909,
        480_208,
        124_629,
        75_366,
        129_299,
        47_516,
        20_259,
        14_693,
        41_888,
        19_852,
    ],
    [
        359_146,
        236_754,
        504_400,
        490_926,
        17_967,
        95_965,
        51_851,
        122_197,
        3_238,
        53_123,
        30_881,
        14_198,
    ],
    [
        404_050,
        397_065,
        459_685,
        19_726,
        78_971,
        94_209,
        51_456,
        107_235,
        38_001,
        62_537,
        19_202,
        15_549,
    ],
    [
        483_989,
        475_998,
        433_909,
        480_208,
        124_629,
        75_366,
        129_299,
        47_516,
        20_259,
        14_693,
        41_888,
        19_852,
    ],
    [
        404_050,
        397_065,
        459_685,
        19_726,
        78_971,
        94_209,
        51_456,
        107_235,
        38_001,
        62_537,
        19_202,
        15_549,
    ],
    [
        301_202,
        211_478,
        104_776,
        447_422,
        107_107,
        119_126,
        84_356,
        13_744,
        39_552,
        7_768,
        34_086,
        27_381,
    ],
]
EXPECTED_SELF_TEST_REPRESENTATIVE_SHA256 = (
    "9d3a1aa633dcfea24d046e332d114293f13c4bd4dcb50b54d285d82047d54f72"
)
EXPECTED_SELF_TEST_HISTOGRAM_SHA256 = (
    "b165bf777796f7918e31c2f47cae371a6d936243f8868a2b2c8486ea57e26c03"
)
EXPECTED_SELF_TEST_CONFIG_SHA256 = (
    "fe3cdd3713374144d30ee487d53ec0eb3de13a865e2b45c52c3225e7e1038863"
)
SOURCE_PATHS = tuple(
    dict.fromkeys(
        (
            *INPUT_VALIDATION_SOURCE_PATHS,
            "experiments/benchmarks/benchmark_line_pair_second_moment_native.py",
            "experiments/benchmarks/line_pair_second_moment_native.cpp",
            "experiments/benchmarks/line_pair_second_moment_native_api.hpp",
            "experiments/brec/common.py",
            "experiments/brec/evaluate_pair354_second_round_moments.py",
            "src/ilg_tower/line_pair_second_round.py",
        )
    )
)
RUNTIME_KEYS = frozenset({"python", "implementation", "platform", "machine", "hostname", "pid"})
EXECUTION_KEYS = frozenset(
    {
        "monitor",
        "max_rss_bytes",
        "peak_child_tree_rss_bytes",
        "peak_parent_plus_child_rss_bytes",
        "samples",
        "timeout_seconds",
        "elapsed_seconds",
        "setsid",
        "pgid",
        "no_live_descendants",
    }
)
PROMOTION_KEYS = frozenset({"path", "file_sha256", "bytes", "suffix"})
RAW_PROMOTION_KEYS = PROMOTION_KEYS | {"content_sha256"}
HISTOGRAM_PROMOTION_KEYS = PROMOTION_KEYS | {"descriptor_sha256"}
WORKER_FILE_KEYS = frozenset({"path", "file_sha256", "bytes"})
BUILD_DOCUMENT_KEYS = frozenset(
    {
        "schema",
        "status",
        "source",
        "request",
        "request_sha256",
        "build_receipt",
        "self_test",
        "binary",
        "runtime",
        "content_sha256",
    }
)
BUILD_BINDING_KEYS = frozenset(
    {
        "request",
        "request_sha256",
        "build_receipt",
        "self_test",
        "binary_receipt",
        "document_receipt",
        "execution",
        "binding_sha256",
    }
)
SELF_TEST_KEYS = frozenset(
    {
        "root_vertices",
        "line_vertices",
        "point_orbits",
        "workers",
        "moduli",
        "moment_orders",
        "token_map_version",
        "config_sha256",
        "moments",
        "representative_ids",
        "representative_moments",
        "representative_evidence_sha256",
        "first_channel_histogram_sha256",
        "first_channel_histogram_nonzero_bins",
        "first_channel_histogram_total",
        "token_probe",
        "nested_deviation_updates",
        "evaluated_target_replacements",
        "first_color_palette",
        "passed",
    }
)
RAW_KEYS = frozenset(
    {
        "schema",
        "status",
        "side",
        "source_sha256",
        "config_sha256",
        "input_binding",
        "native_build_sha256",
        "arithmetic",
        "plan",
        "content_sha256",
    }
)
ARITHMETIC_KEYS = frozenset(
    {
        "line_vertices",
        "moduli",
        "moment_orders",
        "token_map_version",
        "native_config_sha256",
        "moments",
        "moment_sha256",
        "evaluated_representatives",
        "nested_deviation_updates",
        "representative_count",
        "representative_ids",
        "representative_moments",
        "representative_evidence_sha256",
        "first_channel_histogram_bins",
        "first_channel_histogram_total",
        "first_channel_histogram_sha256",
        "evaluated_target_replacements",
    }
)
SIDE_KEYS = frozenset(
    {
        "schema",
        "status",
        "side",
        "source_sha256",
        "config_sha256",
        "request_sha256",
        "input_binding",
        "native_build_sha256",
        "result",
        "runtime",
        "execution",
        "content_sha256",
    }
)
PREFLIGHT_RESULT_KEYS = frozenset({"plan", "plan_sha256"})
EVALUATE_RESULT_KEYS = PREFLIGHT_RESULT_KEYS | {
    "raw_moment_receipt",
    "histogram_receipt",
    "elapsed_seconds",
    "peak_rss_bytes",
}
PLAN_KEYS = frozenset({"schema", *NativeSecondMomentPlan.__dataclass_fields__})
TOP_KEYS = frozenset(
    {
        "schema",
        "status",
        "mode",
        "source",
        "settings",
        "inputs",
        "config_sha256",
        "native_config",
        "native_build",
        "admitted_preflight",
        "sides",
        "side_receipts",
        "comparison",
        "exactness",
        "runtime",
        "content_sha256",
    }
)


class Pair354SecondRoundError(RuntimeError):
    """A source, artifact, arithmetic, cache, or resource contract failed."""


@dataclass(frozen=True, slots=True)
class ValidatedRawResult:
    """A strict raw JSON receipt paired with its physically verified histogram."""

    document: dict[str, Any]
    first_channel_histogram: np.ndarray


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354SecondRoundError(message)


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        return len(bytes.fromhex(value)) == 32
    except ValueError:
        return False


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"JSON document at {path} is not an object")
    return value


def _valid_content(document: object, *, schema: str) -> bool:
    return bool(
        isinstance(document, dict)
        and document.get("schema") == schema
        and document.get("content_sha256") == content_sha256(document)
    )


def _require_exact_keys(value: object, expected: frozenset[str], label: str) -> None:
    _require(isinstance(value, dict) and set(value) == expected, f"{label} keys changed")


def _validate_runtime(value: object, *, label: str) -> None:
    _require_exact_keys(value, RUNTIME_KEYS, f"{label} runtime")
    assert isinstance(value, dict)
    _require(
        all(
            isinstance(value[key], str) and bool(value[key])
            for key in ("python", "implementation", "platform", "machine", "hostname")
        )
        and type(value["pid"]) is int
        and value["pid"] >= 1,
        f"{label} runtime is invalid",
    )


def _validate_terminal_envelope(value: object, *, label: str) -> None:
    _require(_valid_content(value, schema=SCHEMA), f"{label} content changed")
    _require_exact_keys(value, TOP_KEYS, f"{label} document")
    assert isinstance(value, dict)
    _validate_runtime(value["runtime"], label=label)


def _validate_promotion(
    value: object,
    *,
    label: str,
    expected_suffix: str,
    expected_parent_name: str,
    with_content: bool = False,
    extra_keys: frozenset[str] = frozenset(),
) -> Path:
    expected = (RAW_PROMOTION_KEYS if with_content else PROMOTION_KEYS) | extra_keys
    _require_exact_keys(value, expected, f"{label} promotion")
    assert isinstance(value, dict)
    digest = value["file_sha256"]
    suffix = value["suffix"]
    _require(_is_sha256(digest), f"{label} promoted file digest is invalid")
    _require(suffix == expected_suffix, f"{label} promoted suffix changed")
    path = Path(str(value["path"]))
    _require(
        path.is_absolute() and str(path.resolve()) == str(path),
        f"{label} promoted path is not canonical",
    )
    _require(path.parent.name == expected_parent_name, f"{label} promotion directory changed")
    _require(path.name == f"{digest}{suffix}", f"{label} filename is not content addressed")
    _require(path.is_file(), f"{label} promoted file is missing")
    _require(
        type(value["bytes"]) is int and value["bytes"] >= 1,
        f"{label} promoted byte count is invalid",
    )
    _require(path.stat().st_size == value["bytes"], f"{label} promoted size changed")
    _require(file_sha256(path) == digest, f"{label} promoted digest changed")
    if with_content:
        _require(
            _is_sha256(value["content_sha256"]),
            f"{label} promoted content digest is invalid",
        )
    return path


def _limits(settings: dict[str, Any]) -> NativeSecondMomentLimits:
    return NativeSecondMomentLimits(
        memory_bytes=int(settings["native_memory_bytes"]),
        max_representative_row_states=int(settings["max_representative_row_states"]),
        max_nested_deviation_updates=int(settings["max_nested_deviation_updates"]),
        max_radius_four_targets=int(settings["max_radius_four_targets"]),
        max_rss_bytes=int(settings["native_max_rss_bytes"]),
        workers=int(settings["workers"]),
        channels=int(settings["channels"]),
    )


def _expected_pair_payload_bytes(*, channels: int, workers: int) -> tuple[int, int, int]:
    """Recompute the exact pair-354 numeric inventory used by native v2."""

    _require(
        type(channels) is int and channels in (1, len(MODULI)),
        "pair payload channel count is invalid",
    )
    _require(type(workers) is int and workers >= 1, "pair payload worker count is invalid")
    base_table = channels * EXPECTED_LINE_DEGREE_CLASSES * EXPECTED_POINT_ORBITS * 4
    representative_output = EXPECTED_POINT_ORBITS * (2 + 8 * channels) * 4
    schedule_output = (
        (workers + 1) * 8
        + workers * (4 * channels + 3) * 8
        + (8 * channels * 4 + 4 * 8)
        + representative_output
        + 2 * MODULUS * 8
    )
    shared = (
        EXPECTED_GRAPH_INCIDENCE_BYTES
        + EXPECTED_ROOT_VERTICES * 4
        + EXPECTED_LINE_VERTICES * (3 * 4 + 8)
        + EXPECTED_COLOR_LOOKUP_BYTES
        + EXPECTED_PALETTE_UPPER_BOUND * (16 + channels * 3 * 4)
        + EXPECTED_REPRESENTATIVE_DEVIATIONS * 12
        + EXPECTED_POINT_ORBITS * (3 * 8 + 4)
        + base_table
        + schedule_output
    )
    per_worker = (
        EXPECTED_LINE_VERTICES * (channels * 8 + 2 * 4)
        + EXPECTED_MAX_RADIUS_FOUR_BALL * 4
        + EXPECTED_ROOT_VERTICES * 4 * 4
        + EXPECTED_MAX_DEVIATION_SUPPORT * 12 * 2
        + EXPECTED_LINE_DEGREE_CLASSES * channels * (8 + 2 * 4)
        + len(MODULI) * len(MOMENT_ORDERS) * 8
        + MODULUS * 8
    )
    peak = EXPECTED_INPUT_PAYLOAD_BYTES + shared + workers * per_worker
    return shared, per_worker, peak


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    channels = getattr(args, "channels", None)
    _require(
        type(channels) is int and channels in (1, len(MODULI)),
        "channels must select one or three",
    )
    settings = {
        "pair_index": 354,
        "mode": args.mode,
        "workers": args.workers,
        "channels": channels,
        "moduli": list(MODULI[:channels]),
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
        "native_memory_bytes": args.native_memory_bytes,
        "native_max_rss_bytes": args.native_max_rss_bytes,
        "job_max_rss_bytes": args.job_max_rss_bytes,
        "max_representative_row_states": args.max_representative_row_states,
        "max_nested_deviation_updates": args.max_nested_deviation_updates,
        "max_radius_four_targets": args.max_radius_four_targets,
        "timeout_seconds": args.timeout_seconds,
        "compiler": args.compiler,
        "strictly_sequential_sides": True,
        "fresh_spawn_child_per_side": True,
        "dedicated_process_group_per_child": True,
        "parent_loads_brec_object_array": False,
    }
    _require(type(args.workers) is int and 1 <= args.workers <= 64, "workers are invalid")
    _require(
        type(args.job_max_rss_bytes) is int
        and 1 <= args.job_max_rss_bytes < ABSOLUTE_JOB_RSS_CAP_BYTES,
        "the parent-plus-child RSS cap must be strictly below 1 GiB",
    )
    _require(
        type(args.native_max_rss_bytes) is int
        and args.native_memory_bytes < args.native_max_rss_bytes <= args.job_max_rss_bytes,
        "native numeric/RSS caps are inconsistent",
    )
    _require(
        type(args.timeout_seconds) is int and args.timeout_seconds >= 1,
        "timeout must be a positive integer",
    )
    _require(
        isinstance(args.compiler, str) and bool(args.compiler.strip()),
        "compiler must be a nonempty string",
    )
    _limits(settings)
    return settings


def _input_bindings(burnside: Any) -> dict[str, Any]:
    return {
        "burnside_top": burnside.binding(),
        "orbit_npzs": {side: burnside.side(side).binding() for side in ("left", "right")},
    }


def _validate_inputs(
    burnside_top: Path,
    *,
    left_npz: Path | None,
    right_npz: Path | None,
) -> Any:
    burnside = validate_burnside_input(
        burnside_top.resolve(),
        left_npz=None if left_npz is None else left_npz.resolve(),
        right_npz=None if right_npz is None else right_npz.resolve(),
        expected_l3_order=EXPECTED_ROOT_VERTICES,
        expected_l4_order=EXPECTED_LINE_VERTICES,
        validate_npz_payloads=True,
    )
    validate_pinned_production_input(burnside)
    for side in ("left", "right"):
        _require(
            int(burnside.side(side).metadata["orbit_count"]) == EXPECTED_POINT_ORBITS,
            f"{side} point-orbit count changed",
        )
    return burnside


def _valid_self_test(value: object) -> bool:
    return bool(
        isinstance(value, dict)
        and set(value) == SELF_TEST_KEYS
        and value.get("passed") is True
        and value.get("root_vertices") == 5
        and value.get("line_vertices") == 6
        and value.get("point_orbits") == 6
        and value.get("workers") == 2
        and value.get("moduli") == list(MODULI)
        and value.get("moment_orders") == list(MOMENT_ORDERS)
        and value.get("token_map_version") == TOKEN_MAP_VERSION
        and value.get("moments") == EXPECTED_SELF_TEST_MOMENTS
        and value.get("representative_ids") == EXPECTED_SELF_TEST_REPRESENTATIVE_IDS
        and value.get("representative_moments") == EXPECTED_SELF_TEST_REPRESENTATIVE_MOMENTS
        and value.get("representative_evidence_sha256") == EXPECTED_SELF_TEST_REPRESENTATIVE_SHA256
        and value.get("first_channel_histogram_sha256") == EXPECTED_SELF_TEST_HISTOGRAM_SHA256
        and value.get("first_channel_histogram_nonzero_bins") == 20
        and value.get("first_channel_histogram_total") == 36
        and value.get("token_probe") == EXPECTED_TOKEN_PROBE
        and value.get("nested_deviation_updates") == 216
        and value.get("evaluated_target_replacements") == 36
        and value.get("first_color_palette") == 24
        and value.get("config_sha256") == EXPECTED_SELF_TEST_CONFIG_SHA256
    )


def _promote_file(source: Path, directory: Path) -> dict[str, Any]:
    _require(source.is_file(), f"promotion source is missing: {source}")
    digest = file_sha256(source)
    suffix = "".join(source.suffixes)
    destination = directory / f"{digest}{suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _require(file_sha256(destination) == digest, "content-address collision")
    else:
        temporary = directory / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        shutil.copyfile(source, temporary)
        _require(file_sha256(temporary) == digest, "promoted copy changed")
        os.replace(temporary, destination)
    return {
        "path": str(destination.resolve()),
        "file_sha256": digest,
        "bytes": destination.stat().st_size,
        "suffix": suffix,
    }


def _write_first_channel_histogram(path: Path, histogram: np.ndarray) -> None:
    """Atomically persist the canonical little-endian uint64 dense histogram."""

    values = np.asarray(histogram)
    _require(
        values.dtype == np.dtype("<u8")
        and values.shape == (MODULUS,)
        and values.flags.c_contiguous,
        "native first-channel histogram payload changed",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            written = handle.write(memoryview(values).cast("B"))
            _require(written == HISTOGRAM_BYTES, "histogram write was incomplete")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


def _moments_from_first_channel_histogram(histogram: np.ndarray) -> list[int]:
    """Recompute the four public residues from exact dense histogram counts."""

    occupied = np.flatnonzero(histogram)
    return [
        sum(int(histogram[index]) * pow(int(index), order, MODULUS) for index in occupied) % MODULUS
        for order in MOMENT_ORDERS
    ]


def _process_tree(pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []


def _rss(processes: list[psutil.Process]) -> int:
    total = 0
    seen: set[int] = set()
    for process in processes:
        if process.pid in seen:
            continue
        seen.add(process.pid)
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            total += int(process.memory_info().rss)
    return total


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_group(process: mp.Process, pgid: int, known_pids: set[int]) -> None:
    known_pids.update(item.pid for item in _process_tree(process.pid))

    def signal_known(sig: signal.Signals) -> None:
        for pid in sorted(known_pids, reverse=True):
            if pid == os.getpid():
                continue
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                psutil.Process(pid).send_signal(sig)

    if _group_alive(pgid):
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
    signal_known(signal.SIGTERM)
    process.join(timeout=3)
    if process.is_alive() or _group_alive(pgid):
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
    signal_known(signal.SIGKILL)
    process.join(timeout=3)
    _require(not process.is_alive(), "isolated child survived SIGKILL")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        live = []
        for pid in known_pids:
            try:
                status = psutil.Process(pid).status()
                if status != psutil.STATUS_ZOMBIE:
                    live.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not live and not _group_alive(pgid):
            return
        time.sleep(0.05)
    raise Pair354SecondRoundError("isolated process group left live descendants")


def _terminate_unverified_process_tree(process: mp.Process, known_pids: set[int]) -> None:
    """Clean a child whose setsid handshake was never authenticated."""

    known_pids.update(item.pid for item in _process_tree(process.pid))

    def signal_known(sig: signal.Signals) -> None:
        for pid in sorted(known_pids, reverse=True):
            if pid == os.getpid():
                continue
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                psutil.Process(pid).send_signal(sig)

    signal_known(signal.SIGTERM)
    if process.is_alive():
        process.terminate()
    process.join(timeout=3)
    signal_known(signal.SIGKILL)
    if process.is_alive():
        process.kill()
    process.join(timeout=3)
    _require(not process.is_alive(), "unverified isolated child survived SIGKILL")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        live = []
        for pid in known_pids:
            try:
                if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                    live.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if not live:
            return
        time.sleep(0.05)
    raise Pair354SecondRoundError("unverified isolated child left live descendants")


def _lifecycle_probe_descendant(output_path: str, schema: str) -> None:
    """Spawn a sleeping descendant for process-group cleanup regressions only."""

    _require(hasattr(os, "fork"), "lifecycle probe requires POSIX fork")
    descendant = os.fork()
    if descendant == 0:
        time.sleep(60)
        os._exit(0)
    atomic_write_json(
        output_path,
        {"schema": schema, "status": "probe", "descendant_pid": descendant},
    )


def _isolated_entry(
    target_name: str,
    request: dict[str, Any],
    output_path: str,
    handshake: Any,
) -> None:
    try:
        if target_name == "_test_no_handshake_descendant":
            _lifecycle_probe_descendant(output_path, request["output_schema"])
            time.sleep(60)
            return
        _require(hasattr(os, "setsid"), "POSIX process groups are required")
        os.setsid()
        handshake.send((os.getpid(), os.getpgid(0)))
        handshake.close()
        if target_name == "_test_nonzero_descendant":
            _lifecycle_probe_descendant(output_path, request["output_schema"])
            os._exit(7)
        if target_name == "_test_timeout_descendant":
            _lifecycle_probe_descendant(output_path, request["output_schema"])
            time.sleep(60)
            return
        if target_name == "build":
            _build_worker(request, Path(output_path))
        elif target_name == "side":
            _side_worker(request, Path(output_path))
        else:
            raise Pair354SecondRoundError("unknown isolated worker target")
    except BaseException as error:
        atomic_write_json(
            output_path,
            {
                "schema": request["output_schema"],
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "request_sha256": canonical_sha256(request),
                "runtime": runtime_metadata(),
            },
        )


def _run_isolated(
    target_name: str,
    request: dict[str, Any],
    *,
    output_path: Path,
    timeout_seconds: int,
    max_rss_bytes: int,
    _handshake_timeout_seconds: float = 10.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one setsid child under parent+recursive-child RSS and timeout gates."""

    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_isolated_entry,
        args=(target_name, request, str(output_path), sender),
        name=f"pair354-pair2-{target_name}-{request.get('side', 'native')}",
    )
    started = time.monotonic()
    process.start()
    pgid: int | None = None
    known_pids = {process.pid}
    try:
        sender.close()
        _require(
            math.isfinite(_handshake_timeout_seconds) and _handshake_timeout_seconds > 0,
            "isolated handshake timeout is invalid",
        )
        _require(
            receiver.poll(_handshake_timeout_seconds),
            "isolated child did not establish its process group",
        )
        try:
            handshake_record = receiver.recv()
        except EOFError as error:
            raise Pair354SecondRoundError("isolated process-group handshake closed") from error
        _require(
            isinstance(handshake_record, tuple)
            and len(handshake_record) == 2
            and all(type(value) is int for value in handshake_record),
            "isolated process-group handshake is malformed",
        )
        child_pid, observed_pgid = handshake_record
        _require(
            child_pid == process.pid == observed_pgid,
            "isolated process-group handshake changed",
        )
        pgid = observed_pgid
        parent = psutil.Process(os.getpid())
        peak_child = 0
        peak_total = 0
        samples = 0
        failure: str | None = None
        deadline = started + timeout_seconds
        while process.is_alive():
            children = _process_tree(process.pid)
            known_pids.update(item.pid for item in children)
            child_rss = _rss(children)
            total_rss = child_rss + _rss([parent])
            peak_child = max(peak_child, child_rss)
            peak_total = max(peak_total, total_rss)
            samples += 1
            if total_rss >= max_rss_bytes:
                failure = f"parent-plus-child RSS reached strict cap {max_rss_bytes:,}"
                break
            if time.monotonic() >= deadline:
                failure = f"isolated child exceeded {timeout_seconds:,} seconds"
                break
            process.join(timeout=0.05)
        _require(failure is None, str(failure))
        process.join(timeout=1)
        _require(process.exitcode == 0, f"isolated child exited {process.exitcode}")
        _require(output_path.is_file(), "isolated child produced no receipt")
        result = _load_json(output_path)
        _require(result.get("status") == "ok", str(result.get("error", "worker failed")))
        resource = {
            "monitor": "parent plus recursive live child RSS; strict less-than cap",
            "max_rss_bytes": max_rss_bytes,
            "peak_child_tree_rss_bytes": peak_child,
            "peak_parent_plus_child_rss_bytes": peak_total,
            "samples": samples,
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "setsid": True,
            "pgid": pgid,
            "no_live_descendants": True,
        }
        return result, resource
    finally:
        with suppress(OSError):
            receiver.close()
        with suppress(OSError):
            sender.close()
        if pgid is None:
            _terminate_unverified_process_tree(process, known_pids)
        else:
            _terminate_group(process, pgid, known_pids)


def _build_worker(request: dict[str, Any], output_path: Path) -> None:
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source == request["source"], "native build source manifest changed")
    _require(request["request_sha256"] == canonical_sha256(request["request"]), "build changed")
    binary_path = output_path.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
    with CompiledNativeSecondMoment(str(request["request"]["compiler"])) as compiled:
        test = native_self_test(compiled)
        _require(_valid_self_test(test), "native build self-test changed")
        shutil.copyfile(compiled.library_path, binary_path)
        _require(
            file_sha256(binary_path) == compiled.build_receipt.binary_sha256,
            "native binary changed during worker export",
        )
        build_receipt = compiled.build_receipt.to_dict()
    atomic_write_json(
        output_path,
        {
            "schema": BUILD_SCHEMA,
            "status": "ok",
            "source": source,
            "request": request["request"],
            "request_sha256": request["request_sha256"],
            "build_receipt": build_receipt,
            "self_test": test,
            "binary": {
                "path": str(binary_path.resolve()),
                "file_sha256": file_sha256(binary_path),
                "bytes": binary_path.stat().st_size,
            },
            "runtime": runtime_metadata(),
        },
    )


def _validate_build_document(
    document: dict[str, Any],
    *,
    source: dict[str, Any],
    request_record: dict[str, Any],
    promoted_binary: dict[str, Any] | None,
) -> NativeBuildReceipt:
    _require(_valid_content(document, schema=BUILD_SCHEMA), "native build receipt changed")
    _require_exact_keys(document, BUILD_DOCUMENT_KEYS, "native build document")
    _require(document.get("status") == "ok", "native build was not successful")
    _require(document.get("source") == source, "native build source binding changed")
    _require(document.get("request") == request_record, "native build request changed")
    _require(
        document.get("request_sha256") == canonical_sha256(request_record),
        "native build request digest changed",
    )
    _require(_valid_self_test(document.get("self_test")), "native build self-test is invalid")
    raw = document.get("build_receipt")
    _require(
        isinstance(raw, dict) and set(raw) == set(NativeBuildReceipt.__dataclass_fields__),
        "compiler receipt keys changed",
    )
    receipt = NativeBuildReceipt(**raw)
    _require(
        receipt.source_sha256 == source["files"][str(SOURCE.relative_to(REPO_ROOT))],
        "compiler source digest differs from source manifest",
    )
    _require(
        receipt.header_sha256 == source["files"][str(HEADER.relative_to(REPO_ROOT))],
        "compiler header digest differs from source manifest",
    )
    binary = document.get("binary")
    if promoted_binary is None:
        _require_exact_keys(binary, WORKER_FILE_KEYS, "native build worker binary")
        assert isinstance(binary, dict)
        binary_path = Path(str(binary["path"]))
        _require(
            binary_path.is_absolute() and binary_path.is_file(),
            "native build worker binary is missing",
        )
    else:
        _require_exact_keys(binary, PROMOTION_KEYS, "native build promoted binary")
        _require(
            binary == promoted_binary,
            "native build document binary promotion changed",
        )
        binary_path = _validate_promotion(
            binary,
            label="native build embedded binary",
            expected_suffix=".dylib" if sys.platform == "darwin" else ".so",
            expected_parent_name="native_binaries",
        )
        promoted_path = _validate_promotion(
            promoted_binary,
            label="bound native binary",
            expected_suffix=".dylib" if sys.platform == "darwin" else ".so",
            expected_parent_name="native_binaries",
        )
        _require(
            binary_path == promoted_path,
            "native build document binary path changed",
        )
    _require(
        type(binary["bytes"]) is int
        and binary["bytes"] == binary_path.stat().st_size
        and binary["file_sha256"] == receipt.binary_sha256
        and file_sha256(binary_path) == receipt.binary_sha256,
        "native build worker binary changed",
    )
    _validate_runtime(document.get("runtime"), label="native build")
    return receipt


def _build_native(
    *,
    source: dict[str, Any],
    compiler: str,
    output_dir: Path,
    timeout_seconds: int,
    max_rss_bytes: int,
) -> dict[str, Any]:
    request_record = {
        "compiler": compiler,
        "compile_flags_are_source_fixed": True,
        "source_sha256": source["sha256"],
        "job_max_rss_bytes": max_rss_bytes,
        "timeout_seconds": timeout_seconds,
    }
    request = {
        "output_schema": BUILD_SCHEMA,
        "source": source,
        "request": request_record,
        "request_sha256": canonical_sha256(request_record),
    }
    worker_dir = output_dir / ".build_workers" / uuid.uuid4().hex
    worker_dir.mkdir(parents=True, exist_ok=False)
    worker_receipt = worker_dir / "build.json"
    document, execution = _run_isolated(
        "build",
        request,
        output_path=worker_receipt,
        timeout_seconds=timeout_seconds,
        max_rss_bytes=max_rss_bytes,
    )
    receipt = _validate_build_document(
        document,
        source=source,
        request_record=request_record,
        promoted_binary=None,
    )
    binary = document["binary"]
    binary_path = Path(binary["path"])
    _require(file_sha256(binary_path) == receipt.binary_sha256, "built binary changed")
    promoted_binary = _promote_file(binary_path, output_dir / "native_binaries")
    _require(promoted_binary["file_sha256"] == receipt.binary_sha256, "binary promotion changed")
    persistent_document = dict(document)
    persistent_document["binary"] = promoted_binary
    atomic_write_json(worker_receipt, persistent_document)
    persistent_document = _load_json(worker_receipt)
    _validate_build_document(
        persistent_document,
        source=source,
        request_record=request_record,
        promoted_binary=promoted_binary,
    )
    promoted_document = _promote_file(worker_receipt, output_dir / "native_build_receipts")
    return {
        "request": request_record,
        "request_sha256": canonical_sha256(request_record),
        "build_receipt": receipt.to_dict(),
        "self_test": document["self_test"],
        "binary_receipt": promoted_binary,
        "document_receipt": promoted_document,
        "execution": execution,
        "binding_sha256": canonical_sha256(
            {
                "request": request_record,
                "build_receipt": receipt.to_dict(),
                "self_test": document["self_test"],
                "binary_receipt": promoted_binary,
                "document_receipt": promoted_document,
            }
        ),
    }


def _validate_build_binding(
    binding: object,
    *,
    source: dict[str, Any],
    compiler: str,
    job_max_rss_bytes: int,
    timeout_seconds: int,
    expected_output_root: Path | None = None,
) -> NativeBuildReceipt:
    _require_exact_keys(binding, BUILD_BINDING_KEYS, "native build binding")
    assert isinstance(binding, dict)
    request = {
        "compiler": compiler,
        "compile_flags_are_source_fixed": True,
        "source_sha256": source["sha256"],
        "job_max_rss_bytes": job_max_rss_bytes,
        "timeout_seconds": timeout_seconds,
    }
    _require(binding.get("request") == request, "native build binding request changed")
    _require(binding.get("request_sha256") == canonical_sha256(request), "build digest changed")
    raw = binding.get("build_receipt")
    _require(
        isinstance(raw, dict) and set(raw) == set(NativeBuildReceipt.__dataclass_fields__),
        "native compiler receipt keys changed",
    )
    receipt = NativeBuildReceipt(**raw)
    _require(
        receipt.source_sha256 == source["files"][str(SOURCE.relative_to(REPO_ROOT))],
        "bound native source changed",
    )
    _require(
        receipt.header_sha256 == source["files"][str(HEADER.relative_to(REPO_ROOT))],
        "bound native header changed",
    )
    _require(_valid_self_test(binding.get("self_test")), "bound native self-test changed")
    binary = binding.get("binary_receipt")
    binary_suffix = ".dylib" if sys.platform == "darwin" else ".so"
    path = _validate_promotion(
        binary,
        label="native binary",
        expected_suffix=binary_suffix,
        expected_parent_name="native_binaries",
    )
    assert isinstance(binary, dict)
    _require(
        file_sha256(path) == binary.get("file_sha256") == receipt.binary_sha256,
        "promoted native binary digest changed",
    )
    document_receipt = binding.get("document_receipt")
    document_path = _validate_promotion(
        document_receipt,
        label="native build document",
        expected_suffix=".json",
        expected_parent_name="native_build_receipts",
    )
    _require(
        path.parent.parent == document_path.parent.parent,
        "native build promotions do not share one output root",
    )
    if expected_output_root is not None:
        _require(
            path.parent.parent == expected_output_root.resolve(),
            "native build promotion output root changed",
        )
    document = _load_json(document_path)
    _validate_build_document(
        document,
        source=source,
        request_record=request,
        promoted_binary=binary,
    )
    expected_binding = canonical_sha256(
        {
            "request": request,
            "build_receipt": raw,
            "self_test": binding["self_test"],
            "binary_receipt": binary,
            "document_receipt": document_receipt,
        }
    )
    _require(binding.get("binding_sha256") == expected_binding, "build binding digest changed")
    _validate_execution(binding.get("execution"), max_rss_bytes=job_max_rss_bytes)
    _require(
        binding["execution"].get("timeout_seconds") == timeout_seconds,
        "native build timeout receipt changed",
    )
    _require(
        document["runtime"]["pid"] == binding["execution"]["pgid"],
        "native build child identity changed",
    )
    return receipt


@contextmanager
def _private_native(binding: dict[str, Any]) -> Iterator[Any]:
    """Privately copy, verify, load, and self-test one promoted binary."""

    receipt = NativeBuildReceipt(**binding["build_receipt"])
    promoted = binding["binary_receipt"]
    source = _validate_promotion(
        promoted,
        label="private-load native binary",
        expected_suffix=".dylib" if sys.platform == "darwin" else ".so",
        expected_parent_name="native_binaries",
    )
    _require(
        file_sha256(source) == promoted["file_sha256"] == receipt.binary_sha256,
        "promoted binary changed before private load",
    )
    with tempfile.TemporaryDirectory(prefix="ilg_pair2_private_") as temporary:
        private = Path(temporary) / source.name
        shutil.copyfile(source, private)
        _require(file_sha256(private) == receipt.binary_sha256, "private binary copy changed")
        library = ctypes.CDLL(str(private))
        configure_native_library(library)
        compiled = SimpleNamespace(library=library, build_receipt=receipt)
        observed = native_self_test(compiled)
        _require(observed == binding["self_test"], "private native self-test changed")
        yield compiled


def _raw_record(
    *,
    side: str,
    source_sha256: str,
    config_sha256: str,
    input_binding: dict[str, Any],
    build_sha256: str,
    result: Any,
) -> dict[str, Any]:
    return {
        "schema": RAW_SCHEMA,
        "status": "ok",
        "side": side,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "input_binding": input_binding,
        "native_build_sha256": build_sha256,
        "arithmetic": {
            "line_vertices": result.plan.line_vertices,
            "moduli": list(result.moduli),
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "native_config_sha256": result.config_sha256,
            "moments": list(result.moments),
            "moment_sha256": result.digest,
            "representative_count": len(result.representative_ids),
            "representative_ids": list(result.representative_ids),
            "representative_moments": [list(row) for row in result.representative_moments],
            "representative_evidence_sha256": result.representative_evidence_sha256,
            "first_channel_histogram_bins": len(result.first_channel_histogram),
            "first_channel_histogram_total": int(result.first_channel_histogram.sum()),
            "first_channel_histogram_sha256": result.first_channel_histogram_sha256,
            "evaluated_representatives": result.evaluated_representatives,
            "nested_deviation_updates": result.nested_deviation_updates,
            "evaluated_target_replacements": result.evaluated_target_replacements,
        },
        "plan": result.plan.to_dict(),
    }


def _side_worker(request: dict[str, Any], output_path: Path) -> None:
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    _require(source["sha256"] == request["source_sha256"], "side worker source changed")
    config = request["config"]
    _require(request["config_sha256"] == canonical_sha256(config), "side config changed")
    settings = config["settings"]
    burnside = _validate_inputs(
        Path(request["burnside_top"]),
        left_npz=Path(request["left_npz"]),
        right_npz=Path(request["right_npz"]),
    )
    _require(_input_bindings(burnside) == config["inputs"], "side input binding changed")
    orbit = burnside.side(request["side"])
    root, point_orbits = _load_orbit_problem(orbit)
    limits = _limits(settings)
    _require(
        native_config_sha256(limits) == config["native_config_sha256"],
        "native config binding changed",
    )
    build = request["native_build"]
    _validate_build_binding(
        build,
        source=source,
        compiler=str(settings["compiler"]),
        job_max_rss_bytes=int(settings["job_max_rss_bytes"]),
        timeout_seconds=int(settings["timeout_seconds"]),
    )
    with _private_native(build) as compiled:
        plan = preflight_native_second_moments(
            root,
            point_orbits,
            compiled=compiled,
            limits=limits,
        )
        admitted_plan_sha256 = request["admitted_plan_sha256"]
        _require(
            admitted_plan_sha256 is None or plan.digest == admitted_plan_sha256,
            "admitted preflight changed",
        )
        result_record: dict[str, Any] = {"plan": plan.to_dict(), "plan_sha256": plan.digest}
        if settings["mode"] == "evaluate":
            result = evaluate_native_second_moments(
                root,
                point_orbits,
                compiled=compiled,
                limits=limits,
            )
            raw = _raw_record(
                side=request["side"],
                source_sha256=source["sha256"],
                config_sha256=request["config_sha256"],
                input_binding=orbit.binding(),
                build_sha256=build["binding_sha256"],
                result=result,
            )
            histogram_path = output_path.with_suffix(HISTOGRAM_SUFFIX)
            _write_first_channel_histogram(histogram_path, result.first_channel_histogram)
            _require(
                histogram_path.stat().st_size == HISTOGRAM_BYTES,
                "worker histogram byte count changed",
            )
            raw_path = output_path.with_suffix(".moments.json")
            atomic_write_json(raw_path, raw)
            result_record["raw_moment_receipt"] = {
                "path": str(raw_path.resolve()),
                "file_sha256": file_sha256(raw_path),
                "bytes": raw_path.stat().st_size,
                "content_sha256": _load_json(raw_path)["content_sha256"],
            }
            result_record["histogram_receipt"] = {
                "path": str(histogram_path.resolve()),
                "file_sha256": file_sha256(histogram_path),
                "bytes": histogram_path.stat().st_size,
                "descriptor_sha256": result.first_channel_histogram_sha256,
            }
            result_record["elapsed_seconds"] = result.elapsed_seconds
            result_record["peak_rss_bytes"] = result.peak_rss_bytes
    atomic_write_json(
        output_path,
        {
            "schema": SIDE_SCHEMA,
            "status": "ok",
            "side": request["side"],
            "source_sha256": source["sha256"],
            "config_sha256": request["config_sha256"],
            "request_sha256": canonical_sha256(request),
            "input_binding": orbit.binding(),
            "native_build_sha256": build["binding_sha256"],
            "result": result_record,
            "runtime": runtime_metadata(),
        },
    )


def _validate_raw_receipt(
    receipt: object,
    histogram_receipt: object,
    *,
    side: str,
    source_sha256: str,
    config_sha256: str,
    input_binding: dict[str, Any],
    build_sha256: str,
    plan_sha256: str,
    native_config_sha256_value: str,
    point_orbits: Any,
    native_input: NativeInput,
    channels: int,
    output_root: Path,
) -> ValidatedRawResult:
    _require(
        type(channels) is int and channels in (1, len(MODULI)),
        f"{side} raw channel count changed",
    )
    path = _validate_promotion(
        receipt,
        label=f"{side} raw moment",
        expected_suffix=".moments.json",
        expected_parent_name="raw_moment_receipts",
        with_content=True,
    )
    assert isinstance(receipt, dict)
    _require(path.parent.parent == output_root.resolve(), f"{side} raw output root changed")
    document = _load_json(path)
    _require(_valid_content(document, schema=RAW_SCHEMA), f"{side} raw content changed")
    _require_exact_keys(document, RAW_KEYS, f"{side} raw moment")
    _require(
        document.get("content_sha256") == receipt.get("content_sha256"),
        f"{side} raw promotion content changed",
    )
    _require(
        document.get("status") == "ok" and document.get("side") == side,
        f"{side} raw status changed",
    )
    _require(document.get("source_sha256") == source_sha256, f"{side} raw source changed")
    _require(document.get("config_sha256") == config_sha256, f"{side} raw config changed")
    _require(document.get("input_binding") == input_binding, f"{side} raw input changed")
    _require(
        document.get("native_build_sha256") == build_sha256, f"{side} raw native build changed"
    )
    plan = document.get("plan")
    _require(
        isinstance(plan, dict)
        and set(plan) == PLAN_KEYS
        and canonical_sha256(plan) == plan_sha256
        and plan.get("schema") == NATIVE_PLAN_SCHEMA
        and plan.get("endpoint_sha256") == native_input.endpoint_sha256
        and plan.get("orbit_sha256") == native_input.orbit_sha256
        and plan.get("config_sha256") == native_config_sha256_value,
        f"{side} raw plan changed",
    )
    arithmetic = document.get("arithmetic")
    _require_exact_keys(arithmetic, ARITHMETIC_KEYS, f"{side} arithmetic receipt")
    assert isinstance(arithmetic, dict)
    moments = arithmetic["moments"]
    representative_ids = arithmetic["representative_ids"]
    representative_rows = arithmetic["representative_moments"]
    expected_ids = [int(value) for value in point_orbits.representatives]
    expected_moduli = list(MODULI[:channels])
    row_width = channels * len(MOMENT_ORDERS)
    _require(
        arithmetic["line_vertices"] == EXPECTED_LINE_VERTICES
        and arithmetic["moduli"] == expected_moduli
        and arithmetic["moment_orders"] == list(MOMENT_ORDERS)
        and arithmetic["token_map_version"] == TOKEN_MAP_VERSION
        and arithmetic["native_config_sha256"] == native_config_sha256_value
        and arithmetic["evaluated_representatives"] == EXPECTED_POINT_ORBITS
        and arithmetic["representative_count"] == EXPECTED_POINT_ORBITS
        and arithmetic["nested_deviation_updates"] == plan.get("nested_deviation_updates")
        and type(arithmetic["evaluated_target_replacements"]) is int
        and 0
        <= arithmetic["evaluated_target_replacements"]
        <= int(plan.get("radius_four_target_evaluations", -1))
        and arithmetic["first_channel_histogram_bins"] == MODULUS
        and arithmetic["first_channel_histogram_total"] == EXPECTED_LINE_VERTICES**2
        and _is_sha256(arithmetic["first_channel_histogram_sha256"])
        and isinstance(moments, list)
        and len(moments) == row_width
        and representative_ids == expected_ids
        and isinstance(representative_rows, list)
        and len(representative_rows) == EXPECTED_POINT_ORBITS
        and all(isinstance(row, list) and len(row) == row_width for row in representative_rows),
        f"{side} arithmetic receipt is invalid",
    )
    for channel, modulus in enumerate(expected_moduli):
        bounds = slice(channel * len(MOMENT_ORDERS), (channel + 1) * len(MOMENT_ORDERS))
        _require(
            all(type(value) is int and 0 <= value < modulus for value in moments[bounds])
            and all(
                all(type(value) is int and 0 <= value < modulus for value in row[bounds])
                for row in representative_rows
            ),
            f"{side} arithmetic channel {channel} contains an unreduced residue",
        )
    evidence_sha256 = representative_moment_evidence_sha256(
        representative_ids,
        representative_rows,
    )
    _require(
        arithmetic["representative_evidence_sha256"] == evidence_sha256,
        f"{side} representative row evidence digest changed",
    )
    recomputed_moments = [
        sum(
            int(weight) * int(representative_rows[orbit][channel * len(MOMENT_ORDERS) + moment])
            for orbit, weight in enumerate(point_orbits.sizes)
        )
        % modulus
        for channel, modulus in enumerate(expected_moduli)
        for moment in range(len(MOMENT_ORDERS))
    ]
    _require(
        moments == recomputed_moments,
        f"{side} aggregate moments differ from exact representative rows",
    )
    histogram_path = _validate_promotion(
        histogram_receipt,
        label=f"{side} first-channel histogram",
        expected_suffix=HISTOGRAM_SUFFIX,
        expected_parent_name="dense_histograms",
        extra_keys=frozenset({"descriptor_sha256"}),
    )
    assert isinstance(histogram_receipt, dict)
    _require(
        histogram_path.parent.parent == output_root.resolve()
        and histogram_path.stat().st_size == HISTOGRAM_BYTES
        and histogram_receipt["bytes"] == HISTOGRAM_BYTES,
        f"{side} histogram physical binding changed",
    )
    histogram = np.fromfile(histogram_path, dtype="<u8")
    _require(histogram.shape == (MODULUS,), f"{side} histogram length changed")
    histogram_total = sum(int(value) for value in histogram)
    _require(
        histogram_total == EXPECTED_LINE_VERTICES**2,
        f"{side} histogram total differs from the carrier square",
    )
    histogram_sha256 = first_channel_histogram_sha256(
        histogram,
        line_vertices=EXPECTED_LINE_VERTICES,
        endpoint_sha256=native_input.endpoint_sha256,
        orbit_sha256=native_input.orbit_sha256,
        config_sha256=native_config_sha256_value,
    )
    _require(
        histogram_receipt["descriptor_sha256"]
        == arithmetic["first_channel_histogram_sha256"]
        == histogram_sha256,
        f"{side} histogram descriptor is not recomputable from physical bins",
    )
    _require(
        moments[: len(MOMENT_ORDERS)] == _moments_from_first_channel_histogram(histogram),
        f"{side} first-channel moments differ from the physical histogram",
    )
    histogram.flags.writeable = False
    expected_moment_sha256 = canonical_sha256(
        {
            "schema": "ilg-pair-second-public-moments-v4",
            "line_vertices": EXPECTED_LINE_VERTICES,
            "moduli": expected_moduli,
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": arithmetic["native_config_sha256"],
            "moments": moments,
            "evaluated_representatives": EXPECTED_POINT_ORBITS,
            "representative_evidence_sha256": evidence_sha256,
            "first_channel_histogram_sha256": histogram_sha256,
        }
    )
    _require(
        arithmetic["moment_sha256"] == expected_moment_sha256,
        f"{side} raw moment digest is not recomputable",
    )
    return ValidatedRawResult(document=document, first_channel_histogram=histogram)


def _comparison(left: ValidatedRawResult, right: ValidatedRawResult) -> dict[str, Any]:
    left_arithmetic = left.document["arithmetic"]
    right_arithmetic = right.document["arithmetic"]
    if left_arithmetic["line_vertices"] != right_arithmetic["line_vertices"]:
        return {
            "separated": True,
            "conclusion": "carrier-order-distinguished",
            "moduli": left_arithmetic["moduli"],
            "moment_orders": list(MOMENT_ORDERS),
            "histogram_mismatch_bins": None,
            "left_histogram_sha256": left_arithmetic["first_channel_histogram_sha256"],
            "right_histogram_sha256": right_arithmetic["first_channel_histogram_sha256"],
            "left_moments": left_arithmetic["moments"],
            "right_moments": right_arithmetic["moments"],
            "hashes_decide_equality": False,
            "equal_screens_claim_literal_equality": False,
        }
    descriptor_keys = (
        "moduli",
        "moment_orders",
        "token_map_version",
        "native_config_sha256",
        "evaluated_representatives",
    )
    _require(
        all(left_arithmetic[key] == right_arithmetic[key] for key in descriptor_keys),
        "left and right raw moment configurations are incomparable",
    )
    histogram_mismatch = left.first_channel_histogram != right.first_channel_histogram
    mismatch_bins = int(np.count_nonzero(histogram_mismatch))
    moment_mismatch = left_arithmetic["moments"] != right_arithmetic["moments"]
    separated = mismatch_bins != 0 or moment_mismatch
    return {
        "separated": separated,
        "conclusion": (
            "literal-second-round-fingerprint-histogram-distinguished"
            if mismatch_bins
            else (
                "literal-second-round-public-moments-distinguished"
                if moment_mismatch
                else "equal-public-screens-inconclusive"
            )
        ),
        "moduli": left_arithmetic["moduli"],
        "moment_orders": list(MOMENT_ORDERS),
        "histogram_mismatch_bins": mismatch_bins,
        "left_histogram_sha256": left_arithmetic["first_channel_histogram_sha256"],
        "right_histogram_sha256": right_arithmetic["first_channel_histogram_sha256"],
        "left_moments": left_arithmetic["moments"],
        "right_moments": right_arithmetic["moments"],
        "hashes_decide_equality": False,
        "equal_screens_claim_literal_equality": False,
    }


def _validate_execution(value: object, *, max_rss_bytes: int) -> None:
    _require_exact_keys(value, EXECUTION_KEYS, "isolated execution")
    assert isinstance(value, dict)
    elapsed = value["elapsed_seconds"]
    _require(
        value["monitor"] == "parent plus recursive live child RSS; strict less-than cap"
        and value["max_rss_bytes"] == max_rss_bytes
        and type(value["peak_child_tree_rss_bytes"]) is int
        and type(value["peak_parent_plus_child_rss_bytes"]) is int
        and 0 <= value["peak_child_tree_rss_bytes"] < max_rss_bytes
        and 0 <= value["peak_parent_plus_child_rss_bytes"] < max_rss_bytes
        and value["peak_child_tree_rss_bytes"] <= value["peak_parent_plus_child_rss_bytes"]
        and type(value["samples"]) is int
        and value["samples"] >= 0
        and type(value["timeout_seconds"]) is int
        and value["timeout_seconds"] >= 1
        and type(elapsed) in (int, float)
        and not isinstance(elapsed, bool)
        and math.isfinite(elapsed)
        and elapsed >= 0
        and value["setsid"] is True
        and type(value["pgid"]) is int
        and value["pgid"] >= 1
        and value["no_live_descendants"] is True,
        "side execution receipt changed",
    )


def _validate_side_document(
    document: object,
    receipt: object,
    *,
    side: str,
    request: dict[str, Any],
    source_sha256: str,
    config_sha256: str,
    input_binding: dict[str, Any],
    native_build_sha256: str,
    native_config_sha256_value: str,
    native_input: NativeInput,
    max_rss_bytes: int,
    output_root: Path,
) -> dict[str, Any]:
    _require(_valid_content(document, schema=SIDE_SCHEMA), f"{side} side content changed")
    _require_exact_keys(document, SIDE_KEYS, f"{side} side document")
    assert isinstance(document, dict)
    _require(
        document.get("status") == "ok" and document.get("side") == side,
        f"{side} side status changed",
    )
    _require(document.get("source_sha256") == source_sha256, f"{side} source changed")
    _require(document.get("config_sha256") == config_sha256, f"{side} config changed")
    _require(
        document.get("request_sha256") == canonical_sha256(request),
        f"{side} request binding changed",
    )
    _require(document.get("input_binding") == input_binding, f"{side} input changed")
    _require(
        document.get("native_build_sha256") == native_build_sha256, f"{side} build binding changed"
    )
    _validate_execution(document.get("execution"), max_rss_bytes=max_rss_bytes)
    _require(
        document["execution"]["timeout_seconds"]
        == request["config"]["settings"]["timeout_seconds"],
        f"{side} execution timeout changed",
    )
    _validate_runtime(document.get("runtime"), label=f"{side} side")
    _require(
        document["runtime"]["pid"] == document["execution"]["pgid"],
        f"{side} child identity changed",
    )
    result = document.get("result")
    expected_result_keys = (
        EVALUATE_RESULT_KEYS
        if request["config"]["settings"]["mode"] == "evaluate"
        else PREFLIGHT_RESULT_KEYS
    )
    _require_exact_keys(result, expected_result_keys, f"{side} side result")
    assert isinstance(result, dict)
    plan = result.get("plan")
    plan_sha256 = result.get("plan_sha256")
    _require(
        isinstance(plan, dict) and set(plan) == PLAN_KEYS and canonical_sha256(plan) == plan_sha256,
        f"{side} plan digest changed",
    )
    _require(
        plan.get("schema") == NATIVE_PLAN_SCHEMA
        and plan.get("root_vertices") == EXPECTED_ROOT_VERTICES
        and plan.get("line_vertices") == EXPECTED_LINE_VERTICES
        and plan.get("point_orbits") == EXPECTED_POINT_ORBITS
        and plan.get("ordered_pair_states") == EXPECTED_LINE_VERTICES**2
        and plan.get("representative_row_states") == EXPECTED_LINE_VERTICES * EXPECTED_POINT_ORBITS
        and plan.get("endpoint_sha256") == native_input.endpoint_sha256
        and plan.get("orbit_sha256") == native_input.orbit_sha256
        and plan.get("config_sha256") == native_config_sha256_value,
        f"{side} plan carrier/input/config binding changed",
    )
    settings = request["config"]["settings"]
    workers = settings["workers"]
    expected_shared_bytes, expected_per_worker_bytes, expected_peak_bytes = (
        _expected_pair_payload_bytes(
            channels=int(settings["channels"]),
            workers=int(workers),
        )
    )
    _require(
        plan["representative_deviation_entries"] == EXPECTED_REPRESENTATIVE_DEVIATIONS
        and plan["weighted_deviation_entries"] == EXPECTED_WEIGHTED_DEVIATIONS
        and plan["nested_deviation_updates"] == EXPECTED_NESTED_DEVIATION_UPDATES
        and plan["weighted_nested_deviation_updates"] == EXPECTED_WEIGHTED_NESTED_DEVIATION_UPDATES
        and plan["radius_four_target_evaluations"] == EXPECTED_RADIUS_FOUR_TARGETS
        and plan["weighted_radius_four_targets"] == EXPECTED_WEIGHTED_RADIUS_FOUR_TARGETS
        and plan["line_degree_classes"] == EXPECTED_LINE_DEGREE_CLASSES
        and plan["max_deviation_support"] == EXPECTED_MAX_DEVIATION_SUPPORT
        and plan["max_radius_four_ball"] == EXPECTED_MAX_RADIUS_FOUR_BALL
        and plan["input_payload_bytes"] == EXPECTED_INPUT_PAYLOAD_BYTES
        and plan["shared_working_payload_bytes"] == expected_shared_bytes
        and plan["per_worker_payload_bytes"] == expected_per_worker_bytes
        and plan["estimated_peak_payload_bytes"] == expected_peak_bytes
        and plan["estimated_peak_payload_bytes"] <= settings["native_memory_bytes"]
        and plan["representative_row_states"] <= settings["max_representative_row_states"]
        and plan["nested_deviation_updates"] <= settings["max_nested_deviation_updates"]
        and plan["radius_four_target_evaluations"] <= settings["max_radius_four_targets"],
        f"{side} plan exceeds its bound configuration",
    )
    if expected_result_keys == EVALUATE_RESULT_KEYS:
        elapsed = result["elapsed_seconds"]
        _require(
            type(elapsed) in (int, float)
            and not isinstance(elapsed, bool)
            and math.isfinite(elapsed)
            and elapsed >= 0
            and elapsed <= document["execution"]["elapsed_seconds"]
            and type(result["peak_rss_bytes"]) is int
            and 0 <= result["peak_rss_bytes"] < settings["native_max_rss_bytes"],
            f"{side} native resource receipt changed",
        )
    path = _validate_promotion(
        receipt,
        label=f"{side} side",
        expected_suffix=".final.json",
        expected_parent_name="side_receipts",
    )
    _require(path.parent.parent == output_root.resolve(), f"{side} side output root changed")
    if expected_result_keys == EVALUATE_RESULT_KEYS:
        raw_receipt = result["raw_moment_receipt"]
        histogram_receipt = result["histogram_receipt"]
        _require(
            isinstance(raw_receipt, dict)
            and Path(str(raw_receipt.get("path"))).parent.parent == path.parent.parent,
            f"{side} raw and side promotions do not share one output root",
        )
        _require(
            isinstance(histogram_receipt, dict)
            and Path(str(histogram_receipt.get("path"))).parent.parent == path.parent.parent,
            f"{side} histogram and side promotions do not share one output root",
        )
    _require(_load_json(path) == document, f"{side} promoted receipt content changed")
    return document


def _validate_preflight_document(
    path: Path,
    *,
    source: dict[str, Any],
    inputs: dict[str, Any],
    settings: dict[str, Any],
    burnside: Any,
) -> dict[str, Any]:
    _require(path.is_file(), "admitted preflight receipt is missing")
    document = _load_json(path)
    _validate_terminal_envelope(document, label="preflight terminal")
    _require(
        document.get("status") == "ok" and document.get("mode") == "preflight",
        "preflight is not terminally successful",
    )
    _require(document.get("source") == source, "preflight source changed")
    _require(document.get("inputs") == inputs, "preflight inputs changed")
    expected = dict(settings)
    expected["mode"] = "preflight"
    _require(document.get("settings") == expected, "preflight settings changed")
    expected_config = {
        "settings": expected,
        "inputs": inputs,
        "native_config_sha256": native_config_sha256(_limits(expected)),
    }
    _require(
        document.get("config_sha256") == canonical_sha256(expected_config),
        "preflight config changed",
    )
    _require(
        document.get("native_config") == native_config_record(_limits(expected)),
        "preflight native config changed",
    )
    _require(
        document.get("exactness") == _exactness_record(),
        "preflight exactness semantics changed",
    )
    native_build = document.get("native_build")
    _validate_build_binding(
        native_build,
        source=source,
        compiler=str(expected["compiler"]),
        job_max_rss_bytes=int(expected["job_max_rss_bytes"]),
        timeout_seconds=int(expected["timeout_seconds"]),
        expected_output_root=path.parent.parent,
    )
    sides = document.get("sides")
    side_receipts = document.get("side_receipts")
    _require(
        isinstance(sides, dict)
        and set(sides) == {"left", "right"}
        and isinstance(side_receipts, dict)
        and set(side_receipts) == {"left", "right"},
        "preflight side receipts are incomplete",
    )
    for side in ("left", "right"):
        request = _side_request(
            side=side,
            source_sha256=source["sha256"],
            config=expected_config,
            config_sha256=canonical_sha256(expected_config),
            burnside=burnside,
            native_build=native_build,
            admitted_plan_sha256=None,
        )
        root, point_orbits = _load_orbit_problem(burnside.side(side))
        native_input = NativeInput.from_problem(root, point_orbits)
        _validate_side_document(
            sides[side],
            side_receipts[side],
            side=side,
            request=request,
            source_sha256=source["sha256"],
            config_sha256=canonical_sha256(expected_config),
            input_binding=inputs["orbit_npzs"][side],
            native_build_sha256=native_build["binding_sha256"],
            native_config_sha256_value=expected_config["native_config_sha256"],
            native_input=native_input,
            max_rss_bytes=int(expected["job_max_rss_bytes"]),
            output_root=path.parent.parent,
        )
    _require(document.get("comparison") is None, "preflight contains a comparison")
    _require(
        document.get("admitted_preflight") is None, "preflight recursively binds another preflight"
    )
    return document


def _side_request(
    *,
    side: str,
    source_sha256: str,
    config: dict[str, Any],
    config_sha256: str,
    burnside: Any,
    native_build: dict[str, Any],
    admitted_plan_sha256: str | None,
) -> dict[str, Any]:
    return {
        "output_schema": SIDE_SCHEMA,
        "side": side,
        "source_sha256": source_sha256,
        "config": config,
        "config_sha256": config_sha256,
        "burnside_top": str(burnside.path),
        "left_npz": str(burnside.side("left").path),
        "right_npz": str(burnside.side("right").path),
        "native_build": native_build,
        "admitted_plan_sha256": admitted_plan_sha256,
    }


def _exactness_record() -> dict[str, str]:
    return {
        "histogram_mismatch": (
            "rigorous literal second-round 2-FWL fingerprint separation certificate"
        ),
        "moment_mismatch": "rigorous literal second-round 2-FWL separation certificate",
        "equality": "equal public histogram and moments are inconclusive",
        "hashes": "provenance and cache binding only; never mathematical equality",
        "side_schedule": "strictly sequential fresh setsid children",
        "dataset_access": "artifact-only; BREC object array is never loaded",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "evaluate"), default="preflight")
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--left-npz", type=Path)
    parser.add_argument("--right-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--channels", type=int, choices=(1, len(MODULI)), default=1)
    parser.add_argument("--native-memory-bytes", type=int, default=704 * 1024**2)
    parser.add_argument("--native-max-rss-bytes", type=int, default=DEFAULT_NATIVE_RSS_CAP_BYTES)
    parser.add_argument("--job-max-rss-bytes", type=int, default=DEFAULT_JOB_RSS_CAP_BYTES)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--max-representative-row-states", type=int, default=1_000_000_000)
    parser.add_argument("--max-nested-deviation-updates", type=int, default=10_000_000_000)
    parser.add_argument("--max-radius-four-targets", type=int, default=250_000_000)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    output_dir = args.output_dir.resolve() / f"channels_{args.channels}"
    output_path = output_dir / args.mode / "pair_000354.json"
    settings = _settings(args)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    burnside = _validate_inputs(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
    )
    inputs = _input_bindings(burnside)
    config = {
        "settings": settings,
        "inputs": inputs,
        "native_config_sha256": native_config_sha256(_limits(settings)),
    }
    config_sha256 = canonical_sha256(config)

    admitted: dict[str, Any] | None = None
    preflight_path: Path | None = None
    if args.mode == "evaluate":
        preflight_path = (
            args.preflight.resolve()
            if args.preflight is not None
            else output_dir / "preflight" / "pair_000354.json"
        )
        admitted = _validate_preflight_document(
            preflight_path,
            source=source,
            inputs=inputs,
            settings=settings,
            burnside=burnside,
        )

    if output_path.is_file() and not args.no_cache:
        cached = _load_json(output_path)
        _validate_terminal_envelope(cached, label="cached terminal")
        cache_valid = (
            cached.get("source") == source
            and cached.get("config_sha256") == config_sha256
            and cached.get("inputs") == inputs
            and cached.get("settings") == settings
            and cached.get("mode") == args.mode
            and cached.get("native_config") == native_config_record(_limits(settings))
            and cached.get("exactness") == _exactness_record()
            and cached.get("status") == "ok"
        )
        _require(cache_valid, "cached terminal source/config/input contract changed")
        if cache_valid:  # narrowed for static readers after the fail-closed gate
            # Cache hits are accepted only after the same physical input and
            # promoted build/raw-receipt validation used for new results.
            _validate_build_binding(
                cached.get("native_build"),
                source=source,
                compiler=args.compiler,
                job_max_rss_bytes=args.job_max_rss_bytes,
                timeout_seconds=args.timeout_seconds,
                expected_output_root=output_dir,
            )
            if admitted is None:
                _require(
                    cached.get("admitted_preflight") is None,
                    "preflight cache unexpectedly binds an admission receipt",
                )
            else:
                assert preflight_path is not None
                _require(
                    cached.get("admitted_preflight")
                    == {
                        "path": str(preflight_path),
                        "file_sha256": file_sha256(preflight_path),
                        "content_sha256": admitted["content_sha256"],
                    },
                    "cached admitted preflight binding changed",
                )
            sides = cached.get("sides")
            side_receipts = cached.get("side_receipts")
            _require(
                isinstance(sides, dict)
                and set(sides) == {"left", "right"}
                and isinstance(side_receipts, dict)
                and set(side_receipts) == {"left", "right"},
                "cached side receipts are incomplete",
            )
            raw_documents: dict[str, ValidatedRawResult] = {}
            for side in ("left", "right"):
                admitted_plan_sha256 = (
                    None if admitted is None else admitted["sides"][side]["result"]["plan_sha256"]
                )
                request = _side_request(
                    side=side,
                    source_sha256=source["sha256"],
                    config=config,
                    config_sha256=config_sha256,
                    burnside=burnside,
                    native_build=cached["native_build"],
                    admitted_plan_sha256=admitted_plan_sha256,
                )
                root, point_orbits = _load_orbit_problem(burnside.side(side))
                native_input = NativeInput.from_problem(root, point_orbits)
                side_doc = _validate_side_document(
                    sides[side],
                    side_receipts[side],
                    side=side,
                    request=request,
                    source_sha256=source["sha256"],
                    config_sha256=config_sha256,
                    input_binding=inputs["orbit_npzs"][side],
                    native_build_sha256=cached["native_build"]["binding_sha256"],
                    native_config_sha256_value=config["native_config_sha256"],
                    native_input=native_input,
                    max_rss_bytes=args.job_max_rss_bytes,
                    output_root=output_dir,
                )
                if args.mode == "evaluate":
                    raw_documents[side] = _validate_raw_receipt(
                        side_doc["result"]["raw_moment_receipt"],
                        side_doc["result"]["histogram_receipt"],
                        side=side,
                        source_sha256=source["sha256"],
                        config_sha256=config_sha256,
                        input_binding=inputs["orbit_npzs"][side],
                        build_sha256=cached["native_build"]["binding_sha256"],
                        plan_sha256=side_doc["result"]["plan_sha256"],
                        native_config_sha256_value=config["native_config_sha256"],
                        point_orbits=point_orbits,
                        native_input=native_input,
                        channels=int(settings["channels"]),
                        output_root=output_dir,
                    )
            if args.mode == "evaluate":
                _require(
                    cached.get("comparison")
                    == _comparison(raw_documents["left"], raw_documents["right"]),
                    "cached comparison changed",
                )
            else:
                _require(cached.get("comparison") is None, "preflight has a comparison")
            print(json.dumps(cached, indent=2, sort_keys=True))
            return

    native_build = _build_native(
        source=source,
        compiler=args.compiler,
        output_dir=output_dir,
        timeout_seconds=args.timeout_seconds,
        max_rss_bytes=args.job_max_rss_bytes,
    )
    _validate_build_binding(
        native_build,
        source=source,
        compiler=args.compiler,
        job_max_rss_bytes=args.job_max_rss_bytes,
        timeout_seconds=args.timeout_seconds,
        expected_output_root=output_dir,
    )

    side_documents: dict[str, Any] = {}
    side_receipts: dict[str, Any] = {}
    raw_documents: dict[str, ValidatedRawResult] = {}
    for side in ("left", "right"):
        if admitted is not None:
            plan_sha256 = admitted["sides"][side]["result"]["plan_sha256"]
        else:
            plan_sha256 = None
        request = _side_request(
            side=side,
            source_sha256=source["sha256"],
            config=config,
            config_sha256=config_sha256,
            burnside=burnside,
            native_build=native_build,
            admitted_plan_sha256=plan_sha256,
        )
        worker_dir = output_dir / ".side_workers" / uuid.uuid4().hex
        worker_dir.mkdir(parents=True, exist_ok=False)
        worker_path = worker_dir / f"{side}.json"
        document, execution = _run_isolated(
            "side",
            request,
            output_path=worker_path,
            timeout_seconds=args.timeout_seconds,
            max_rss_bytes=args.job_max_rss_bytes,
        )
        _require(_valid_content(document, schema=SIDE_SCHEMA), f"{side} side content changed")
        _require(
            document.get("request_sha256") == canonical_sha256(request),
            f"{side} side request changed",
        )
        if args.mode == "evaluate":
            raw_worker_receipt = document["result"]["raw_moment_receipt"]
            raw_path = Path(raw_worker_receipt["path"])
            promoted_raw = _promote_file(raw_path, output_dir / "raw_moment_receipts")
            promoted_raw["content_sha256"] = raw_worker_receipt["content_sha256"]
            document["result"]["raw_moment_receipt"] = promoted_raw
            histogram_worker_receipt = document["result"]["histogram_receipt"]
            histogram_path = Path(histogram_worker_receipt["path"])
            promoted_histogram = _promote_file(
                histogram_path,
                output_dir / "dense_histograms",
            )
            promoted_histogram["descriptor_sha256"] = histogram_worker_receipt["descriptor_sha256"]
            document["result"]["histogram_receipt"] = promoted_histogram
        document["execution"] = execution
        document.pop("content_sha256", None)
        finalized = worker_dir / f"{side}.final.json"
        atomic_write_json(finalized, document)
        side_document = _load_json(finalized)
        promoted_side = _promote_file(finalized, output_dir / "side_receipts")
        side_receipts[side] = promoted_side
        root, point_orbits = _load_orbit_problem(burnside.side(side))
        native_input = NativeInput.from_problem(root, point_orbits)
        if args.mode == "evaluate":
            raw_documents[side] = _validate_raw_receipt(
                side_document["result"]["raw_moment_receipt"],
                side_document["result"]["histogram_receipt"],
                side=side,
                source_sha256=source["sha256"],
                config_sha256=config_sha256,
                input_binding=inputs["orbit_npzs"][side],
                build_sha256=native_build["binding_sha256"],
                plan_sha256=side_document["result"]["plan_sha256"],
                native_config_sha256_value=config["native_config_sha256"],
                point_orbits=point_orbits,
                native_input=native_input,
                channels=int(settings["channels"]),
                output_root=output_dir,
            )
        _validate_side_document(
            side_document,
            promoted_side,
            side=side,
            request=request,
            source_sha256=source["sha256"],
            config_sha256=config_sha256,
            input_binding=inputs["orbit_npzs"][side],
            native_build_sha256=native_build["binding_sha256"],
            native_config_sha256_value=config["native_config_sha256"],
            native_input=native_input,
            max_rss_bytes=args.job_max_rss_bytes,
            output_root=output_dir,
        )
        side_documents[side] = side_document

    comparison = None
    if args.mode == "evaluate":
        comparison = _comparison(raw_documents["left"], raw_documents["right"])
    output = {
        "schema": SCHEMA,
        "status": "ok",
        "mode": args.mode,
        "source": source,
        "settings": settings,
        "inputs": inputs,
        "config_sha256": config_sha256,
        "native_config": native_config_record(_limits(settings)),
        "native_build": native_build,
        "admitted_preflight": None
        if admitted is None
        else {
            "path": str(preflight_path),
            "file_sha256": file_sha256(preflight_path),
            "content_sha256": admitted["content_sha256"],
        },
        "sides": side_documents,
        "side_receipts": side_receipts,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "runtime": runtime_metadata(),
    }
    atomic_write_json(output_path, output)
    terminal = _load_json(output_path)
    _validate_terminal_envelope(terminal, label="fresh terminal")
    print(json.dumps(terminal, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
