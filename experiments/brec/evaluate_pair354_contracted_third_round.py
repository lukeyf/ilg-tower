#!/usr/bin/env python3
"""Production runner for the pair-354 contracted third-round screen.

The runner consumes only the pinned endpoint/full-automorphism orbit
artifacts.  It compiles and self-tests a private native kernel, evaluates the
left and right sides strictly sequentially, and writes the native orbit-block
evidence directly to a little-endian ``uint32`` memory-mapped file.  A
separate Python reducer then reopens that physical file, validates every
residue in bounded chunks, and recomputes the contracted third-round matrix.

A mismatch in either the deterministic joint-histogram sketch or the
contracted matrix is a one-way positive certificate.  Equality of all public
screens is explicitly inconclusive.  File hashes bind provenance and caches;
they are never interpreted as graph-equality evidence.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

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
    JOINT_HISTOGRAM_SKETCH_LANES,
    MODULI,
    MOMENT_ORDERS,
    SOURCE,
    THIRD_SCREEN_TOKEN_DOMAIN,
    TOKEN_MAP_VERSION,
    CompiledNativeSecondMoment,
    NativeBuildReceipt,
    NativeInput,
    NativeSecondMomentLimits,
    NativeSecondMomentPlan,
    evaluate_native_contracted_third_blocks,
    native_config_record,
    native_config_sha256,
    native_self_test,
    preflight_native_second_moments,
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
from ilg_tower.line_pair_third_screen import (
    PAIR354_LINE_DEGREE_CLASSES,
    PAIR354_LINE_VERTICES,
    PAIR354_POINT_ORBITS,
    PAIR354_V2_FUSED_PAYLOAD_BYTES,
    ContractedThirdScreenLimits,
    ContractedThirdScreenPlan,
    pair354_contracted_third_screen_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-pair354-contracted-third-round-v1"
EVIDENCE_SCHEMA = "ilg-tower-contracted-third-orbit-block-evidence-v1"
REDUCTION_SCHEMA = "ilg-tower-contracted-third-independent-reduction-v1"
DEFAULT_OUTPUT_DIR = Path("results/brec_pair354_contracted_third_round")
EVIDENCE_SUFFIX = ".orbit_blocks.u32le"
EXPECTED_ROOT_VERTICES = 19_926
EXPECTED_REPRESENTATIVE_DEVIATIONS = 1_809_046
EXPECTED_NESTED_DEVIATION_UPDATES = 3_469_155_678
EXPECTED_RADIUS_FOUR_TARGETS = 69_240_429
EXPECTED_WEIGHTED_RADIUS_FOUR_TARGETS = 29_381_477_814
EXPECTED_WORKERS = 4
DEFAULT_NATIVE_MEMORY_BYTES = 704 * 1024**2
DEFAULT_NATIVE_MAX_RSS_BYTES = 896 * 1024**2
SOURCE_PATHS = tuple(
    dict.fromkeys(
        (
            *INPUT_VALIDATION_SOURCE_PATHS,
            "experiments/benchmarks/benchmark_line_pair_second_moment_native.py",
            "experiments/benchmarks/line_pair_second_moment_native.cpp",
            "experiments/benchmarks/line_pair_second_moment_native_api.hpp",
            "experiments/brec/evaluate_pair354_contracted_third_round.py",
            "src/ilg_tower/line_pair_second_round.py",
            "src/ilg_tower/line_pair_third_screen.py",
        )
    )
)


class Pair354ContractedThirdError(RuntimeError):
    """An input, arithmetic, resource, evidence, or cache contract failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354ContractedThirdError(message)


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        return len(bytes.fromhex(value)) == 32
    except ValueError:
        return False


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Pair354ContractedThirdError(f"cannot read JSON receipt {path}") from error
    _require(isinstance(value, dict), f"JSON receipt {path} is not an object")
    return value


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
        expected_l4_order=PAIR354_LINE_VERTICES,
        validate_npz_payloads=True,
    )
    validate_pinned_production_input(burnside)
    for side in ("left", "right"):
        _require(
            int(burnside.side(side).metadata["orbit_count"]) == PAIR354_POINT_ORBITS,
            f"{side} point-orbit count changed",
        )
    return burnside


def _input_bindings(burnside: Any) -> dict[str, Any]:
    return {
        "burnside_top": burnside.binding(),
        "orbit_npzs": {side: burnside.side(side).binding() for side in ("left", "right")},
    }


def _limits(settings: dict[str, Any]) -> NativeSecondMomentLimits:
    return NativeSecondMomentLimits(
        memory_bytes=int(settings["native_memory_bytes"]),
        max_representative_row_states=1_000_000_000,
        max_nested_deviation_updates=10_000_000_000,
        max_radius_four_targets=250_000_000,
        max_rss_bytes=int(settings["native_max_rss_bytes"]),
        workers=EXPECTED_WORKERS,
        channels=len(MODULI),
    )


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    _require(
        type(args.native_memory_bytes) is int and args.native_memory_bytes > 0,
        "native numeric memory cap must be positive",
    )
    _require(
        type(args.native_max_rss_bytes) is int
        and args.native_memory_bytes < args.native_max_rss_bytes < 1024**3,
        "native RSS cap must exceed the numeric cap and remain below 1 GiB",
    )
    _require(
        isinstance(args.compiler, str) and bool(args.compiler.strip()),
        "compiler must be nonempty",
    )
    settings = {
        "pair_index": 354,
        "mode": args.mode,
        "workers": EXPECTED_WORKERS,
        "channels": len(MODULI),
        "moduli": list(MODULI),
        "moment_orders": list(MOMENT_ORDERS),
        "token_map_version": TOKEN_MAP_VERSION,
        "third_token_domain": THIRD_SCREEN_TOKEN_DOMAIN,
        "joint_histogram_sketch_lanes": JOINT_HISTOGRAM_SKETCH_LANES,
        "native_memory_bytes": args.native_memory_bytes,
        "native_max_rss_bytes": args.native_max_rss_bytes,
        "compiler": args.compiler,
        "strictly_sequential_sides": True,
        "physical_mmap_orbit_blocks": args.mode == "evaluate",
        "independent_physical_reduction": args.mode == "evaluate",
    }
    _limits(settings)
    return settings


def _require_pair_plan(plan: Any) -> None:
    expected = {
        "root_vertices": EXPECTED_ROOT_VERTICES,
        "line_vertices": PAIR354_LINE_VERTICES,
        "point_orbits": PAIR354_POINT_ORBITS,
        "representative_deviation_entries": EXPECTED_REPRESENTATIVE_DEVIATIONS,
        "nested_deviation_updates": EXPECTED_NESTED_DEVIATION_UPDATES,
        "radius_four_target_evaluations": EXPECTED_RADIUS_FOUR_TARGETS,
        "weighted_radius_four_targets": EXPECTED_WEIGHTED_RADIUS_FOUR_TARGETS,
        "line_degree_classes": PAIR354_LINE_DEGREE_CLASSES,
    }
    for field, value in expected.items():
        _require(int(getattr(plan, field)) == value, f"pair-354 native plan {field} changed")
    _require(
        plan.estimated_peak_payload_bytes == PAIR354_V2_FUSED_PAYLOAD_BYTES,
        "pair-354 fused v2 numeric payload changed",
    )


def _third_plan(native_plan: Any, *, memory_cap_bytes: int) -> Any:
    _require_pair_plan(native_plan)
    plan = pair354_contracted_third_screen_plan(
        limits=ContractedThirdScreenLimits(
            memory_cap_bytes=memory_cap_bytes,
            workers=EXPECTED_WORKERS,
            base_v2_payload_bytes=native_plan.estimated_peak_payload_bytes,
        )
    )
    _require(plan.within_memory_cap, "contracted-third numeric plan exceeds its cap")
    _require(
        plan.orbit_block_evidence_bytes
        == PAIR354_POINT_ORBITS**2 * len(MODULI) * len(MOMENT_ORDERS) * 4,
        "contracted-third evidence byte inventory changed",
    )
    return plan


def _block_shape(point_orbits: int = PAIR354_POINT_ORBITS) -> tuple[int, int, int, int]:
    return point_orbits, point_orbits, len(MODULI), len(MOMENT_ORDERS)


def _logical_evidence_sha256(
    path: Path,
    *,
    line_vertices: int,
    point_orbits: int,
    endpoint_sha256: str,
    orbit_sha256: str,
) -> str:
    for name, value in (
        ("endpoint_sha256", endpoint_sha256),
        ("orbit_sha256", orbit_sha256),
    ):
        _require(_is_sha256(value), f"{name} is invalid")
    expected_bytes = math.prod(_block_shape(point_orbits)) * np.dtype("<u4").itemsize
    _require(path.is_file() and path.stat().st_size == expected_bytes, "evidence size changed")
    descriptor = np.asarray(
        [
            1,
            line_vertices,
            point_orbits,
            len(MODULI),
            len(MOMENT_ORDERS),
            THIRD_SCREEN_TOKEN_DOMAIN,
            *MODULI,
            *MOMENT_ORDERS,
        ],
        dtype="<u8",
    )
    digest = hashlib.sha256(b"ilg-pair2/contracted-third-orbit-blocks/v1\0")
    digest.update(descriptor.tobytes())
    digest.update(bytes.fromhex(endpoint_sha256))
    digest.update(bytes.fromhex(orbit_sha256))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _independent_physical_reduction(
    path: Path,
    *,
    orbit_weights: object,
    line_vertices: int,
    point_orbits: int,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Reopen and reduce physical evidence without calling the native kernel."""

    shape = _block_shape(point_orbits)
    expected_bytes = math.prod(shape) * np.dtype("<u4").itemsize
    _require(path.is_file(), "physical orbit-block evidence is missing")
    _require(path.stat().st_size == expected_bytes, "physical orbit-block size changed")
    weights = np.asarray(orbit_weights)
    _require(
        weights.shape == (point_orbits,) and np.issubdtype(weights.dtype, np.integer),
        "one integer weight is required per point orbit",
    )
    if np.issubdtype(weights.dtype, np.signedinteger):
        _require(not np.any(weights < 1), "point-orbit weights must be positive")
    weights_u64 = np.asarray(weights, dtype=np.uint64)
    _require(not np.any(weights_u64 == 0), "point-orbit weights must be positive")
    physical_order = sum(int(value) for value in weights_u64)
    _require(physical_order == line_vertices, "point-orbit weights do not sum to carrier")

    blocks = np.memmap(path, mode="r", dtype="<u4", shape=shape, order="C")
    channel_results: list[tuple[tuple[int, ...], ...]] = []
    try:
        rows_per_chunk = min(64, max(1, point_orbits))
        for channel, modulus in enumerate(MODULI):
            _require(
                point_orbits * (modulus - 1) ** 2 <= np.iinfo(np.uint64).max,
                "contracted matrix multiplication can overflow uint64",
            )
            _require(
                physical_order * (modulus - 1) <= np.iinfo(np.uint64).max,
                "weighted incoming sum can overflow uint64",
            )
            outgoing = np.zeros((point_orbits, len(MOMENT_ORDERS)), dtype=np.uint64)
            incoming = np.zeros_like(outgoing)
            for begin in range(0, point_orbits, rows_per_chunk):
                end = min(point_orbits, begin + rows_per_chunk)
                raw = blocks[begin:end, :, channel, :]
                _require(
                    not np.any(raw >= modulus),
                    f"channel {channel} evidence contains an unreduced residue",
                )
                chunk = np.asarray(raw, dtype=np.uint64)
                outgoing[begin:end] = np.sum(chunk, axis=1, dtype=np.uint64) % modulus
                weighted = chunk * weights_u64[begin:end, None, None]
                incoming += np.sum(weighted, axis=0, dtype=np.uint64)
                incoming %= modulus
            matrix = (outgoing.T @ incoming) % modulus
            channel_results.append(tuple(tuple(int(value) for value in row) for row in matrix))
    finally:
        del blocks
    return tuple(channel_results)


def _promote_evidence(
    source: Path,
    *,
    evidence_dir: Path,
    logical_sha256: str,
    point_orbits: int = PAIR354_POINT_ORBITS,
) -> dict[str, Any]:
    _require(source.is_file(), "temporary evidence is missing")
    _require(_is_sha256(logical_sha256), "logical evidence digest is invalid")
    digest = file_sha256(source)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    destination = evidence_dir / f"{digest}{EVIDENCE_SUFFIX}"
    if destination.exists():
        _require(
            destination.is_file() and file_sha256(destination) == digest,
            "content-addressed evidence collision",
        )
        source.unlink()
    else:
        os.replace(source, destination)
        _require(file_sha256(destination) == digest, "promoted evidence changed")
    return {
        "schema": EVIDENCE_SCHEMA,
        "path": str(destination.resolve()),
        "suffix": EVIDENCE_SUFFIX,
        "dtype": "<u4",
        "shape": list(_block_shape(point_orbits)),
        "bytes": destination.stat().st_size,
        "file_sha256": digest,
        "logical_sha256": logical_sha256,
    }


def _validate_evidence_receipt(
    receipt: object,
    *,
    evidence_dir: Path,
    orbit_weights: object,
    line_vertices: int,
    point_orbits: int,
    endpoint_sha256: str,
    orbit_sha256: str,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    expected_keys = {
        "schema",
        "path",
        "suffix",
        "dtype",
        "shape",
        "bytes",
        "file_sha256",
        "logical_sha256",
    }
    _require(
        isinstance(receipt, dict) and set(receipt) == expected_keys, "evidence receipt keys changed"
    )
    assert isinstance(receipt, dict)
    _require(receipt["schema"] == EVIDENCE_SCHEMA, "evidence schema changed")
    _require(receipt["suffix"] == EVIDENCE_SUFFIX, "evidence suffix changed")
    _require(receipt["dtype"] == "<u4", "evidence dtype changed")
    _require(receipt["shape"] == list(_block_shape(point_orbits)), "evidence shape changed")
    digest = receipt["file_sha256"]
    _require(_is_sha256(digest), "evidence file digest is invalid")
    path = Path(str(receipt["path"]))
    _require(path.is_absolute() and path == path.resolve(), "evidence path is not canonical")
    _require(path.parent == evidence_dir.resolve(), "evidence escaped its output directory")
    _require(path.name == f"{digest}{EVIDENCE_SUFFIX}", "evidence is not content addressed")
    expected_bytes = math.prod(_block_shape(point_orbits)) * np.dtype("<u4").itemsize
    _require(receipt["bytes"] == expected_bytes, "evidence receipt byte count changed")
    _require(path.is_file() and path.stat().st_size == expected_bytes, "evidence file size changed")
    _require(file_sha256(path) == digest, "evidence file digest changed")
    logical = _logical_evidence_sha256(
        path,
        line_vertices=line_vertices,
        point_orbits=point_orbits,
        endpoint_sha256=endpoint_sha256,
        orbit_sha256=orbit_sha256,
    )
    _require(receipt["logical_sha256"] == logical, "logical evidence digest changed")
    return _independent_physical_reduction(
        path,
        orbit_weights=orbit_weights,
        line_vertices=line_vertices,
        point_orbits=point_orbits,
    )


def _plan_record(plan: Any, *, schema: str) -> dict[str, Any]:
    payload = asdict(plan)
    return {"schema": schema, "values": payload, "sha256": canonical_sha256(payload)}


def _second_round_record(result: Any) -> dict[str, Any]:
    return {
        "moments": list(result.moments),
        "moment_sha256": result.digest,
        "representative_evidence_sha256": result.representative_evidence_sha256,
        "first_channel_histogram_sha256": result.first_channel_histogram_sha256,
        "first_channel_histogram_total": int(result.first_channel_histogram.sum()),
        "nested_deviation_updates": result.nested_deviation_updates,
        "evaluated_representatives": result.evaluated_representatives,
        "evaluated_target_replacements": result.evaluated_target_replacements,
        "first_color_palette": result.first_color_palette,
        "native_elapsed_seconds": result.elapsed_seconds,
        "native_peak_rss_bytes": result.peak_rss_bytes,
    }


def _evaluate_side(
    side: str,
    orbit_artifact: Any,
    *,
    compiled: Any,
    limits: NativeSecondMomentLimits,
    mode: str,
    output_root: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    root, point_orbits = _load_orbit_problem(orbit_artifact)
    native_plan = preflight_native_second_moments(
        root,
        point_orbits,
        compiled=compiled,
        limits=limits,
    )
    _require_pair_plan(native_plan)
    third_plan = _third_plan(native_plan, memory_cap_bytes=limits.memory_bytes)
    record: dict[str, Any] = {
        "side": side,
        "input_binding": orbit_artifact.binding(),
        "native_plan": _plan_record(native_plan, schema="native-second-moment-plan-v2"),
        "third_plan": _plan_record(third_plan, schema="contracted-third-screen-plan-v1"),
        "evidence": None,
        "second_round": None,
        "contracted": None,
        "joint_histogram_sketch": None,
        "elapsed_seconds": None,
    }
    if mode == "preflight":
        record["elapsed_seconds"] = time.perf_counter() - started
        return record

    work_dir = output_root / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    temporary_path: Path | None = None
    mmap: np.memmap | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f"pair354-{side}-",
            suffix=EVIDENCE_SUFFIX,
            dir=work_dir,
        )
        temporary_path = Path(temporary_name)
        os.ftruncate(descriptor, third_plan.orbit_block_evidence_bytes)
        os.close(descriptor)
        descriptor = None
        mmap = np.memmap(
            temporary_path,
            mode="r+",
            dtype="<u4",
            shape=_block_shape(),
            order="C",
        )
        result = evaluate_native_contracted_third_blocks(
            root,
            point_orbits,
            compiled=compiled,
            limits=limits,
            output=mmap,
        )
        _require(
            result.second_round.plan.digest == native_plan.digest, "native evaluation plan changed"
        )
        mmap.flush()
        with temporary_path.open("rb") as handle:
            os.fsync(handle.fileno())
        logical_sha256 = _logical_evidence_sha256(
            temporary_path,
            line_vertices=root.edge_count,
            point_orbits=point_orbits.orbit_count,
            endpoint_sha256=native_plan.endpoint_sha256,
            orbit_sha256=native_plan.orbit_sha256,
        )
        _require(
            logical_sha256 == result.evidence_sha256,
            "streamed evidence digest differs from native view",
        )
        second_round = _second_round_record(result.second_round)
        sketch = list(result.joint_histogram_sketch)
        # Release the writable mapping before content-addressed promotion and
        # force the independent reducer to reopen the physical file.
        del result
        del mmap
        mmap = None
        gc.collect()
        evidence = _promote_evidence(
            temporary_path,
            evidence_dir=output_root / "evidence",
            logical_sha256=logical_sha256,
        )
        temporary_path = None
        contracted = _validate_evidence_receipt(
            evidence,
            evidence_dir=output_root / "evidence",
            orbit_weights=point_orbits.sizes,
            line_vertices=root.edge_count,
            point_orbits=point_orbits.orbit_count,
            endpoint_sha256=native_plan.endpoint_sha256,
            orbit_sha256=native_plan.orbit_sha256,
        )
        record.update(
            {
                "evidence": evidence,
                "second_round": second_round,
                "contracted": {
                    "schema": REDUCTION_SCHEMA,
                    "moduli": list(MODULI),
                    "moment_orders": list(MOMENT_ORDERS),
                    "values": [[list(row) for row in matrix] for matrix in contracted],
                    "sha256": canonical_sha256(contracted),
                },
                "joint_histogram_sketch": sketch,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        return record
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if mmap is not None:
            mmap.flush()
            del mmap
        if temporary_path is not None:
            with suppress(FileNotFoundError):
                temporary_path.unlink()


_T = TypeVar("_T")


def _strictly_sequential_sides(
    worker: Callable[[str], _T],
) -> dict[str, _T]:
    """Run exactly one completed side at a time, in stable order."""

    results: dict[str, _T] = {}
    for side in ("left", "right"):
        results[side] = worker(side)
    return results


def _comparison(sides: dict[str, dict[str, Any]], *, mode: str) -> dict[str, Any]:
    _require(set(sides) == {"left", "right"}, "side results are incomplete")
    if mode == "preflight":
        return {
            "separated": None,
            "conclusion": "preflight-only-no-mathematical-comparison",
            "equality_is_inconclusive": True,
        }
    left = sides["left"]
    right = sides["right"]
    sketch_mismatch = left["joint_histogram_sketch"] != right["joint_histogram_sketch"]
    contraction_mismatch = left["contracted"]["values"] != right["contracted"]["values"]
    separated = bool(sketch_mismatch or contraction_mismatch)
    return {
        "separated": separated,
        "conclusion": (
            "joint-second-fingerprint-histogram-sketch-distinguished"
            if sketch_mismatch
            else (
                "contracted-third-round-distinguished"
                if contraction_mismatch
                else "equal-public-third-screens-inconclusive"
            )
        ),
        "joint_histogram_sketch_mismatch": sketch_mismatch,
        "contracted_matrix_mismatch": contraction_mismatch,
        "left_joint_histogram_sketch": left["joint_histogram_sketch"],
        "right_joint_histogram_sketch": right["joint_histogram_sketch"],
        "left_contracted_sha256": left["contracted"]["sha256"],
        "right_contracted_sha256": right["contracted"]["sha256"],
        "equality_is_inconclusive": True,
    }


def _exactness_record() -> dict[str, str]:
    return {
        "joint_sketch_mismatch": (
            "one-way exact certificate that the complete public second-fingerprint "
            "histograms differ; equal histograms necessarily have equal sketches"
        ),
        "contracted_mismatch": (
            "one-way exact certificate that the deterministic projection of the literal "
            "third-round replacement-color histograms differs"
        ),
        "equality": "equal joint sketches and contracted matrices are inconclusive",
        "hashes": "provenance and cache binding only; never mathematical equality",
        "reduction": (
            "physical little-endian orbit blocks are reopened by an independent Python reducer"
        ),
        "schedule": (
            "left and right execute strictly sequentially in one private native-build lifetime"
        ),
        "dataset": "artifact-only pinned endpoint/full-automorphism orbit payloads",
    }


def _validate_build_record(value: object, *, source: dict[str, Any]) -> None:
    _require(
        isinstance(value, dict) and set(value) == {"receipt", "self_test", "self_test_sha256"},
        "native build record keys changed",
    )
    assert isinstance(value, dict)
    receipt = NativeBuildReceipt(**value["receipt"])
    cpp_key = str(SOURCE.relative_to(REPO_ROOT))
    header_key = str(HEADER.relative_to(REPO_ROOT))
    _require(receipt.source_sha256 == source["files"][cpp_key], "cached native source changed")
    _require(receipt.header_sha256 == source["files"][header_key], "cached native header changed")
    _require(
        isinstance(value["self_test"], dict)
        and value["self_test"].get("passed") is True
        and value["self_test_sha256"] == canonical_sha256(value["self_test"]),
        "cached native self-test changed",
    )
    compiler_path = Path(receipt.compiler_path)
    _require(
        compiler_path.is_file() and file_sha256(compiler_path) == receipt.compiler_sha256,
        "cached compiler identity changed",
    )


def _validate_plan_records(
    record: dict[str, Any],
    *,
    root: Any,
    point_orbits: Any,
    limits: NativeSecondMomentLimits,
    side: str,
) -> NativeSecondMomentPlan:
    native_record = record.get("native_plan")
    _require(
        isinstance(native_record, dict)
        and set(native_record) == {"schema", "values", "sha256"}
        and native_record["schema"] == "native-second-moment-plan-v2"
        and isinstance(native_record["values"], dict)
        and set(native_record["values"]) == set(NativeSecondMomentPlan.__dataclass_fields__)
        and native_record["sha256"] == canonical_sha256(native_record["values"]),
        f"cached {side} native plan changed",
    )
    native_plan = NativeSecondMomentPlan(**native_record["values"])
    _require_pair_plan(native_plan)
    native_input = NativeInput.from_problem(root, point_orbits)
    native_input.validate_bindings()
    _require(
        native_plan.endpoint_sha256 == native_input.endpoint_sha256
        and native_plan.orbit_sha256 == native_input.orbit_sha256,
        f"cached {side} native plan input binding changed",
    )
    _require(
        native_plan.config_sha256 == native_config_sha256(limits),
        f"cached {side} native plan config changed",
    )

    third_record = record.get("third_plan")
    _require(
        isinstance(third_record, dict)
        and set(third_record) == {"schema", "values", "sha256"}
        and third_record["schema"] == "contracted-third-screen-plan-v1"
        and isinstance(third_record["values"], dict)
        and set(third_record["values"]) == set(ContractedThirdScreenPlan.__dataclass_fields__)
        and third_record["sha256"] == canonical_sha256(third_record["values"]),
        f"cached {side} third plan changed",
    )
    third_plan = ContractedThirdScreenPlan(**third_record["values"])
    expected_third = _third_plan(native_plan, memory_cap_bytes=limits.memory_bytes)
    _require(third_plan == expected_third, f"cached {side} third plan arithmetic changed")
    return native_plan


def _validate_second_round_record(
    value: object,
    *,
    plan: NativeSecondMomentPlan,
    limits: NativeSecondMomentLimits,
    side: str,
) -> None:
    expected_keys = {
        "moments",
        "moment_sha256",
        "representative_evidence_sha256",
        "first_channel_histogram_sha256",
        "first_channel_histogram_total",
        "nested_deviation_updates",
        "evaluated_representatives",
        "evaluated_target_replacements",
        "first_color_palette",
        "native_elapsed_seconds",
        "native_peak_rss_bytes",
    }
    _require(
        isinstance(value, dict) and set(value) == expected_keys,
        f"cached {side} second-round record changed",
    )
    assert isinstance(value, dict)
    moments = value["moments"]
    _require(
        isinstance(moments, list) and len(moments) == len(MODULI) * len(MOMENT_ORDERS),
        f"cached {side} moment vector changed",
    )
    for channel, modulus in enumerate(MODULI):
        row = moments[channel * len(MOMENT_ORDERS) : (channel + 1) * len(MOMENT_ORDERS)]
        _require(
            all(type(item) is int and 0 <= item < modulus for item in row),
            f"cached {side} moment residue changed",
        )
    _require(
        _is_sha256(value["representative_evidence_sha256"])
        and _is_sha256(value["first_channel_histogram_sha256"]),
        f"cached {side} second-round digest changed",
    )
    _require(
        value["evaluated_representatives"] == plan.point_orbits
        and value["nested_deviation_updates"] == plan.nested_deviation_updates
        and type(value["evaluated_target_replacements"]) is int
        and 0 <= value["evaluated_target_replacements"] <= plan.radius_four_target_evaluations,
        f"cached {side} second-round completion changed",
    )
    _require(
        value["first_channel_histogram_total"] == plan.ordered_pair_states,
        f"cached {side} histogram total changed",
    )
    _require(
        type(value["first_color_palette"]) is int and value["first_color_palette"] >= 1,
        f"cached {side} palette receipt changed",
    )
    _require(
        type(value["native_elapsed_seconds"]) in (int, float)
        and not isinstance(value["native_elapsed_seconds"], bool)
        and math.isfinite(value["native_elapsed_seconds"])
        and value["native_elapsed_seconds"] >= 0,
        f"cached {side} native elapsed time changed",
    )
    _require(
        type(value["native_peak_rss_bytes"]) is int
        and 0 <= value["native_peak_rss_bytes"] < limits.max_rss_bytes,
        f"cached {side} native RSS receipt changed",
    )
    expected_moment_sha256 = canonical_sha256(
        {
            "schema": "ilg-pair-second-public-moments-v4",
            "line_vertices": plan.line_vertices,
            "moduli": list(MODULI),
            "moment_orders": list(MOMENT_ORDERS),
            "token_map_version": TOKEN_MAP_VERSION,
            "config_sha256": plan.config_sha256,
            "moments": moments,
            "evaluated_representatives": value["evaluated_representatives"],
            "representative_evidence_sha256": value["representative_evidence_sha256"],
            "first_channel_histogram_sha256": value["first_channel_histogram_sha256"],
        }
    )
    _require(
        value["moment_sha256"] == expected_moment_sha256,
        f"cached {side} moment digest is not recomputable",
    )


def _validate_cached_terminal(
    path: Path,
    *,
    source: dict[str, Any],
    settings: dict[str, Any],
    inputs: dict[str, Any],
    burnside: Any,
    output_root: Path,
) -> dict[str, Any]:
    document = _load_json(path)
    expected_keys = {
        "schema",
        "status",
        "mode",
        "source",
        "settings",
        "inputs",
        "config_sha256",
        "native_config",
        "native_build",
        "sides",
        "comparison",
        "exactness",
        "runtime",
        "content_sha256",
    }
    _require(set(document) == expected_keys, "cached terminal keys changed")
    _require(
        document["schema"] == SCHEMA and document["status"] == "ok",
        "cached terminal status changed",
    )
    _require(
        document["content_sha256"] == content_sha256(document), "cached terminal content changed"
    )
    _require(document["source"] == source, "cached terminal source changed")
    _require(
        document["settings"] == settings and document["mode"] == settings["mode"],
        "cached settings changed",
    )
    _require(document["inputs"] == inputs, "cached input binding changed")
    config = {
        "settings": settings,
        "inputs": inputs,
        "native_config": native_config_record(_limits(settings)),
    }
    _require(document["config_sha256"] == canonical_sha256(config), "cached config digest changed")
    _require(document["native_config"] == config["native_config"], "cached native config changed")
    _require(document["exactness"] == _exactness_record(), "cached exactness semantics changed")
    _validate_build_record(document["native_build"], source=source)
    sides = document["sides"]
    _require(isinstance(sides, dict) and set(sides) == {"left", "right"}, "cached sides changed")
    side_keys = {
        "side",
        "input_binding",
        "native_plan",
        "third_plan",
        "evidence",
        "second_round",
        "contracted",
        "joint_histogram_sketch",
        "elapsed_seconds",
    }
    limits = _limits(settings)
    for side in ("left", "right"):
        record = sides[side]
        _require(
            isinstance(record, dict) and set(record) == side_keys and record.get("side") == side,
            f"cached {side} side changed",
        )
        _require(
            record.get("input_binding") == burnside.side(side).binding(),
            f"cached {side} input changed",
        )
        _require(
            type(record["elapsed_seconds"]) in (int, float)
            and not isinstance(record["elapsed_seconds"], bool)
            and math.isfinite(record["elapsed_seconds"])
            and record["elapsed_seconds"] >= 0,
            f"cached {side} elapsed time changed",
        )
        root, point_orbits = _load_orbit_problem(burnside.side(side))
        native_plan = _validate_plan_records(
            record,
            root=root,
            point_orbits=point_orbits,
            limits=limits,
            side=side,
        )
        if settings["mode"] == "preflight":
            _require(
                record.get("evidence") is None
                and record.get("second_round") is None
                and record.get("contracted") is None
                and record.get("joint_histogram_sketch") is None,
                f"cached {side} preflight contains evaluation evidence",
            )
            del root, point_orbits
            gc.collect()
            continue
        _validate_second_round_record(
            record.get("second_round"),
            plan=native_plan,
            limits=limits,
            side=side,
        )
        reduced = _validate_evidence_receipt(
            record.get("evidence"),
            evidence_dir=output_root / "evidence",
            orbit_weights=point_orbits.sizes,
            line_vertices=root.edge_count,
            point_orbits=point_orbits.orbit_count,
            endpoint_sha256=native_plan.endpoint_sha256,
            orbit_sha256=native_plan.orbit_sha256,
        )
        contracted = record.get("contracted")
        expected_values = [[list(row) for row in matrix] for matrix in reduced]
        _require(
            isinstance(contracted, dict)
            and set(contracted) == {"schema", "moduli", "moment_orders", "values", "sha256"}
            and contracted.get("schema") == REDUCTION_SCHEMA
            and contracted.get("moduli") == list(MODULI)
            and contracted.get("moment_orders") == list(MOMENT_ORDERS)
            and contracted.get("values") == expected_values
            and contracted.get("sha256") == canonical_sha256(expected_values),
            f"cached {side} independent contraction changed",
        )
        sketch = record.get("joint_histogram_sketch")
        _require(
            isinstance(sketch, list)
            and len(sketch) == JOINT_HISTOGRAM_SKETCH_LANES
            and all(type(value) is int and 0 <= value < 2**64 for value in sketch),
            f"cached {side} joint sketch changed",
        )
        del root, point_orbits
        gc.collect()
    _require(
        document["comparison"] == _comparison(sides, mode=settings["mode"]),
        "cached comparison changed",
    )
    return document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "evaluate"), default="preflight")
    parser.add_argument("--burnside-top", type=Path, default=DEFAULT_BURNSIDE_TOP)
    parser.add_argument("--left-npz", type=Path)
    parser.add_argument("--right-npz", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--native-memory-bytes", type=int, default=DEFAULT_NATIVE_MEMORY_BYTES)
    parser.add_argument("--native-max-rss-bytes", type=int, default=DEFAULT_NATIVE_MAX_RSS_BYTES)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    settings = _settings(args)
    output_root = args.output_dir.resolve()
    output_path = output_root / args.mode / "pair_000354.json"
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    burnside = _validate_inputs(
        args.burnside_top,
        left_npz=args.left_npz,
        right_npz=args.right_npz,
    )
    inputs = _input_bindings(burnside)
    limits = _limits(settings)
    config = {
        "settings": settings,
        "inputs": inputs,
        "native_config": native_config_record(limits),
    }
    config_sha256 = canonical_sha256(config)
    if output_path.is_file() and not args.no_cache:
        cached = _validate_cached_terminal(
            output_path,
            source=source,
            settings=settings,
            inputs=inputs,
            burnside=burnside,
            output_root=output_root,
        )
        print(
            json.dumps(
                {
                    "cache": "validated",
                    "path": str(output_path),
                    "comparison": cached["comparison"],
                },
                sort_keys=True,
            )
        )
        return

    with CompiledNativeSecondMoment(args.compiler) as compiled:
        self_test = native_self_test(compiled)
        _require(self_test.get("passed") is True, "private native self-test failed")
        build = {
            "receipt": compiled.build_receipt.to_dict(),
            "self_test": self_test,
            "self_test_sha256": canonical_sha256(self_test),
        }
        sides = _strictly_sequential_sides(
            lambda side: _evaluate_side(
                side,
                burnside.side(side),
                compiled=compiled,
                limits=limits,
                mode=args.mode,
                output_root=output_root,
            )
        )
    comparison = _comparison(sides, mode=args.mode)
    document = {
        "schema": SCHEMA,
        "status": "ok",
        "mode": args.mode,
        "source": source,
        "settings": settings,
        "inputs": inputs,
        "config_sha256": config_sha256,
        "native_config": config["native_config"],
        "native_build": build,
        "sides": sides,
        "comparison": comparison,
        "exactness": _exactness_record(),
        "runtime": runtime_metadata(),
    }
    atomic_write_json(output_path, document)
    _validate_cached_terminal(
        output_path,
        source=source,
        settings=settings,
        inputs=inputs,
        burnside=burnside,
        output_root=output_root,
    )
    print(
        json.dumps(
            {"cache": "new", "path": str(output_path), "comparison": comparison}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
