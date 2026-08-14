"""Exact aligned-stability verifier for a saturated streamed orbital partition.

This runner is deliberately narrower than :mod:`audit_streamed_orbital_depth`.
It first replays that runner's deterministic positive coarsening until the
partition is both stable and saturated at the full-automorphism orbital count.
It then aligns the unique left/right orbital carrying each shared color and
compares their complete replacement multisets exactly.

No ``ordered_pair_orbitals x carrier`` table is allocated.  Exact rows are
rebuilt in small batches, encoded as uint64 color pairs, and stably sorted.
Hashes are retained only as provenance: every decision is made by literal
array equality.  A successful all-row comparison certifies exact 2-FWL
nonseparation; a differing row is an exact positive certificate.

The CLI defaults to preflight.  Execution additionally requires an explicit
cell-count acknowledgement so this expensive audit cannot be launched by
accident.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
from experiments.brec.audit_orbital_depth import (
    OrbitalPlan,
    _predecessor,
    _root_digest,
    preflight_orbital_model,
)
from experiments.brec.audit_streamed_orbital_depth import (
    FINGERPRINT_MOMENTS,
    FINGERPRINT_PARAMETERS,
    StreamModel,
    _fingerprints,
    _histogram_record,
    _joint_fingerprint_classes,
    _relation_rows,
    _stream_preflight,
    _weighted_histogram,
    build_stream_model,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
    verify_brec_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-exact-aligned-stability-v1"
COLOR_CHECKPOINT_SCHEMA = "ilg-tower-brec-aligned-colors-checkpoint-v1"
PROGRESS_SCHEMA = "ilg-tower-brec-aligned-stability-progress-v1"
MISMATCH_SCHEMA = "ilg-tower-brec-aligned-stability-mismatch-v1"
SOURCE_PATHS = (
    "src/ilg_tower/graphs.py",
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_orbital_depth.py",
    "experiments/brec/audit_streamed_orbital_depth.py",
    "experiments/brec/audit_exact_aligned_stability.py",
)

# The requested ceiling is decimal 0.9 GB, not a soft NumPy estimate.
ABSOLUTE_RSS_CAP_BYTES = 900_000_000
DEFAULT_RSS_CAP_BYTES = 850 * 1024 * 1024
PREFLIGHT_HEADROOM_BYTES = 192 * 1024 * 1024
DEFAULT_OUTPUT_DIR = Path("results/brec_exact_aligned_stability")
DEFAULT_INDEX = 354
DEFAULT_DEPTH = 3
DEFAULT_BATCH_SIZE = 8
DEFAULT_EXACT_BATCH_SIZE = 4
DEFAULT_SIDE_WORKERS = 2
DEFAULT_EXACT_BATCHES_IN_FLIGHT = 2
DEFAULT_CHECKPOINT_INTERVAL = 256
DEFAULT_MAX_REPLAY_ROUNDS = 8
DEFAULT_MAX_TOWER_EDGES = 2_000_000


class AlignedStabilityError(RuntimeError):
    """Base class for a failed aligned-stability audit."""


class ResourceRefusal(AlignedStabilityError):
    """The exact verifier cannot honor its strict resource contract."""


class CheckpointError(AlignedStabilityError):
    """A checkpoint is incomplete, stale, or content-invalid."""


def _peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


@dataclass
class RSSWatchdog:
    """Fail closed if process peak RSS reaches the configured hard cap."""

    cap_bytes: int
    emergency_path: Path
    config_sha256: str

    def __post_init__(self) -> None:
        if not 0 < self.cap_bytes < ABSOLUTE_RSS_CAP_BYTES:
            raise ResourceRefusal(f"RSS cap must be below {ABSOLUTE_RSS_CAP_BYTES:,} bytes")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "starting"
        self._next_color = 0
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def update(self, stage: str, next_color: int = 0) -> None:
        with self._lock:
            self._stage = stage
            self._next_color = int(next_color)

    def check(self) -> None:
        observed = _peak_rss_bytes()
        if observed >= self.cap_bytes:
            raise ResourceRefusal(f"peak RSS {observed:,} reached hard cap {self.cap_bytes:,}")

    def _monitor(self) -> None:
        while not self._stop.wait(0.05):
            observed = _peak_rss_bytes()
            if observed < self.cap_bytes:
                continue
            with self._lock:
                stage = self._stage
                next_color = self._next_color
            with suppress(Exception):
                atomic_write_json(
                    self.emergency_path,
                    {
                        "schema": SCHEMA,
                        "status": "rss_watchdog_terminated",
                        "config_sha256": self.config_sha256,
                        "stage": stage,
                        "next_color": next_color,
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


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(np.asarray(value.shape, dtype="<u8").tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _plan_coordinate_sha256(plan: OrbitalPlan) -> str:
    """Bind every array that determines orbital coordinates and row lookup."""

    return canonical_sha256(
        {
            "name": plan.name,
            "predecessor_order": plan.predecessor.order,
            "predecessor_endpoints": _array_sha256(plan.predecessor.endpoints),
            "group_order": plan.group_order,
            "generators": [_array_sha256(value) for value in plan.generators],
            "edge_generators": [_array_sha256(value) for value in plan.edge_generators],
            "edge_orbit_labels": _array_sha256(plan.edge_orbit_labels),
            "edge_orbit_sizes": list(plan.edge_orbit_sizes),
            "edge_orbit_bases": list(plan.edge_orbit_bases),
            "stabilizer_labels": [_array_sha256(value) for value in plan.stabilizer_labels],
            "stabilizer_sizes": [list(value) for value in plan.stabilizer_sizes],
            "stabilizer_orders": list(plan.stabilizer_orders),
            "orbital_sources": _array_sha256(plan.orbital_sources),
            "orbital_targets": _array_sha256(plan.orbital_targets),
            "orbital_weights": _array_sha256(plan.orbital_weights),
        }
    )


def _joint_plan_coordinate_sha256(
    plans: tuple[OrbitalPlan, OrbitalPlan],
) -> str:
    return canonical_sha256(
        {
            "left": _plan_coordinate_sha256(plans[0]),
            "right": _plan_coordinate_sha256(plans[1]),
        }
    )


def _atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _valid_content_record(record: dict[str, Any], schema: str) -> bool:
    return record.get("schema") == schema and record.get("content_sha256") == content_sha256(record)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_histogram_record(record: object, *, color_count: int) -> bool:
    return bool(
        isinstance(record, dict)
        and type(record.get("nonzero_colors")) is int
        and 0 <= record["nonzero_colors"] <= color_count
        and type(record.get("ordered_pairs")) is int
        and record["ordered_pairs"] > 0
        and _is_sha256(record.get("sha256"))
    )


def _validate_color_trace(
    record: dict[str, Any],
    *,
    joint_orbitals: int,
) -> None:
    refinements = record.get("refinements")
    color_count = record.get("color_count")
    candidate_stable = record.get("candidate_stable")
    trace = record.get("trace")
    if (
        type(refinements) is not int
        or refinements < 1
        or type(color_count) is not int
        or not 3 <= color_count <= np.iinfo(np.uint32).max
        or type(candidate_stable) is not bool
        or not isinstance(trace, list)
        or len(trace) != refinements
    ):
        raise CheckpointError("color checkpoint refinement metadata is invalid")

    previous_count = 3
    for position, item in enumerate(trace, start=1):
        if not isinstance(item, dict):
            raise CheckpointError("color checkpoint trace record is invalid")
        output_count = item.get("output_colors")
        stable = item.get("candidate_stable")
        left_histogram = item.get("left_histogram")
        right_histogram = item.get("right_histogram")
        seconds = item.get("seconds")
        if not (
            type(item.get("refinements_applied")) is int
            and item["refinements_applied"] == position
            and type(item.get("input_colors")) is int
            and item["input_colors"] == previous_count
            and type(output_count) is int
            and previous_count <= output_count <= joint_orbitals
            and type(stable) is bool
            and stable is (output_count == previous_count)
            and type(item.get("fingerprint_singletons")) is int
            and 0 <= item["fingerprint_singletons"] <= joint_orbitals
            and _valid_histogram_record(left_histogram, color_count=previous_count)
            and left_histogram == right_histogram
            and isinstance(seconds, (int, float))
            and not isinstance(seconds, bool)
            and np.isfinite(seconds)
            and seconds >= 0
        ):
            raise CheckpointError("color checkpoint trace semantics are invalid")
        if position < refinements and stable:
            raise CheckpointError("color checkpoint continues after candidate stability")
        previous_count = output_count
    if previous_count != color_count or bool(trace[-1]["candidate_stable"]) is not candidate_stable:
        raise CheckpointError("color checkpoint terminal trace is inconsistent")


def _color_checkpoint_paths(checkpoint_dir: Path, refinements: int) -> tuple[Path, Path]:
    stem = checkpoint_dir / f"colors_round_{refinements:03d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def _write_color_checkpoint(
    checkpoint_dir: Path,
    *,
    left: np.ndarray,
    right: np.ndarray,
    color_count: int,
    refinements: int,
    candidate_stable: bool,
    trace: list[dict[str, Any]],
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
) -> dict[str, Any]:
    left_colors = np.ascontiguousarray(left, dtype=np.uint32)
    right_colors = np.ascontiguousarray(right, dtype=np.uint32)
    npz_path, record_path = _color_checkpoint_paths(checkpoint_dir, refinements)
    _atomic_write_npz(npz_path, left=left_colors, right=right_colors)
    record = {
        "schema": COLOR_CHECKPOINT_SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "plan_coordinate_sha256": plan_coordinate_sha256,
        "refinements": refinements,
        "color_count": color_count,
        "candidate_stable": candidate_stable,
        "left_shape": list(left_colors.shape),
        "right_shape": list(right_colors.shape),
        "left_sha256": _array_sha256(left_colors),
        "right_sha256": _array_sha256(right_colors),
        "npz_path": npz_path.name,
        "npz_sha256": file_sha256(npz_path),
        "trace": trace,
    }
    atomic_write_json(record_path, record)
    return json.loads(record_path.read_text(encoding="utf-8"))


def _load_color_checkpoint(
    record_path: Path,
    *,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"cannot read {record_path}") from exc
    if not _valid_content_record(record, COLOR_CHECKPOINT_SCHEMA):
        raise CheckpointError("color checkpoint record digest is invalid")
    if (
        record.get("dataset_sha256") != BREC_ARTIFACT_SHA256
        or record.get("source_sha256") != source_sha256
        or record.get("config_sha256") != config_sha256
        or record.get("plan_coordinate_sha256") != plan_coordinate_sha256
    ):
        raise CheckpointError("color checkpoint provenance does not match this run")
    refinements = record.get("refinements")
    if type(refinements) is not int or refinements < 1:
        raise CheckpointError("color checkpoint refinement count is invalid")
    expected_npz, expected_record = _color_checkpoint_paths(record_path.parent, refinements)
    if record_path.resolve() != expected_record.resolve():
        raise CheckpointError("color checkpoint filename disagrees with its refinement count")
    npz_path = (record_path.parent / str(record.get("npz_path"))).resolve()
    if npz_path != expected_npz.resolve() or not npz_path.is_file():
        raise CheckpointError("color checkpoint array path is invalid")
    if file_sha256(npz_path) != record.get("npz_sha256"):
        raise CheckpointError("color checkpoint array-file digest is invalid")
    with np.load(npz_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"left", "right"}:
            raise CheckpointError("color checkpoint has unexpected arrays")
        raw_left = np.asarray(arrays["left"])
        raw_right = np.asarray(arrays["right"])
        if (
            raw_left.dtype != np.dtype(np.uint32)
            or raw_right.dtype != np.dtype(np.uint32)
            or raw_left.ndim != 1
            or raw_right.ndim != 1
        ):
            raise CheckpointError("color checkpoint array dtype or rank is invalid")
        left = raw_left.copy()
        right = raw_right.copy()
    if list(left.shape) != record.get("left_shape") or list(right.shape) != record.get(
        "right_shape"
    ):
        raise CheckpointError("color checkpoint shape is invalid")
    if _array_sha256(left) != record.get("left_sha256") or _array_sha256(right) != record.get(
        "right_sha256"
    ):
        raise CheckpointError("color checkpoint array digest is invalid")
    color_count = record.get("color_count")
    if (
        type(color_count) is not int
        or color_count < 3
        or color_count > np.iinfo(np.uint32).max
        or color_count > len(left) + len(right)
        or not len(left)
        or not len(right)
        or int(left.max(initial=0)) >= color_count
        or int(right.max(initial=0)) >= color_count
    ):
        raise CheckpointError("color checkpoint color range is invalid")
    represented = np.unique(np.concatenate((left, right)))
    if not np.array_equal(represented, np.arange(color_count, dtype=np.uint32)):
        raise CheckpointError("color checkpoint does not represent its joint namespace")
    _validate_color_trace(record, joint_orbitals=len(left) + len(right))
    return left, right, record


def _latest_color_checkpoint(
    checkpoint_dir: Path,
    *,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    for path in sorted(checkpoint_dir.glob("colors_round_*.json"), reverse=True):
        try:
            return _load_color_checkpoint(
                path,
                config_sha256=config_sha256,
                source_sha256=source_sha256,
                plan_coordinate_sha256=plan_coordinate_sha256,
            )
        except CheckpointError:
            continue
    return None


def _encode_and_sort_message_rows(
    first_relations: np.ndarray,
    second_relations: np.ndarray,
    colors: np.ndarray,
    color_count: int,
) -> np.ndarray:
    """Return exact, deterministic sorted replacement codes for each row."""

    first = np.asarray(first_relations)
    second = np.asarray(second_relations)
    palette = np.asarray(colors, dtype=np.uint32)
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("relation rows must be equally shaped matrices")
    if color_count < 1 or color_count * color_count > np.iinfo(np.uint64).max:
        raise ResourceRefusal("color-pair encoding does not fit uint64")
    if np.any(first < 0) or np.any(second < 0):
        raise ValueError("relation index is negative")
    first_max = int(first.max()) if first.size else -1
    second_max = int(second.max()) if second.size else -1
    if first_max >= len(palette) or second_max >= len(palette):
        raise ValueError("relation index exceeds the color array")
    codes = palette[first].astype(np.uint64)
    codes *= np.uint64(color_count)
    codes += palette[second]
    # NumPy selects its stable integer sorting implementation (radix on the
    # supported production builds).  Equality is literal; sort stability or
    # implementation choice cannot change the result.
    # Equal uint64 message codes carry no identity, so an unstable numeric
    # sort produces the identical canonical multiset more quickly.
    codes.sort(axis=1, kind="quicksort")
    return codes


def _aligned_inverses(
    left_colors: np.ndarray,
    right_colors: np.ndarray,
    left_weights: np.ndarray,
    right_weights: np.ndarray,
    left_atomic: np.ndarray,
    right_atomic: np.ndarray,
    color_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate saturation and return shared-color-to-orbital maps."""

    arrays = (left_colors, right_colors, left_weights, right_weights, left_atomic, right_atomic)
    if any(np.asarray(value).ndim != 1 for value in arrays):
        raise AlignedStabilityError("alignment inputs must be vectors")
    if len(left_colors) != len(left_weights) or len(left_colors) != len(left_atomic):
        raise AlignedStabilityError("left orbital vectors disagree in length")
    if len(right_colors) != len(right_weights) or len(right_colors) != len(right_atomic):
        raise AlignedStabilityError("right orbital vectors disagree in length")
    if color_count != len(left_colors) or color_count != len(right_colors):
        raise AlignedStabilityError("candidate partition is not saturated at the orbital count")

    expected = np.arange(color_count, dtype=np.uint32)
    if not np.array_equal(np.sort(left_colors), expected) or not np.array_equal(
        np.sort(right_colors), expected
    ):
        raise AlignedStabilityError("each shared color must occur exactly once on each side")
    inverse_left = np.empty(color_count, dtype=np.int64)
    inverse_right = np.empty(color_count, dtype=np.int64)
    inverse_left[left_colors] = np.arange(color_count, dtype=np.int64)
    inverse_right[right_colors] = np.arange(color_count, dtype=np.int64)
    if not np.array_equal(left_weights[inverse_left], right_weights[inverse_right]):
        raise AlignedStabilityError("aligned orbital weights differ")
    if not np.array_equal(left_atomic[inverse_left], right_atomic[inverse_right]):
        raise AlignedStabilityError("aligned atomic colors differ")
    return inverse_left, inverse_right


def _signature_stream_hasher(color_count: int, carrier_order: int) -> Any:
    """Create a batch-independent digest of canonical rows in color order."""

    digest = sha256()
    digest.update(b"ilg-tower.exact-aligned-signature-stream.v1\0")
    digest.update(int(color_count).to_bytes(8, "little", signed=False))
    digest.update(int(carrier_order).to_bytes(8, "little", signed=False))
    return digest


def _update_signature_stream(digest: Any, sorted_rows: np.ndarray) -> None:
    """Hash a contiguous row block without per-row Python byte copies."""

    rows = np.ascontiguousarray(sorted_rows, dtype="<u8")
    digest.update(rows)


def _progress_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "exact_progress.json"


def _write_progress(
    checkpoint_dir: Path,
    *,
    next_color: int,
    chain: bytes,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
    colors_record_sha256: str,
    elapsed_seconds: float,
) -> None:
    atomic_write_json(
        _progress_path(checkpoint_dir),
        {
            "schema": PROGRESS_SCHEMA,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "source_sha256": source_sha256,
            "config_sha256": config_sha256,
            "plan_coordinate_sha256": plan_coordinate_sha256,
            "colors_record_sha256": colors_record_sha256,
            "next_color": next_color,
            "signature_chain_sha256": chain.hex(),
            "elapsed_seconds": elapsed_seconds,
            "peak_rss_bytes": _peak_rss_bytes(),
        },
    )


def _load_progress(
    checkpoint_dir: Path,
    *,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
    colors_record_sha256: str,
    color_count: int,
) -> tuple[int, bytes]:
    path = _progress_path(checkpoint_dir)
    if not path.is_file():
        return 0, bytes(32)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError("cannot read exact verification progress") from exc
    if not isinstance(record, dict) or not _valid_content_record(record, PROGRESS_SCHEMA):
        raise CheckpointError("exact verification progress digest is invalid")
    if (
        record.get("dataset_sha256") != BREC_ARTIFACT_SHA256
        or record.get("source_sha256") != source_sha256
        or record.get("config_sha256") != config_sha256
        or record.get("plan_coordinate_sha256") != plan_coordinate_sha256
        or record.get("colors_record_sha256") != colors_record_sha256
    ):
        raise CheckpointError("exact verification progress provenance is stale")
    next_color = record.get("next_color")
    if type(next_color) is not int or not 0 <= next_color <= color_count:
        raise CheckpointError("exact verification progress cursor is invalid")
    encoded_chain = record.get("signature_chain_sha256")
    if not isinstance(encoded_chain, str):
        raise CheckpointError("exact verification chain is invalid")
    try:
        chain = bytes.fromhex(encoded_chain)
    except ValueError as exc:
        raise CheckpointError("exact verification chain is invalid") from exc
    if len(chain) != 32:
        raise CheckpointError("exact verification chain has the wrong size")
    return next_color, chain


def _plan_record(plan: OrbitalPlan) -> dict[str, Any]:
    audit = plan.audit()
    return {
        "predecessor_vertices": audit["predecessor_vertices"],
        "carrier_vertices": audit["carrier_vertices"],
        "automorphism_group_order": audit["automorphism_group_order"],
        "carrier_vertex_orbits": audit["carrier_vertex_orbits"],
        "ordered_pair_orbitals": audit["ordered_pair_orbitals"],
        "ordered_pair_weight_sum": audit["ordered_pair_weight_sum"],
        "preflight_seconds": audit["preflight_seconds"],
    }


def _preflight_gate(
    plans: tuple[OrbitalPlan, OrbitalPlan],
    *,
    batch_size: int,
    rss_cap_bytes: int,
    side_workers: int = 1,
    exact_batch_size: int | None = None,
    exact_batches_in_flight: int = 1,
) -> dict[str, Any]:
    if side_workers not in {1, 2}:
        raise ValueError("side workers must be one or two")
    if exact_batch_size is None:
        exact_batch_size = batch_size
    if exact_batch_size < 1:
        raise ValueError("exact batch size must be positive")
    if exact_batches_in_flight not in {1, 2}:
        raise ValueError("exact batches in flight must be one or two")
    if not 0 < rss_cap_bytes < ABSOLUTE_RSS_CAP_BYTES:
        raise ResourceRefusal(
            f"RSS cap must be positive and below {ABSOLUTE_RSS_CAP_BYTES:,} bytes"
        )
    streamed = _stream_preflight(plans, batch_size=batch_size, signature_cap_bytes=0)
    largest_carrier = max(plan.carrier_order for plan in plans)
    exact_sort_scratch = (
        6
        * side_workers
        * exact_batches_in_flight
        * exact_batch_size
        * largest_carrier
        * np.dtype(np.uint64).itemsize
    )
    parallel_batch_workspace = (side_workers - 1) * int(streamed["batch_workspace_bytes"])
    estimated_peak = (
        int(streamed["estimated_working_set_bytes"])
        + parallel_batch_workspace
        + exact_sort_scratch
        + PREFLIGHT_HEADROOM_BYTES
    )
    within_cap = estimated_peak < rss_cap_bytes
    return {
        "streamed": streamed,
        "side_workers": side_workers,
        "exact_batch_size": exact_batch_size,
        "exact_batches_in_flight": exact_batches_in_flight,
        "parallel_batch_workspace_bytes": parallel_batch_workspace,
        "exact_sort_scratch_bytes": exact_sort_scratch,
        "fixed_rss_headroom_bytes": PREFLIGHT_HEADROOM_BYTES,
        "estimated_peak_with_headroom_bytes": estimated_peak,
        "rss_cap_bytes": rss_cap_bytes,
        "within_cap": within_cap,
    }


def _replay_candidate(
    models: tuple[StreamModel, StreamModel],
    *,
    checkpoint_dir: Path,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
    batch_size: int,
    max_rounds: int,
    resume: bool,
    watchdog: RSSWatchdog,
    side_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
    if side_workers not in {1, 2}:
        raise ValueError("side workers must be one or two")
    # Checkpoints are recovery aids, not trusted computation.  Keep the newest
    # valid checkpoint only as an expected deterministic state; replay from the
    # atomic partition and compare before it can influence a certificate.
    cached = (
        _latest_color_checkpoint(
            checkpoint_dir,
            config_sha256=config_sha256,
            source_sha256=source_sha256,
            plan_coordinate_sha256=plan_coordinate_sha256,
        )
        if resume
        else None
    )
    cached_refinements = None if cached is None else int(cached[2]["refinements"])
    if cached_refinements is not None and cached_refinements > max_rounds:
        raise CheckpointError("color checkpoint exceeds this run's replay limit")
    colors = [models[0].atomic_colors.copy(), models[1].atomic_colors.copy()]
    color_count = 3
    refinements = 0
    trace: list[dict[str, Any]] = []

    while refinements < max_rounds:
        watchdog.update("coarsening_replay", refinements)
        watchdog.check()
        histograms = [
            _weighted_histogram(color, model.plan.orbital_weights, color_count)
            for model, color in zip(models, colors, strict=True)
        ]
        if not np.array_equal(histograms[0], histograms[1]):
            raise AlignedStabilityError(
                f"deterministic coarsening distinguished the pair after {refinements} refinements"
            )
        started = time.perf_counter()
        if side_workers == 1:
            fingerprints = tuple(
                _fingerprints(model, color, batch_size=batch_size)
                for model, color in zip(models, colors, strict=True)
            )
        else:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = tuple(
                    executor.submit(_fingerprints, model, color, batch_size=batch_size)
                    for model, color in zip(models, colors, strict=True)
                )
                fingerprints = tuple(future.result() for future in futures)
        next_colors, _, counts = _joint_fingerprint_classes(fingerprints)
        next_count = int(len(counts))
        if next_count < color_count:
            raise AssertionError("a refinement unexpectedly merged colors")
        stable = next_count == color_count
        refinements += 1
        trace.append(
            {
                "refinements_applied": refinements,
                "input_colors": color_count,
                "output_colors": next_count,
                "candidate_stable": stable,
                "fingerprint_singletons": int(np.count_nonzero(counts == 1)),
                "left_histogram": _histogram_record(histograms[0]),
                "right_histogram": _histogram_record(histograms[1]),
                "seconds": time.perf_counter() - started,
            }
        )
        if cached_refinements == refinements:
            assert cached is not None
            cached_left, cached_right, cached_record = cached
            cached_trace = [
                {key: value for key, value in item.items() if key != "seconds"}
                for item in cached_record["trace"]
            ]
            replay_trace = [
                {key: value for key, value in item.items() if key != "seconds"} for item in trace
            ]
            if (
                int(cached_record["color_count"]) != next_count
                or bool(cached_record["candidate_stable"]) is not stable
                or not np.array_equal(cached_left, next_colors[0])
                or not np.array_equal(cached_right, next_colors[1])
                or cached_trace != replay_trace
            ):
                raise CheckpointError("color checkpoint differs from deterministic atomic replay")
        record = _write_color_checkpoint(
            checkpoint_dir,
            left=next_colors[0],
            right=next_colors[1],
            color_count=next_count,
            refinements=refinements,
            candidate_stable=stable,
            trace=trace,
            config_sha256=config_sha256,
            source_sha256=source_sha256,
            plan_coordinate_sha256=plan_coordinate_sha256,
        )
        colors = next_colors
        color_count = next_count
        print(
            json.dumps(
                {
                    "event": "coarsening_checkpoint",
                    "refinements": refinements,
                    "colors": color_count,
                    "candidate_stable": stable,
                    "peak_rss_bytes": _peak_rss_bytes(),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if stable:
            return colors[0], colors[1], color_count, record
    raise AlignedStabilityError(
        f"coarsening did not reach candidate stability within {max_rounds} refinements"
    )


def _sorted_rows(
    model: StreamModel,
    colors: np.ndarray,
    orbital_indices: np.ndarray,
    color_count: int,
) -> np.ndarray:
    first, second = _relation_rows(model, orbital_indices)
    try:
        return _encode_and_sort_message_rows(first, second, colors, color_count)
    finally:
        del first, second


def _write_mismatch_witness(
    output_dir: Path,
    *,
    color: int,
    left_orbital: int,
    right_orbital: int,
    left_sorted: np.ndarray,
    right_sorted: np.ndarray,
    first_difference: int,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
) -> dict[str, Any]:
    arrays_path = output_dir / "mismatch_rows.npz"
    _atomic_write_npz(
        arrays_path,
        left=np.ascontiguousarray(left_sorted, dtype=np.uint64),
        right=np.ascontiguousarray(right_sorted, dtype=np.uint64),
    )
    record_path = output_dir / "mismatch_rows.json"
    record = {
        "schema": MISMATCH_SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source_sha256": source_sha256,
        "config_sha256": config_sha256,
        "plan_coordinate_sha256": plan_coordinate_sha256,
        "color": color,
        "left_orbital": left_orbital,
        "right_orbital": right_orbital,
        "first_sorted_difference": first_difference,
        "left_code": int(left_sorted[first_difference]),
        "right_code": int(right_sorted[first_difference]),
        "left_sha256": _array_sha256(left_sorted),
        "right_sha256": _array_sha256(right_sorted),
        "arrays_path": arrays_path.name,
        "arrays_sha256": file_sha256(arrays_path),
    }
    atomic_write_json(record_path, record)
    return json.loads(record_path.read_text(encoding="utf-8"))


def _verify_aligned_stability(
    models: tuple[StreamModel, StreamModel],
    colors: tuple[np.ndarray, np.ndarray],
    *,
    color_count: int,
    colors_record: dict[str, Any],
    checkpoint_dir: Path,
    output_dir: Path,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
    batch_size: int,
    checkpoint_interval: int,
    resume: bool,
    watchdog: RSSWatchdog,
    side_workers: int = 1,
    batches_in_flight: int = 1,
) -> dict[str, Any]:
    if side_workers not in {1, 2}:
        raise ValueError("side workers must be one or two")
    if batches_in_flight not in {1, 2}:
        raise ValueError("batches in flight must be one or two")
    inverse_left, inverse_right = _aligned_inverses(
        colors[0],
        colors[1],
        models[0].plan.orbital_weights,
        models[1].plan.orbital_weights,
        models[0].atomic_colors,
        models[1].atomic_colors,
        color_count,
    )
    colors_record_sha256 = str(colors_record["content_sha256"])
    if resume:
        try:
            recorded_next_color, recorded_chain = _load_progress(
                checkpoint_dir,
                config_sha256=config_sha256,
                source_sha256=source_sha256,
                plan_coordinate_sha256=plan_coordinate_sha256,
                colors_record_sha256=colors_record_sha256,
                color_count=color_count,
            )
            restart_reason = "non-authoritative progress cursor"
        except CheckpointError as exc:
            # Progress is an operational hint, never certificate evidence.
            # A replay can legitimately replace a checkpoint record solely
            # because its timing changed, invalidating the old progress
            # binding. Malformed or stale progress therefore restarts from
            # color zero instead of aborting exact verification.
            recorded_next_color, recorded_chain = 0, bytes(32)
            restart_reason = str(exc)
        if recorded_next_color or _progress_path(checkpoint_dir).is_file():
            print(
                json.dumps(
                    {
                        "event": "exact_progress_restarted",
                        "discarded_next_color": recorded_next_color,
                        "discarded_signature_chain_sha256": recorded_chain.hex(),
                        "reason": restart_reason,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    # A content hash is not an authenticated proof that earlier rows were
    # compared. Always rebuild the exact digest from color zero. Rows have a
    # fixed length and are consumed in shared-color order, so hashing their
    # contiguous bytes is independent of operational batch size.
    next_color = 0
    signature_digest = _signature_stream_hasher(color_count, models[0].carrier_order)
    started = time.perf_counter()
    last_checkpoint = next_color

    with ThreadPoolExecutor(max_workers=side_workers * batches_in_flight) as executor:
        while next_color < color_count:
            watchdog.update("exact_aligned_rows", next_color)
            watchdog.check()
            pending: list[tuple[Any, ...]] = []
            submit_cursor = next_color
            for _ in range(batches_in_flight):
                if submit_cursor >= color_count:
                    break
                stop = min(submit_cursor + batch_size, color_count)
                shared = np.arange(submit_cursor, stop, dtype=np.int64)
                left_indices = inverse_left[shared]
                right_indices = inverse_right[shared]
                left_future = executor.submit(
                    _sorted_rows, models[0], colors[0], left_indices, color_count
                )
                right_future = (
                    executor.submit(_sorted_rows, models[1], colors[1], right_indices, color_count)
                    if side_workers == 2
                    else None
                )
                pending.append(
                    (stop, shared, left_indices, right_indices, left_future, right_future)
                )
                submit_cursor = stop

            for stop, shared, left_indices, right_indices, left_future, right_future in pending:
                left_sorted = left_future.result()
                right_sorted = (
                    right_future.result()
                    if right_future is not None
                    else _sorted_rows(models[1], colors[1], right_indices, color_count)
                )
                equal_rows = np.all(left_sorted == right_sorted, axis=1)
                if not bool(np.all(equal_rows)):
                    row = int(np.flatnonzero(~equal_rows)[0])
                    color = int(shared[row])
                    differences = np.flatnonzero(left_sorted[row] != right_sorted[row])
                    first_difference = int(differences[0])
                    witness = _write_mismatch_witness(
                        output_dir,
                        color=color,
                        left_orbital=int(left_indices[row]),
                        right_orbital=int(right_indices[row]),
                        left_sorted=left_sorted[row],
                        right_sorted=right_sorted[row],
                        first_difference=first_difference,
                        config_sha256=config_sha256,
                        source_sha256=source_sha256,
                        plan_coordinate_sha256=plan_coordinate_sha256,
                    )
                    return {
                        "status": "distinguished",
                        "distinguished": True,
                        "exact_positive_certificate": True,
                        "stable": False,
                        "first_differing_color": color,
                        "mismatch_witness": witness,
                        "colors_compared": color,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                _update_signature_stream(signature_digest, left_sorted)
                chain = signature_digest.copy().digest()
                next_color = stop
                if next_color == color_count or next_color - last_checkpoint >= checkpoint_interval:
                    _write_progress(
                        checkpoint_dir,
                        next_color=next_color,
                        chain=chain,
                        config_sha256=config_sha256,
                        source_sha256=source_sha256,
                        plan_coordinate_sha256=plan_coordinate_sha256,
                        colors_record_sha256=colors_record_sha256,
                        elapsed_seconds=time.perf_counter() - started,
                    )
                    last_checkpoint = next_color
                    print(
                        json.dumps(
                            {
                                "event": "exact_progress",
                                "next_color": next_color,
                                "color_count": color_count,
                                "signature_chain_sha256": chain.hex(),
                                "peak_rss_bytes": _peak_rss_bytes(),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                del left_sorted, right_sorted

    return {
        "status": "exact_nonseparation",
        "distinguished": False,
        "exact_positive_certificate": False,
        "stable": True,
        "colors_compared": color_count,
        "signature_chain_sha256": signature_digest.hexdigest(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _build_plans(
    dataset: Any, index: int, depth: int, max_tower_edges: int
) -> tuple[tuple[OrbitalPlan, OrbitalPlan], dict[str, Any]]:
    roots = (to_indexed_graph(dataset[index, 0]), to_indexed_graph(dataset[index, 1]))
    predecessors = tuple(_predecessor(root, depth, max_tower_edges) for root in roots)
    plans = (
        preflight_orbital_model("left", predecessors[0]),
        preflight_orbital_model("right", predecessors[1]),
    )
    root_record = {"left": _root_digest(roots[0]), "right": _root_digest(roots[1])}
    return plans, root_record


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "index": args.index,
        "depth": args.depth,
        "batch_size": args.batch_size,
        "exact_batch_size": args.exact_batch_size,
        "side_workers": args.side_workers,
        "exact_batches_in_flight": args.exact_batches_in_flight,
        "checkpoint_interval": args.checkpoint_interval,
        "max_replay_rounds": args.max_replay_rounds,
        "max_tower_edges": args.max_tower_edges,
        "rss_cap_bytes": args.max_rss_bytes,
        "fingerprint_parameters": [
            {"prime": prime, "base": base, "moments": list(FINGERPRINT_MOMENTS)}
            for prime, base in FINGERPRINT_PARAMETERS
        ],
        "exact_row_encoding": "color(z,y) * color_count + color(x,z)",
        "exact_row_canonicalization": "numpy stable uint64 sort followed by literal equality",
        "signature_digest": ("sha256 domain header plus canonical left rows in shared-color order"),
    }


def _config_sha256(settings: dict[str, Any], source_sha256: str) -> str:
    return canonical_sha256(
        {
            "schema": SCHEMA,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "source_sha256": source_sha256,
            "settings": settings,
        }
    )


def _result_path(output_dir: Path, index: int) -> Path:
    return output_dir / f"pair_{index:06d}.json"


def _valid_root_record(record: object) -> bool:
    return bool(
        isinstance(record, dict)
        and type(record.get("vertices")) is int
        and record["vertices"] > 0
        and type(record.get("edges")) is int
        and record["edges"] > 0
        and _is_sha256(record.get("endpoints_sha256"))
    )


def _valid_plan_record(record: object) -> bool:
    if not isinstance(record, dict):
        return False
    carrier = record.get("carrier_vertices")
    orbitals = record.get("ordered_pair_orbitals")
    seconds = record.get("preflight_seconds")
    return bool(
        type(record.get("predecessor_vertices")) is int
        and record["predecessor_vertices"] > 0
        and type(carrier) is int
        and carrier > 0
        and type(record.get("automorphism_group_order")) is int
        and record["automorphism_group_order"] > 0
        and type(record.get("carrier_vertex_orbits")) is int
        and 1 <= record["carrier_vertex_orbits"] <= carrier
        and type(orbitals) is int
        and 3 <= orbitals <= np.iinfo(np.uint32).max
        and type(record.get("ordered_pair_weight_sum")) is int
        and record["ordered_pair_weight_sum"] == carrier * carrier
        and isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and np.isfinite(seconds)
        and seconds >= 0
    )


def _valid_mismatch_witness(
    witness: object,
    *,
    output_dir: Path,
    color_count: int,
    carrier_order: int,
    config_sha256: str,
    source_sha256: str,
    plan_coordinate_sha256: str,
) -> bool:
    if not isinstance(witness, dict) or not _valid_content_record(witness, MISMATCH_SCHEMA):
        return False
    color = witness.get("color")
    difference = witness.get("first_sorted_difference")
    if not (
        witness.get("dataset_sha256") == BREC_ARTIFACT_SHA256
        and witness.get("source_sha256") == source_sha256
        and witness.get("config_sha256") == config_sha256
        and witness.get("plan_coordinate_sha256") == plan_coordinate_sha256
        and type(color) is int
        and 0 <= color < color_count
        and type(witness.get("left_orbital")) is int
        and 0 <= witness["left_orbital"] < color_count
        and type(witness.get("right_orbital")) is int
        and 0 <= witness["right_orbital"] < color_count
        and type(difference) is int
        and 0 <= difference < carrier_order
        and type(witness.get("left_code")) is int
        and type(witness.get("right_code")) is int
        and witness["left_code"] != witness["right_code"]
        and _is_sha256(witness.get("left_sha256"))
        and _is_sha256(witness.get("right_sha256"))
        and witness.get("arrays_path") == "mismatch_rows.npz"
        and _is_sha256(witness.get("arrays_sha256"))
    ):
        return False
    arrays_path = (output_dir / "mismatch_rows.npz").resolve()
    if arrays_path.parent != output_dir.resolve() or not arrays_path.is_file():
        return False
    try:
        if file_sha256(arrays_path) != witness["arrays_sha256"]:
            return False
        with np.load(arrays_path, allow_pickle=False) as arrays:
            if set(arrays.files) != {"left", "right"}:
                return False
            left = np.asarray(arrays["left"])
            right = np.asarray(arrays["right"])
            if (
                left.dtype != np.dtype(np.uint64)
                or right.dtype != np.dtype(np.uint64)
                or left.shape != (carrier_order,)
                or right.shape != (carrier_order,)
            ):
                return False
            left = left.copy()
            right = right.copy()
    except (OSError, ValueError, KeyError):
        return False
    return bool(
        left.shape == right.shape == (carrier_order,)
        and _array_sha256(left) == witness["left_sha256"]
        and _array_sha256(right) == witness["right_sha256"]
        and np.all(left[:-1] <= left[1:])
        and np.all(right[:-1] <= right[1:])
        and int(left.max(initial=0)) < color_count * color_count
        and int(right.max(initial=0)) < color_count * color_count
        and int(left[difference]) == witness["left_code"]
        and int(right[difference]) == witness["right_code"]
        and np.array_equal(left[:difference], right[:difference])
        and int(left[difference]) != int(right[difference])
    )


def _resumable_result(
    path: Path,
    *,
    config_sha256: str,
    settings: dict[str, Any],
    source: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _valid_content_record(record, SCHEMA):
        return None
    source_sha256 = source.get("sha256")
    source_record = record.get("source")
    result_record = record.get("result")
    if not isinstance(source_record, dict) or not isinstance(result_record, dict):
        return None
    source_files = source_record.get("files")
    if not isinstance(source_files, dict):
        return None
    if (
        record.get("dataset_sha256") != BREC_ARTIFACT_SHA256
        or record.get("source_sha256") != source_sha256
        or record.get("config_sha256") != config_sha256
        or record.get("settings") != settings
        or config_sha256 != _config_sha256(settings, str(source_sha256))
        or source_record.get("sha256") != source_sha256
        or source_record.get("sha256") != canonical_sha256(source_files)
        or source_record != source
    ):
        return None
    plan_sha256 = record.get("plan_coordinate_sha256")
    try:
        valid_plan_digest = (
            isinstance(plan_sha256, str)
            and len(plan_sha256) == 64
            and len(bytes.fromhex(plan_sha256)) == 32
        )
    except ValueError:
        valid_plan_digest = False
    if not valid_plan_digest or result_record.get("plan_coordinate_sha256") != plan_sha256:
        return None
    comparison = result_record.get("comparison")
    plans = result_record.get("plans")
    candidate = result_record.get("candidate_colors")
    preflight = result_record.get("preflight")
    index = settings.get("index")
    depth = settings.get("depth")
    if not (
        isinstance(comparison, dict)
        and isinstance(plans, dict)
        and set(plans) == {"left", "right"}
        and _valid_plan_record(plans["left"])
        and _valid_plan_record(plans["right"])
        and isinstance(candidate, dict)
        and isinstance(preflight, dict)
        and type(index) is int
        and index == DEFAULT_INDEX
        and type(depth) is int
        and depth == DEFAULT_DEPTH
        and result_record.get("index") == index
        and result_record.get("depth") == depth
        and result_record.get("category") == category_for_index(index)
        and result_record.get("subcategory") == subcategory_for_index(index)
        and _valid_root_record(result_record.get("left_root"))
        and _valid_root_record(result_record.get("right_root"))
        and result_record["left_root"]["vertices"] == result_record["right_root"]["vertices"]
        and result_record["left_root"]["edges"] == result_record["right_root"]["edges"]
        and plans["left"]["carrier_vertices"] == plans["right"]["carrier_vertices"]
        and plans["left"]["ordered_pair_orbitals"] == plans["right"]["ordered_pair_orbitals"]
        and candidate.get("color_count") == plans["left"]["ordered_pair_orbitals"]
        and type(candidate.get("refinements")) is int
        and 1 <= candidate["refinements"] <= settings.get("max_replay_rounds", -1)
        and _is_sha256(candidate.get("checkpoint_content_sha256"))
        and _is_sha256(candidate.get("left_sha256"))
        and _is_sha256(candidate.get("right_sha256"))
        and preflight.get("within_cap") is True
        and preflight.get("rss_cap_bytes") == settings.get("rss_cap_bytes")
        and type(preflight.get("estimated_peak_with_headroom_bytes")) is int
        and preflight["estimated_peak_with_headroom_bytes"] < settings.get("rss_cap_bytes", 0)
        and isinstance(preflight.get("streamed"), dict)
        and preflight["streamed"].get("joint_orbitals") == 2 * candidate["color_count"]
        and type(result_record.get("peak_rss_bytes")) is int
        and 0 < result_record["peak_rss_bytes"] < settings.get("rss_cap_bytes", 0)
    ):
        return None
    status = comparison.get("status")
    color_count = int(candidate["color_count"])
    if status == "exact_nonseparation":
        valid_terminal = bool(
            comparison.get("distinguished") is False
            and comparison.get("exact_positive_certificate") is False
            and comparison.get("stable") is True
            and comparison.get("colors_compared") == color_count
            and _is_sha256(comparison.get("signature_chain_sha256"))
            and "mismatch_witness" not in comparison
            and "first_differing_color" not in comparison
        )
    elif status == "distinguished":
        mismatch_witness = comparison.get("mismatch_witness")
        valid_terminal = bool(
            comparison.get("distinguished") is True
            and comparison.get("exact_positive_certificate") is True
            and comparison.get("stable") is False
            and type(comparison.get("first_differing_color")) is int
            and 0 <= comparison["first_differing_color"] < color_count
            and comparison.get("colors_compared") == comparison["first_differing_color"]
            and isinstance(mismatch_witness, dict)
            and mismatch_witness.get("color") == comparison["first_differing_color"]
            and _valid_mismatch_witness(
                mismatch_witness,
                output_dir=path.parent,
                color_count=color_count,
                carrier_order=int(plans["left"]["carrier_vertices"]),
                config_sha256=config_sha256,
                source_sha256=str(source_sha256),
                plan_coordinate_sha256=str(plan_sha256),
            )
        )
    else:
        valid_terminal = False
    return record if valid_terminal else None


def _execute(
    plans: tuple[OrbitalPlan, OrbitalPlan],
    *,
    root_record: dict[str, Any],
    output_dir: Path,
    settings: dict[str, Any],
    source: dict[str, Any],
    config_sha256: str,
    plan_coordinate_sha256: str,
    preflight: dict[str, Any],
    resume: bool,
    watchdog: RSSWatchdog,
) -> dict[str, Any]:
    index = int(settings["index"])
    checkpoint_dir = output_dir / "checkpoints" / f"pair_{index:06d}"
    result_path = _result_path(output_dir, index)
    started = time.perf_counter()
    watchdog.update("model_build")
    models = (build_stream_model(plans[0]), build_stream_model(plans[1]))
    watchdog.check()
    left, right, color_count, colors_record = _replay_candidate(
        models,
        checkpoint_dir=checkpoint_dir,
        config_sha256=config_sha256,
        source_sha256=str(source["sha256"]),
        plan_coordinate_sha256=plan_coordinate_sha256,
        batch_size=int(settings["batch_size"]),
        max_rounds=int(settings["max_replay_rounds"]),
        resume=resume,
        watchdog=watchdog,
        side_workers=int(settings["side_workers"]),
    )
    if not bool(colors_record["candidate_stable"]):
        raise AlignedStabilityError("candidate color checkpoint is not stable")
    comparison = _verify_aligned_stability(
        models,
        (left, right),
        color_count=color_count,
        colors_record=colors_record,
        checkpoint_dir=checkpoint_dir,
        output_dir=result_path.parent,
        config_sha256=config_sha256,
        source_sha256=str(source["sha256"]),
        plan_coordinate_sha256=plan_coordinate_sha256,
        batch_size=int(settings["exact_batch_size"]),
        checkpoint_interval=int(settings["checkpoint_interval"]),
        resume=resume,
        watchdog=watchdog,
        side_workers=int(settings["side_workers"]),
        batches_in_flight=int(settings["exact_batches_in_flight"]),
    )
    watchdog.check()

    result = {
        "index": index,
        "category": category_for_index(index),
        "subcategory": subcategory_for_index(index),
        "depth": int(settings["depth"]),
        "plan_coordinate_sha256": plan_coordinate_sha256,
        "left_root": root_record["left"],
        "right_root": root_record["right"],
        "plans": {"left": _plan_record(plans[0]), "right": _plan_record(plans[1])},
        "preflight": preflight,
        "candidate_colors": {
            "color_count": color_count,
            "refinements": int(colors_record["refinements"]),
            "checkpoint_content_sha256": colors_record["content_sha256"],
            "left_sha256": colors_record["left_sha256"],
            "right_sha256": colors_record["right_sha256"],
        },
        "comparison": comparison,
        "peak_rss_bytes": _peak_rss_bytes(),
        "elapsed_seconds": time.perf_counter() - started,
        "runtime": runtime_metadata(),
    }
    payload = {
        "schema": SCHEMA,
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "source": source,
        "source_sha256": source["sha256"],
        "config_sha256": config_sha256,
        "plan_coordinate_sha256": plan_coordinate_sha256,
        "settings": settings,
        "result": result,
        "exactness": {
            "claim": (
                "all aligned saturated full-automorphism orbital colors have identical exact "
                "replacement multisets; the balanced cross partition is stable, certifying "
                "exact ordered-pair 2-FWL nonseparation"
            ),
            "positive_direction": (
                "a literal sorted-row difference is an exact positive 2-FWL certificate"
            ),
            "hash_role": "SHA-256 values are provenance only and never decide equality",
            "streaming": "bounded row batches; no q-by-n relation table",
        },
    }
    atomic_write_json(result_path, payload)
    return json.loads(result_path.read_text(encoding="utf-8"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--index", type=int, default=DEFAULT_INDEX)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--exact-batch-size",
        type=int,
        default=DEFAULT_EXACT_BATCH_SIZE,
        help="literal sorted-row batch size; calibrated separately from coarsening replay",
    )
    parser.add_argument(
        "--side-workers",
        type=int,
        choices=(1, 2),
        default=DEFAULT_SIDE_WORKERS,
        help="run the two graph-side NumPy kernels concurrently; exact semantics are unchanged",
    )
    parser.add_argument(
        "--exact-batches-in-flight",
        type=int,
        choices=(1, 2),
        default=DEFAULT_EXACT_BATCHES_IN_FLIGHT,
        help="pipeline independent exact row batches while consuming results in color order",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=DEFAULT_CHECKPOINT_INTERVAL)
    parser.add_argument("--max-replay-rounds", type=int, default=DEFAULT_MAX_REPLAY_ROUNDS)
    parser.add_argument("--max-tower-edges", type=int, default=DEFAULT_MAX_TOWER_EDGES)
    parser.add_argument(
        "--max-rss-mb",
        type=int,
        default=DEFAULT_RSS_CAP_BYTES // (1024 * 1024),
        help="hard process-RSS cap; must remain below decimal 0.9 GB",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--acknowledge-joint-cells",
        type=int,
        help="required with --execute; must exactly match the preflight cell count",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.max_rss_bytes = args.max_rss_mb * 1024 * 1024
    if (
        args.depth < 1
        or args.batch_size < 1
        or args.exact_batch_size < 1
        or args.checkpoint_interval < 1
        or args.max_replay_rounds < 1
        or args.max_tower_edges < 1
    ):
        raise SystemExit("depth, batch/checkpoint sizes, rounds and tower cap must be positive")
    if not 0 < args.max_rss_bytes < ABSOLUTE_RSS_CAP_BYTES:
        raise SystemExit(f"--max-rss-mb must encode fewer than {ABSOLUTE_RSS_CAP_BYTES:,} bytes")
    if args.execute and (args.index != DEFAULT_INDEX or args.depth != DEFAULT_DEPTH):
        raise SystemExit(
            "this source-bound verifier currently permits execution only for pair354 at depth3"
        )

    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    settings = _settings(args)
    config_sha256 = _config_sha256(settings, str(source["sha256"]))
    result_path = _result_path(args.output_dir, args.index)
    checkpoint_dir = args.output_dir / "checkpoints" / f"pair_{args.index:06d}"
    watchdog = RSSWatchdog(
        args.max_rss_bytes,
        checkpoint_dir / "rss_emergency.json",
        config_sha256,
    )
    with watchdog:
        cached = (
            _resumable_result(
                result_path,
                config_sha256=config_sha256,
                settings=settings,
                source=source,
            )
            if args.resume
            else None
        )
        if cached is not None:
            # A completed result is bound to the pinned digest; also verify that
            # the artifact supplied for this invocation really has that digest.
            watchdog.update("completed_result_dataset_verify")
            verify_brec_artifact(args.brec_path)
            watchdog.check()
            print(
                json.dumps(
                    {
                        "event": "resumed_completed_result",
                        "path": str(result_path),
                        "status": cached["result"]["comparison"]["status"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return

        watchdog.update("plan_build")
        dataset = load_brec_artifact(args.brec_path)
        plans, root_record = _build_plans(dataset, args.index, args.depth, args.max_tower_edges)
        plan_coordinate_sha256 = _joint_plan_coordinate_sha256(plans)
        watchdog.check()
        preflight = _preflight_gate(
            plans,
            batch_size=args.batch_size,
            rss_cap_bytes=args.max_rss_bytes,
            side_workers=args.side_workers,
            exact_batch_size=args.exact_batch_size,
            exact_batches_in_flight=args.exact_batches_in_flight,
        )
        joint_cells = int(preflight["streamed"]["joint_replacement_cells_per_pass"])
        summary = {
            "event": "preflight",
            "index": args.index,
            "plans": {"left": _plan_record(plans[0]), "right": _plan_record(plans[1])},
            "preflight": preflight,
            "config_sha256": config_sha256,
            "plan_coordinate_sha256": plan_coordinate_sha256,
        }
        print(json.dumps(summary, sort_keys=True), flush=True)
        if not bool(preflight["within_cap"]):
            raise ResourceRefusal(f"strict RSS preflight refused execution: {preflight}")
        if not args.execute:
            return
        if args.acknowledge_joint_cells != joint_cells:
            raise SystemExit(
                "--execute requires --acknowledge-joint-cells equal to the exact preflight "
                f"value {joint_cells}"
            )

        result = _execute(
            plans,
            root_record=root_record,
            output_dir=args.output_dir,
            settings=settings,
            source=source,
            config_sha256=config_sha256,
            plan_coordinate_sha256=plan_coordinate_sha256,
            preflight=preflight,
            resume=args.resume,
            watchdog=watchdog,
        )
    print(
        json.dumps(
            {
                "event": "completed",
                "path": str(_result_path(args.output_dir, args.index)),
                "status": result["result"]["comparison"]["status"],
                "peak_rss_bytes": result["result"]["peak_rss_bytes"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
