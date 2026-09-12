"""Bounded external reducers for complete finite-colour positive screens.

The routines use fixed-width little-endian records.  They never materialize a
global colour dictionary.  Oversized partitions are recursively split by
successive key bytes before an in-memory leaf sort.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

COUNT_RECORD_DTYPE: Final = np.dtype(
    [("key", "<u8"), ("support", "<u4"), ("active", "<u4"), ("mass", "<u8")]
)
SUMMARY_RECORD_DTYPE: Final = np.dtype(
    [
        ("key", "<u8"),
        ("support", "<u8"),
        ("mass", "<u8"),
        ("active", "<u4"),
        ("padding", "<u4"),
    ]
)
HISTOGRAM_RECORD_DTYPE: Final = np.dtype([("old", "<u8"), ("feature", "<u8"), ("delta", "<i8")])


class ExternalKappaError(RuntimeError):
    """A fixed-width, coverage, arithmetic, or leaf-memory contract failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExternalKappaError(message)


def external_leaf_memory_upper(
    *, count_leaf_bytes: int, histogram_leaf_bytes: int
) -> dict[str, int]:
    """Return conservative numeric-array peaks for the two leaf reducers."""

    _require(count_leaf_bytes > 0 and histogram_leaf_bytes > 0, "leaf bytes must be positive")
    count_records = (
        count_leaf_bytes + COUNT_RECORD_DTYPE.itemsize - 1
    ) // COUNT_RECORD_DTYPE.itemsize
    histogram_records = (
        histogram_leaf_bytes + HISTOGRAM_RECORD_DTYPE.itemsize - 1
    ) // HISTOGRAM_RECORD_DTYPE.itemsize
    # Count: one raw leaf, up to three simultaneous summary-shaped arrays
    # across the left/right reduction boundary, and six uint64 index/reduction
    # temporaries.  Histogram: one raw leaf, two record-shaped arrays, and five
    # uint64/bool/index temporaries.  These bounds deliberately overcount.
    count_upper = (
        count_leaf_bytes
        + 3 * count_records * SUMMARY_RECORD_DTYPE.itemsize
        + 6 * count_records * np.dtype("<u8").itemsize
    )
    histogram_upper = (
        histogram_leaf_bytes
        + 2 * histogram_records * HISTOGRAM_RECORD_DTYPE.itemsize
        + 5 * histogram_records * np.dtype("<u8").itemsize
    )
    return {
        "count_leaf_records_upper": count_records,
        "count_numeric_peak_upper_bytes": count_upper,
        "histogram_leaf_records_upper": histogram_records,
        "histogram_numeric_peak_upper_bytes": histogram_upper,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _append_partitioned(
    records: np.ndarray,
    buckets: np.ndarray,
    directory: Path,
    *,
    prefix: str,
) -> None:
    _require(records.ndim == 1 and buckets.shape == records.shape, "spill shape changed")
    if not len(records):
        return
    order = np.argsort(buckets, kind="stable")
    values = buckets[order]
    boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(order)]
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        bucket = int(values[start])
        with (directory / f"{prefix}{bucket:03d}.bin").open("ab") as destination:
            destination.write(records[order[start:stop]].tobytes(order="C"))


@dataclass(frozen=True, slots=True)
class CountSpill:
    directory: Path
    partitions: tuple[Path | None, ...]
    row_palette_records: int
    representative_mass: int
    weighted_mass: int
    partition_receipts: tuple[dict[str, int | str], ...]


def spill_row_counts(
    rows: np.ndarray,
    weights: np.ndarray,
    directory: Path,
    *,
    key_encoder: Callable[[np.ndarray], np.ndarray],
    progress: Callable[[int, int, int, int], None] | None = None,
) -> CountSpill:
    """Spill one aggregated record per ``(representative row, key)``."""

    values = np.asarray(rows)
    weights = np.asarray(weights)
    _require(values.ndim >= 2, "representative table must have at least two axes")
    row_count, columns = values.shape[:2]
    _require(weights.shape == (row_count,), "one weight is required per row")
    _require(weights.dtype.kind in "iu", "weights must be integral")
    directory.mkdir(parents=True, exist_ok=False)
    row_palette_records = 0
    representative_mass = 0
    weighted_mass = 0
    for row in range(row_count):
        keys = np.asarray(key_encoder(values[row]), dtype="<u8")
        _require(keys.shape == (columns,), "key encoder changed the row width")
        unique, multiplicities = np.unique(keys, return_counts=True)
        _require(
            int(multiplicities.max(initial=0)) <= np.iinfo(np.uint32).max,
            "support count exceeds u32",
        )
        records = np.empty(len(unique), dtype=COUNT_RECORD_DTYPE)
        records["key"] = unique
        records["support"] = multiplicities.astype("<u4")
        records["active"] = 1
        records["mass"] = multiplicities.astype(np.uint64) * np.uint64(weights[row])
        _append_partitioned(
            records,
            (unique & np.uint64(255)).astype(np.uint16),
            directory,
            prefix="p",
        )
        row_palette_records += len(records)
        representative_mass += int(multiplicities.astype(np.uint64).sum())
        weighted_mass += int(records["mass"].sum(dtype=np.uint64))
        if progress is not None:
            progress(row + 1, row_count, row_palette_records, weighted_mass)
    _require(representative_mass == row_count * columns, "representative mass changed")
    _require(weighted_mass == int(weights.astype(object).sum()) * columns, "weighted mass changed")
    partitions: list[Path | None] = []
    receipts = []
    for bucket in range(256):
        path = directory / f"p{bucket:03d}.bin"
        if not path.exists():
            partitions.append(None)
            continue
        _require(path.stat().st_size % COUNT_RECORD_DTYPE.itemsize == 0, "count spill truncated")
        partitions.append(path)
        receipts.append(
            {
                "bucket": bucket,
                "bytes": path.stat().st_size,
                "records": path.stat().st_size // COUNT_RECORD_DTYPE.itemsize,
                "file_sha256": _sha256(path),
            }
        )
    return CountSpill(
        directory=directory,
        partitions=tuple(partitions),
        row_palette_records=row_palette_records,
        representative_mass=representative_mass,
        weighted_mass=weighted_mass,
        partition_receipts=tuple(receipts),
    )


def _split_file(
    path: Path | None,
    directory: Path,
    *,
    dtype: np.dtype,
    key_hash: Callable[[np.ndarray], np.ndarray],
    shift: int,
) -> dict[int, Path]:
    if path is None or not path.exists():
        return {}
    _require(path.stat().st_size % dtype.itemsize == 0, "partition is truncated")
    output: dict[int, Path] = {}
    with path.open("rb") as source:
        while True:
            records = np.fromfile(source, dtype=dtype, count=max(1, 16 * 1024**2 // dtype.itemsize))
            if not len(records):
                break
            hashes = key_hash(records)
            buckets = ((hashes >> np.uint64(shift)) & np.uint64(255)).astype(np.uint16)
            order = np.argsort(buckets, kind="stable")
            values = buckets[order]
            boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(order)]
            for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
                bucket = int(values[start])
                target = output.setdefault(bucket, directory / f"p{bucket:03d}.bin")
                with target.open("ab") as destination:
                    destination.write(records[order[start:stop]].tobytes(order="C"))
    path.unlink()
    return output


def _count_leaves(
    left: Path | None,
    right: Path | None,
    *,
    shift: int,
    work: Path,
    leaf_bytes: int,
) -> list[tuple[Path | None, Path | None]]:
    left_bytes = 0 if left is None or not left.exists() else left.stat().st_size
    right_bytes = 0 if right is None or not right.exists() else right.stat().st_size
    if max(left_bytes, right_bytes) <= leaf_bytes:
        return [(left, right)]
    if shift >= 64:
        # All key bits have already been partitioned.  An oversized terminal
        # leaf therefore contains repeats of exactly one key and is reduced
        # by the streaming branch in ``_reduce_count_leaf``.
        return [(left, right)]
    left_dir = work / f"l{shift}_{uuid.uuid4().hex}"
    right_dir = work / f"r{shift}_{uuid.uuid4().hex}"
    left_dir.mkdir()
    right_dir.mkdir()

    def key_hash(records: np.ndarray) -> np.ndarray:
        return records["key"]

    left_parts = _split_file(
        left, left_dir, dtype=COUNT_RECORD_DTYPE, key_hash=key_hash, shift=shift
    )
    right_parts = _split_file(
        right, right_dir, dtype=COUNT_RECORD_DTYPE, key_hash=key_hash, shift=shift
    )
    output = []
    for bucket in sorted(set(left_parts) | set(right_parts)):
        output.extend(
            _count_leaves(
                left_parts.get(bucket),
                right_parts.get(bucket),
                shift=shift + 8,
                work=work,
                leaf_bytes=leaf_bytes,
            )
        )
    return output


def _reduce_count_leaf(path: Path | None, *, leaf_bytes: int) -> np.ndarray:
    if path is None or not path.exists():
        return np.empty(0, dtype=SUMMARY_RECORD_DTYPE)
    if path.stat().st_size > leaf_bytes:
        key: int | None = None
        support = 0
        mass = 0
        active = 0
        with path.open("rb") as source:
            while True:
                block = np.fromfile(source, dtype=COUNT_RECORD_DTYPE, count=500_000)
                if not len(block):
                    break
                block_keys = np.unique(block["key"])
                _require(len(block_keys) == 1, "oversized terminal count leaf has multiple keys")
                current = int(block_keys[0])
                _require(key is None or key == current, "terminal count key changed by block")
                key = current
                support += int(block["support"].astype(np.uint64).sum())
                mass += int(block["mass"].sum(dtype=np.uint64))
                active += int(block["active"].astype(np.uint64).sum())
        _require(key is not None, "oversized terminal count leaf is empty")
        output = np.zeros(1, dtype=SUMMARY_RECORD_DTYPE)
        output["key"] = key
        output["support"] = support
        output["mass"] = mass
        output["active"] = active
        return output
    records = np.fromfile(path, dtype=COUNT_RECORD_DTYPE)
    records.sort(order="key", kind="quicksort")
    starts = np.r_[0, np.flatnonzero(records["key"][1:] != records["key"][:-1]) + 1]
    output = np.zeros(len(starts), dtype=SUMMARY_RECORD_DTYPE)
    output["key"] = records["key"][starts]
    output["support"] = np.add.reduceat(records["support"].astype(np.uint64), starts)
    output["mass"] = np.add.reduceat(records["mass"], starts)
    active = np.add.reduceat(records["active"].astype(np.uint64), starts)
    _require(int(active.max(initial=0)) <= np.iinfo(np.uint32).max, "active count exceeds u32")
    output["active"] = active.astype("<u4")
    return output


@dataclass(frozen=True, slots=True)
class CountComparison:
    distinct_keys: int
    representative_mass_left: int
    representative_mass_right: int
    weighted_mass_left: int
    weighted_mass_right: int
    support_distribution_left: tuple[tuple[int, int], ...]
    support_distribution_right: tuple[tuple[int, int], ...]
    rare_records: tuple[dict[str, int], ...]
    mismatch: dict[str, int | str | bool] | None


def compare_count_spills(
    left: CountSpill,
    right: CountSpill,
    work: Path,
    *,
    rare_count: int,
    leaf_bytes: int,
    max_support_distribution_bins: int = 100_000,
    progress: Callable[[int, int], None] | None = None,
) -> CountComparison:
    """Exactly compare complete weighted palettes and retain global rare keys."""

    _require(rare_count > 0 and leaf_bytes >= COUNT_RECORD_DTYPE.itemsize, "invalid count limits")
    _require(max_support_distribution_bins > 0, "support-distribution cap must be positive")
    work.mkdir(parents=True, exist_ok=False)
    distinct = 0
    rep_mass = {"left": 0, "right": 0}
    weighted = {"left": 0, "right": 0}
    distributions = {"left": Counter(), "right": Counter()}
    candidates: list[tuple[tuple[int, int, int, int], dict[str, int]]] = []
    mismatch: dict[str, int | str | bool] | None = None
    try:
        for bucket in range(256):
            for left_leaf, right_leaf in _count_leaves(
                left.partitions[bucket],
                right.partitions[bucket],
                shift=8,
                work=work,
                leaf_bytes=leaf_bytes,
            ):
                left_summary = _reduce_count_leaf(left_leaf, leaf_bytes=leaf_bytes)
                right_summary = _reduce_count_leaf(right_leaf, leaf_bytes=leaf_bytes)
                if not np.array_equal(left_summary["key"], right_summary["key"]):
                    left_keys = left_summary["key"]
                    right_keys = right_summary["key"]
                    left_index = 0
                    right_index = 0
                    key = None
                    while left_index < len(left_keys) and right_index < len(right_keys):
                        left_key = int(left_keys[left_index])
                        right_key = int(right_keys[right_index])
                        if left_key == right_key:
                            left_index += 1
                            right_index += 1
                        else:
                            key = min(left_key, right_key)
                            break
                    if key is None:
                        if left_index < len(left_keys):
                            key = int(left_keys[left_index])
                        else:
                            key = int(right_keys[right_index])
                    mismatch = {
                        "kind": "palette",
                        "key": key,
                        "left_present": bool(np.any(left_keys == key)),
                        "right_present": bool(np.any(right_keys == key)),
                    }
                    break
                locations = np.flatnonzero(left_summary["mass"] != right_summary["mass"])
                if len(locations):
                    index = int(locations[0])
                    mismatch = {
                        "kind": "weighted_mass",
                        "key": int(left_summary["key"][index]),
                        "left_mass": int(left_summary["mass"][index]),
                        "right_mass": int(right_summary["mass"][index]),
                    }
                    break
                distinct += len(left_summary)
                for side, summary in (("left", left_summary), ("right", right_summary)):
                    rep_mass[side] += int(summary["support"].sum(dtype=np.uint64))
                    weighted[side] += int(summary["mass"].sum(dtype=np.uint64))
                    values, counts = np.unique(summary["support"], return_counts=True)
                    distributions[side].update(
                        {
                            int(value): int(count)
                            for value, count in zip(values, counts, strict=True)
                        }
                    )
                    _require(
                        len(distributions[side]) <= max_support_distribution_bins,
                        "support-distribution bin cap crossed",
                    )
                if len(left_summary):
                    maximum_support = np.maximum(left_summary["support"], right_summary["support"])
                    active_sum = left_summary["active"].astype(np.uint64) + right_summary[
                        "active"
                    ].astype(np.uint64)
                    order = np.lexsort(
                        (
                            left_summary["key"],
                            active_sum,
                            maximum_support,
                            left_summary["mass"],
                        )
                    )[:rare_count]
                    for index in order.tolist():
                        record = {
                            "key": int(left_summary["key"][index]),
                            "weighted_mass": int(left_summary["mass"][index]),
                            "left_support": int(left_summary["support"][index]),
                            "right_support": int(right_summary["support"][index]),
                            "left_active_rows": int(left_summary["active"][index]),
                            "right_active_rows": int(right_summary["active"][index]),
                        }
                        rank = (
                            record["weighted_mass"],
                            max(record["left_support"], record["right_support"]),
                            record["left_active_rows"] + record["right_active_rows"],
                            record["key"],
                        )
                        candidates.append((rank, record))
                del left_summary, right_summary
            if mismatch is not None:
                break
            if progress is not None:
                progress(bucket + 1, 256)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(left.directory, ignore_errors=True)
        shutil.rmtree(right.directory, ignore_errors=True)
    rare = tuple(item[1] for item in sorted(candidates, key=lambda item: item[0])[:rare_count])
    if mismatch is None:
        _require(len(rare) == rare_count, "palette has too few matched keys")
    return CountComparison(
        distinct_keys=distinct,
        representative_mass_left=rep_mass["left"],
        representative_mass_right=rep_mass["right"],
        weighted_mass_left=weighted["left"],
        weighted_mass_right=weighted["right"],
        support_distribution_left=tuple(sorted(distributions["left"].items())),
        support_distribution_right=tuple(sorted(distributions["right"].items())),
        rare_records=rare,
        mismatch=mismatch,
    )


def _pair_hash(records: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return records["old"] ^ (records["feature"] * np.uint64(0x9E3779B97F4A7C15))


def _old_hash(records: np.ndarray) -> np.ndarray:
    return records["old"]


def _feature_hash(records: np.ndarray) -> np.ndarray:
    return records["feature"]


class HistogramSpill:
    """Fixed-width signed histogram records partitioned by pair hash."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.records = 0
        self.absolute_delta_mass = 0

    def append(
        self,
        old: np.ndarray,
        feature: np.ndarray,
        coefficient: int,
    ) -> None:
        old = np.asarray(old, dtype="<u8")
        feature = np.asarray(feature, dtype="<u8")
        _require(old.ndim == 1 and feature.shape == old.shape, "histogram lanes differ")
        _require(type(coefficient) is int and coefficient != 0, "coefficient must be nonzero")
        order = np.lexsort((feature, old))
        sorted_old = old[order]
        sorted_feature = feature[order]
        starts = np.r_[
            0,
            np.flatnonzero(
                (sorted_old[1:] != sorted_old[:-1]) | (sorted_feature[1:] != sorted_feature[:-1])
            )
            + 1,
        ]
        stops = np.r_[starts[1:], len(old)]
        multiplicities = stops - starts
        records = np.empty(len(starts), dtype=HISTOGRAM_RECORD_DTYPE)
        records["old"] = sorted_old[starts]
        records["feature"] = sorted_feature[starts]
        records["delta"] = multiplicities.astype(np.int64) * coefficient
        buckets = (_pair_hash(records) & np.uint64(255)).astype(np.uint16)
        _append_partitioned(records, buckets, self.directory, prefix="p")
        self.records += len(old)
        self.absolute_delta_mass += len(old) * abs(coefficient)


def _histogram_leaves(path: Path, *, shift: int, work: Path, leaf_bytes: int) -> list[Path]:
    if path.stat().st_size <= leaf_bytes:
        return [path]
    if shift >= 192:
        # Pair hash, old key, and feature key have all been exhausted.  The
        # terminal file contains one repeated exact pair and is reduced in a
        # streaming branch below.
        return [path]
    directory = work / f"h{shift}_{uuid.uuid4().hex}"
    directory.mkdir()
    if shift < 64:
        key_hash = _pair_hash
        local_shift = shift
    elif shift < 128:
        key_hash = _old_hash
        local_shift = shift - 64
    else:
        key_hash = _feature_hash
        local_shift = shift - 128
    parts = _split_file(
        path,
        directory,
        dtype=HISTOGRAM_RECORD_DTYPE,
        key_hash=key_hash,
        shift=local_shift,
    )
    output = []
    for bucket in sorted(parts):
        output.extend(
            _histogram_leaves(parts[bucket], shift=shift + 8, work=work, leaf_bytes=leaf_bytes)
        )
    return output


def _reduce_histogram_leaf(path: Path, *, leaf_bytes: int) -> np.ndarray:
    if path.stat().st_size > leaf_bytes:
        pair: tuple[int, int] | None = None
        total = 0
        with path.open("rb") as source:
            while True:
                block = np.fromfile(source, dtype=HISTOGRAM_RECORD_DTYPE, count=500_000)
                if not len(block):
                    break
                pairs = np.unique(block[["old", "feature"]])
                _require(len(pairs) == 1, "oversized terminal histogram leaf has multiple pairs")
                current = (int(pairs["old"][0]), int(pairs["feature"][0]))
                _require(pair is None or pair == current, "terminal histogram pair changed")
                pair = current
                total += int(block["delta"].sum(dtype=np.int64))
        _require(pair is not None, "oversized terminal histogram leaf is empty")
        if total == 0:
            return np.empty(0, dtype=HISTOGRAM_RECORD_DTYPE)
        output = np.empty(1, dtype=HISTOGRAM_RECORD_DTYPE)
        output["old"] = pair[0]
        output["feature"] = pair[1]
        output["delta"] = total
        return output
    records = np.fromfile(path, dtype=HISTOGRAM_RECORD_DTYPE)
    records.sort(order=("old", "feature"), kind="quicksort")
    starts = np.r_[
        0,
        np.flatnonzero(
            (records["old"][1:] != records["old"][:-1])
            | (records["feature"][1:] != records["feature"][:-1])
        )
        + 1,
    ]
    sums = np.add.reduceat(records["delta"], starts)
    keep = sums != 0
    output = np.empty(int(np.count_nonzero(keep)), dtype=HISTOGRAM_RECORD_DTYPE)
    output["old"] = records["old"][starts[keep]]
    output["feature"] = records["feature"][starts[keep]]
    output["delta"] = sums[keep]
    return output


@dataclass(frozen=True, slots=True)
class HistogramReduction:
    input_records: int
    absolute_input_delta_mass: int
    nonzero_bins: int
    first_bin: tuple[int, int, int] | None
    output_path: Path | None
    output_sha256: str | None
    output_bytes: int


def reduce_histogram_spill(
    spill: HistogramSpill,
    output_path: Path,
    *,
    leaf_bytes: int,
) -> HistogramReduction:
    """Externally sort/reduce a signed pair histogram exactly."""

    _require(leaf_bytes >= HISTOGRAM_RECORD_DTYPE.itemsize, "invalid histogram leaf cap")
    work = spill.directory / "reduce"
    work.mkdir()
    temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.partial")
    nonzero = 0
    first: tuple[int, int, int] | None = None
    try:
        with temporary.open("wb") as destination:
            for bucket in range(256):
                path = spill.directory / f"p{bucket:03d}.bin"
                if not path.exists():
                    continue
                for leaf in _histogram_leaves(path, shift=8, work=work, leaf_bytes=leaf_bytes):
                    reduced = _reduce_histogram_leaf(leaf, leaf_bytes=leaf_bytes)
                    if len(reduced) and first is None:
                        first = tuple(int(reduced[name][0]) for name in ("old", "feature", "delta"))
                    destination.write(reduced.tobytes(order="C"))
                    nonzero += len(reduced)
        if nonzero:
            os.replace(temporary, output_path)
            digest = _sha256(output_path)
            path_value: Path | None = output_path
            size = output_path.stat().st_size
        else:
            temporary.unlink()
            digest = None
            path_value = None
            size = 0
    finally:
        shutil.rmtree(spill.directory, ignore_errors=True)
    return HistogramReduction(
        input_records=spill.records,
        absolute_input_delta_mass=spill.absolute_delta_mass,
        nonzero_bins=nonzero,
        first_bin=first,
        output_path=path_value,
        output_sha256=digest,
        output_bytes=size,
    )


__all__ = [
    "COUNT_RECORD_DTYPE",
    "CountComparison",
    "CountSpill",
    "ExternalKappaError",
    "HISTOGRAM_RECORD_DTYPE",
    "HistogramReduction",
    "HistogramSpill",
    "compare_count_spills",
    "external_leaf_memory_upper",
    "reduce_histogram_spill",
    "spill_row_counts",
]
