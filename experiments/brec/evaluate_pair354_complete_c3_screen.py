"""Production complete-support positive c3 screen for BREC pair 354.

This runner is fail-closed.  It first runs the source-only transporter oracle,
then builds a complete, side-specific representative table for the declared
three-lane uint16 coarsening ``kappa``.  It never uses the cross-mate
disagreement route.  Candidate colours are selected symmetrically from exact
complete weighted counts, and actual support/work totals are admitted before
any third-round contraction.

For each admitted colour ``b`` it compares the exact signed correction to the
common weighted histogram of ``(kappa(x,y), 0)`` induced by

    F_b(x,y) = sum_{z : kappa(x,z)=b} kappa(z,y)

with lane-wise reduction.  A nonzero exact histogram delta is a sound positive
literal-c3 separation certificate.  Equality of this finite bank is only an
inconclusive screen.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import shutil
import sys
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, Final

import numpy as np
import psutil

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.benchmarks.benchmark_line_pair_second_moment_native import (
    CompiledNativeSecondMoment,
    NativeSecondMomentLimits,
    evaluate_native_selected_fingerprints,
)
from experiments.brec.evaluate_pair354_q4_full_aut import _load_orbit_problem
from experiments.brec.evaluate_pair354_second_round_moments import (
    DEFAULT_BURNSIDE_TOP,
    _validate_inputs,
)
from experiments.brec.preflight_pair354_complete_c3_screen import (
    COARSENING_MODULI,
    COARSENING_SALTS,
    LINE_VERTICES,
    POINT_ORBITS,
    RAW_MODULI,
    REPRESENTATIVE_STATES,
    RSS_CAP_BYTES,
    SideTransport,
    coarsen_public_fingerprints,
    pack_mixed_radix,
    run_source_oracle,
)
from ilg_tower.external_kappa_screen import (
    COUNT_RECORD_DTYPE,
    HISTOGRAM_RECORD_DTYPE,
    CountSpill,
    HistogramSpill,
    compare_count_spills,
    external_leaf_memory_upper,
    reduce_histogram_spill,
    spill_row_counts,
)
from ilg_tower.line_pair_exact_c3 import _lifted_action
from ilg_tower.line_pair_second_round import (
    second_signature_fingerprint,
    sparse_second_round_signature,
)

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
OUTPUT_DIR: Final = Path("results/brec_pair354_complete_c3_screen_v1")
LEFT_NPZ: Final = Path(
    "results/brec_pair354_full_aut_burnside/artifacts/"
    "d31198c29d9c85026e69ad8b0ac4e71bdabf1147af36f6ec65f90d3d6ec5d2a5.npz"
)
RIGHT_NPZ: Final = Path(
    "results/brec_pair354_full_aut_burnside/artifacts/"
    "14ea703486598207cdd1da74cfcfe8611d390372b07782a936bed2099a99a374.npz"
)
TABLE_SHAPE: Final = (POINT_ORBITS, LINE_VERTICES, len(COARSENING_MODULI))
TABLE_BYTES: Final = REPRESENTATIVE_STATES * len(COARSENING_MODULI) * 2
CHUNK_COLUMNS: Final = 4_000
SELECTED_KEYS: Final = 10
MAX_TOTAL_SUPPORT_REFS: Final = 100_000
MAX_TOTAL_ACTIVE_ROWS: Final = 1_000
MAX_DENSE_ROW_LOOKUPS: Final = 5_000_000_000
KNOWN_PAIR_ORBITALS: Final = 100_668_625
COUNT_LEAF_BYTES: Final = 32 * 1024**2
HISTOGRAM_LEAF_BYTES: Final = 32 * 1024**2
MIN_FREE_BYTES: Final = 64 * 1024**3
NATIVE_MEMORY_BYTES: Final = 704 * 1024**2
SCHEMA: Final = "ilg-tower-pair354-complete-c3-positive-screen-v1"
TABLE_SCHEMA: Final = "ilg-tower-pair354-complete-kappa-table-v1"
SUMMARY_SCHEMA: Final = "ilg-tower-pair354-complete-kappa-summary-v1"
SOURCE_PATHS: Final = (
    "experiments/_provenance.py",
    "experiments/benchmarks/benchmark_line_pair_second_moment_native.py",
    "experiments/benchmarks/line_pair_second_moment_native.cpp",
    "experiments/benchmarks/line_pair_second_moment_native_api.hpp",
    "experiments/brec/evaluate_pair354_complete_c3_screen.py",
    "experiments/brec/evaluate_pair354_q4_full_aut.py",
    "experiments/brec/evaluate_pair354_second_round_moments.py",
    "experiments/brec/preflight_pair354_complete_c3_screen.py",
    "src/ilg_tower/line_pair_exact_c3.py",
    "src/ilg_tower/line_pair_second_round.py",
    "src/ilg_tower/external_kappa_screen.py",
)


class Pair354CompleteC3Error(RuntimeError):
    """A correctness, provenance, coverage, or resource gate failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Pair354CompleteC3Error(message)


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _tree_rss_bytes() -> int:
    process = psutil.Process(os.getpid())
    total = 0
    for item in [process, *process.children(recursive=True)]:
        with suppress(psutil.Error):
            total += int(item.memory_info().rss)
    return total


class ProcessTreeWatchdog:
    """Strict live self-plus-descendants RSS watchdog."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "starting"
        self._peak = 0
        self._samples = 0
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def __enter__(self) -> ProcessTreeWatchdog:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def update(self, stage: str) -> None:
        with self._lock:
            self._stage = stage
        self.check()

    def check(self) -> None:
        observed = _tree_rss_bytes()
        with self._lock:
            self._peak = max(self._peak, observed)
            self._samples += 1
        _require(observed < RSS_CAP_BYTES, f"process-tree RSS reached {observed:,}")

    def receipt(self) -> dict[str, Any]:
        with self._lock:
            return {
                "monitor": "self plus recursive live descendants; strict less-than cap",
                "cap_bytes": RSS_CAP_BYTES,
                "peak_sampled_bytes": self._peak,
                "samples": self._samples,
            }

    def _monitor(self) -> None:
        while not self._stop.wait(0.05):
            observed = _tree_rss_bytes()
            with self._lock:
                self._peak = max(self._peak, observed)
                self._samples += 1
                stage = self._stage
            if observed < RSS_CAP_BYTES:
                continue
            with suppress(Exception):
                atomic_write_json(
                    self.output_dir / "rss_emergency.json",
                    {
                        "schema": SCHEMA,
                        "status": "rss_watchdog_terminated",
                        "stage": stage,
                        "observed_tree_rss_bytes": observed,
                        "cap_bytes": RSS_CAP_BYTES,
                    },
                )
            os._exit(97)


def _contract() -> dict[str, Any]:
    leaf_memory = external_leaf_memory_upper(
        count_leaf_bytes=COUNT_LEAF_BYTES,
        histogram_leaf_bytes=HISTOGRAM_LEAF_BYTES,
    )
    count_spill_one_side = REPRESENTATIVE_STATES * COUNT_RECORD_DTYPE.itemsize
    count_disk_upper = 2 * TABLE_BYTES + 3 * count_spill_one_side
    histogram_spill_upper = (
        2
        * MAX_TOTAL_ACTIVE_ROWS
        * LINE_VERTICES
        * HISTOGRAM_RECORD_DTYPE.itemsize
    )
    histogram_disk_upper = 2 * TABLE_BYTES + 2 * histogram_spill_upper
    return {
        "schema": SCHEMA,
        "carrier_vertices": LINE_VERTICES,
        "point_orbits": POINT_ORBITS,
        "representative_states": REPRESENTATIVE_STATES,
        "raw_public_moduli": list(RAW_MODULI),
        "stored_kappa_moduli": list(COARSENING_MODULI),
        "stored_kappa_salts": list(COARSENING_SALTS),
        "stored_kappa_definition": (
            "splitmix64(losslessly-packed-public-fingerprint xor fixed salt) mod lane-prime"
        ),
        "stored_dtype": "<u2",
        "stored_shape": list(TABLE_SHAPE),
        "stored_bytes_per_side": TABLE_BYTES,
        "screen": (
            "exact weighted histogram of (kappa(x,y), "
            "sum_z 1[kappa(x,z)=b] kappa(z,y) mod lane-primes)"
        ),
        "selection": (
            "ten globally lowest weighted-mass kappa keys after exact complete "
            "side histograms match; symmetric tie-break by max support, total "
            "active rows, then numeric key"
        ),
        "support": "complete side-specific representative support; no routed D",
        "transport": "separate labels, actions, and q_z for each side",
        "conclusion": {
            "nonzero_delta": "sound positive literal-c3 separation",
            "zero_delta": "finite deterministic screen equality; inconclusive",
        },
        "external_leaf_bytes": {
            "count": COUNT_LEAF_BYTES,
            "histogram": HISTOGRAM_LEAF_BYTES,
        },
        "external_leaf_numeric_memory_upper": leaf_memory,
        "external_disk_upper_bytes": {
            "count_with_one_recursive_copy": count_disk_upper,
            "histogram_with_one_recursive_copy": histogram_disk_upper,
        },
        "free_space_gate_bytes": MIN_FREE_BYTES,
    }


def _load_problem() -> tuple[Any, dict[str, tuple[Any, Any]]]:
    burnside = _validate_inputs(
        DEFAULT_BURNSIDE_TOP,
        left_npz=LEFT_NPZ,
        right_npz=RIGHT_NPZ,
    )
    problems = {side: _load_orbit_problem(burnside.side(side)) for side in ("left", "right")}
    for side, (root, point_orbits) in problems.items():
        _require(root.edge_count == LINE_VERTICES, f"{side} carrier order changed")
        _require(
            point_orbits.orbit_count == POINT_ORBITS,
            f"{side} point-orbit count changed",
        )
    return burnside, problems


def _input_bindings(burnside: Any) -> dict[str, Any]:
    return {
        "burnside": burnside.binding(),
        "sides": {side: burnside.side(side).binding() for side in ("left", "right")},
    }


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _progress(
    output_dir: Path,
    *,
    stage: str,
    percent: float,
    detail: dict[str, Any] | None = None,
) -> None:
    record = {
        "schema": SCHEMA,
        "status": "running",
        "stage": stage,
        "percent": percent,
        "detail": detail or {},
        "timestamp": time.time(),
    }
    record["content_sha256"] = canonical_sha256(record)
    atomic_write_json(output_dir / "progress.json", record)
    print(json.dumps(record, sort_keys=True), flush=True)


def _build_table(
    *,
    side: str,
    root: Any,
    point_orbits: Any,
    compiled: CompiledNativeSecondMoment,
    output_dir: Path,
    source: dict[str, Any],
    inputs: dict[str, Any],
    contract: dict[str, Any],
    watchdog: ProcessTreeWatchdog,
) -> tuple[Path, dict[str, Any]]:
    partial = output_dir / f".{side}.{uuid.uuid4().hex}.kappa.partial"
    table = np.memmap(partial, mode="w+", dtype="<u2", shape=TABLE_SHAPE)
    _require(table.nbytes == TABLE_BYTES, "table allocation size changed")
    table.flush()
    table._mmap.close()
    del table
    coverage: list[tuple[int, int]] = []
    native_bindings: set[tuple[str, str]] = set()
    limits = NativeSecondMomentLimits(
        channels=len(RAW_MODULI),
        workers=8,
        memory_bytes=NATIVE_MEMORY_BYTES,
        max_rss_bytes=RSS_CAP_BYTES,
    )
    started = time.monotonic()
    try:
        for start in range(0, LINE_VERTICES, CHUNK_COLUMNS):
            stop = min(LINE_VERTICES, start + CHUNK_COLUMNS)
            watchdog.update(f"build-{side}-{start}-{stop}")
            result = evaluate_native_selected_fingerprints(
                root,
                point_orbits,
                np.arange(start, stop, dtype=np.uint32),
                compiled=compiled,
                limits=limits,
            )
            raw = result.fingerprints
            kappa = coarsen_public_fingerprints(raw)
            native_bindings.add(
                (
                    result.second_round.native_build_sha256,
                    result.second_round.config_sha256,
                )
            )
            del result, raw
            gc.collect()
            output = np.memmap(partial, mode="r+", dtype="<u2", shape=TABLE_SHAPE)
            output[:, start:stop, :] = kappa
            output.flush()
            output._mmap.close()
            del output, kappa
            gc.collect()
            coverage.append((start, stop))
            watchdog.check()
            base = 0.0 if side == "left" else 30.0
            _progress(
                output_dir,
                stage=f"build_{side}",
                percent=base + 30.0 * stop / LINE_VERTICES,
                detail={
                    "completed_columns": stop,
                    "total_columns": LINE_VERTICES,
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
        expected = [
            (start, min(LINE_VERTICES, start + CHUNK_COLUMNS))
            for start in range(0, LINE_VERTICES, CHUNK_COLUMNS)
        ]
        _require(coverage == expected, f"{side} chunk coverage is incomplete")
        _require(partial.stat().st_size == TABLE_BYTES, f"{side} table bytes changed")
        _require(len(native_bindings) == 1, f"{side} native binding changed by chunk")
        watchdog.update(f"hash-{side}-table")
        digest = _hash_file(partial)
        table_path = output_dir / f"{digest}.{side}.kappa.u16"
        os.replace(partial, table_path)
        native_build_sha, native_config_sha = next(iter(native_bindings))
        marker = {
            "schema": TABLE_SCHEMA,
            "status": "complete",
            "side": side,
            "source": source,
            "inputs": inputs,
            "contract_sha256": canonical_sha256(contract),
            "table_path": str(table_path.resolve()),
            "table_file_sha256": digest,
            "table_bytes": TABLE_BYTES,
            "table_dtype": "<u2",
            "table_shape": list(TABLE_SHAPE),
            "coverage": [list(item) for item in coverage],
            "coverage_sha256": canonical_sha256(coverage),
            "native_build_sha256": native_build_sha,
            "native_config_sha256": native_config_sha,
            "elapsed_seconds": time.monotonic() - started,
            "peak_process_rss_bytes": _peak_rss_bytes(),
            "watchdog": watchdog.receipt(),
        }
        marker["content_sha256"] = canonical_sha256(marker)
        atomic_write_json(output_dir / f"{side}_table.json", marker)
        return table_path, marker
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _count_table(
    *,
    side: str,
    table_path: Path,
    weights: np.ndarray,
    output_dir: Path,
    watchdog: ProcessTreeWatchdog,
) -> tuple[CountSpill, dict[str, Any]]:
    table = np.memmap(table_path, mode="r", dtype="<u2", shape=TABLE_SHAPE)
    started = time.monotonic()

    def progress(row: int, rows: int, records: int, weighted_mass: int) -> None:
        if row % 25 != 0 and row != rows:
            return
        watchdog.update(f"count-{side}-row-{row}")
        base = 60.0 if side == "left" else 65.0
        _progress(
            output_dir,
            stage=f"count_{side}",
            percent=base + 5.0 * row / rows,
            detail={
                "completed_rows": row,
                "total_rows": rows,
                "row_palette_records": records,
                "weighted_mass_so_far": weighted_mass,
                "elapsed_seconds": time.monotonic() - started,
            },
        )

    try:
        spill = spill_row_counts(
            table,
            weights,
            output_dir / f".{side}.{uuid.uuid4().hex}.count_spill",
            key_encoder=lambda row: pack_mixed_radix(row, COARSENING_MODULI),
            progress=progress,
        )
    finally:
        table._mmap.close()
        del table
    marker = {
        "schema": SUMMARY_SCHEMA,
        "side": side,
        "table_file_sha256": file_sha256(table_path),
        "row_palette_records": spill.row_palette_records,
        "representative_mass": spill.representative_mass,
        "weighted_mass": spill.weighted_mass,
        "partitions": list(spill.partition_receipts),
        "elapsed_seconds": time.monotonic() - started,
    }
    marker["content_sha256"] = canonical_sha256(marker)
    atomic_write_json(output_dir / f"{side}_count_spill.json", marker)
    return spill, marker


def _load_transport(path: Path) -> SideTransport:
    with np.load(path, allow_pickle=False) as archive:
        generators = np.asarray(archive["l3_full_generator_actions"], dtype=np.uint32)
        endpoints = np.asarray(archive["l4_vertex_endpoints_in_L3"], dtype=np.uint32)
        labels = np.asarray(archive["l4_orbit_labels"], dtype=np.uint32)
        representatives = np.asarray(archive["l4_orbit_representatives"], dtype=np.uint32)
        sizes = np.asarray(archive["l4_orbit_sizes"], dtype=np.uint32)
    l3_order = generators.shape[1]
    edge_keys = endpoints[:, 0].astype(np.uint64) * l3_order + endpoints[:, 1]
    actions = np.stack(
        [_lifted_action(action, endpoints, edge_keys, l3_order) for action in generators]
    )
    transport = SideTransport.build(actions)
    _require(np.array_equal(transport.labels, labels), "stored orbit labels changed")
    _require(
        np.array_equal(transport.representatives, representatives),
        "stored representatives changed",
    )
    _require(np.array_equal(transport.sizes, sizes), "stored orbit sizes changed")
    return transport


def _selected_supports(
    table: np.ndarray,
    selected_keys: list[int],
) -> dict[int, dict[int, np.ndarray]]:
    """Extract all selected complete supports in one table scan."""

    ordered = np.asarray(sorted(selected_keys), dtype="<u8")
    _require(len(np.unique(ordered)) == len(selected_keys), "selected keys repeat")
    output: dict[int, dict[int, np.ndarray]] = {key: {} for key in selected_keys}
    for outer in range(table.shape[0]):
        keys = pack_mixed_radix(np.asarray(table[outer]), COARSENING_MODULI)
        locations = np.searchsorted(ordered, keys)
        safe = np.minimum(locations, len(ordered) - 1)
        mask = (locations < len(ordered)) & (ordered[safe] == keys)
        columns = np.flatnonzero(mask)
        if not len(columns):
            continue
        matched = keys[columns]
        for key in np.unique(matched).tolist():
            output[int(key)][outer] = columns[matched == key].astype(np.uint32)
    return output


def _side_correction(
    *,
    side: str,
    table: np.ndarray,
    transport: SideTransport,
    selected_key: int,
    groups: dict[int, np.ndarray],
    side_sign: int,
    spill: HistogramSpill,
    watchdog: ProcessTreeWatchdog,
) -> int:
    moduli = np.asarray(COARSENING_MODULI, dtype=np.uint64)
    carrier = table.shape[1]
    dense_lookups = 0
    for outer, middles in groups.items():
        accumulator = np.zeros((carrier, len(COARSENING_MODULI)), dtype=np.uint64)
        for middle in middles.tolist():
            orbit = int(transport.labels[middle])
            inverse = transport.inverse_transporter(middle)
            accumulator += np.asarray(table[orbit, inverse], dtype=np.uint64)
            dense_lookups += carrier
        accumulator %= moduli
        old_keys = pack_mixed_radix(np.asarray(table[outer]), COARSENING_MODULI)
        feature_keys = pack_mixed_radix(accumulator, COARSENING_MODULI)
        zeros = np.zeros(carrier, dtype=np.uint64)
        coefficient = side_sign * int(transport.sizes[outer])
        spill.append(old_keys, feature_keys, coefficient)
        spill.append(old_keys, zeros, -coefficient)
        watchdog.update(f"screen-{side}-key-{selected_key}-outer-{outer}")
        del accumulator, old_keys, feature_keys, zeros
        gc.collect()
    return dense_lookups


def _scalar_kappa(root: Any, left: int, right: int) -> np.ndarray:
    signature = sparse_second_round_signature(root, left, right)
    raw = np.asarray(
        [
            second_signature_fingerprint(signature, modulus=modulus, channel=channel)
            for channel, modulus in enumerate(RAW_MODULI)
        ],
        dtype="<u4",
    )
    return coarsen_public_fingerprints(raw[None, :])[0]


def _independent_sample(
    *,
    side: str,
    root: Any,
    table: np.ndarray,
    transport: SideTransport,
    selected_key: int,
    groups: dict[int, np.ndarray],
) -> dict[str, Any]:
    outer = min(groups)
    outer_vertex = int(transport.representatives[outer])
    middles = groups[outer]
    carrier = root.edge_count
    targets = np.asarray([0, carrier // 2, carrier - 1], dtype=np.uint32)
    old_direct = np.stack([_scalar_kappa(root, outer_vertex, int(y)) for y in targets])
    old_table = np.asarray(table[outer, targets])
    _require(np.array_equal(old_direct, old_table), f"{side} scalar old-colour mismatch")
    feature_direct = np.zeros((len(targets), len(COARSENING_MODULI)), dtype=np.uint64)
    support_checks = []
    for middle in middles.tolist():
        support_value = _scalar_kappa(root, outer_vertex, middle)
        _require(
            int(pack_mixed_radix(support_value[None, :], COARSENING_MODULI)[0]) == selected_key,
            f"{side} scalar support mismatch",
        )
        support_checks.append(middle)
        for index, target in enumerate(targets.tolist()):
            feature_direct[index] += _scalar_kappa(root, middle, target)
    feature_direct %= np.asarray(COARSENING_MODULI, dtype=np.uint64)
    feature_table = np.zeros_like(feature_direct)
    for middle in middles.tolist():
        orbit = int(transport.labels[middle])
        inverse = transport.inverse_transporter(middle)
        feature_table += np.asarray(table[orbit, inverse[targets]], dtype=np.uint64)
    feature_table %= np.asarray(COARSENING_MODULI, dtype=np.uint64)
    _require(
        np.array_equal(feature_direct, feature_table),
        f"{side} scalar transported feature mismatch",
    )
    return {
        "side": side,
        "outer_representative_row": outer,
        "outer_representative_vertex": outer_vertex,
        "middle_count": len(middles),
        "middle_vertices": support_checks,
        "target_vertices": targets.tolist(),
        "old_kappa": old_direct.tolist(),
        "feature_kappa": feature_direct.tolist(),
    }


def run(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _require(
        shutil.disk_usage(output_dir).free > MIN_FREE_BYTES,
        "free-space gate requires more than 64 GiB",
    )
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    contract = _contract()
    _require(
        max(contract["external_disk_upper_bytes"].values()) < MIN_FREE_BYTES,
        "declared free-space gate is below the external-spill upper bound",
    )
    _require(
        max(contract["external_leaf_numeric_memory_upper"].values())
        + 128 * 1024**2
        < RSS_CAP_BYTES,
        "external leaf numeric peak plus orchestration reserve reaches RSS cap",
    )
    oracle = run_source_oracle()
    _require(oracle["status"] == "passed", "source-only oracle failed")
    burnside, problems = _load_problem()
    inputs = _input_bindings(burnside)
    started = time.monotonic()
    with ProcessTreeWatchdog(output_dir) as watchdog:
        watchdog.update("source-oracle-passed")
        _progress(output_dir, stage="oracle", percent=0.0, detail=oracle)
        with CompiledNativeSecondMoment() as compiled:
            table_paths: dict[str, Path] = {}
            table_markers: dict[str, dict[str, Any]] = {}
            for side in ("left", "right"):
                table_path, marker = _build_table(
                    side=side,
                    root=problems[side][0],
                    point_orbits=problems[side][1],
                    compiled=compiled,
                    output_dir=output_dir,
                    source=source,
                    inputs=inputs,
                    contract=contract,
                    watchdog=watchdog,
                )
                table_paths[side] = table_path
                table_markers[side] = marker
        spills: dict[str, CountSpill] = {}
        summary_markers: dict[str, dict[str, Any]] = {}
        for side in ("left", "right"):
            spill, marker = _count_table(
                side=side,
                table_path=table_paths[side],
                weights=np.asarray(problems[side][1].sizes, dtype=np.uint64),
                output_dir=output_dir,
                watchdog=watchdog,
            )
            spills[side] = spill
            summary_markers[side] = marker
        comparison = compare_count_spills(
            spills["left"],
            spills["right"],
            output_dir / f".count_compare.{uuid.uuid4().hex}",
            rare_count=SELECTED_KEYS,
            leaf_bytes=COUNT_LEAF_BYTES,
            progress=lambda completed, total: watchdog.update(
                f"compare-count-partitions-{completed}-{total}"
            ),
        )
        selected_records = list(comparison.rare_records)
        selected_map = {record["key"]: record for record in selected_records}
        selected = [record["key"] for record in selected_records]
        c2_witness = comparison.mismatch
        count_comparison = {
            "schema": SUMMARY_SCHEMA,
            "complete": c2_witness is None,
            "distinct_kappa_keys": comparison.distinct_keys,
            "known_pair_orbitals": KNOWN_PAIR_ORBITALS,
            "equals_known_pair_orbitals": c2_witness is None
            and comparison.distinct_keys == KNOWN_PAIR_ORBITALS,
            "coarsened_stability_caveat": (
                "matching the pair-orbital count is only an indication; "
                "literal-key injectivity is not certified"
            ),
            "representative_mass": {
                "left": comparison.representative_mass_left,
                "right": comparison.representative_mass_right,
            },
            "weighted_mass": {
                "left": comparison.weighted_mass_left,
                "right": comparison.weighted_mass_right,
            },
            "support_distribution": {
                "left": [list(item) for item in comparison.support_distribution_left],
                "right": [list(item) for item in comparison.support_distribution_right],
            },
            "selected_records": selected_records,
            "c2_witness": c2_witness,
        }
        count_comparison["support_distribution_sha256"] = canonical_sha256(
            count_comparison["support_distribution"]
        )
        count_comparison["content_sha256"] = canonical_sha256(count_comparison)
        atomic_write_json(output_dir / "complete_count_comparison.json", count_comparison)
        if c2_witness is not None:
            conclusion = "literal-c2-separated-by-complete-kappa-mass"
            witness = c2_witness
            screen_results: list[dict[str, Any]] = []
            admission: dict[str, Any] = {}
        else:
            _require(
                comparison.representative_mass_left
                == comparison.representative_mass_right
                == REPRESENTATIVE_STATES,
                "complete count representative mass changed",
            )
            _require(
                comparison.weighted_mass_left == comparison.weighted_mass_right == LINE_VERTICES**2,
                "complete count weighted mass changed",
            )
            total_support = sum(
                record["left_support"] + record["right_support"] for record in selected_records
            )
            total_active = sum(
                record["left_active_rows"] + record["right_active_rows"]
                for record in selected_records
            )
            dense_work = total_support * LINE_VERTICES
            histogram_records = 2 * total_active * LINE_VERTICES
            admission = {
                "selected_keys": selected,
                "per_key": selected_records,
                "total_support_references": total_support,
                "total_active_rows": total_active,
                "dense_row_lookups": dense_work,
                "exact_signed_histogram_records_upper": histogram_records,
                "caps": {
                    "support_references": MAX_TOTAL_SUPPORT_REFS,
                    "active_rows": MAX_TOTAL_ACTIVE_ROWS,
                    "dense_row_lookups": MAX_DENSE_ROW_LOOKUPS,
                },
            }
            _require(total_support <= MAX_TOTAL_SUPPORT_REFS, "support admission failed")
            _require(total_active <= MAX_TOTAL_ACTIVE_ROWS, "active-row admission failed")
            _require(dense_work <= MAX_DENSE_ROW_LOOKUPS, "lookup admission failed")
            admission["admitted"] = True
            admission["content_sha256"] = canonical_sha256(admission)
            atomic_write_json(output_dir / "admission.json", admission)
            _progress(output_dir, stage="admitted", percent=70.0, detail=admission)

            transports = {
                "left": _load_transport(LEFT_NPZ),
                "right": _load_transport(RIGHT_NPZ),
            }
            tables = {
                side: np.memmap(table_paths[side], mode="r", dtype="<u2", shape=TABLE_SHAPE)
                for side in ("left", "right")
            }
            supports = {
                side: _selected_supports(tables[side], selected)
                for side in ("left", "right")
            }
            for expected in selected_records:
                key = expected["key"]
                _require(
                    sum(len(values) for values in supports["left"][key].values())
                    == expected["left_support"]
                    and sum(len(values) for values in supports["right"][key].values())
                    == expected["right_support"],
                    "one-pass selected support differs from complete count",
                )
            screen_results = []
            witness = None
            conclusion = "equal-complete-support-screen-inconclusive"
            try:
                for position, key in enumerate(selected):
                    histogram_spill = HistogramSpill(output_dir / f".hist.{key}.{uuid.uuid4().hex}")
                    groups_by_side: dict[str, dict[int, np.ndarray]] = {}
                    work_by_side: dict[str, int] = {}
                    for side, sign in (("left", 1), ("right", -1)):
                        groups = supports[side][key]
                        work = _side_correction(
                            side=side,
                            table=tables[side],
                            transport=transports[side],
                            selected_key=key,
                            groups=groups,
                            side_sign=sign,
                            spill=histogram_spill,
                            watchdog=watchdog,
                        )
                        groups_by_side[side] = groups
                        work_by_side[side] = work
                    reduction = reduce_histogram_spill(
                        histogram_spill,
                        output_dir / f"key_{key}.signed_delta.bin",
                        leaf_bytes=HISTOGRAM_LEAF_BYTES,
                    )
                    expected = selected_map[key]
                    record = {
                        "key": key,
                        "weighted_mass": expected["weighted_mass"],
                        "left_support": sum(len(v) for v in groups_by_side["left"].values()),
                        "right_support": sum(len(v) for v in groups_by_side["right"].values()),
                        "left_active_rows": len(groups_by_side["left"]),
                        "right_active_rows": len(groups_by_side["right"]),
                        "left_dense_row_lookups": work_by_side["left"],
                        "right_dense_row_lookups": work_by_side["right"],
                        "external_histogram_input_records": reduction.input_records,
                        "external_histogram_absolute_input_delta_mass": (
                            reduction.absolute_input_delta_mass
                        ),
                        "nonzero_exact_delta_bins": reduction.nonzero_bins,
                        "equal": reduction.nonzero_bins == 0,
                    }
                    _require(
                        record["left_support"] == expected["left_support"]
                        and record["right_support"] == expected["right_support"],
                        "screen support differs from complete count pass",
                    )
                    _require(
                        record["left_active_rows"] == expected["left_active_rows"]
                        and record["right_active_rows"] == expected["right_active_rows"],
                        "screen active rows differ from complete count pass",
                    )
                    screen_results.append(record)
                    if reduction.nonzero_bins:
                        _require(reduction.output_path is not None, "witness path is missing")
                        target = output_dir / f"{reduction.output_sha256}.witness.bin"
                        os.replace(reduction.output_path, target)
                        witness = {
                            "selected_key": key,
                            "nonzero_bins": reduction.nonzero_bins,
                            "first_bin": list(reduction.first_bin or ()),
                            "path": str(target.resolve()),
                            "file_sha256": reduction.output_sha256,
                            "bytes": reduction.output_bytes,
                            "record_dtype": "<u8 old, <u8 feature, <i8 delta",
                        }
                        witness["independent_scalar_samples"] = [
                            _independent_sample(
                                side=side,
                                root=problems[side][0],
                                table=tables[side],
                                transport=transports[side],
                                selected_key=key,
                                groups=groups_by_side[side],
                            )
                            for side in ("left", "right")
                        ]
                        conclusion = "literal-c3-separated-by-complete-support-screen"
                        break
                    _progress(
                        output_dir,
                        stage="screen",
                        percent=70.0 + 30.0 * (position + 1) / SELECTED_KEYS,
                        detail={
                            "completed_keys": position + 1,
                            "total_keys": SELECTED_KEYS,
                            "last_result": record,
                        },
                    )
            finally:
                for table in tables.values():
                    table._mmap.close()
        watchdog.update("terminal")
        terminal = {
            "schema": SCHEMA,
            "status": "complete",
            "conclusion": conclusion,
            "source": source,
            "inputs": inputs,
            "contract": contract,
            "contract_sha256": canonical_sha256(contract),
            "source_oracle": oracle,
            "tables": table_markers,
            "summaries": summary_markers,
            "complete_count_comparison": count_comparison,
            "admission": admission,
            "screen_results": screen_results,
            "witness": witness,
            "elapsed_seconds": time.monotonic() - started,
            "peak_process_rss_bytes": _peak_rss_bytes(),
            "watchdog": watchdog.receipt(),
            "runtime": runtime_metadata(),
        }
        terminal["content_sha256"] = canonical_sha256(terminal)
        atomic_write_json(output_dir / "pair_000354.json", terminal)
        _progress(output_dir, stage="complete", percent=100.0, detail={"conclusion": conclusion})
        return terminal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
