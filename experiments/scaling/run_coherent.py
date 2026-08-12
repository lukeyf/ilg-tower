"""Calibrate the two exact coherent pair-refinement kernels.

Every declared carrier order ``N`` and incoming palette size ``C`` is run
through both forced backends on the same seeded pair of color matrices.  The
runner validates equality of the resulting *joint partitions* up to color
renaming before reporting timings.  Measurements are local calibration data,
not asymptotic or cross-machine performance claims.
"""

from __future__ import annotations

import argparse
import statistics
import struct
import time
import tomllib
from collections import defaultdict
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    runtime_metadata,
    source_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-coherent-scaling-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/scaling/run_coherent.py",
    "src/ilg_tower/coherent.py",
)
CONFIG_KEYS = {
    "schema_version",
    "experiment_id",
    "orders",
    "color_counts",
    "row_chunk_size",
    "accumulator",
    "adaptive_count_color_limit",
    "max_signature_bytes",
    "warmup",
    "repeats",
    "seed",
    "output",
}


def _integer(name: str, value: object, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _integer_grid(name: str, value: object, *, minimum: int) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(item) is not int or item < minimum for item in value)
    ):
        raise ValueError(f"{name} must be a nonempty integer array >= {minimum}")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")
    return value


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    if set(raw) != CONFIG_KEYS:
        raise ValueError(
            f"coherent scaling config keys must be exactly {sorted(CONFIG_KEYS)}, got {sorted(raw)}"
        )
    if raw["schema_version"] != 1:
        raise ValueError("unsupported coherent scaling config schema")
    if not isinstance(raw["experiment_id"], str) or not raw["experiment_id"]:
        raise ValueError("experiment_id must be a nonempty string")
    orders = _integer_grid("orders", raw["orders"], minimum=1)
    color_counts = _integer_grid("color_counts", raw["color_counts"], minimum=1)
    _integer("row_chunk_size", raw["row_chunk_size"], minimum=1)
    _integer(
        "adaptive_count_color_limit",
        raw["adaptive_count_color_limit"],
        minimum=0,
    )
    _integer("max_signature_bytes", raw["max_signature_bytes"], minimum=1)
    _integer("warmup", raw["warmup"], minimum=0)
    _integer("repeats", raw["repeats"], minimum=1)
    _integer("seed", raw["seed"], minimum=0)
    if raw["accumulator"] not in {"auto", "float64", "uint64"}:
        raise ValueError("accumulator must be auto, float64, or uint64")
    if not isinstance(raw["output"], str) or not raw["output"]:
        raise ValueError("output must be a nonempty path string")
    # Every declared palette is realized, rather than merely passed as a
    # larger unused upper bound, in each jointly generated benchmark case.
    if max(color_counts) > 2 * min(orders) ** 2:
        raise ValueError("every color_count must fit in the two N-by-N input matrices")
    return raw


def _case_matrices(
    order: int,
    color_count: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two deterministic matrices whose joint palette is exactly C."""

    sequence = np.random.SeedSequence([seed, order, color_count])
    rng = np.random.Generator(np.random.PCG64(sequence))
    matrices = rng.integers(
        0,
        color_count,
        size=(2, order, order),
        dtype=np.uint64,
    )
    positions = rng.permutation(2 * order * order)[:color_count]
    flat = matrices.reshape(-1)
    flat[positions] = np.arange(color_count, dtype=np.uint64)
    return matrices[0].copy(), matrices[1].copy()


def _same_joint_partition(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
) -> bool:
    """Test equality of joint partitions without comparing numeric color IDs."""

    if len(left) != len(right):
        return False
    if any(a.shape != b.shape for a, b in zip(left, right, strict=True)):
        return False
    left_to_right: dict[int, int] = {}
    right_to_left: dict[int, int] = {}
    for left_matrix, right_matrix in zip(left, right, strict=True):
        for left_color, right_color in zip(
            left_matrix.reshape(-1),
            right_matrix.reshape(-1),
            strict=True,
        ):
            left_value = int(left_color)
            right_value = int(right_color)
            if left_to_right.setdefault(left_value, right_value) != right_value:
                return False
            if right_to_left.setdefault(right_value, left_value) != left_value:
                return False
    return True


def _partition_sha256(matrices: Sequence[np.ndarray]) -> str:
    """Hash the joint partition canonically under arbitrary color renaming."""

    digest = sha256()
    canonical: dict[int, int] = {}
    next_color = 0
    for matrix in matrices:
        digest.update(struct.pack("<QQ", matrix.shape[0], matrix.shape[1]))
        relabeled = np.empty(matrix.size, dtype="<u8")
        for index, value in enumerate(matrix.reshape(-1)):
            color = int(value)
            if color not in canonical:
                canonical[color] = next_color
                next_color += 1
            relabeled[index] = canonical[color]
        digest.update(relabeled.tobytes())
    return digest.hexdigest()


def _input_sha256(matrices: Sequence[np.ndarray]) -> str:
    digest = sha256()
    for matrix in matrices:
        normalized = np.asarray(matrix, dtype="<u8")
        digest.update(struct.pack("<QQ", normalized.shape[0], normalized.shape[1]))
        digest.update(normalized.tobytes())
    return digest.hexdigest()


def _timed(
    operation: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
) -> tuple[Any, dict[str, float | int | list[float]]]:
    for _ in range(warmup):
        operation()
    samples: list[float] = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append(time.perf_counter() - started)
    return result, {
        "clock": "time.perf_counter",
        "warmup_iterations": warmup,
        "measured_iterations": repeats,
        "median_seconds": statistics.median(samples),
        "minimum_seconds": min(samples),
        "samples_seconds": samples,
    }


def _count_itemsize(order: int) -> int:
    if order <= np.iinfo(np.uint8).max:
        return 1
    if order <= np.iinfo(np.uint16).max:
        return 2
    if order <= np.iinfo(np.uint32).max:
        return 4
    return 8


def _workspace_telemetry(
    *,
    backend: str,
    order: int,
    color_count: int,
    row_chunk_size: int,
    accumulator: str | None,
    unique_signature_bytes: int,
) -> dict[str, Any]:
    """Return implementation-derived payload proxies, not process RSS."""

    input_bytes = 2 * order**2 * np.dtype(np.uint64).itemsize
    output_bytes = input_bytes
    common = {
        "scope": "numeric payload proxy; excludes Python dictionary/object overhead",
        "joint_input_color_bytes": input_bytes,
        "joint_output_color_bytes": output_bytes,
        "unique_signature_bytes": unique_signature_bytes,
    }
    if backend == "count":
        chunk_rows = min(order, row_chunk_size)
        count_bytes = _count_itemsize(order)
        accumulator_bytes = np.dtype(np.float64 if accumulator == "float64" else np.uint64).itemsize
        indicator_bytes = color_count * order**2 * accumulator_bytes
        marginal_bytes = 2 * order * color_count * np.dtype(np.uint64).itemsize
        count_chunk_bytes = chunk_rows * order * color_count**2 * count_bytes
        product_bytes = max(0, color_count - 1) * chunk_rows * order * accumulator_bytes
        return {
            **common,
            "row_chunk_size_effective": chunk_rows,
            "count_item_bytes": count_bytes,
            "indicator_plane_bytes_per_graph": indicator_bytes,
            "marginal_bytes_per_graph": marginal_bytes,
            "count_table_chunk_bytes": count_chunk_bytes,
            "one_gemm_product_bytes": product_bytes,
            "interior_color_pair_products": max(0, color_count - 1) ** 2,
            "stacked_gemm_calls_per_graph": max(0, color_count - 1),
            "numeric_payload_proxy_bytes": (
                input_bytes
                + output_bytes
                + indicator_bytes
                + marginal_bytes
                + count_chunk_bytes
                + product_bytes
            ),
        }

    packed_item_bytes = 4 if color_count**2 <= np.iinfo(np.uint32).max else 8
    if color_count**2 > np.iinfo(np.uint64).max:
        packed_item_bytes = 16
    message_bytes = order * np.dtype(np.uint64).itemsize
    return {
        **common,
        "sorted_message_work_bytes_per_state": message_bytes,
        "signature_payload_bytes_per_state": order * packed_item_bytes,
        "packed_message_item_bytes": packed_item_bytes,
        "numeric_payload_proxy_bytes": input_bytes + output_bytes + message_bytes,
    }


def _route_record(
    result: Any,
    timing: dict[str, Any],
    *,
    order: int,
    color_count: int,
    row_chunk_size: int,
) -> dict[str, Any]:
    partition_sha = _partition_sha256(result.colors)
    return {
        "selected_backend": result.backend,
        "incoming_color_count": result.incoming_color_count,
        "output_color_count": result.color_count,
        "accumulator": result.accumulator,
        "row_chunk_size": result.row_chunk_size,
        "library_estimated_workspace_bytes": result.estimated_workspace_bytes,
        "route_reason": result.route_reason,
        "partition_sha256": partition_sha,
        "unique_signature_bytes": result.unique_signature_bytes,
        "signature_bytes_per_unique_color": (
            result.unique_signature_bytes / result.color_count if result.color_count else 0.0
        ),
        "timing": timing,
        "workspace": _workspace_telemetry(
            backend=result.backend,
            order=order,
            color_count=color_count,
            row_chunk_size=row_chunk_size,
            accumulator=result.accumulator,
            unique_signature_bytes=result.unique_signature_bytes,
        ),
    }


def _calibration_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[int(record["incoming_color_count"])].append(record)

    color_rows: list[dict[str, Any]] = []
    recommended_limit = 0
    prefix_open = True
    for color_count in sorted(grouped):
        rows = grouped[color_count]
        speedups = [float(row["calibration"]["count_speedup_over_multiset"]) for row in rows]
        median_speedup = statistics.median(speedups)
        count_wins = sum(value > 1.0 for value in speedups)
        color_rows.append(
            {
                "incoming_color_count": color_count,
                "orders": sorted(int(row["order"]) for row in rows),
                "median_count_speedup_over_multiset": median_speedup,
                "count_faster_cases": count_wins,
                "multiset_faster_or_tied_cases": len(rows) - count_wins,
            }
        )
        if prefix_open and median_speedup >= 1.0:
            recommended_limit = color_count
        else:
            prefix_open = False

    return {
        "scope": "hardware-specific observed grid; not a complexity theorem",
        "threshold_method": (
            "largest tested prefix of increasing C whose median across declared N "
            "does not favor multiset"
        ),
        "recommended_count_color_limit_on_tested_grid": recommended_limit,
        "by_incoming_color_count": color_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/coherent_scaling.toml"),
    )
    parser.add_argument("--output", type=Path, help="Override the config output path.")
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    output = args.output or Path(config["output"])

    from ilg_tower.coherent import PairKernelConfig, refine_joint_pair_round, select_pair_backend

    count_config = PairKernelConfig(
        backend="count",
        row_chunk_size=config["row_chunk_size"],
        accumulator=config["accumulator"],
        max_signature_bytes=config["max_signature_bytes"],
    )
    multiset_config = PairKernelConfig(
        backend="multiset",
        max_signature_bytes=config["max_signature_bytes"],
    )
    adaptive_config = PairKernelConfig(
        backend="adaptive",
        count_color_limit=config["adaptive_count_color_limit"],
        row_chunk_size=config["row_chunk_size"],
        accumulator=config["accumulator"],
        max_signature_bytes=config["max_signature_bytes"],
    )

    started_all = time.perf_counter()
    records: list[dict[str, Any]] = []
    for order in config["orders"]:
        for color_count in config["color_counts"]:
            matrices = _case_matrices(order, color_count, seed=config["seed"])
            observed_palette = len(
                {int(value) for matrix in matrices for value in matrix.reshape(-1)}
            )
            if observed_palette != color_count:
                raise AssertionError("seeded benchmark input did not realize its declared palette")

            count_result, count_timing = _timed(
                lambda matrices=matrices, color_count=color_count: refine_joint_pair_round(
                    matrices,
                    color_count,
                    config=count_config,
                ),
                warmup=config["warmup"],
                repeats=config["repeats"],
            )
            multiset_result, multiset_timing = _timed(
                lambda matrices=matrices, color_count=color_count: refine_joint_pair_round(
                    matrices,
                    color_count,
                    config=multiset_config,
                ),
                warmup=config["warmup"],
                repeats=config["repeats"],
            )
            if count_result is None or multiset_result is None:  # pragma: no cover
                raise AssertionError("the timing loop produced no result")
            same_partition = _same_joint_partition(
                count_result.colors,
                multiset_result.colors,
            )
            if not same_partition or count_result.color_count != multiset_result.color_count:
                raise AssertionError(
                    f"count/multiset partition mismatch for N={order}, C={color_count}"
                )

            count_record = _route_record(
                count_result,
                count_timing,
                order=order,
                color_count=color_count,
                row_chunk_size=config["row_chunk_size"],
            )
            multiset_record = _route_record(
                multiset_result,
                multiset_timing,
                order=order,
                color_count=color_count,
                row_chunk_size=config["row_chunk_size"],
            )
            count_median = float(count_timing["median_seconds"])
            multiset_median = float(multiset_timing["median_seconds"])
            winner = "count" if count_median < multiset_median else "multiset"
            adaptive_route = select_pair_backend(color_count, adaptive_config)
            records.append(
                {
                    "order": order,
                    "incoming_color_count": color_count,
                    "observed_input_color_count": observed_palette,
                    "seed_material": [config["seed"], order, color_count],
                    "input_sha256": _input_sha256(matrices),
                    "joint_partition_equal": same_partition,
                    "joint_partition_sha256": count_record["partition_sha256"],
                    "routes": {
                        "count": count_record,
                        "multiset": multiset_record,
                    },
                    "calibration": {
                        "measured_median_winner": winner,
                        "count_speedup_over_multiset": multiset_median / count_median,
                        "adaptive_selected_backend": adaptive_route,
                        "adaptive_matches_measured_winner": adaptive_route == winner,
                    },
                }
            )

    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    payload = {
        "schema": SCHEMA,
        "config": config,
        "config_sha256": canonical_sha256(config),
        "source": source,
        "source_sha256": source["sha256"],
        "runtime": {**runtime_metadata(), "numpy": np.__version__},
        "benchmark_contract": {
            "timing_scope": "one complete exact joint pair-refinement round",
            "correctness": "joint partition equality up to bijective color renaming",
            "input": "two seeded N-by-N uint64 matrices realizing every declared color",
            "route_order": ["count", "multiset"],
        },
        "elapsed_seconds": time.perf_counter() - started_all,
        "calibration": _calibration_summary(records),
        "records": records,
    }
    atomic_write_json(output, payload)
    print(f"wrote {len(records)} coherent-kernel scaling records to {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
