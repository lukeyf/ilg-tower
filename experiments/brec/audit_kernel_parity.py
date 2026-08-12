"""Audit exact pair-kernel parity on a bounded, pinned BREC selection.

The BREC artifact is not vendored.  The command rejects any artifact whose
SHA-256 differs from the digest in the strict configuration.  At each
requested line depth it runs four exact schedules from one joint atomic
coloring: forced multiset, forced count, and alternating schedules with both
starting phases.  Partitions are compared after every round up to a bijective
renaming of joint colors.

Forced-count work is preflighted conservatively.  A carrier/round that exceeds
the declared state, palette, workspace, or signature-payload bound is recorded
as skipped before the count allocation is attempted; it is never silently
replaced by another backend.
"""

from __future__ import annotations

import argparse
import struct
import time
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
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
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
    verify_brec_artifact,
)
from ilg_tower.coherent import (
    PairKernelConfig,
    PairSignatureLimitError,
    estimate_pair_workspace_bytes,
    refine_joint_pair_round,
)
from ilg_tower.exact import _initial_colors
from ilg_tower.graphs import (
    GraphResourceError,
    IndexedGraph,
    LineGraphLimits,
    line_graph_once,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-kernel-parity-v1"
DEFAULT_CONFIG = Path("configs/brec_kernel_parity.toml")
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_kernel_parity.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/coherent.py",
    "src/ilg_tower/exact.py",
)
CONFIG_KEYS = {
    "schema_version",
    "experiment_id",
    "brec_path",
    "brec_sha256",
    "indices",
    "depths",
    "max_rounds",
    "max_carrier_vertices",
    "max_line_edges",
    "max_pair_states",
    "max_forced_count_colors",
    "max_count_workspace_bytes",
    "max_signature_bytes",
    "row_chunk_size",
    "accumulator",
    "minimum_fully_passed_pairs",
    "output",
}
SCHEDULES = (
    "forced_multiset",
    "forced_count",
    "alternating_count_first",
    "alternating_multiset_first",
)


class InfeasibleParityCase(RuntimeError):
    """A forced-count parity case exceeds an explicit preflight bound."""


class KernelParityMismatch(RuntimeError):
    """Two exact schedules induce different joint partitions."""


def _integer(name: str, value: object, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _integer_array(
    name: str,
    value: object,
    *,
    minimum: int,
    maximum: int | None = None,
) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty integer array")
    if any(type(item) is not int or item < minimum for item in value):
        raise ValueError(f"{name} entries must be integers >= {minimum}")
    if maximum is not None and any(item > maximum for item in value):
        raise ValueError(f"{name} entries must be <= {maximum}")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")
    return value


def validate_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the strict parity-audit configuration."""

    config = dict(raw)
    if set(config) != CONFIG_KEYS:
        raise ValueError(
            "BREC kernel parity config keys must be exactly "
            f"{sorted(CONFIG_KEYS)}, got {sorted(config)}"
        )
    if config["schema_version"] != 1:
        raise ValueError("unsupported BREC kernel parity config schema")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"]:
        raise ValueError("experiment_id must be a nonempty string")
    if not isinstance(config["brec_path"], str) or not config["brec_path"]:
        raise ValueError("brec_path must be a nonempty path string")
    digest = config["brec_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("brec_sha256 must be a lowercase SHA-256 digest")
    indices = _integer_array("indices", config["indices"], minimum=0, maximum=399)
    depths = _integer_array("depths", config["depths"], minimum=0, maximum=2)
    if depths != sorted(depths) or depths != [0, 1, 2]:
        raise ValueError("depths must be exactly [0, 1, 2]")
    for name, minimum in {
        "max_rounds": 1,
        "max_carrier_vertices": 1,
        "max_line_edges": 1,
        "max_pair_states": 1,
        "max_forced_count_colors": 1,
        "max_count_workspace_bytes": 1,
        "max_signature_bytes": 1,
        "row_chunk_size": 1,
        "minimum_fully_passed_pairs": 0,
    }.items():
        _integer(name, config[name], minimum=minimum)
    if config["minimum_fully_passed_pairs"] > len(indices):
        raise ValueError("minimum_fully_passed_pairs cannot exceed selected indices")
    if config["accumulator"] not in {"auto", "float64", "uint64"}:
        raise ValueError("accumulator must be auto, float64, or uint64")
    if not isinstance(config["output"], str) or not config["output"]:
        raise ValueError("output must be a nonempty path string")
    return config


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return validate_config(tomllib.load(handle))


def same_joint_partition(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
) -> bool:
    """Compare two joint partitions without comparing numeric color IDs."""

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


def partition_sha256(matrices: Sequence[np.ndarray]) -> str:
    """Hash a joint partition canonically under arbitrary color renaming."""

    digest = sha256()
    canonical: dict[int, int] = {}
    next_color = 0
    for matrix in matrices:
        digest.update(struct.pack("<QQ", matrix.shape[0], matrix.shape[1]))
        normalized = np.empty(matrix.size, dtype="<u8")
        for index, value in enumerate(matrix.reshape(-1)):
            color = int(value)
            if color not in canonical:
                canonical[color] = next_color
                next_color += 1
            normalized[index] = canonical[color]
        digest.update(normalized.tobytes())
    return digest.hexdigest()


def _carrier_sha256(graphs: Sequence[IndexedGraph]) -> str:
    digest = sha256()
    for graph in graphs:
        digest.update(struct.pack("<QQ", graph.order, graph.edge_count))
        digest.update(graph.endpoints.astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def _count_itemsize(max_order: int) -> int:
    if max_order <= np.iinfo(np.uint8).max:
        return 1
    if max_order <= np.iinfo(np.uint16).max:
        return 2
    if max_order <= np.iinfo(np.uint32).max:
        return 4
    return 8


def _forced_count_preflight(
    orders: tuple[int, int],
    incoming_colors: int,
    config: Mapping[str, Any],
) -> dict[str, int]:
    if incoming_colors > config["max_forced_count_colors"]:
        raise InfeasibleParityCase(
            f"incoming color count {incoming_colors:,} exceeds forced-count limit "
            f"{config['max_forced_count_colors']:,}"
        )
    workspace = estimate_pair_workspace_bytes(
        orders,
        incoming_colors,
        backend="count",
        row_chunk_size=config["row_chunk_size"],
        accumulator=config["accumulator"],
    )
    if workspace > config["max_count_workspace_bytes"]:
        raise InfeasibleParityCase(
            f"estimated forced-count workspace {workspace:,} bytes exceeds limit "
            f"{config['max_count_workspace_bytes']:,}"
        )
    state_count = sum(order**2 for order in orders)
    signature_upper = state_count * (8 + incoming_colors**2 * _count_itemsize(max(orders)))
    if signature_upper > config["max_signature_bytes"]:
        raise InfeasibleParityCase(
            f"forced-count signature upper bound {signature_upper:,} bytes exceeds limit "
            f"{config['max_signature_bytes']:,}"
        )
    return {
        "estimated_workspace_bytes": workspace,
        "signature_bytes_upper_bound": signature_upper,
    }


def _backend_for_schedule(schedule: str, round_index: int) -> str:
    if schedule == "forced_multiset":
        return "multiset"
    if schedule == "forced_count":
        return "count"
    if schedule == "alternating_count_first":
        return "count" if round_index % 2 == 1 else "multiset"
    if schedule == "alternating_multiset_first":
        return "multiset" if round_index % 2 == 1 else "count"
    raise AssertionError(f"unknown parity schedule {schedule}")


def _kernel_config(backend: str, config: Mapping[str, Any]) -> PairKernelConfig:
    return PairKernelConfig(
        backend=backend,  # type: ignore[arg-type]
        row_chunk_size=config["row_chunk_size"],
        accumulator=config["accumulator"],
        max_signature_bytes=config["max_signature_bytes"],
    )


def _route_record(result: Any) -> dict[str, Any]:
    return {
        "backend": result.backend,
        "incoming_color_count": result.incoming_color_count,
        "output_color_count": result.color_count,
        "partition_sha256": partition_sha256(result.colors),
        "accumulator": result.accumulator,
        "row_chunk_size": result.row_chunk_size,
        "estimated_workspace_bytes": result.estimated_workspace_bytes,
        "unique_signature_bytes": result.unique_signature_bytes,
    }


def audit_carrier_pair(
    left: IndexedGraph,
    right: IndexedGraph,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit all exact schedules on one already-materialized carrier pair."""

    orders = (left.order, right.order)
    pair_states = left.order**2 + right.order**2
    if pair_states > config["max_pair_states"]:
        raise InfeasibleParityCase(
            f"joint pair states {pair_states:,} exceed limit {config['max_pair_states']:,}"
        )

    initial, initial_color_count, _ = _initial_colors((left, right), 2)
    initial_colors = (initial[0], initial[1])
    initial_digest = partition_sha256(initial_colors)
    states = {schedule: (initial_colors, initial_color_count) for schedule in SCHEDULES}
    trajectories = {schedule: [initial_color_count] for schedule in SCHEDULES}
    digests = {schedule: [initial_digest] for schedule in SCHEDULES}
    rounds: list[dict[str, Any]] = [
        {
            "round": 0,
            "incoming_color_count": None,
            "output_color_count": initial_color_count,
            "joint_partition_sha256": initial_digest,
            "partitions_equal": True,
            "routes": {
                schedule: {
                    "backend": "atomic",
                    "output_color_count": initial_color_count,
                    "partition_sha256": initial_digest,
                }
                for schedule in SCHEDULES
            },
        }
    ]

    stable = pair_states == 0
    stop_reason = "stable" if stable else "round_limit"
    for round_index in range(1, config["max_rounds"] + 1):
        if stable:
            break
        incoming_counts = {color_count for _, color_count in states.values()}
        if len(incoming_counts) != 1:
            raise KernelParityMismatch(
                f"schedule color counts disagree before round {round_index}: "
                f"{sorted(incoming_counts)}"
            )
        incoming_color_count = incoming_counts.pop()
        preflight = _forced_count_preflight(orders, incoming_color_count, config)
        results: dict[str, Any] = {}
        for schedule in SCHEDULES:
            colors, schedule_color_count = states[schedule]
            backend = _backend_for_schedule(schedule, round_index)
            try:
                results[schedule] = refine_joint_pair_round(
                    colors,
                    schedule_color_count,
                    config=_kernel_config(backend, config),
                )
            except PairSignatureLimitError as exc:
                raise InfeasibleParityCase(str(exc)) from exc

        reference = results["forced_multiset"]
        reference_digest = partition_sha256(reference.colors)
        route_records: dict[str, Any] = {}
        for schedule, result in results.items():
            if result.color_count < incoming_color_count:
                raise KernelParityMismatch(f"{schedule} merged old classes in round {round_index}")
            if result.color_count != reference.color_count or not same_joint_partition(
                result.colors,
                reference.colors,
            ):
                raise KernelParityMismatch(
                    f"{schedule} differs from forced multiset in round {round_index}"
                )
            route_records[schedule] = _route_record(result)
            states[schedule] = (result.colors, result.color_count)
            trajectories[schedule].append(result.color_count)
            digests[schedule].append(route_records[schedule]["partition_sha256"])

        rounds.append(
            {
                "round": round_index,
                "incoming_color_count": incoming_color_count,
                "output_color_count": reference.color_count,
                "joint_partition_sha256": reference_digest,
                "partitions_equal": True,
                "forced_count_preflight": preflight,
                "routes": route_records,
            }
        )
        stable = reference.color_count == incoming_color_count
        if stable:
            stop_reason = "stable"

    return {
        "status": "passed",
        "carrier_orders": list(orders),
        "carrier_edges": [left.edge_count, right.edge_count],
        "carrier_sha256": _carrier_sha256((left, right)),
        "joint_pair_states": pair_states,
        "rounds_checked": len(rounds) - 1,
        "stable": stable,
        "stop_reason": stop_reason,
        "color_trajectories": trajectories,
        "partition_digests": digests,
        "rounds": rounds,
    }


def _skipped_depth(
    depth: int,
    reason: str,
    *,
    left: IndexedGraph | None = None,
    right: IndexedGraph | None = None,
) -> dict[str, Any]:
    return {
        "depth": depth,
        "status": "skipped",
        "reason": reason,
        "carrier_orders": None if left is None or right is None else [left.order, right.order],
        "carrier_edges": (
            None if left is None or right is None else [left.edge_count, right.edge_count]
        ),
    }


def audit_dataset_pair(
    dataset: Any,
    index: int,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit the configured depth prefix for one dataset pair."""

    left = to_indexed_graph(dataset[index, 0])
    right = to_indexed_graph(dataset[index, 1])
    root_orders = [left.order, right.order]
    depth_records: list[dict[str, Any]] = []
    requested_depths = tuple(config["depths"])
    max_depth = max(requested_depths)
    line_limits = LineGraphLimits(
        max_vertices=config["max_carrier_vertices"],
        max_edges=config["max_line_edges"],
    )

    blocked_reason: str | None = None
    for depth in range(max_depth + 1):
        if blocked_reason is not None:
            if depth in requested_depths:
                depth_records.append(_skipped_depth(depth, blocked_reason))
            continue

        construction_bound = (
            max(left.order, right.order) > config["max_carrier_vertices"]
            or max(left.edge_count, right.edge_count) > config["max_line_edges"]
        )
        if construction_bound:
            blocked_reason = "carrier exceeds materialization bound"
            if depth in requested_depths:
                depth_records.append(_skipped_depth(depth, blocked_reason, left=left, right=right))
            continue

        if depth in requested_depths:
            try:
                record = audit_carrier_pair(left, right, config=config)
                depth_records.append({"depth": depth, **record})
            except InfeasibleParityCase as exc:
                depth_records.append(_skipped_depth(depth, str(exc), left=left, right=right))
            except KernelParityMismatch as exc:
                depth_records.append(
                    {
                        "depth": depth,
                        "status": "failed",
                        "reason": str(exc),
                        "carrier_orders": [left.order, right.order],
                        "carrier_edges": [left.edge_count, right.edge_count],
                    }
                )

        if depth < max_depth:
            try:
                left = line_graph_once(left, limits=line_limits)
                right = line_graph_once(right, limits=line_limits)
            except GraphResourceError as exc:
                blocked_reason = f"line-depth materialization blocked: {exc}"

    statuses = Counter(record["status"] for record in depth_records)
    return {
        "index": index,
        "category": category_for_index(index),
        "subcategory": subcategory_for_index(index),
        "root_orders": root_orders,
        "status": (
            "failed"
            if statuses["failed"]
            else "passed"
            if statuses["passed"] == len(requested_depths)
            else "partial"
        ),
        "depths": depth_records,
    }


def _summary(records: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    depth_records = [depth for record in records for depth in record["depths"]]
    statuses = Counter(depth["status"] for depth in depth_records)
    fully_passed = sum(record["status"] == "passed" for record in records)
    minimum = config["minimum_fully_passed_pairs"]
    return {
        "selected_pairs": len(records),
        "requested_depth_records": len(records) * len(config["depths"]),
        "depth_status_counts": dict(sorted(statuses.items())),
        "fully_passed_pairs": fully_passed,
        "partial_pairs": sum(record["status"] == "partial" for record in records),
        "failed_pairs": sum(record["status"] == "failed" for record in records),
        "minimum_fully_passed_pairs": minimum,
        "minimum_attained": fully_passed >= minimum,
        "parity_passed": statuses["failed"] == 0,
    }


def run_parity_audit(
    config: Mapping[str, Any],
    dataset: Any,
    *,
    artifact_sha256: str,
    output: str | Path,
    source: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run an injectable dataset contract and atomically write its audit."""

    normalized = validate_config(config)
    if artifact_sha256 != normalized["brec_sha256"]:
        raise ValueError(
            "dataset artifact digest mismatch: expected "
            f"{normalized['brec_sha256']}, observed {artifact_sha256}"
        )
    source_record = dict(source or source_manifest(SOURCE_PATHS, root=REPO_ROOT))
    if source_record.get("sha256") is None:
        raise ValueError("source provenance must contain sha256")

    started = time.perf_counter()
    records = [
        audit_dataset_pair(dataset, index, config=normalized) for index in normalized["indices"]
    ]
    summary = _summary(records, normalized)
    payload = {
        "schema": SCHEMA,
        "artifact": {
            "path": normalized["brec_path"],
            "expected_sha256": normalized["brec_sha256"],
            "observed_sha256": artifact_sha256,
            "official_pinned_brec": artifact_sha256 == BREC_ARTIFACT_SHA256,
        },
        "config": normalized,
        "config_path": None if config_path is None else str(config_path),
        "config_sha256": canonical_sha256(normalized),
        "source": source_record,
        "source_sha256": source_record["sha256"],
        "runtime": {**runtime_metadata(), "numpy": np.__version__},
        "contract": {
            "paper_k": 3,
            "folklore_arity": 2,
            "joint_namespace": True,
            "comparison": "joint partition equality up to bijective color renaming",
            "schedules": list(SCHEDULES),
            "infeasible_policy": "skip before forced-count allocation; never substitute",
        },
        "selection": {
            "indices": normalized["indices"],
            "depths": normalized["depths"],
        },
        "summary": summary,
        "records": records,
        "elapsed_seconds": time.perf_counter() - started,
        "output": str(output),
    }
    atomic_write_json(output, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    artifact_path = Path(config["brec_path"] or BREC_DEFAULT_PATH)
    observed_digest = verify_brec_artifact(artifact_path)
    dataset = load_brec_artifact(artifact_path)
    output = args.output or Path(config["output"])
    payload = run_parity_audit(
        config,
        dataset,
        artifact_sha256=observed_digest,
        output=output,
        config_path=args.config,
    )
    summary = payload["summary"]
    print(
        f"wrote {summary['selected_pairs']} pair records to {output}; "
        f"fully passed={summary['fully_passed_pairs']}, "
        f"failed={summary['failed_pairs']}"
    )
    if not summary["parity_passed"]:
        return 1
    if not summary["minimum_attained"]:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
