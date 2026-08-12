"""Run resumable exploratory cumulative ILG-3 neural RPC-style cells on BREC.

Each ``(main pair, configured seed)`` is an independent cell with a fresh
model.  The runner computes that pair's longest feasible cumulative line-depth
prefix, writes an atomic content-addressed cell record, and refreshes an atomic
aggregate after every attempted cell.  Existing cells are reused only when
their complete semantic fingerprint still matches.

This executor does not reproduce or inherit the historical 359/400 result.  It
runs the separately configured optimized model and intentionally leaves the
cross-seed headline aggregation undefined because the current TOML schema does
not pin such a policy.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_MAIN_PAIR_COUNT,
    category_for_index,
    load_brec_artifact,
    subcategory_for_index,
    to_indexed_graph,
)
from experiments.neural.config import NeuralExperimentConfig, load_neural_config
from experiments.neural.plan import _plan_pair
from experiments.neural.protocol import EXECUTOR_CONTRACT, run_neural_cell

REPO_ROOT = Path(__file__).resolve().parents[2]
CELL_SCHEMA = "ilg-tower-neural-brec-cell-v1"
AGGREGATE_SCHEMA = "ilg-tower-neural-brec-aggregate-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/neural/config.py",
    "experiments/neural/plan.py",
    "experiments/neural/protocol.py",
    "experiments/neural/run_brec.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/growth.py",
    "src/ilg_tower/neural/__init__.py",
    "src/ilg_tower/neural/coherent.py",
    "src/ilg_tower/neural/data.py",
    "src/ilg_tower/neural/layers.py",
    "src/ilg_tower/neural/model.py",
    "src/ilg_tower/neural/relations.py",
)


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def _validate_runner_config(config: NeuralExperimentConfig) -> None:
    if config.status != "exploratory" or config.model is None:
        raise ValueError("the neural BREC runner accepts exploratory model configs only")
    if config.dataset.name != "BREC":
        raise ValueError("the neural BREC runner requires dataset.name='BREC'")
    if config.tower.paper_k != 3:
        raise ValueError("the neural BREC runner supports exactly paper_k=3")
    if not config.tower.cumulative:
        raise ValueError("the neural BREC runner requires a cumulative depth prefix")
    if config.evaluation.protocol != "brec-release-compatible-rpc-v1":
        raise ValueError(
            "unsupported evaluation protocol; expected 'brec-release-compatible-rpc-v1'"
        )
    if not EXECUTOR_CONTRACT["covariance_ridge"]:
        raise ValueError("the exploratory invariant-model runner requires covariance ridge")
    if config.evaluation.reliability_side_seed != 2022:
        raise ValueError("the official main-side reliability control requires seed 2022")
    if config.numerics.autocast:
        raise ValueError(
            "numerics.autocast=true is underspecified by schema v1; no autocast run is claimed"
        )


def _dataset_dimensions(dataset: Any) -> tuple[int, int]:
    try:
        rows = len(dataset)
        columns = len(dataset[0]) if rows else 0
    except (TypeError, IndexError) as exc:
        raise ValueError("the injected BREC dataset must be a two-column sequence") from exc
    if columns != 2:
        raise ValueError("the BREC dataset must have exactly two graph columns")
    return rows, columns


def _load_dataset(
    config: NeuralExperimentConfig,
    *,
    dataset: Any | None,
    dataset_sha256: str | None,
    repo_root: Path,
) -> tuple[Any, dict[str, Any]]:
    if dataset is None:
        if config.dataset.sha256 != BREC_ARTIFACT_SHA256:
            raise ValueError("the CLI runner requires the pinned official BREC artifact digest")
        if config.dataset.main_pairs != BREC_MAIN_PAIR_COUNT:
            raise ValueError("the CLI runner requires all 400 official BREC main pairs")
        artifact = Path(config.dataset.artifact)
        if not artifact.is_absolute():
            artifact = repo_root / artifact
        loaded = load_brec_artifact(artifact)
        observed_sha256 = BREC_ARTIFACT_SHA256
        injected = False
    else:
        if dataset_sha256 is None:
            raise ValueError("an injected dataset requires its declared SHA-256 digest")
        if dataset_sha256 != config.dataset.sha256:
            raise ValueError("injected dataset digest does not match the neural config")
        loaded = dataset
        observed_sha256 = dataset_sha256
        injected = True
    rows, columns = _dataset_dimensions(loaded)
    if rows < config.dataset.main_pairs:
        raise ValueError(
            f"dataset has {rows} rows but config declares {config.dataset.main_pairs} main pairs"
        )
    official = (
        not injected
        and observed_sha256 == BREC_ARTIFACT_SHA256
        and config.dataset.main_pairs == BREC_MAIN_PAIR_COUNT
        and rows == 800
    )
    return loaded, {
        "name": config.dataset.name,
        "sha256": observed_sha256,
        "rows": rows,
        "columns": columns,
        "main_pairs": config.dataset.main_pairs,
        "injected": injected,
        "official_pinned_brec": official,
        "main_rows_used": [0, config.dataset.main_pairs],
        "artifact_reliability_rows_used": False,
    }


def _selection(
    config: NeuralExperimentConfig,
    *,
    start: int,
    end: int | None,
    pair_indices: Sequence[int] | None,
    seeds: Sequence[int] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    maximum = config.dataset.main_pairs
    resolved_end = maximum if end is None else end
    if not 0 <= start <= resolved_end <= maximum:
        raise ValueError(f"pair range must lie in [0,{maximum}]")
    if pair_indices is None:
        indices = tuple(range(start, resolved_end))
    else:
        if start != 0 or end is not None:
            raise ValueError("explicit pair indices cannot be combined with start/end")
        indices = tuple(pair_indices)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("explicit pair indices must be nonempty and unique")
        if any(type(index) is not int or not 0 <= index < maximum for index in indices):
            raise ValueError(f"pair indices must lie in [0,{maximum})")
    configured_seeds = config.training.seeds
    resolved_seeds = configured_seeds if seeds is None else tuple(seeds)
    if not resolved_seeds or len(set(resolved_seeds)) != len(resolved_seeds):
        raise ValueError("selected seeds must be nonempty and unique")
    if not set(resolved_seeds) <= set(configured_seeds):
        raise ValueError("selected seeds must be a subset of training.seeds")
    return indices, resolved_seeds


def _graph_payload(graph: Any) -> dict[str, Any]:
    indexed = to_indexed_graph(graph)
    return {
        "order": indexed.order,
        "edges": [list(edge) for edge in indexed.iter_edges()],
    }


def _pair_binding(left: Any, right: Any) -> dict[str, Any]:
    payload = {"left": _graph_payload(left), "right": _graph_payload(right)}
    return {
        "sha256": canonical_sha256(payload),
        "left_order": payload["left"]["order"],
        "left_edges": len(payload["left"]["edges"]),
        "right_order": payload["right"]["order"],
        "right_edges": len(payload["right"]["edges"]),
    }


def _runtime_contract(config: NeuralExperimentConfig, device: Any) -> dict[str, Any]:
    import networkx as nx
    import numpy as np
    import torch

    environment_names = (
        "CUBLAS_WORKSPACE_CONFIG",
        "CUDA_VISIBLE_DEVICES",
        "MKL_NUM_THREADS",
        "NVIDIA_TF32_OVERRIDE",
        "OMP_NUM_THREADS",
        "PYTHONHASHSEED",
        "PYTORCH_ENABLE_MPS_FALLBACK",
    )
    device_details: dict[str, Any] = {"type": device.type, "index": device.index}
    if device.type == "cuda":
        resolved_index = torch.cuda.current_device() if device.index is None else device.index
        device_details.update(
            {
                "resolved_index": resolved_index,
                "name": torch.cuda.get_device_name(resolved_index),
                "capability": list(torch.cuda.get_device_capability(resolved_index)),
            }
        )
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "torch": torch.__version__,
        "torch_build_sha256": canonical_sha256(torch.__config__.show()),
        "device": str(device),
        "device_details": device_details,
        "model_dtype": config.numerics.model_dtype,
        "loss_dtype": config.numerics.loss_dtype,
        "statistic_dtype": config.numerics.statistic_dtype,
        "autocast": config.numerics.autocast,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "cudnn_version": torch.backends.cudnn.version(),
        "backends": {
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "environment": {name: os.environ.get(name) for name in environment_names},
    }


def _configure_determinism(device: Any) -> None:
    import torch

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {
        ":16:8",
        ":4096:8",
    }:
        raise ValueError(
            "deterministic CUDA execution requires CUBLAS_WORKSPACE_CONFIG=:4096:8 "
            "or :16:8 before process start"
        )


def _cell_fingerprint(
    *,
    config: NeuralExperimentConfig,
    source: dict[str, Any],
    dataset: dict[str, Any],
    pair: dict[str, Any],
    index: int,
    seed: int,
    plan: dict[str, Any],
    runtime: dict[str, Any],
) -> str:
    return canonical_sha256(
        {
            "schema": CELL_SCHEMA,
            "experiment_id": config.experiment_id,
            "config_sha256": config.sha256,
            "source_sha256": source["sha256"],
            "dataset_sha256": dataset["sha256"],
            "pair_sha256": pair["sha256"],
            "index": index,
            "seed": seed,
            "plan": plan,
            "runtime": runtime,
            "executor_contract": EXECUTOR_CONTRACT,
        }
    )


def _valid_cell(path: Path, fingerprint: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("schema") != CELL_SCHEMA:
        return None
    if payload.get("status") not in {"completed", "not_evaluated_resource"}:
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    if payload.get("content_sha256") != content_sha256(payload):
        return None
    return payload


def _relative_record_path(path: Path, output: Path) -> str:
    try:
        return str(path.resolve().relative_to(output.parent.resolve()))
    except ValueError:
        return str(path.resolve())


def _record_summary(
    payload: dict[str, Any],
    *,
    path: Path,
    output: Path,
    resumed: bool,
) -> dict[str, Any]:
    evaluation = payload.get("result", {}).get("evaluation", {})
    return {
        "index": payload["pair"]["index"],
        "seed": payload["seed"],
        "status": payload["status"],
        "selected_depth": payload.get("selected_depth"),
        "separated": evaluation.get("separated"),
        "reliable": evaluation.get("reliable"),
        "fingerprint": payload["fingerprint"],
        "content_sha256": payload.get("content_sha256"),
        "path": _relative_record_path(path, output),
        "resumed": resumed,
    }


def _aggregate_payload(
    *,
    config: NeuralExperimentConfig,
    source: dict[str, Any],
    dataset: dict[str, Any],
    runtime: dict[str, Any],
    indices: tuple[int, ...],
    seeds: tuple[int, ...],
    records: list[dict[str, Any]],
    expected_cells: int,
    invocation_runtime: dict[str, Any],
) -> dict[str, Any]:
    attempted_all = len(records) == expected_cells
    failed = sum(record["status"] == "failed" for record in records)
    completed = sum(record["status"] == "completed" for record in records)
    excluded = sum(record["status"] == "not_evaluated_resource" for record in records)
    return {
        "schema": AGGREGATE_SCHEMA,
        "status": (
            "running"
            if not attempted_all
            else "complete"
            if failed == 0
            else "complete_with_failures"
        ),
        "experiment": {"id": config.experiment_id, "status": config.status},
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "source": source,
        "dataset": dataset,
        "runtime_contract": runtime,
        "invocation_runtime": invocation_runtime,
        "selection": {
            "indices": list(indices),
            "seeds": list(seeds),
            "expected_cells": expected_cells,
        },
        "reporting_policy": {
            "per_seed_outcomes_only": True,
            "cross_seed_aggregation": None,
            "headline_score": None,
            "missing_pinned_choice": (
                "schema v1 does not declare a cross-seed aggregation/headline policy"
            ),
            "legacy_score_inherited": False,
        },
        "summary": {
            "recorded_cells": len(records),
            "completed_cells": completed,
            "resource_excluded_cells": excluded,
            "failed_cells": failed,
            "separated_cells": sum(record.get("separated") is True for record in records),
            "reliable_cells": sum(record.get("reliable") is True for record in records),
            "resumed_cells": sum(record.get("resumed") is True for record in records),
        },
        "records": sorted(records, key=lambda row: (row["index"], row["seed"])),
    }


def run_brec_experiment(
    config_path: str | Path,
    output: str | Path,
    *,
    cell_dir: str | Path | None = None,
    start: int = 0,
    end: int | None = None,
    pair_indices: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    device_override: str | None = None,
    force: bool = False,
    dataset: Any | None = None,
    dataset_sha256: str | None = None,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute or resume a neural BREC selection and return its aggregate."""

    import torch

    config = load_neural_config(config_path)
    _validate_runner_config(config)
    root = Path(repo_root).resolve()
    output_path = Path(output)
    cells_path = (
        Path(cell_dir) if cell_dir is not None else Path(f"{output_path.with_suffix('')}.cells")
    )
    cells_path.mkdir(parents=True, exist_ok=True)
    loaded_dataset, dataset_binding = _load_dataset(
        config,
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        repo_root=root,
    )
    indices, resolved_seeds = _selection(
        config,
        start=start,
        end=end,
        pair_indices=pair_indices,
        seeds=seeds,
    )
    if not indices:
        raise ValueError("neural BREC selection is empty")
    source = source_manifest(SOURCE_PATHS, root=root)
    device = _resolve_device(device_override or config.numerics.device)
    _configure_determinism(device)
    runtime_contract = _runtime_contract(config, device)
    invocation_runtime = {
        **runtime_metadata(),
        "torch": torch.__version__,
        "device": str(device),
    }
    summaries: list[dict[str, Any]] = []
    expected_cells = len(indices) * len(resolved_seeds)

    def write_aggregate() -> None:
        atomic_write_json(
            output_path,
            _aggregate_payload(
                config=config,
                source=source,
                dataset=dataset_binding,
                runtime=runtime_contract,
                indices=indices,
                seeds=resolved_seeds,
                records=summaries,
                expected_cells=expected_cells,
                invocation_runtime=invocation_runtime,
            ),
        )

    write_aggregate()
    for index in indices:
        left_raw, right_raw = loaded_dataset[index][0], loaded_dataset[index][1]
        pair_binding = _pair_binding(left_raw, right_raw)
        plan = _plan_pair(index, left_raw, right_raw, config=config)
        selected_depth = plan["selected_max_depth"]
        for seed in resolved_seeds:
            cell_path = cells_path / f"pair_{index:04d}_seed_{seed}.json"
            fingerprint = _cell_fingerprint(
                config=config,
                source=source,
                dataset=dataset_binding,
                pair=pair_binding,
                index=index,
                seed=seed,
                plan=plan,
                runtime=runtime_contract,
            )
            existing = None if force else _valid_cell(cell_path, fingerprint)
            if existing is not None:
                summaries.append(
                    _record_summary(
                        existing,
                        path=cell_path,
                        output=output_path,
                        resumed=True,
                    )
                )
                write_aggregate()
                continue

            base_record: dict[str, Any] = {
                "schema": CELL_SCHEMA,
                "fingerprint": fingerprint,
                "experiment": {"id": config.experiment_id, "status": config.status},
                "config": config.to_dict(),
                "config_sha256": config.sha256,
                "source": source,
                "dataset": dataset_binding,
                "pair": {
                    "index": index,
                    "category": category_for_index(index),
                    "subcategory": subcategory_for_index(index),
                    **pair_binding,
                },
                "seed": seed,
                "selected_depth": selected_depth,
                "plan": plan,
                "runtime_contract": runtime_contract,
                "executor_contract": EXECUTOR_CONTRACT,
            }
            if selected_depth is None:
                record = {
                    **base_record,
                    "status": "not_evaluated_resource",
                    "reason": "no requested cumulative prefix satisfies the declared budgets",
                }
            else:
                try:
                    result = run_neural_cell(
                        to_indexed_graph(left_raw),
                        to_indexed_graph(right_raw),
                        index=index,
                        seed=seed,
                        selected_depth=selected_depth,
                        config=config,
                        device=device,
                        dataset_sha256=dataset_binding["sha256"],
                    )
                    record = {**base_record, "status": "completed", "result": result}
                except Exception as error:  # durable per-cell failure evidence
                    record = {
                        **base_record,
                        "status": "failed",
                        "error": {
                            "type": type(error).__name__,
                            "message": str(error),
                            "traceback": traceback.format_exc(),
                        },
                    }
            atomic_write_json(cell_path, record)
            persisted = json.loads(cell_path.read_text(encoding="utf-8"))
            summaries.append(
                _record_summary(
                    persisted,
                    path=cell_path,
                    output=output_path,
                    resumed=False,
                )
            )
            write_aggregate()

    return json.loads(output_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/brec_neural_optimized.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/brec_neural_optimized.json"))
    parser.add_argument("--cell-dir", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--pair-index", type=int, action="append", dest="pair_indices")
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    aggregate = run_brec_experiment(
        args.config,
        args.output,
        cell_dir=args.cell_dir,
        start=args.start,
        end=args.end,
        pair_indices=args.pair_indices,
        seeds=args.seeds,
        device_override=args.device,
        force=args.force,
    )
    summary = aggregate["summary"]
    print(
        f"recorded {summary['recorded_cells']} neural BREC cells; "
        f"completed={summary['completed_cells']}, failed={summary['failed_cells']}; "
        f"wrote {args.output}"
    )
    return 1 if summary["failed_cells"] else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())


__all__ = [
    "AGGREGATE_SCHEMA",
    "CELL_SCHEMA",
    "run_brec_experiment",
]
