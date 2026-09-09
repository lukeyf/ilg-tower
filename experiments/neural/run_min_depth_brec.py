"""Fit BREC at certified minimum line depths or run a complete root baseline.

This is an oracle-assigned experiment, not an adaptive learned depth search or
a collection of complete fixed-depth benchmarks. Only measured RPC passes at
the assigned depth count. The separate --experiment baseline mode evaluates
every selected pair at r=0 with a native output head. Run --plan-only before a rental.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from experiments._provenance import (
    atomic_write_json,
    content_sha256,
    file_sha256,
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
)
from experiments.neural.brec_rpc import BREC_SEEDS
from experiments.neural.min_depth_protocol import (
    DEFAULT_SCHEDULE,
    assignments,
    load_minimum_schedule,
    render_assigned_markdown,
    summarize_assigned,
)
from experiments.neural.summarize_brec import _checked_json, _validate_decisions
from experiments.neural.train_brec import BrecTrainingConfig, train_cell
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, root_graph_digest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("ppgnpp", "g2n2", "jointilg3")


def runner_sources():
    return source_manifest(
        [
            *sorted((ROOT / "src/ilg_tower/neural").glob("*.py")),
            "src/ilg_tower/graphs.py",
            "experiments/_provenance.py",
            "experiments/brec/common.py",
            "experiments/brec/audit_orbital_depth.py",
            "experiments/brec/audit_streamed_orbital_depth.py",
            "experiments/brec/audit_cfi_cycle_wht.py",
            "experiments/brec/audit_cfi_backbones.py",
            "publication/evidence/brec_cfi_backbone_manifest_v2.json",
            "experiments/neural/train_brec.py",
            "experiments/neural/training_checkpoint.py",
            "experiments/neural/brec_rpc.py",
            "experiments/neural/min_depth_protocol.py",
            "experiments/neural/summarize_brec.py",
            Path(__file__),
        ],
        root=ROOT,
    )


def build_plan(args, schedule, dataset):
    baseline = args.experiment == "baseline"
    selection_cap = (
        max(row["minimum_depth"] for row in schedule["pairs"]) if baseline else args.max_depth
    )
    eligible, excluded = assignments(schedule, args.pair_indices, selection_cap)
    if not eligible:
        raise ValueError("no selected pair is within the requested line-depth cap")
    required_layers = 0 if baseline else max(row["round_upper_bound"] for row in eligible)
    if not baseline and args.layers < required_layers:
        raise ValueError(
            f"selected certificate round bounds require {required_layers} layers; "
            "line depth is not a substitute for neural layers"
        )
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.hard_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_orbitals=160_000_000,
    )
    cells = []
    for row in sorted(
        eligible, key=lambda item: (0 if baseline else item["minimum_depth"], item["index"])
    ):
        index, depth = row["index"], 0 if baseline else row["minimum_depth"]
        digests = [root_graph_digest(to_indexed_graph(graph)) for graph in dataset[index]]
        for seed in args.seeds:
            for backbone in args.backbones:
                config = BrecTrainingConfig(
                    backbone=backbone,
                    adapter="root" if baseline else "general",
                    depth=depth,
                    seed=seed,
                    hidden_dim=args.hidden_dim,
                    layers=args.layers,
                    device=args.device,
                    dtype="float64",
                    loss_dtype="float64",
                    execution="streaming",
                    activation_name="sine",
                    activation_frequency=5,
                    normalization="layernorm",
                    backend="dense" if depth <= 2 else "fourier",
                    relabelings=args.relabelings,
                    epochs=args.epochs,
                    batch_graphs=args.batch_graphs,
                    pair_gradient_replay=False,
                    reuse_relabel_plans=True,
                    allow_estimate_over_budget=(
                        torch.device(args.device).type == "cuda" and args.allow_estimate_over_budget
                    ),
                    streaming_row_chunk_size=args.row_chunk_size,
                    streaming_channel_chunk_size=1,
                    fourier_transform_chunk_entries=4_194_304,
                    fourier_product_channel_chunk=1,
                )
                cells.append(
                    dict(
                        pair_index=index,
                        backbone=backbone,
                        seed=seed,
                        depth=depth,
                        config=asdict(config),
                        root_digests=digests,
                    )
                )
    result = {
        "schema": "ilg-brec-minimum-depth-plan-v1",
        "experiment": args.experiment,
        "protocol": (
            "root-only baseline; every selected pair measured at r=0 with a native output head"
            if baseline
            else "oracle-assigned minimum line depth; no depth escalation or imputed success"
        ),
        "dataset_sha256": BREC_ARTIFACT_SHA256,
        "schedule_content_sha256": schedule["content_sha256"],
        "ledger_content_sha256": schedule["ledger_content_sha256"],
        "max_depth": 0 if baseline else args.max_depth,
        "pair_indices": sorted(args.pair_indices),
        "seeds": args.seeds,
        "backbones": args.backbones,
        "excluded_pairs": excluded,
        "cells": cells,
        "limits": asdict(limits),
        "source_manifest": runner_sources(),
        "torch_version": str(torch.__version__),
        "layer_policy": (
            "uniform baseline layers; no oracle separation prerequisite"
            if baseline
            else "uniform; at least the selected certificate round bounds"
        ),
        "backend_policy": "dense at r=0" if baseline else "dense at r<=2; exact Fourier at r=3",
    }
    result["content_sha256"] = content_sha256(result)
    return result


def cell_name(cell):
    return f"{cell['backbone']}-r{cell['depth']}-s{cell['seed']}-p{cell['pair_index']:03}"


def _binding(plan, cell):
    return {
        "plan_content_sha256": plan.get("content_sha256") or content_sha256(plan),
        "dataset_sha256": plan["dataset_sha256"],
        "schedule_content_sha256": plan["schedule_content_sha256"],
        "source_manifest": plan["source_manifest"],
        "cell": cell,
    }


def _check_result(result, plan, cell, folder):
    expected = {
        "pair_index": cell["pair_index"],
        "config": cell["config"],
        "root_digests": cell["root_digests"],
        "limits": plan["limits"],
        "dataset_sha256": plan["dataset_sha256"],
        "source_manifest": plan["source_manifest"],
        "schedule_content_sha256": plan["schedule_content_sha256"],
        "torch_version": plan["torch_version"],
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"cell fingerprint mismatch: {folder}")
    _validate_decisions(result, folder)
    if result["status"] == "completed":
        checkpoint = result.get("model_checkpoint")
        path = folder / "model.pt"
        if not checkpoint or not path.is_file() or file_sha256(path) != checkpoint["sha256"]:
            raise ValueError(f"completed cell checkpoint mismatch: {folder}")


def _attempt(output_dir, plan, cell, *, resume, retry_failed):
    directory = output_dir / "cells" / cell_name(cell)
    attempts = sorted(directory.glob("attempt-*"))
    if any(not p.is_dir() or p.name != f"attempt-{i:04}" for i, p in enumerate(attempts, 1)):
        raise ValueError(f"invalid attempt sequence: {directory}")
    if attempts and not resume:
        raise FileExistsError(f"existing cell requires --resume: {directory}")
    folder = attempts[-1] if attempts else directory / "attempt-0001"
    if attempts:
        # Recover interruption between directory creation and its first atomic write.
        if not any(folder.iterdir()):
            atomic_write_json(folder / "binding.json", {"binding": _binding(plan, cell)})
        marker = _checked_json(folder / "binding.json")
        if marker.get("binding") != _binding(plan, cell):
            raise ValueError(f"attempt binding mismatch: {folder}")
        if (folder / "result.json").exists():
            result = _checked_json(folder / "result.json")
            _check_result(result, plan, cell, folder)
            if result["status"] == "completed" or not retry_failed:
                return folder, result
            folder = directory / f"attempt-{len(attempts) + 1:04}"
    if not folder.exists():
        folder.mkdir(parents=True)
        atomic_write_json(folder / "binding.json", {"binding": _binding(plan, cell)})
    return folder, None


def write_summary(output_dir, plan, records):
    summary = summarize_assigned(plan, records)
    atomic_write_json(output_dir / "summary.json", summary)
    (output_dir / "report.md").write_text(render_assigned_markdown(summary))


def retained_results(output_dir, plan):
    """Read existing receipts without creating missing experiment cells."""
    records = []
    for cell in plan["cells"]:
        directory = output_dir / "cells" / cell_name(cell)
        if not directory.exists():
            continue
        _, result = _attempt(output_dir, plan, cell, resume=True, retry_failed=False)
        if result is not None:
            records.append(result)
    return records


def execute_plan(
    plan, dataset, *, output_dir, cache_dir, resume=False, retry_failed=False, keep_plans=False
):
    records = []
    limits = MatrixBackendLimits(**plan["limits"])
    cache_namespace = content_sha256({"output_dir": str(output_dir.resolve())})[:16]
    for position, cell in enumerate(plan["cells"]):
        folder, retained = _attempt(
            output_dir,
            plan,
            cell,
            resume=resume,
            retry_failed=retry_failed,
        )
        pair_cache = (
            cache_dir / cache_namespace / plan["content_sha256"] / f"p{cell['pair_index']:03}"
        )
        if retained is None:
            roots = tuple(to_indexed_graph(graph) for graph in dataset[cell["pair_index"]])

            def progress(state, *, folder=folder, cell=cell):
                atomic_write_json(folder / "progress.json", state)
                print(json.dumps({"cell": cell_name(cell), **state}), flush=True)

            result = train_cell(
                *roots,
                pair_index=cell["pair_index"],
                config=BrecTrainingConfig(**cell["config"]),
                limits=limits,
                cache_dir=pair_cache,
                checkpoint_path=folder / "model.pt",
                progress_path=folder / "progress.pt",
                resume_progress=resume and (folder / "progress.pt").is_file(),
                progress_binding=_binding(plan, cell),
                progress_callback=progress,
            )
            result.update(
                category=category_for_index(cell["pair_index"]),
                subcategory=subcategory_for_index(cell["pair_index"]),
                dataset_sha256=plan["dataset_sha256"],
                source_manifest=plan["source_manifest"],
                schedule_content_sha256=plan["schedule_content_sha256"],
                experiment=plan.get("experiment", "assigned-depth"),
                evaluation_line_depth=cell["depth"],
                runtime=runtime_metadata(),
                attempt=folder.name,
            )
            if plan.get("experiment", "assigned-depth") == "assigned-depth":
                result["assigned_minimum_depth"] = cell["depth"]
            atomic_write_json(folder / "result.json", result)
            retained = _checked_json(folder / "result.json")
            _check_result(retained, plan, cell, folder)
        records.append(retained)
        print(
            json.dumps(
                {
                    "cell": cell_name(cell),
                    "status": retained["status"],
                    "progress_percent": round(100 * len(records) / len(plan["cells"]), 2),
                }
            ),
            flush=True,
        )
        last_for_pair = (
            position + 1 == len(plan["cells"])
            or plan["cells"][position + 1]["pair_index"] != cell["pair_index"]
        )
        if last_for_pair:
            write_summary(output_dir, plan, records)
        if last_for_pair and not keep_plans and pair_cache.exists():
            # This runner creates its own output- and plan-addressed pair subtree.
            # Learned checkpoints and results are outside the disposable cache.
            shutil.rmtree(pair_cache)
    return 0 if all(record["status"] == "completed" for record in records) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=("assigned-depth", "baseline"),
        default="assigned-depth",
        help="baseline evaluates all selected pairs at r=0 with a native output head",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/min-depth-brec"))
    parser.add_argument("--pair-indices", type=int, nargs="+", default=list(range(400)))
    parser.add_argument("--backbones", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(BREC_SEEDS))
    parser.add_argument(
        "--max-depth",
        type=int,
        choices=range(4),
        default=3,
        help="line-depth cap for assigned-depth mode; baseline always evaluates r=0",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--relabelings", type=int, default=32)
    parser.add_argument("--batch-graphs", type=int, default=32)
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=64)
    parser.add_argument("--row-chunk-size", type=int, default=131_072)
    parser.add_argument(
        "--allow-estimate-over-budget",
        action="store_true",
        help="explicit CUDA probe override; actual allocator cap remains enforced",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="with --resume, preserve failed attempts and start new ones",
    )
    parser.add_argument("--keep-plans", action="store_true")
    args = parser.parse_args(argv)
    for name in ("pair_indices", "backbones", "seeds"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f"duplicate {name}")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    dataset = load_brec_artifact(args.artifact)
    schedule = load_minimum_schedule(args.schedule)
    plan = build_plan(args, schedule, dataset)
    destination = args.output_dir / "plan.json"
    if destination.exists():
        if not args.resume:
            parser.error("output already contains a plan; use --resume")
        old = _checked_json(destination)
        if old["content_sha256"] != content_sha256(plan):
            raise ValueError("resume plan differs in scope, configuration, dataset or source")
    else:
        atomic_write_json(destination, plan)
    print(
        json.dumps(
            {
                "planned_cells": len(plan["cells"]),
                "excluded_pairs": plan["excluded_pairs"],
                "plan_only": args.plan_only,
            }
        ),
        flush=True,
    )
    if args.plan_only:
        write_summary(args.output_dir, plan, retained_results(args.output_dir, plan))
        return 0
    try:
        return execute_plan(
            plan,
            dataset,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            resume=args.resume,
            retry_failed=args.retry_failed,
            keep_plans=args.keep_plans,
        )
    except KeyboardInterrupt:
        print("Interrupted; resume from the last saved optimizer batch with --resume.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
