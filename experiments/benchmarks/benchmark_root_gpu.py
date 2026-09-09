"""Matched, fixed-work FP32 timings of root-only PPGN++ and G2N2 training.

Run one process per GPU. Warmups are retained but excluded from summaries.
This measures the rental's complete training path, including CPU dispatch;
it is not a hardware-only FLOPS benchmark or a BREC separation experiment.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch

from experiments._provenance import atomic_write_json, file_sha256
from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact, to_indexed_graph
from experiments.neural.run_min_depth_brec import runner_sources
from experiments.neural.train_brec import BrecTrainingConfig, train_cell
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pair-indices", type=int, nargs="+", default=[0, 360, 345])
    parser.add_argument(
        "--executions",
        nargs="+",
        choices=["canonical", "streaming"],
        default=["canonical", "streaming"],
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args(argv)
    if args.repetitions < 1 or args.epochs < 1:
        parser.error("repetitions and epochs must be positive")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = load_brec_artifact(args.artifact)
    configs = []
    for execution in args.executions:
        for model in ("ppgnpp", "g2n2"):
            config = BrecTrainingConfig(
                backbone=model,
                adapter="root",
                depth=0,
                hidden_dim=16,
                layers=5,
                output_dim=16,
                relabelings=4,
                batch_graphs=8,
                epochs=args.epochs,
                early_stop_loss=0.0,
                seed=100,
                device=args.device,
                dtype="float32",
                loss_dtype="float32",
                backend="dense",
                execution=execution,
                activation_name="sine",
                activation_frequency=5.0,
                normalization="layernorm",
                checkpoint_layers=execution == "streaming",
                streaming_row_chunk_size=131072,
                streaming_channel_chunk_size=1,
                reuse_relabel_plans=execution == "streaming",
            )
            configs.append(config)
    limits = MatrixBackendLimits(
        preferred_device_bytes=10_000_000_000,
        hard_device_bytes=10_000_000_000,
        max_cpu_plan_bytes=8_000_000_000,
    )
    metadata = dict(
        started_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU",
        script_sha256=file_sha256(Path(__file__)),
        source=runner_sources(),
        dataset_sha256=file_sha256(args.artifact),
        configs=[asdict(c) for c in configs],
        pair_indices=args.pair_indices,
        repetitions=args.repetitions,
        note="Fixed work, no early stopping; TF32/AMP off; one process and CPU thread.",
    )
    if args.device.startswith("cuda"):
        metadata["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-q"], text=True)
    metadata["cpuinfo"] = (
        Path("/proc/cpuinfo").read_text()
        if Path("/proc/cpuinfo").exists()
        else platform.processor()
    )
    atomic_write_json(args.output_dir / "environment.json", metadata)
    records = []
    planned = len(configs) * len(args.pair_indices) * args.repetitions
    started = perf_counter()
    for pair in args.pair_indices:
        roots = tuple(to_indexed_graph(g) for g in dataset[pair])
        # A complete untimed pass per shape/config warms CUDA libraries/kernels.
        for repetition in range(-1, args.repetitions):
            for config in configs:
                label = f"{config.execution}-{config.backbone}-p{pair}-rep{repetition}"
                folder = args.output_dir / label
                folder.mkdir()
                result = train_cell(
                    *roots,
                    pair_index=pair,
                    config=config,
                    limits=limits,
                    cache_dir=folder / "cache",
                    checkpoint_path=folder / "model.pt",
                    progress_path=folder / "progress.pt",
                )
                result.update(repetition=repetition, warmup=repetition == -1)
                atomic_write_json(folder / "result.json", result)
                if result["status"] != "completed":
                    raise RuntimeError(f"{label}: {result.get('error', result['status'])}")
                if result["optimizer_steps"] != args.epochs:
                    raise RuntimeError("Unexpected optimizer work; timing comparison invalid")
                if repetition >= 0:
                    records.append(result)
                print(
                    json.dumps(
                        dict(
                            cell=label,
                            completed=len(records),
                            planned=planned,
                            training_s=result["training_seconds"],
                            total_s=result["elapsed_seconds"],
                            wall_s=perf_counter() - started,
                        )
                    ),
                    flush=True,
                )
    groups = []
    for config in configs:
        for pair in args.pair_indices:
            selected = [
                r for r in records if r["pair_index"] == pair and r["config"] == asdict(config)
            ]
            row = dict(
                execution=config.execution,
                backbone=config.backbone,
                pair=pair,
                order=selected[0]["root_orders"][0],
                repetitions=len(selected),
            )
            for metric in (
                "training_seconds",
                "inference_seconds",
                "elapsed_seconds",
                "preprocessing_seconds",
                "cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes",
            ):
                values = [r[metric] for r in selected if r.get(metric) is not None]
                row[metric] = (
                    dict(median=statistics.median(values), min=min(values), max=max(values))
                    if values
                    else None
                )
            row["reliable_passes"] = sum(r["raw_rpc"]["passed"] for r in selected)
            row["reliability_failures"] = sum(not r["raw_rpc"]["reliable"] for r in selected)
            groups.append(row)
    atomic_write_json(
        args.output_dir / "summary.json",
        dict(
            status="completed",
            cells=len(records),
            groups=groups,
            wall_seconds=perf_counter() - started,
            source=metadata["source"],
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
