"""Controlled CPU sine5 width/precision comparison using the existing BREC fitter.

This is a selected-pair experiment, never a 399-pair score. Full model/state
precision is varied while the small cosine loss is FP64 in every cell. Model
initialization starts in FP32 before promotion so matching precision cells have
identical initial real-valued parameters. Fourier execution preserves the model
algebra; each completed checkpoint receives an independent dense FP64 audit.
"""

from __future__ import annotations

import argparse
import json
import signal
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments._provenance import (
    atomic_write_json,
    content_sha256,
    file_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural import train_brec as training
from experiments.neural.audit_trained_pair import AuditConfig, numerical_metrics
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import MatrixBackendLimits

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "experiments/neural/local_precision_grid.py",
    "experiments/neural/train_brec.py",
    "experiments/neural/brec_rpc.py",
    "experiments/neural/audit_trained_pair.py",
    "experiments/brec/common.py",
    "src/ilg_tower/neural/backbones.py",
    "src/ilg_tower/neural/layers.py",
    "src/ilg_tower/neural/fourier_backend.py",
    "src/ilg_tower/neural/matrix_backend.py",
    "src/ilg_tower/neural/universal_adapter.py",
)
BASE_MODEL_FACTORY = training.make_model
LOADED_SOURCE_MANIFEST = source_manifest(SOURCES, root=ROOT)


def replace_activations(module: nn.Module) -> int:
    """Replace all pointwise/head ReLUs; retain affine maps and normalization."""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, Sine(5.0))
            count += 1
        else:
            count += replace_activations(child)
    return count


def parameter_value_digest(model: nn.Module) -> str:
    """Hash exact values in a common FP64 encoding, independently of storage dtype."""
    digest = sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().double().numpy().astype("<f8").tobytes())
    return digest.hexdigest()


def make_sine_model(config: training.BrecTrainingConfig):
    if config.backbone != "ppgnpp" or config.device != "cpu":
        raise ValueError("this bounded comparison supports CPU PPGN++ only")
    # Initialization precision must not depend on a caller's global default.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = BASE_MODEL_FACTORY(replace(config, dtype="float32"))
    finally:
        torch.set_default_dtype(previous)
    replaced = replace_activations(model)
    if replaced != 6 * config.layers + 1:
        raise ValueError("unexpected PPGN++ activation layout; inspect before running")
    model.to(dtype=getattr(torch, config.dtype))
    return model


class LocalCellTimeout(TimeoutError):
    pass


@contextmanager
def deadline(seconds: float):
    """Bound a sequential main-thread CPU cell; restore previous signal state."""

    def expire(signum, frame):
        raise LocalCellTimeout(f"local cell exceeded {seconds:g} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0]:
        raise RuntimeError("cannot replace an existing alarm")
    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def dense_audit(checkpoint: Path, graphs, config, cache_dir: Path) -> dict:
    """Fresh same-weight FP64 dense permutations, independent of training cohorts."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    audit_config = replace(config, dtype="float64", backend="dense", checkpoint_layers=False)
    model = make_sine_model(audit_config)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    store = training._PlanStore(audit_config, MatrixBackendLimits(), cache_dir)
    settings = AuditConfig()
    rng = np.random.default_rng(settings.seed)
    start = perf_counter()
    samples = []
    with torch.no_grad():
        for graph in graphs:
            samples.append(
                torch.stack(
                    [
                        training._forward(
                            model, store, training.relabel(graph, rng.permutation(graph.order))
                        )
                        for _ in range(settings.permutations)
                    ]
                )
            )
    result = numerical_metrics(*samples, config=settings, below_exact_minimum=config.depth < 3)
    return {
        **result,
        "status": "completed",
        "elapsed_seconds": perf_counter() - start,
        "configuration": asdict(settings),
        "dtype": "float64",
        "backend": "dense",
        "trained_weights_dtype": config.dtype,
        "scope": "fresh same-weight dense diagnostic; no refitting and not a BREC score",
        "embeddings": [item.tolist() for item in samples],
    }


def run_cell(graphs, config, *, output: Path, cache_dir: Path, timeout_seconds: float) -> dict:
    if output.exists() or output.with_suffix(".pt").exists():
        raise FileExistsError("choose an unused receipt/checkpoint path")
    if config.depth not in (2, 3) or config.hidden_dim not in (16, 32):
        raise ValueError("the controlled grid uses r=2/3 and widths 16/32")
    initial = {}

    def factory(cfg):
        model = make_sine_model(cfg)
        initial.update(
            parameter_value_sha256=parameter_value_digest(model),
            parameter_dtype_counts={
                dtype: sum(p.numel() for p in model.parameters() if str(p.dtype) == dtype)
                for dtype in sorted({str(p.dtype) for p in model.parameters()})
            },
            activation="sin(5*x)",
            activation_scope="all 6*layers+1 pointwise and graph-head MLP activations",
            initialization="standard runner FP32 initialization; promoted unchanged for FP64",
        )
        return model

    previous_factory = training.make_model
    training.make_model = factory
    started = perf_counter()
    try:
        with deadline(timeout_seconds):
            record = training.train_cell(
                *graphs,
                pair_index=333,
                config=config,
                cache_dir=cache_dir,
                checkpoint_path=output.with_suffix(".pt"),
            )
    finally:
        training.make_model = previous_factory
    if record.get("error_type") == "LocalCellTimeout":
        record["status"] = "timed_out"
    record.update(
        dataset_sha256=BREC_ARTIFACT_SHA256,
        local_comparison_schema="ilg-tower-local-precision-grid-cell-v1",
        initial_model=initial,
        exact_minimum_depth=3,
        local_timeout_seconds=timeout_seconds,
        scope="one seed and one selected pair; no full BREC or architecture guarantee",
        torch_threads=torch.get_num_threads(),
        runtime=runtime_metadata(),
        source_manifest=LOADED_SOURCE_MANIFEST,
    )
    if record["status"] == "completed":
        checkpoint = output.with_suffix(".pt")
        # The base fitter has no activation field: bind the trained artifact to
        # its actual factory so it cannot silently be reloaded as a ReLU model.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved["activation"] = {"name": "sine", "frequency": 5.0, "scope": "all MLPs"}
        saved["factory"] = "experiments.neural.local_precision_grid.make_sine_model"
        saved["source_manifest"] = record["source_manifest"]
        torch.save(saved, checkpoint)
        record["model_checkpoint"]["sha256"] = file_sha256(checkpoint)
        record["model_checkpoint"]["factory"] = saved["factory"]
        predictions = record["embeddings"]
        record["common_fp64_statistic"] = {
            "scope": "same saved embeddings cast to FP64; no new inference or training",
            "raw_rpc": training.evaluate_rpc(
                **{
                    name: torch.tensor(values, dtype=torch.float64)
                    for name, values in predictions.items()
                },
                ridge=config.diagnostic_ridge,
            )["raw_rpc"],
        }
        record["training_backend_numerical_diagnostic"] = numerical_metrics(
            torch.tensor(predictions["main_left"], dtype=torch.float64),
            torch.tensor(predictions["main_right"], dtype=torch.float64),
            config=AuditConfig(),
            below_exact_minimum=config.depth < 3,
        )
        try:
            with deadline(min(300.0, timeout_seconds)):
                record["dense_fp64_audit"] = dense_audit(
                    checkpoint, graphs, config, cache_dir / "dense-audit"
                )
        except Exception as error:
            record["dense_fp64_audit"] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
    record["local_total_seconds"] = perf_counter() - started
    record["content_sha256"] = content_sha256(record)
    atomic_write_json(output, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/local-precision-grid"))
    parser.add_argument("--widths", type=int, nargs="+", choices=[16, 32], default=[16, 32])
    parser.add_argument("--depths", type=int, nargs="+", choices=[2, 3], default=[3, 2])
    parser.add_argument(
        "--dtypes", nargs="+", choices=["float32", "float64"], default=["float32", "float64"]
    )
    parser.add_argument("--backend", choices=["dense", "fourier"], default="fourier")
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--cell-timeout-seconds", type=float, default=1200)
    args = parser.parse_args(argv)
    if not np.isfinite(args.cell_timeout_seconds) or args.cell_timeout_seconds <= 0:
        parser.error("timeout must be finite and positive")
    torch.set_num_threads(args.threads)
    graphs = tuple(to_indexed_graph(graph) for graph in load_brec_artifact()[333])
    planned = [
        (width, depth, dtype)
        for width in args.widths
        for depth in args.depths
        for dtype in args.dtypes
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for width, depth, dtype in planned:
        name = f"p333-r{depth}-ppgnpp-h{width}-{dtype}-sin5.json"
        output = args.output_dir / name
        if output.exists():
            raise FileExistsError(f"receipt already exists: {output}")
        config = training.BrecTrainingConfig(
            hidden_dim=width,
            depth=depth,
            dtype=dtype,
            loss_dtype="float64",
            device="cpu",
            backend=args.backend,
            checkpoint_layers=False,
        )
        print(json.dumps({"event": "starting", "cell": name, "config": asdict(config)}), flush=True)
        result = run_cell(
            graphs,
            config,
            output=output,
            cache_dir=args.cache_dir,
            timeout_seconds=args.cell_timeout_seconds,
        )
        rows.append(
            {
                "receipt": name,
                "content_sha256": result["content_sha256"],
                "width": width,
                "depth": depth,
                "dtype": dtype,
                "status": result["status"],
                "raw_rpc": result["raw_rpc"],
                "initial_model": result["initial_model"],
                "elapsed_seconds": result["local_total_seconds"],
                "dense_fp64_audit": {
                    key: value
                    for key, value in result.get("dense_fp64_audit", {}).items()
                    if key != "embeddings"
                },
            }
        )
        summary = {
            "schema": "ilg-tower-local-precision-grid-v1",
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "planned_cells": len(planned),
            "finished_cells": len(rows),
            "rows": rows,
            "status": "completed" if len(rows) == len(planned) else "running",
            "scope": "selected pair333 CPU comparison; full runner schedule; one seed",
        }
        summary["content_sha256"] = content_sha256(summary)
        atomic_write_json(args.output_dir / "summary.json", summary)
        print(
            json.dumps(
                {
                    "event": "finished",
                    "cell": name,
                    "status": result["status"],
                    "seconds": result["local_total_seconds"],
                    "rpc_passed": (result["raw_rpc"] or {}).get("passed"),
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
