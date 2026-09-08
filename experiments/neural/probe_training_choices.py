"""Isolated CUDA probes of capacity, replay, and experimental BF16 autocast.

The parameter dtype stays FP32. Autocast is explicitly recorded separately;
unsupported custom operations remain failures, never silent FP32 fallbacks.
These selected-pair measurements do not constitute a full BREC score.
"""

from __future__ import annotations

import argparse
import gc
import math
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn

from experiments._provenance import atomic_write_json, source_manifest
from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural import benchmark_backbones as cost
from experiments.neural import train_brec as training
from experiments.neural.audit_trained_pair import AuditConfig, numerical_metrics
from ilg_tower.neural.matrix_backend import MatrixBackendLimits


class PrecisionProbe(nn.Module):
    """Keep FP32 master weights and loss inputs; record actual linear dtypes."""

    def __init__(self, model, precision):
        super().__init__()
        if precision not in ("fp32", "amp-bf16"):
            raise ValueError("unsupported probe precision")
        self.model = model
        self.precision = precision
        self.linear_output_dtypes = Counter()
        counter = self.linear_output_dtypes

        def observe(module, args, output):
            # Capture only the counter, not this wrapper: a bound-method hook
            # would retain model -> hook -> wrapper -> model reference cycles.
            counter[str(output.dtype)] += 1

        self._hook_handles = []
        for module in model.modules():
            if isinstance(module, nn.Linear):
                self._hook_handles.append(module.register_forward_hook(observe))

    def close(self):
        """Remove instrumentation before releasing the trained model."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def forward(self, *args, **kwargs):
        device = next(self.model.parameters()).device.type
        with torch.autocast(device, dtype=torch.bfloat16, enabled=self.precision == "amp-bf16"):
            result = self.model(*args, **kwargs)
        return result.float()

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)


def audit_weights(checkpoint, graphs, config, factory, limits):
    """Fresh same-weight FP64 GPU diagnostic on small dense carriers only."""
    import numpy as np

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    replay_config = replace(config, dtype="float64", backend="dense", checkpoint_layers=False)
    model = factory(replay_config)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    store = training._PlanStore(replay_config, limits, checkpoint.parent / "audit-plans")
    rng = np.random.default_rng(20260908)
    outputs = []
    with torch.no_grad():
        for graph in graphs:
            samples = []
            for _ in range(4):
                permuted = training.relabel(graph, rng.permutation(graph.order))
                samples.append(training._forward(model, store, permuted).cpu())
            outputs.append(torch.stack(samples))
    # These two controls have independently retained exact minimum line depth 3.
    below = config.depth < 3
    result = numerical_metrics(*outputs, config=AuditConfig(), below_exact_minimum=below)
    result.update(
        status="completed",
        execution=(
            f"same trained FP32 weights evaluated in FP64; {config.device} dense; "
            "four fresh permutations"
        ),
        dtype="float64",
        backend="dense",
        device=config.device,
        permutations=4,
        seed=20260908,
        exact_minimum_depth=3,
        relative_gap_threshold=AuditConfig().relative_gap_threshold,
        relabeling_tolerance=AuditConfig().relabeling_tolerance,
        scope="same-weight numerical diagnostic; not a BREC score or formal certificate",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cost", "train"], default="cost")
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument("--depth", type=int, default=3, choices=range(4))
    parser.add_argument("--backbone", choices=["ppgnpp", "g2n2", "jointilg3"], required=True)
    parser.add_argument("--backend", choices=["dense", "orbital", "fourier"], default="fourier")
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--precision", choices=["fp32", "amp-bf16"], default="fp32")
    parser.add_argument("--loss-dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--budget-gb", type=float, default=94)
    parser.add_argument("--max-orbitals", type=int, default=160_000_000)
    parser.add_argument("--cpu-gb", type=float, default=40)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--relabelings", type=int, default=32)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--checkpoint-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--fourier-transform-chunk-entries",
        type=int,
        default=training.BrecTrainingConfig.fourier_transform_chunk_entries,
        help="Fourier only: spatial entries per Walsh-transform tile; larger tiles reduce launches",
    )
    parser.add_argument(
        "--fourier-product-channel-chunk",
        type=int,
        default=training.BrecTrainingConfig.fourier_product_channel_chunk,
        help="Fourier only: channels per character-block product; larger tiles use more memory",
    )
    parser.add_argument(
        "--joint-pair-chunk-size",
        type=int,
        default=training.BrecTrainingConfig.joint_pair_chunk_size,
        help="jointilg3 only: target pairs per message tile; larger tiles use more memory",
    )
    parser.add_argument(
        "--joint-replacement-chunk-size",
        type=int,
        default=training.BrecTrainingConfig.joint_replacement_chunk_size,
        help="jointilg3 only: replacement vertices per message tile; all replacements are retained",
    )
    parser.add_argument("--measure-over-estimate", action="store_true")
    parser.add_argument("--audit-weights", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/pro96"))
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output; probe receipts are never overwritten")
    if args.mode == "train" and args.output.with_suffix(".pt").exists():
        parser.error("choose a new output; the associated trained checkpoint already exists")
    if args.mode == "train" and args.output.suffix == ".pt":
        parser.error("the JSON receipt and trained .pt checkpoint need different paths")
    if args.pair not in range(400) or args.width < 2:
        parser.error("need a main BREC pair and width >= 2; LayerNorm(1) collapses features")
    if args.audit_weights and (args.mode != "train" or args.pair not in (333, 336)):
        parser.error("bounded FP64 audit is available only for trained controls 333 and 336")
    if args.mode == "train" and args.measure_over_estimate:
        parser.error("--measure-over-estimate is supported only by cost probes")
    if any(not math.isfinite(value) or value <= 0 for value in (args.budget_gb, args.cpu_gb)):
        parser.error("memory budgets must be finite and positive")
    config = training.BrecTrainingConfig(
        backbone=args.backbone,
        backend=args.backend,
        depth=args.depth,
        hidden_dim=args.width,
        layers=args.layers,
        device="cuda",
        dtype="float32",
        loss_dtype=args.loss_dtype,
        pair_gradient_replay=args.replay,
        checkpoint_layers=args.checkpoint_layers,
        fourier_transform_chunk_entries=args.fourier_transform_chunk_entries,
        fourier_product_channel_chunk=args.fourier_product_channel_chunk,
        joint_pair_chunk_size=args.joint_pair_chunk_size,
        joint_replacement_chunk_size=args.joint_replacement_chunk_size,
        epochs=args.epochs,
        relabelings=args.relabelings,
        seed=args.seed,
    )
    limits = MatrixBackendLimits(
        preferred_device_bytes=min(80_000_000_000, int(args.budget_gb * 1e9)),
        hard_device_bytes=int(args.budget_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_gb * 1e9),
        max_orbitals=args.max_orbitals,
    )
    dataset = load_brec_artifact()
    graphs = tuple(to_indexed_graph(g) for g in dataset[args.pair])
    factory = training.make_model
    cost_factory = cost.make_model
    wrappers = []

    def probe_factory(cfg):
        model = PrecisionProbe(factory(cfg), args.precision)
        wrappers.append(model)
        return model

    generators = None
    if args.backend == "fourier" and args.depth:
        from ilg_tower.neural.fourier_backend import cfi_root_generators

        def generators():
            return tuple(
                cfi_root_generators(args.pair, side, g)
                for side, g in zip(("left", "right"), graphs, strict=True)
            )

    try:
        training.make_model = cost.make_model = probe_factory
        if args.mode == "cost":
            record = cost.benchmark_cell(
                *graphs,
                config=config,
                limits=limits,
                cache_dir=args.cache_dir,
                warmup=args.warmup,
                repeats=args.repeats,
                root_generator_factory=generators,
                measure_over_estimate=args.measure_over_estimate,
            )
        else:
            record = training.train_cell(
                *graphs,
                pair_index=args.pair,
                config=config,
                limits=limits,
                cache_dir=args.cache_dir,
                checkpoint_path=args.output.with_suffix(".pt"),
            )
    finally:
        training.make_model, cost.make_model = factory, cost_factory
        for wrapper_index in range(len(wrappers)):
            wrappers[wrapper_index].close()
    record.update(
        pair_index=args.pair,
        probe_precision=args.precision,
        parameter_dtype="float32",
        loss_input_dtype="float32",
        loss_compute_dtype=args.loss_dtype,
        probe_mode=args.mode,
        dataset_sha256=BREC_ARTIFACT_SHA256,
        probe_scope="selected-pair experiment; not a complete BREC result or coverage guarantee",
        observed_linear_output_dtypes=dict(
            sum((w.linear_output_dtypes for w in wrappers), Counter())
        ),
        precision_policy={
            "autocast": args.precision == "amp-bf16",
            "autocast_dtype": "bfloat16" if args.precision == "amp-bf16" else None,
            "master_parameter_dtype": "float32",
            "adapter_output_and_loss_input_dtype": "float32",
            "loss_compute_dtype": args.loss_dtype,
            "gradient_scaling": False,
            "tf32": False,
            "memory_preflight_dtype": config.dtype,
            "note": "autocast chooses eligible operation dtypes; this is not all-BF16 execution",
        },
        requested_config=asdict(config),
    )
    # BF16 is an experimental numerical variant even when the schedule matches BREC.
    record["standard_fp32_execution"] = args.precision == "fp32" and args.loss_dtype == "float32"
    root = Path(__file__).resolve().parents[2]
    record["probe_source_manifest"] = source_manifest(
        [
            Path(__file__),
            "experiments/neural/train_brec.py",
            "experiments/neural/benchmark_backbones.py",
            "src/ilg_tower/neural/gradient_replay.py",
            "src/ilg_tower/neural/backbones.py",
            "src/ilg_tower/neural/matrix_backend.py",
            "src/ilg_tower/neural/fourier_backend.py",
            "src/ilg_tower/neural/joint_ilg3.py",
            "src/ilg_tower/neural/layers.py",
            "src/ilg_tower/neural/universal_adapter.py",
            "experiments/neural/audit_trained_pair.py",
            "experiments/neural/brec_rpc.py",
            "experiments/brec/common.py",
            "results/brec_min_depth_ledger.json",
        ],
        root=root,
    )
    atomic_write_json(args.output, record)
    if args.audit_weights and record["status"] == "completed":
        try:
            # Free trained FP32 tensors before the separate audit; its memory is not
            # included in the already recorded training peak.
            wrappers.clear()
            gc.collect()
            torch.cuda.empty_cache()
            record["fp64_weight_audit"] = audit_weights(
                args.output.with_suffix(".pt"), graphs, config, factory, limits
            )
        except Exception as error:
            record["fp64_weight_audit"] = {"status": "failed", "error": str(error)}
        atomic_write_json(args.output, record)
    print(
        {
            k: record.get(k)
            for k in (
                "pair_index",
                "status",
                "error",
                "probe_precision",
                "cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes",
                "elapsed_seconds",
                "median_seconds",
                "raw_rpc",
                "fp64_weight_audit",
            )
        },
        flush=True,
    )
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
