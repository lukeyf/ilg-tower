"""Measure full adapter training work with dense and exact orbital execution.

A cost cell uses the same two BREC graphs, initialization and model configuration
for each executor. Preparation and neural execution are measured separately.
Warmups populate Adam state; measured repetitions then time forward, backward and
optimizer operations. No learned benchmark score is inferred from these timings.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from experiments._provenance import atomic_write_json, source_manifest
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    load_brec_artifact,
    to_indexed_graph,
)
from experiments.neural.train_brec import (
    BrecTrainingConfig,
    _cuda_device_index,
    _PlanStore,
    _preflight_pair,
    backbone_label,
    make_model,
    stable_seed,
    training_loss,
)
from ilg_tower.graphs import GraphResourceError
from ilg_tower.neural.gradient_replay import PairGradientReplay
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, root_graph_digest


def _cost_preflight_pair(
    store, left, right, parameter_bytes, *, measure_over_estimate, cuda_allocator_cap_active
):
    """Optionally measure past a device estimate under a real allocator cap.

    Only the final two-graph estimate comparison sees the enlarged allowance.
    Plan loading remains bound to the original store and its original limits;
    CPU limits and individual backend operation guards are unchanged.
    """
    if type(measure_over_estimate) is not bool:
        raise ValueError("measure_over_estimate must be Boolean")
    if not measure_over_estimate:
        return _preflight_pair(store, left, right, parameter_bytes)
    if torch.device(store.config.device).type != "cuda" or not cuda_allocator_cap_active:
        raise ValueError("measuring over an estimate requires CUDA with an active allocator cap")
    estimate_store = SimpleNamespace(
        config=store.config,
        limits=replace(
            store.limits, hard_device_bytes=max(sys.maxsize, store.limits.hard_device_bytes)
        ),
        load=store.load,
    )
    return _preflight_pair(estimate_store, left, right, parameter_bytes)


def benchmark_cell(
    left,
    right,
    *,
    config,
    limits=None,
    cache_dir,
    warmup=1,
    repeats=3,
    root_generators=None,
    root_generator_factory=None,
    measure_over_estimate=False,
):
    """Return timings or an explicit failed cell; CUDA peaks are null on CPU."""
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats positive integers")
    limits = limits or MatrixBackendLimits()
    store = _PlanStore(config, limits, cache_dir)
    cuda = torch.device(config.device).type == "cuda"
    original_fraction = None
    cuda_allocator_device = None
    cuda_stats_ready = False
    cap_applied = False
    result = {
        "schema": "ilg-adapter-cost-v1",
        "loss_compute_dtype": "float64"
        if "float64" in (config.dtype, config.loss_dtype)
        else "float32",
        "config": asdict(config),
        "execution": config.execution,
        "backbone_label": backbone_label(config.backbone),
        "limits": asdict(limits),
        "root_digests": [root_graph_digest(g) for g in (left, right)],
        "warmup": warmup,
        "repeats": repeats,
        "status": "running",
        "cuda_peak_allocated_bytes": None,
        "cuda_peak_reserved_bytes": None,
        "measure_over_estimate_requested": measure_over_estimate,
        "gpu_estimate_override_applied": False,
        "scope": "one two-graph adapter loss; no RPC score or trained expressivity claim",
    }
    started = perf_counter()

    def synchronize():
        if cuda:
            torch.cuda.synchronize(config.device)

    try:
        if type(measure_over_estimate) is not bool or (measure_over_estimate and not cuda):
            raise ValueError("measure_over_estimate requires a CUDA device and Boolean flag")
        if cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            cuda_allocator_device = _cuda_device_index(config.device)
            getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
            original_fraction = getter(cuda_allocator_device) if getter else 1.0
            total = torch.cuda.get_device_properties(config.device).total_memory
            fraction = min(original_fraction, limits.hard_device_bytes / total, 1.0)
            torch.cuda.set_per_process_memory_fraction(fraction, cuda_allocator_device)
            cap_applied = True
            result["cuda_allocator_memory_fraction"] = fraction
            result["cuda_allocator_cap_bytes"] = int(fraction * total)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(config.device)
            cuda_stats_ready = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            result["cuda_device_name"] = torch.cuda.get_device_name(config.device)
        seed = stable_seed("ilg-cost-weights-v1", config.seed)
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed_all(seed)
        model = make_model(config)
        result["model_seed"] = seed
        parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        result["parameter_count"] = sum(p.numel() for p in model.parameters())
        before = perf_counter()
        try:
            generation_started = perf_counter()
            try:
                if root_generator_factory is not None:
                    if root_generators is not None:
                        raise ValueError("supply either root generators or their factory")
                    root_generators = root_generator_factory()
                if root_generators is not None:
                    if len(root_generators) != 2:
                        raise ValueError("cost execution requires generators for both roots")
                    store.register_generators(left, root_generators[0])
                    store.register_generators(right, root_generators[1])
            finally:
                result["generator_preparation_seconds"] = perf_counter() - generation_started
            result["preflight"] = _cost_preflight_pair(
                store,
                left,
                right,
                parameter_bytes,
                measure_over_estimate=measure_over_estimate,
                cuda_allocator_cap_active=cap_applied,
            )
            result["gpu_estimate_override_applied"] = (
                result["preflight"]["estimated_device_bytes"] > limits.hard_device_bytes
            )
            # Keep current root/top plans resident. Generator discovery/binding,
            # compilation and disk reads are charged to preparation, while
            # forward/backward timings measure the neural computation itself.
            prepared = [store.branches(graph) for graph in (left, right)]
        finally:
            result["preparation_seconds"] = perf_counter() - before
        result["plans"] = store.estimates
        result["backend_disk_hits"] = store.disk_hits
        result["backend_accesses"] = store.calls
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            foreach=False,
        )
        model.train()
        samples = []
        for iteration in range(warmup + repeats):
            optimizer.zero_grad(set_to_none=False)
            synchronize()
            before = perf_counter()
            if config.pair_gradient_replay:
                replay = PairGradientReplay(
                    lambda: model(left, *prepared[0]), lambda: model(right, *prepared[1])
                )
                first, second = replay.forward()
            else:
                first = model(left, *prepared[0])
                second = model(right, *prepared[1])
            loss = training_loss(
                first,
                second,
                omit_root_order=(config.adapter == "connected" and left.order == right.order),
                dtype=getattr(torch, config.loss_dtype),
            )
            synchronize()
            forward_seconds = perf_counter() - before
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite cost loss")
            if iteration == 0:
                result["initial_outputs"] = [
                    first.detach().cpu().tolist(),
                    second.detach().cpu().tolist(),
                ]
            synchronize()
            before = perf_counter()
            if config.pair_gradient_replay:
                replay.backward(loss)
            else:
                loss.backward()
            synchronize()
            backward_seconds = perf_counter() - before
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError("nonfinite cost gradient")
            synchronize()
            before = perf_counter()
            optimizer.step()
            synchronize()
            optimizer_seconds = perf_counter() - before
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("nonfinite cost parameter")
            if iteration >= warmup:
                samples.append(
                    {
                        "forward_seconds": forward_seconds,
                        "backward_seconds": backward_seconds,
                        "optimizer_seconds": optimizer_seconds,
                        "step_seconds": forward_seconds + backward_seconds + optimizer_seconds,
                    }
                )
            del first, second, loss
        result["samples"] = samples
        result["median_seconds"] = {
            key: statistics.median(row[key] for row in samples) for key in samples[0]
        }
        result["status"] = "completed"
    except (GraphResourceError, MemoryError, torch.cuda.OutOfMemoryError) as error:
        result.update(status="resource_limited", error_type=type(error).__name__, error=str(error))
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
    finally:
        if cuda_stats_ready:
            result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(config.device)
            result["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(config.device)
            if (
                max(result["cuda_peak_reserved_bytes"], result["cuda_peak_allocated_bytes"])
                > limits.hard_device_bytes
            ):
                result.update(status="resource_limited", error="reserved CUDA peak exceeded budget")
        if cap_applied and original_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(original_fraction, cuda_allocator_device)
        result["elapsed_seconds"] = perf_counter() - started
        result["torch_version"] = torch.__version__
        result["cuda_runtime_version"] = torch.version.cuda
        result["measurement_note"] = (
            "synchronized execution; peaks include warmup/model/Adam; "
            "preparation includes cache I/O; "
            "generator preparation is included in preparation and elapsed time; "
            "device-wide driver and other processes are not measured; "
            "warmup=0 includes first-step Adam initialization; zero_grad is outside phase timings"
            "; pair gradient replay, when enabled, charges recomputed forwards to backward time"
        )
        if config.execution == "streaming":
            result["measurement_note"] += (
                "; streamed encoder backward includes layer-prefix and pointwise recomputation; "
                "plan estimates use the streaming array proxy, not a measured allocator bound"
            )
        gc.collect()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/neural-cost-plans"))
    parser.add_argument("--pair-indices", type=int, nargs="+", default=[0, 110, 354, 356, 359])
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=["ppgnpp", "g2n2", "cospppgnpp", "jointilg3"],
        default=["ppgnpp", "g2n2"],
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["dense", "orbital", "fourier"],
        default=["dense", "orbital"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument(
        "--loss-dtype",
        choices=["float32", "float64"],
        default="float32",
        help="minimum precision for the small-output cosine loss; graph states are unchanged",
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument(
        "--execution",
        choices=["canonical", "streaming"],
        default=BrecTrainingConfig.execution,
        help="streaming retains the selected model equations and recomputes bounded execution",
    )
    parser.add_argument(
        "--activation-name",
        choices=["relu", "sine"],
        default=BrecTrainingConfig.activation_name,
    )
    parser.add_argument(
        "--activation-frequency", type=float, default=BrecTrainingConfig.activation_frequency
    )
    parser.add_argument(
        "--streaming-row-chunk-size", type=int, default=BrecTrainingConfig.streaming_row_chunk_size
    )
    parser.add_argument(
        "--streaming-channel-chunk-size",
        type=int,
        default=BrecTrainingConfig.streaming_channel_chunk_size,
    )
    parser.add_argument("--normalization", choices=["none", "layernorm"], default="layernorm")
    parser.add_argument(
        "--pair-gradient-replay",
        action="store_true",
        help="recompute left/right graph forwards to retain one graph's autograd tape at a time",
    )
    parser.add_argument("--max-orbitals", type=int, default=2_000_000)
    parser.add_argument("--fourier-transform-chunk-entries", type=int, default=65536)
    parser.add_argument("--fourier-product-channel-chunk", type=int, default=4)
    parser.add_argument(
        "--joint-pair-chunk-size",
        type=int,
        default=BrecTrainingConfig.joint_pair_chunk_size,
        help="jointilg3 only: target pairs per message tile; larger tiles use more memory",
    )
    parser.add_argument(
        "--joint-replacement-chunk-size",
        type=int,
        default=BrecTrainingConfig.joint_replacement_chunk_size,
        help="jointilg3 only: replacement vertices per message tile; all replacements are retained",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--preferred-device-gb", type=float, default=40)
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=8)
    parser.add_argument(
        "--measure-over-estimate",
        action="store_true",
        help=(
            "CUDA only: measure despite the conservative two-graph memory estimate; "
            "retain the allocator cap, CPU limits and backend operation guards"
        ),
    )
    args = parser.parse_args(argv)
    if args.measure_over_estimate and torch.device(args.device).type != "cuda":
        parser.error("--measure-over-estimate requires a CUDA device")
    if args.output.exists():
        parser.error("choose a new output path; existing results are never overwritten")
    if any(i not in range(400) for i in args.pair_indices):
        parser.error("pair indices must be 0..399")
    for name in ("pair_indices", "depths", "backbones", "backends"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f"duplicate {name}")
    dataset = load_brec_artifact(args.artifact)
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.preferred_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_orbitals=args.max_orbitals,
    )
    base = BrecTrainingConfig(
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        device=args.device,
        dtype=args.dtype,
        loss_dtype=args.loss_dtype,
        seed=args.seed,
        normalization=args.normalization,
        pair_gradient_replay=args.pair_gradient_replay,
        fourier_transform_chunk_entries=args.fourier_transform_chunk_entries,
        fourier_product_channel_chunk=args.fourier_product_channel_chunk,
        joint_pair_chunk_size=args.joint_pair_chunk_size,
        joint_replacement_chunk_size=args.joint_replacement_chunk_size,
        execution=args.execution,
        activation_name=args.activation_name,
        activation_frequency=args.activation_frequency,
        streaming_row_chunk_size=args.streaming_row_chunk_size,
        streaming_channel_chunk_size=args.streaming_channel_chunk_size,
    )
    root = Path(__file__).resolve().parents[2]
    manifest = source_manifest(
        [
            Path(__file__),
            "experiments/neural/train_brec.py",
            "experiments/neural/brec_rpc.py",
            "src/ilg_tower/neural/backbones.py",
            "src/ilg_tower/neural/layers.py",
            "src/ilg_tower/neural/matrix_backend.py",
            "src/ilg_tower/neural/fourier_backend.py",
            "experiments/brec/audit_cfi_cycle_wht.py",
            "experiments/brec/audit_cfi_backbones.py",
            "publication/evidence/brec_cfi_backbone_manifest_v2.json",
            "src/ilg_tower/neural/universal_adapter.py",
            "src/ilg_tower/neural/gradient_replay.py",
            "src/ilg_tower/graphs.py",
            "src/ilg_tower/neural/line_adapter.py",
            "experiments/brec/common.py",
            "experiments/brec/audit_orbital_depth.py",
            "experiments/brec/audit_streamed_orbital_depth.py",
        ]
        + (["src/ilg_tower/neural/cosparsify.py"] if "cospppgnpp" in args.backbones else [])
        + (
            ["src/ilg_tower/neural/joint_ilg3.py"]
            if "jointilg3" in args.backbones or args.execution == "streaming"
            else []
        )
        + (
            [
                "src/ilg_tower/neural/streaming_executor.py",
                "src/ilg_tower/neural/streaming_ops.py",
                "src/ilg_tower/neural/streaming_extra_layers.py",
            ]
            if args.execution == "streaming"
            else []
        ),
        root=root,
    )
    planned = len(args.pair_indices) * len(args.depths) * len(args.backbones) * len(args.backends)
    records = []
    for index in args.pair_indices:
        graphs = tuple(to_indexed_graph(g) for g in dataset[index])
        for depth in args.depths:
            for backbone in args.backbones:
                for backend in args.backends:
                    config = replace(base, depth=depth, backbone=backbone, backend=backend)
                    generator_factory = None
                    if backend == "fourier" and depth > 0:

                        def generator_factory(index=index, graphs=graphs):
                            from ilg_tower.neural.fourier_backend import cfi_root_generators

                            return tuple(
                                cfi_root_generators(index, "left" if side == 0 else "right", graph)
                                for side, graph in enumerate(graphs)
                            )

                    row = benchmark_cell(
                        *graphs,
                        config=config,
                        limits=limits,
                        cache_dir=args.cache_dir,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        root_generator_factory=generator_factory,
                        measure_over_estimate=args.measure_over_estimate,
                    )
                    row["pair_index"] = index
                    records.append(row)
                    atomic_write_json(
                        args.output,
                        {
                            "schema": "ilg-adapter-cost-study-v1",
                            "dataset_sha256": BREC_ARTIFACT_SHA256,
                            "source_manifest": manifest,
                            "planned_cells": planned,
                            "recorded_cells": len(records),
                            "records": records,
                        },
                    )
                    print(
                        f"{len(records)}/{planned}: pair {index}, {backbone}, "
                        f"r={depth}, {backend}: {row['status']}",
                        flush=True,
                    )
    return 0 if all(r["status"] == "completed" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
