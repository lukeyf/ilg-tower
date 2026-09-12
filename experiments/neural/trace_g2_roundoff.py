"""Three same-view G2N2 forwards with small layer traces; no BREC score.

Default prints the plan. An external controller must bound execution time.
Trace timings include sampling and synchronization, so are diagnostic costs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.neural.probe_streaming_throughput import (
    differences,
    peaks,
    state_digest,
    synchronize,
)
from experiments.neural.run_canonical_fourier import (
    OFFICIAL_SHA256,
    R3_PAIRS,
    atomic_json,
    construct_encoder,
    file_sha256,
    load_brec_artifact,
    prepare_views,
    worker_sources,
)
from ilg_tower.neural import streaming_executor as execution
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_ops import PairStructure


@torch.no_grad()
def trace_forward(encoder, backend, *, rows=131_072, channels=1, sample_count=128, progress=None):
    """Use production layer functions; retain CPU samples, never full pair states."""
    if execution._kind(encoder) != "g2n2" or sample_count < 1:
        raise ValueError("this trace supports G2N2 and a positive sample count")
    encoder.eval()
    prototype = next(encoder.parameters())
    device = prototype.device
    options = execution.StreamingOptions(rows, channels)
    ops = PairStructure(backend, row_chunk_size=rows)
    selected = np.linspace(
        0, ops.pair_state_count - 1, min(sample_count, ops.pair_state_count), dtype=np.int64
    )
    selected_device = torch.from_numpy(selected).to(device)
    tensors, timings = {}, {}

    def retain(prefix, pairs, nodes, summary):
        tensors[prefix + ".pair_sample"] = pairs[selected_device].detach().cpu().clone()
        tensors[prefix + ".nodes"] = nodes.detach().cpu().clone()
        tensors[prefix + ".summary"] = summary.detach().cpu().clone()

    synchronize(device)
    started = time.perf_counter()
    pairs, nodes = execution._initial(encoder, ops, prototype)
    initial_summary = execution._summary(encoder, pairs, nodes, ops, 0)
    summaries = [initial_summary] if encoder.readout_layers == "all" else []
    retain("initial", pairs, nodes, initial_summary)
    synchronize(device)
    timings["initial"] = time.perf_counter() - started

    for index, layer in enumerate(encoder.layers):
        label = f"layer{index + 1}"
        if progress:
            progress(dict(phase="layer", layer=index + 1))
        phase_parts = {"pair_pre_sine": [], "node_pre_sine": []}

        def capture(name, indices, phase_parts=phase_parts):
            offset = 0

            def on_activation(module, args):
                nonlocal offset
                value = args[0]
                first, last = np.searchsorted(indices, (offset, offset + len(value)))
                if last > first:
                    local = torch.from_numpy(indices[first:last] - offset).to(value.device)
                    phase_parts[name].append(value[local].detach().cpu().clone())
                offset += len(value)

            return on_activation

        hooks = [
            layer.pair_update[1].register_forward_pre_hook(capture("pair_pre_sine", selected)),
            layer.node_update[1].register_forward_pre_hook(
                capture("node_pre_sine", np.arange(len(nodes), dtype=np.int64))
            ),
        ]
        synchronize(device)
        started = time.perf_counter()
        try:
            pairs, nodes = execution._layer_forward(encoder, index, pairs, nodes, ops, options)
        finally:
            for hook in hooks:
                hook.remove()
        summary = execution._summary(encoder, pairs, nodes, ops, index + 1)
        if encoder.readout_layers == "all" or index == len(encoder.layers) - 1:
            summaries.append(summary)
        retain(label, pairs, nodes, summary)
        for name, parts in phase_parts.items():
            tensors[label + "." + name] = torch.cat(parts)
        synchronize(device)
        timings[label] = time.perf_counter() - started
        if progress:
            progress(dict(phase="layer_complete", layer=index + 1, seconds=timings[label]))

    def head_phase(module, args):
        tensors["head.pre_sine"] = args[0].detach().cpu().clone()

    hook = encoder.head[1].register_forward_pre_hook(head_phase)
    synchronize(device)
    started = time.perf_counter()
    try:
        tensors["output"] = encoder.head(torch.cat(summaries)).detach().cpu().clone()
    finally:
        hook.remove()
    synchronize(device)
    timings["head"] = time.perf_counter() - started
    return tensors, dict(
        stage_seconds=timings,
        pair_sample_indices=selected.tolist(),
        timing_scope="Includes diagnostic sampling, pooling and synchronization",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pair", type=int, choices=R3_PAIRS, default=345)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--row-chunk-size", type=int, default=131_072)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_v3.npy"))
    parser.add_argument(
        "--artifact", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_nonGNN.npy")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache/roundoff-trace"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=64)
    parser.add_argument("--scale-reference-order", type=int, default=None)
    args = parser.parse_args(argv)
    if (
        args.row_chunk_size < 1
        or args.hard_device_gb <= 0
        or args.cpu_plan_gb <= 0
        or (args.scale_reference_order is not None and args.scale_reference_order < 1)
    ):
        parser.error("invalid row tile, budget or scaling reference")
    cases = (("main0-c1-a", 1), ("main0-c1-b", 1), ("main0-c2", 2))
    plan = dict(
        model="g2n2",
        pair=args.pair,
        seed=args.seed,
        cases=cases,
        row_chunk_size=args.row_chunk_size,
        sample_count=128,
        scale_reference_order=args.scale_reference_order,
        scope="Same-view numerical diagnosis only; no training or BREC score",
    )
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if args.out is None:
        parser.error("execution requires a fresh --out directory")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "plan.json", plan)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no CPU fallback")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(
            min(
                1.0,
                args.hard_device_gb * 1e9 / torch.cuda.get_device_properties(device).total_memory,
            ),
            device,
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    if file_sha256(args.data) != OFFICIAL_SHA256:
        raise ValueError("official dataset hash mismatch")
    started = time.time()

    def progress(value):
        atomic_json(
            args.out / "progress.json",
            dict(value, updated_unix=time.time(), elapsed_seconds=time.time() - started),
        )

    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.hard_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_orbitals=160_000_000,
    )
    raw, roots = np.load(args.data, allow_pickle=True), load_brec_artifact(args.artifact)
    views, families, receipt = prepare_views(
        raw,
        roots[args.pair],
        args.pair,
        relabelings=2,
        limits=limits,
        cache_dir=args.cache,
        progress=progress,
    )
    atomic_json(args.out / "cohorts.json", receipt)
    torch.manual_seed(args.seed)
    encoder = construct_encoder("g2n2").double()
    initial_digest = state_digest(encoder.state_dict())
    scaling = None
    if args.scale_reference_order is not None:
        from ilg_tower.neural.cell_scale import apply_cell_scale

        scaling = apply_cell_scale(
            encoder,
            carrier_order=max(f.shared_backend.order for f in families),
            reference_order=args.scale_reference_order,
        ).as_dict()
    encoder.to(device)
    for family in families if device.type == "cuda" else ():
        family.shared_backend._cuda_metadata_for(next(encoder.parameters()))
    binding = dict(
        plan,
        initial_state_sha256=initial_digest,
        scaling=scaling,
        execution_state_sha256=state_digest(encoder.state_dict()),
        initialization="one construct_encoder after torch.manual_seed; performance only",
        source_manifest=worker_sources(),
        trace_sha256=file_sha256(Path(__file__)),
        data_sha256=OFFICIAL_SHA256,
        artifact_sha256=file_sha256(args.artifact),
        device=str(device),
        torch=str(torch.__version__),
    )
    atomic_json(args.out / "binding.json", binding)
    reference, completed = None, []
    for name, channels in cases:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        try:
            tensors, detail = trace_forward(
                encoder,
                views["main"][0],
                rows=args.row_chunk_size,
                channels=channels,
                progress=lambda value, case=name: progress(dict(value, case=case)),
            )
            path = args.out / (name + ".pt")
            torch.save(tensors, path)
            finite = all(bool(torch.isfinite(t).all()) for t in tensors.values())
            record = dict(
                status="complete" if finite else "nonfinite",
                case=name,
                binding=binding,
                seconds=time.perf_counter() - before,
                **detail,
                **peaks(device),
                tensor_artifact_sha256=file_sha256(path),
                max_absolute_values={
                    k: float(t.abs().max()) if t.numel() else 0.0 for k, t in tensors.items()
                },
                comparison_to_first=None if reference is None else differences(tensors, reference),
            )
            atomic_json(args.out / (name + ".json"), record)
            if not finite:
                raise FloatingPointError("nonfinite trace; raw tensors retained")
            if (
                max(
                    record.get("cuda_peak_allocated_bytes", 0),
                    record.get("cuda_peak_reserved_bytes", 0),
                )
                > limits.hard_device_bytes
            ):
                raise MemoryError("trace exceeded the configured CUDA memory budget")
            if reference is None:
                reference = tensors
            completed.append(name)
            print(
                json.dumps(
                    dict(case=name, seconds=record["seconds"], stages=detail["stage_seconds"])
                ),
                flush=True,
            )
        except Exception as error:
            atomic_json(
                args.out / "completion.json",
                dict(
                    status="needs_review",
                    completed=completed,
                    case=name,
                    error=f"{type(error).__name__}: {error}",
                    **peaks(device),
                ),
            )
            raise
    atomic_json(
        args.out / "completion.json",
        dict(
            status="complete", completed=completed, completed_unix=time.time(), scope=plan["scope"]
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
