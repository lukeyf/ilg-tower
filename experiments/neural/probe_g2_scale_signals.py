"""Four actual G2N2 views at three fixed scales; no training or BREC score.

Default previews the plan. Enforce a 20-minute external timeout when executing.
Only structural plans are shared; every view executes its own complete model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.neural.probe_streaming_throughput import peaks, state_digest, synchronize
from experiments.neural.run_canonical_fourier import (
    OFFICIAL_SHA256,
    R3_PAIRS,
    atomic_json,
    construct_encoder,
    file_sha256,
    load_brec_artifact,
    predict,
    prepare_views,
    worker_sources,
)
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder

REFERENCES = (128, 16, 2)
LABELS = ("main0", "main1", "reliability0", "reliability1")


def signal_norms(values):
    """Descriptive differences between two graph views, not a statistical test."""
    finite = bool(torch.isfinite(values).all())
    return dict(
        finite=finite,
        main_difference_norm=float(torch.linalg.vector_norm(values[0] - values[1]))
        if finite
        else None,
        own_difference_norm=float(torch.linalg.vector_norm(values[2] - values[3]))
        if finite
        else None,
        per_view_norms=torch.linalg.vector_norm(values, dim=1).tolist() if finite else None,
    )


@torch.no_grad()
def measure_scale(template, views, *, reference_order, carrier_order, device, progress=None):
    """Copy identical initial parameters before applying this scale exactly once."""
    encoder = deepcopy(template)
    profile = apply_cell_scale(
        encoder, carrier_order=carrier_order, reference_order=reference_order
    )
    initial_state = {
        key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()
    }
    model = (
        StreamingEncoder(encoder, row_chunk_size=131_072, channel_chunk_size=1).to(device).eval()
    )
    device = next(encoder.parameters()).device
    payload = dict(initial_state=initial_state, cell_scale=profile.as_dict(), views={})
    if progress:
        progress(dict(phase="case_start", scale_reference_order=reference_order), payload)
    timings = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    started = time.perf_counter()
    for label in LABELS:
        captured = {}

        def before_head(module, args, captured=captured):
            captured["pooled"] = args[0].detach().cpu().clone()

        def after_head(module, args, output, captured=captured):
            captured["head_pre_sine"] = output.detach().cpu().clone()

        hooks = [
            encoder.head[0].register_forward_pre_hook(before_head),
            encoder.head[0].register_forward_hook(after_head),
        ]
        if progress:
            progress(dict(phase="forward", view=label), None)
        before = time.perf_counter()
        try:
            captured["embedding"] = predict(model, views[label], "g2n2").detach().cpu().clone()
        finally:
            for hook in hooks:
                hook.remove()
        synchronize(device)
        timings[label] = time.perf_counter() - before
        payload["views"][label] = captured
        if progress:
            progress(dict(phase="view_complete", view=label, seconds=timings[label]), payload)
        if not all(torch.isfinite(value).all() for value in captured.values()):
            raise FloatingPointError("nonfinite view; partial raw tensors retained")
    statistics = {
        key: signal_norms(torch.stack([payload["views"][label][key] for label in LABELS]))
        for key in ("embedding", "pooled", "head_pre_sine")
    }
    pooled = torch.stack([payload["views"][label]["pooled"] for label in LABELS])
    h = encoder.hidden_dim
    statistics["pooled_by_layer"] = dict(initial=signal_norms(pooled[:, :5]))
    for index in range(len(encoder.layers)):
        first = 5 + index * 3 * h
        statistics["pooled_by_layer"][str(index + 1)] = signal_norms(
            pooled[:, first : first + 3 * h]
        )
    final_digest = state_digest(encoder.state_dict())
    if final_digest != state_digest(initial_state):
        raise RuntimeError("inference changed model parameters")
    record = dict(
        status="complete",
        scale_reference_order=reference_order,
        cell_scale=profile.as_dict(),
        initial_state_sha256=final_digest,
        view_labels=list(LABELS),
        row_chunk_size=131_072,
        channel_chunk_size=1,
        per_view_seconds=timings,
        elapsed_seconds=time.perf_counter() - started,
        statistics=statistics,
        **peaks(device),
    )
    del model, encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record, payload


def save_payload(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pair", type=int, choices=R3_PAIRS, default=345)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_v3.npy"))
    parser.add_argument(
        "--artifact", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_nonGNN.npy")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache/g2-scale-signals"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hard-device-gb", type=float, default=80)
    parser.add_argument("--cpu-plan-gb", type=float, default=64)
    args = parser.parse_args(argv)
    if any(not math.isfinite(x) or x <= 0 for x in (args.hard_device_gb, args.cpu_plan_gb)):
        parser.error("budgets must be positive and finite")
    plan = dict(
        model="g2n2",
        pair=args.pair,
        seed=args.seed,
        scale_references=list(REFERENCES),
        view_labels=list(LABELS),
        hidden_dim=16,
        layers=5,
        dtype="float64",
        activation="sin5",
        row_chunk_size=131_072,
        channel_chunk_size=1,
        scope="Untrained numerical diagnostic only; no BREC score or separation claim",
    )
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if args.out is None:
        parser.error("execution requires a fresh --out directory")
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "plan.json", plan)
    started = time.time()
    records = []

    def progress(value):
        atomic_json(args.out / "progress.json", dict(value, updated_unix=time.time()))

    try:
        device = torch.device(args.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; no CPU fallback")
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(
                min(
                    1.0,
                    args.hard_device_gb
                    * 1e9
                    / torch.cuda.get_device_properties(device).total_memory,
                ),
                device,
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
        if file_sha256(args.data) != OFFICIAL_SHA256:
            raise ValueError("official dataset hash mismatch")
        limits = MatrixBackendLimits(
            preferred_device_bytes=int(args.hard_device_gb * 1e9),
            hard_device_bytes=int(args.hard_device_gb * 1e9),
            max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
            max_orbitals=160_000_000,
        )
        cohorts, families, receipt = prepare_views(
            np.load(args.data, allow_pickle=True),
            load_brec_artifact(args.artifact)[args.pair],
            args.pair,
            relabelings=2,
            limits=limits,
            cache_dir=args.cache,
            progress=progress,
        )
        atomic_json(args.out / "cohorts.json", receipt)
        views = {
            name + str(i): cohorts[name][i] for name in ("main", "reliability") for i in (0, 1)
        }
        torch.manual_seed(args.seed)
        template = construct_encoder("g2n2").double()
        prototype = torch.empty(0, dtype=torch.float64, device=device)
        if device.type == "cuda":
            for family in families:
                family.shared_backend._cuda_metadata_for(prototype)
        synchronize(device)
        binding = dict(
            model="g2n2",
            pair=args.pair,
            seed=args.seed,
            data_sha256=OFFICIAL_SHA256,
            artifact_sha256=file_sha256(args.artifact),
            source_manifest=worker_sources(),
            diagnostic_sha256=file_sha256(Path(__file__)),
            template_state_sha256=state_digest(template.state_dict()),
            initialization="one construct_encoder after manual_seed, copied before each scale",
            device=str(device),
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            preparation_seconds=time.time() - started,
            scope=plan["scope"],
            structural_cuda_metadata="prewarmed outside forward timings",
        )
        atomic_json(args.out / "binding.json", binding)
        for reference in REFERENCES:
            path = args.out / f"reference{reference}.pt"

            def retain(event, payload, reference=reference, path=path):
                if payload is not None:
                    save_payload(path, payload)
                progress(dict(event, scale_reference_order=reference, completed_cases=len(records)))

            record, payload = measure_scale(
                template,
                views,
                reference_order=reference,
                carrier_order=max(f.shared_backend.order for f in families),
                device=device,
                progress=retain,
            )
            save_payload(path, payload)
            record.update(binding=binding, tensor_artifact_sha256=file_sha256(path))
            if (
                max(
                    record.get("cuda_peak_allocated_bytes", 0),
                    record.get("cuda_peak_reserved_bytes", 0),
                )
                > limits.hard_device_bytes
            ):
                record["status"] = "over_budget"
            atomic_json(path.with_suffix(".json"), record)
            records.append(record)
            if record["status"] != "complete":
                raise MemoryError("measured CUDA peak exceeded the hard budget")
        atomic_json(
            args.out / "completion.json",
            dict(status="complete", cases=records, elapsed_seconds=time.time() - started),
        )
        return 0
    except Exception as exc:
        atomic_json(
            args.out / "completion.json",
            dict(
                status="needs_review",
                error=repr(exc),
                completed_cases=len(records),
                elapsed_seconds=time.time() - started,
            ),
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
