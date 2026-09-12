"""Explicit, bounded-work streaming cases; default only previews the plan.

This measures independently executed stored views, not BREC separation. A train
case is one two-graph forward/backward/Adam step, not a full logical BREC batch.
The external controller must enforce a wall-clock timeout for each invocation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.brec.common import load_brec_artifact
from experiments.neural.run_canonical_fourier import (
    MODELS,
    OFFICIAL_SHA256,
    R3_PAIRS,
    atomic_json,
    construct_encoder,
    predict,
    prepare_views,
    worker_sources,
)
from ilg_tower.neural.cell_scale import adam_parameters, apply_cell_scale
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def differences(actual, reference):
    """Retain measured errors; choosing an acceptance tolerance is a review step."""
    if set(actual) != set(reference):
        raise ValueError("comparison tensor inventories differ")
    result = {}
    for name in actual:
        a, b = actual[name], reference[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("comparison tensor shape or dtype differs: " + name)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            result[name] = dict(finite=False)
            continue
        error = float((a - b).abs().max()) if a.numel() else 0.0
        scale = max(1.0, float(a.abs().max()), float(b.abs().max())) if a.numel() else 1.0
        result[name] = dict(
            finite=True,
            max_absolute=error,
            max_scaled=error / scale,
            bitwise_equal=torch.equal(a, b),
        )
    return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peaks(device):
    if device.type != "cuda":
        return {}
    return dict(
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )


def measure_case(
    template,
    views,
    *,
    backbone,
    phase,
    rows,
    channels,
    device,
    progress=None,
    cell_scale=None,
    evaluation_views=4,
    cache_ppgn_producers=False,
    atomic_first_layer=False,
    cache_joint_operands=False,
):
    """No hidden warmup/repeat; every case begins with the supplied same weights."""
    if evaluation_views not in (1, 4):
        raise ValueError("performance evaluation supports 1 or 4 actual views")
    if cache_ppgn_producers and (backbone != "ppgnpp" or phase != "eval" or channels != 1):
        raise ValueError("producer caching is PPGN++ inference-only with channel tile1")
    if atomic_first_layer and (backbone != "jointilg3" or phase != "eval"):
        raise ValueError("atomic first-layer execution is native ILG inference-only")
    if cache_joint_operands and (backbone != "jointilg3" or phase != "eval"):
        raise ValueError("cached joint operands are native ILG inference-only")
    model = StreamingEncoder(
        deepcopy(template),
        row_chunk_size=rows,
        channel_chunk_size=channels,
        cache_ppgn_producers=cache_ppgn_producers,
        atomic_first_layer=atomic_first_layer,
        cache_joint_operands=cache_joint_operands,
    )
    model = model.to(device=device, dtype=torch.float64)
    model.train(phase == "train")
    optimizer = (
        torch.optim.Adam(
            adam_parameters(model.encoder, cell_scale, learning_rate=1e-4)
            if cell_scale is not None
            else model.parameters(),
            lr=1e-4,
            weight_decay=1e-4,
        )
        if phase == "train"
        else None
    )
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    labels = (
        ("main0", "main1")
        if phase == "train"
        else ("main0", "main1", "reliability0", "reliability1")[:evaluation_views]
    )
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    predictions, per_view_seconds = [], {}
    for label in labels:
        if progress:
            progress(dict(phase="forward", view=label, started_unix=started))
        before = time.perf_counter()
        with torch.set_grad_enabled(phase == "train"):
            predictions.append(predict(model, views[label], backbone))
        synchronize(device)
        per_view_seconds[label] = time.perf_counter() - before
    loss_value, backward_seconds, optimizer_seconds = None, 0.0, 0.0
    gradients = {}
    if phase == "train":
        loss = F.cosine_embedding_loss(
            predictions[0][None], predictions[1][None], predictions[0].new_tensor([-1]), margin=0.0
        )
        if not torch.isfinite(loss) or not all(torch.isfinite(x).all() for x in predictions):
            raise FloatingPointError("nonfinite training output or loss")
        loss_value = float(loss.detach())
        if progress:
            progress(dict(phase="backward", started_unix=started, loss=loss_value))
        before = time.perf_counter()
        loss.backward()
        synchronize(device)
        backward_seconds = time.perf_counter() - before
        # Gradient capture is outside phase timings; all parameters are small.
        gradients = {
            name: value.grad.detach().cpu().clone()
            for name, value in model.encoder.named_parameters()
            if value.grad is not None
        }
        if not all(torch.isfinite(value).all() for value in gradients.values()):
            raise FloatingPointError("nonfinite parameter gradients")
        if progress:
            progress(dict(phase="optimizer", started_unix=started))
        before = time.perf_counter()
        optimizer.step()
        synchronize(device)
        optimizer_seconds = time.perf_counter() - before
    final_state = {
        name: value.detach().cpu().clone() for name, value in model.encoder.state_dict().items()
    }
    if not all(torch.isfinite(value).all() for value in final_state.values()):
        raise FloatingPointError(
            "nonfinite final parameter state after Adam"
            if optimizer
            else "nonfinite parameter state"
        )
    prediction_tensor = torch.stack([value.detach().cpu() for value in predictions])
    finite = bool(torch.isfinite(prediction_tensor).all())
    record = dict(
        status="complete",
        phase=phase,
        row_chunk_size=rows,
        channel_chunk_size=channels,
        fourier_product_channel_chunk=1,
        cache_ppgn_producers=cache_ppgn_producers,
        atomic_first_layer=atomic_first_layer,
        cache_joint_operands=cache_joint_operands,
        dtype="float64",
        model=backbone,
        started_unix=started,
        completed_unix=time.time(),
        elapsed_seconds=time.time() - started,
        forward_seconds=sum(per_view_seconds.values()),
        per_view_seconds=per_view_seconds,
        backward_seconds=backward_seconds,
        optimizer_seconds=optimizer_seconds,
        step_seconds=sum(per_view_seconds.values()) + backward_seconds + optimizer_seconds,
        loss=loss_value,
        optimizer_steps=int(phase == "train"),
        view_labels=list(labels),
        predictions_finite=finite,
        predictions=prediction_tensor.tolist() if finite else None,
        gradient_parameter_count=len(gradients),
        gradients_finite=True,
        gradients_measured=phase == "train",
        final_parameters_finite=True,
        **peaks(device),
    )
    payload = dict(predictions=prediction_tensor, gradients=gradients, final_state=final_state)
    del model, optimizer, predictions
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not finite:
        record["status"] = "nonfinite"
    return record, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="ppgnpp")
    parser.add_argument(
        "--phase", choices=("eval", "train"), help="Explicit opt-in; omission only prints the plan"
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--pair", type=int, choices=R3_PAIRS, default=345)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--row-tiles", nargs="+", type=int, default=[131_072])
    parser.add_argument("--channel-tiles", nargs="+", type=int, choices=(1, 2, 4), default=[1])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_v3.npy"))
    parser.add_argument(
        "--artifact", type=Path, default=Path("/root/autodl-tmp/brec-data/brec_nonGNN.npy")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache/throughput-probe"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Optional completed case JSON from identical weights/views"
    )
    parser.add_argument("--cache-ppgn-producers", action="store_true")
    parser.add_argument("--atomic-first-layer", action="store_true")
    parser.add_argument("--cache-joint-operands", action="store_true")
    parser.add_argument("--evaluation-views", type=int, choices=(1, 4), default=4)
    parser.add_argument("--scale-reference-order", type=int, default=None)
    parser.add_argument("--hard-device-gb", type=float, default=80.0)
    parser.add_argument("--cpu-plan-gb", type=float, default=64.0)
    args = parser.parse_args(argv)
    if args.atomic_first_layer and (args.model != "jointilg3" or args.phase == "train"):
        parser.error("atomic first-layer execution is native ILG inference-only")
    if args.cache_joint_operands and (args.model != "jointilg3" or args.phase == "train"):
        parser.error("cached joint operands are native ILG inference-only")
    if (
        (args.scale_reference_order is not None and args.scale_reference_order < 1)
        or any(row < 1 for row in args.row_tiles)
        or len(set(args.row_tiles)) != len(args.row_tiles)
        or len(set(args.channel_tiles)) != len(args.channel_tiles)
        or any(not math.isfinite(x) or x <= 0 for x in (args.hard_device_gb, args.cpu_plan_gb))
    ):
        parser.error("invalid tile or budget")
    if args.cache_ppgn_producers and (
        args.model != "ppgnpp" or args.phase == "train" or args.channel_tiles != [1]
    ):
        parser.error("producer caching requires PPGN++ inference and channel tile1")
    if args.phase == "train" and args.channel_tiles != [1]:
        parser.error(
            "this training probe keeps channel tiles at 1; wider stripes are inference-only"
        )
    plan = dict(
        model=args.model,
        phase=args.phase,
        evaluation_views=args.evaluation_views,
        cache_ppgn_producers=args.cache_ppgn_producers,
        scale_reference_order=args.scale_reference_order,
        pair=args.pair,
        seed=args.seed,
        cases=[dict(rows=r, channels=c) for r in args.row_tiles for c in args.channel_tiles],
        hidden_dim=16,
        layers=5,
        output_dim=16,
        dtype="float64",
        activation="sin5",
        atomic_first_layer=args.atomic_first_layer,
        cache_joint_operands=args.cache_joint_operands,
        hard_device_gb=args.hard_device_gb,
        cache=str(args.cache),
        scope="Performance only, no BREC score. Enforce an external wall-clock timeout.",
    )
    if args.phase is None or args.plan_only:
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
            dict(
                value,
                updated_unix=time.time(),
                elapsed_seconds=time.time() - started,
                model=args.model,
                pair=args.pair,
            ),
        )

    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.hard_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_orbitals=160_000_000,
    )
    raw = np.load(args.data, allow_pickle=True)
    roots = load_brec_artifact(args.artifact)
    cohorts, families, cohort_receipt = prepare_views(
        raw,
        roots[args.pair],
        args.pair,
        relabelings=2,
        limits=limits,
        cache_dir=args.cache,
        progress=progress,
    )
    views = {name + str(i): cohorts[name][i] for name in ("main", "reliability") for i in (0, 1)}
    atomic_json(args.out / "cohorts.json", cohort_receipt)
    torch.manual_seed(args.seed)
    template = construct_encoder(args.model).double()
    scale = (
        apply_cell_scale(
            template,
            carrier_order=max(f.shared_backend.order for f in families),
            reference_order=args.scale_reference_order,
        )
        if args.scale_reference_order is not None
        else None
    )
    # Fill shared structural caches once, outside timed model execution. Each
    # actual relabeling still performs its own atomic inputs and neural forward.
    prototype = torch.empty(0, dtype=torch.float64, device=device)
    if device.type == "cuda":
        for family in families:
            family.shared_backend._cuda_metadata_for(prototype)
    synchronize(device)
    binding = dict(
        model=args.model,
        pair=args.pair,
        seed=args.seed,
        dtype="float64",
        cell_scale=scale.as_dict() if scale else None,
        atomic_first_layer=args.atomic_first_layer,
        cache_joint_operands=args.cache_joint_operands,
        initial_state_sha256=state_digest(template.state_dict()),
        initialization="one construct_encoder after torch.manual_seed; performance only",
        data_sha256=OFFICIAL_SHA256,
        artifact_sha256=file_sha256(args.artifact),
        source_manifest=worker_sources(),
        probe_sha256=file_sha256(Path(__file__)),
        device=str(device),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        preparation_seconds=time.time() - started,
        structural_cuda_metadata="prewarmed outside phase timings",
        mathematical_equivalence="same real equations; tiled sums need not be bitwise identical",
    )
    atomic_json(args.out / "binding.json", binding)
    reference_record = json.loads(args.reference.read_text()) if args.reference else None
    if args.reference and file_sha256(args.reference.with_suffix(".pt")) != reference_record.get(
        "tensor_artifact_sha256"
    ):
        raise ValueError("reference tensor artifact hash mismatch")
    reference_payload = (
        torch.load(args.reference.with_suffix(".pt"), weights_only=True) if args.reference else None
    )
    reference_name = str(args.reference) if args.reference else None
    completed = []
    for case in plan["cases"]:
        name = f"{args.phase}-r{case['rows']}-c{case['channels']}"
        path = args.out / (name + ".json")
        progress(dict(phase="starting_case", case=name, completed_cases=len(completed)))
        try:
            record, payload = measure_case(
                template,
                views,
                backbone=args.model,
                phase=args.phase,
                rows=case["rows"],
                channels=case["channels"],
                device=device,
                progress=progress,
                cell_scale=scale,
                evaluation_views=args.evaluation_views,
                cache_ppgn_producers=args.cache_ppgn_producers,
                atomic_first_layer=args.atomic_first_layer,
                cache_joint_operands=args.cache_joint_operands,
            )
            record["binding"] = binding
            if (
                max(
                    record.get("cuda_peak_allocated_bytes", 0),
                    record.get("cuda_peak_reserved_bytes", 0),
                )
                > limits.hard_device_bytes
            ):
                raise MemoryError("complete case exceeded the configured CUDA memory budget")
            torch.save(payload, path.with_suffix(".pt"))
            record["tensor_artifact_sha256"] = file_sha256(path.with_suffix(".pt"))
            if record["status"] != "complete":
                raise FloatingPointError("nonfinite inference outputs; saved raw tensor artifact")
            if reference_record is not None:
                for key in (
                    "model",
                    "pair",
                    "seed",
                    "dtype",
                    "initial_state_sha256",
                    "data_sha256",
                    "artifact_sha256",
                ):
                    if binding[key] != reference_record["binding"][key]:
                        raise ValueError("incompatible reference binding: " + key)
                if (
                    record["phase"] != reference_record["phase"]
                    or record["view_labels"] != reference_record["view_labels"]
                ):
                    raise ValueError("reference phase/views differ")
                record["comparison"] = dict(
                    reference=reference_name,
                    predictions=differences(
                        {"predictions": payload["predictions"]},
                        {"predictions": reference_payload["predictions"]},
                    ),
                    gradients=differences(payload["gradients"], reference_payload["gradients"]),
                    final_state=differences(
                        payload["final_state"], reference_payload["final_state"]
                    ),
                )
            else:
                reference_record, reference_payload, reference_name = record, payload, str(path)
            atomic_json(path, record)
            completed.append(name)
            print(
                json.dumps(
                    {
                        key: record[key]
                        for key in (
                            "status",
                            "phase",
                            "row_chunk_size",
                            "channel_chunk_size",
                            "step_seconds",
                        )
                    }
                ),
                flush=True,
            )
        except Exception as error:
            atomic_json(
                path,
                dict(
                    status="failed",
                    binding=binding,
                    case=case,
                    error_type=type(error).__name__,
                    error=str(error),
                    updated_unix=time.time(),
                    **peaks(device),
                ),
            )
            raise
    atomic_json(
        args.out / "completion.json",
        dict(
            status="complete",
            completed_unix=time.time(),
            cases=completed,
            scope=plan["scope"],
            elapsed_seconds=time.time() - started,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
