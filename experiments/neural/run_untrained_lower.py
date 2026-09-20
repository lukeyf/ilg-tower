"""Untrained BREC controls and assigned line depths, using all stored own controls.

Native ILG uses its existing batched sine factorization; the external encoders
execute their unchanged dense forward methods. Only the current pair's int8
carrier matrices are retained in RAM. No optimizer or training is constructed.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256, source_manifest
from experiments.brec.common import category_for_index, to_indexed_graph
from experiments.neural.common import (
    atomic_json,
    checked_result,
    compatible_binding,
    score_embeddings,
)
from experiments.neural.min_depth_protocol import DEFAULT_SCHEDULE, load_minimum_schedule
from experiments.neural.run_canonical_fourier import (
    MODELS,
    OFFICIAL_SHA256,
    _atomic_torch,
    construct_encoder,
)
from experiments.neural.run_canonical_fourier import (
    worker_sources as fourier_sources,
)
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.fast_joint_executor import jointilg3_forward
from ilg_tower.neural.matrix_backend import (
    DensePairBackend,
    MatrixBackendLimits,
    build_line_backend,
    root_graph_digest,
)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(100, 1001, 100))


def allowed_pairs(model, depth):
    """The fixed experiment schedule is independent of the neural outcomes."""
    if model not in MODELS or depth not in (0, 1, 2):
        raise ValueError("unsupported model or line depth")
    if model == "jointilg3":
        if depth == 0:
            raise ValueError("native ILG starts at line depth 1")
        return tuple(range(400)) if depth == 1 else (380,)
    if depth == 0:
        return tuple(range(400))
    schedule = load_minimum_schedule()
    return tuple(row["index"] for row in schedule["pairs"] if row["minimum_depth"] == depth)


def profile(model, depth, micro_batch=2):
    allowed_pairs(model, depth)
    if type(micro_batch) is not int or micro_batch < 1 or micro_batch > 32:
        raise ValueError("micro batch must be an integer from 1 to 32")
    return dict(
        model=model,
        depth=depth,
        training_mode="untrained",
        hidden_dim=16,
        output_dim=16,
        layers=5,
        dtype="float64",
        activation="sine",
        frequency=5.0,
        hidden_norm="none" if model == "jointilg3" else "layernorm",
        output_layernorm=model == "jointilg3",
        output_layernorm_eps=1e-5,
        adapter="top-only",
        scale_reference_order=1024 if model == "jointilg3" else None,
        reduction="sine-factorized-ordinary-readout" if model == "jointilg3" else "dense-ordinary",
        mathematical_equivalence="real equations; not bitwise Fourier or sorted-dense equivalence",
        relabelings=32,
        epochs=0,
        optimizer_steps=0,
        optimizer=None,
        threshold=72.34,
        seed_policy="preceding-model-construction",
        physical_micro_batch=micro_batch if model == "jointilg3" else 1,
        heterogeneous_order_policy="split batches at a change in carrier order",
        deterministic_algorithms=False,
        cudnn_deterministic=True,
        tf32=False,
    )


def initialized_pairs(model, seed, pairs):
    """Consume the identical initialization stream for full, sharded and resumed runs."""
    selected = sorted(pairs)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(not 0 <= p < 400 for p in selected)
    ):
        raise ValueError("pairs must be distinct indices in 0..399")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    constructed = 0
    for pair in selected:
        # One unused model precedes pair 0, exactly as in both canonical runners.
        while constructed < pair + 1:
            construct_encoder(model)
            constructed += 1
        encoder = construct_encoder(model)
        constructed += 1
        yield pair, encoder


def prepare_cohorts(raw, pair, depth, limits):
    """Transform every official stored graph, never substituting a root embedding.

    The caller verifies the complete official artifact SHA256 before this method.
    Its fixed main/own index ranges are retained in the receipt. Repeated byte-
    identical graphs may share their input matrix, but never their predictions.
    """
    cohorts, receipt, cache = {}, {}, {}
    retained = 0
    for name, start in (("main", pair * 64), ("reliability", (pair + 400) * 64)):
        matrices, records = [], []
        for index in range(start, start + 64):
            encoded = bytes(raw[index])
            if encoded not in cache:
                graph = to_indexed_graph(nx.from_graph6_bytes(encoded))
                backend = build_line_backend(graph, depth=depth, kind="dense", limits=limits)
                codes = backend.relations.to(torch.int8)
                retained += codes.numel()
                if retained > limits.max_cpu_plan_bytes:
                    raise MemoryError("current-pair input matrices exceed the CPU plan budget")
                cache[encoded] = (codes, root_graph_digest(graph))
            codes, root = cache[encoded]
            matrices.append(codes)
            records.append(
                dict(
                    raw_index=index,
                    graph6_sha256=hashlib.sha256(encoded).hexdigest(),
                    root_digest=root,
                    carrier_order=len(codes),
                )
            )
        cohorts[name], receipt[name] = matrices, records
    receipt.update(
        retained_cpu_plan_bytes=retained,
        official_data_sha256=OFFICIAL_SHA256,
        cohort_policy="all 32 stored main comparisons and the pair's own 32 stored controls",
        depth=depth,
        base_carrier_orders=[len(cohorts["main"][i]) for i in (0, 1)],
        base_roots=[receipt["main"][i]["root_digest"] for i in (0, 1)],
    )
    return cohorts, receipt


@torch.no_grad()
def evaluate_cohorts(encoder, cohorts, config, limits, progress=None):
    """All 128 forwards are independent, even when their stored inputs coincide."""
    encoder.eval()
    parameter = next(encoder.parameters())
    embeddings, statistics, diagnostics = {}, {}, {}
    for name, matrices in cohorts.items():
        predictions, index = [], 0
        while index < len(matrices):
            if config["model"] == "jointilg3" and len(matrices[index]):
                stop = min(len(matrices), index + config["physical_micro_batch"])
                # Different-order graphs cannot be stacked; no padding changes the sums.
                stop = next(
                    (
                        j
                        for j in range(index + 1, stop)
                        if matrices[j].shape != matrices[index].shape
                    ),
                    stop,
                )
                codes = torch.stack(matrices[index:stop]).to(
                    device=parameter.device, dtype=torch.long
                )
                values = jointilg3_forward(
                    encoder, codes, use_checkpoint=False, sorted_readout=False
                )
                values = F.layer_norm(values, values.shape[-1:], eps=config["output_layernorm_eps"])
                predictions.extend(values.unbind())
                index = stop
            else:
                backend = DensePairBackend(matrices[index].long(), limits=limits)
                value = encoder(backend)
                if config["output_layernorm"]:
                    value = F.layer_norm(
                        value, value.shape[-1:], eps=config["output_layernorm_eps"]
                    )
                predictions.append(value)
                index += 1
            if progress:
                progress(
                    dict(
                        phase="evaluation",
                        cohort=name,
                        graphs_completed=index,
                        graphs_total=len(matrices),
                    )
                )
        values = torch.stack(predictions)
        statistics[name], diagnostics[name] = score_embeddings(values)
        embeddings[name] = values.cpu().numpy()
    return embeddings, statistics, diagnostics


def worker_sources():
    paths = [
        *fourier_sources()["files"],
        str(Path(__file__).relative_to(ROOT)),
        "experiments/neural/min_depth_protocol.py",
        "experiments/neural/common.py",
        str(DEFAULT_SCHEDULE.relative_to(ROOT)),
    ]
    return source_manifest(paths, root=ROOT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--depth", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--pairs", type=int, nargs="+")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--hard-device-gb", type=float, default=30)
    parser.add_argument("--cpu-plan-gb", type=float, default=8)
    args = parser.parse_args(argv)
    config = profile(args.model, args.depth, args.micro_batch)
    allowed = allowed_pairs(args.model, args.depth)
    pairs = list(allowed) if args.pairs is None else args.pairs
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(allowed):
        parser.error("pairs must be a distinct subset of this model/depth's fixed schedule")
    if args.hard_device_gb <= 0 or args.cpu_plan_gb <= 0:
        parser.error("memory budgets must be positive")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
    if cuda and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if file_sha256(args.data) != OFFICIAL_SHA256:
        raise ValueError("official brec_v3.npy SHA256 mismatch")
    raw = np.load(args.data, allow_pickle=True)
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.hard_device_gb * 1e9),
        hard_device_bytes=int(args.hard_device_gb * 1e9),
        max_cpu_plan_bytes=int(args.cpu_plan_gb * 1e9),
        max_dense_order=4096,
    )
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if cuda:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, limits.hard_device_bytes / total), device
        )
    binding = dict(
        config=config,
        seed=args.seed,
        data_sha256=OFFICIAL_SHA256,
        source_manifest=worker_sources(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        networkx=nx.__version__,
        device=str(device),
        limits=dataclasses.asdict(limits),
        cpu_threads=torch.get_num_threads(),
        cuda_version=torch.version.cuda,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    binding_path = args.out / "binding.json"
    if binding_path.exists() and not compatible_binding(
        json.loads(binding_path.read_text()), binding
    ):
        raise ValueError("incompatible worker output binding")
    atomic_json(binding_path, binding)
    for pair, encoder in initialized_pairs(args.model, args.seed, pairs):
        if checked_result(args.out, pair, binding, require_pass=False) is not None:
            continue
        directory = args.out / f"pair{pair:03d}"
        directory.mkdir(exist_ok=True)
        if (directory / "progress.pt").exists():
            raise ValueError("untrained output contains an incompatible training checkpoint")
        started = time.monotonic()
        last_report = 0.0

        def progress(value, pair=pair, started=started, directory=directory):
            nonlocal last_report
            now = time.monotonic()
            if (
                value.get("phase") == "evaluation"
                and now - last_report < 1.0
                and value["graphs_completed"] != value["graphs_total"]
            ):
                return
            last_report = now
            live = dict(
                value,
                pair=pair,
                model=args.model,
                depth=args.depth,
                seed=args.seed,
                elapsed_seconds=now - started,
                updated_unix=time.time(),
            )
            atomic_json(directory / "live.json", live)
            atomic_json(args.out / "live.json", live)

        progress(dict(phase="preparing"))
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        cohorts, receipt = prepare_cohorts(raw, pair, args.depth, limits)
        atomic_json(directory / "cohorts.json", receipt)
        encoder = encoder.to(device=device, dtype=torch.float64)
        scale = (
            apply_cell_scale(
                encoder,
                carrier_order=max(receipt["base_carrier_orders"]),
                reference_order=config["scale_reference_order"],
            )
            if config["scale_reference_order"] is not None
            else None
        )
        if cuda:
            torch.cuda.synchronize(device)
        preparation = time.monotonic() - started
        evaluation_started = time.monotonic()
        embeddings, statistics, diagnostics = evaluate_cohorts(
            encoder, cohorts, config, limits, progress
        )
        if cuda:
            torch.cuda.synchronize(device)
        evaluation_seconds = time.monotonic() - evaluation_started
        first, own = statistics["main"], statistics["reliability"]
        if not torch.isfinite(first).all() or not torch.isfinite(own).all():
            raise FloatingPointError("nonfinite evaluation statistic")
        separated = bool(first > 72.34 and not torch.isclose(first, own, atol=1e-6))
        reliable = bool(own < 72.34)
        temporary = directory / f"embeddings.{os.getpid()}.tmp.npz"
        with temporary.open("wb") as handle:
            np.savez(handle, **embeddings)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(directory / "embeddings.npz")
        _atomic_torch(
            directory / "weights.pt", {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
        )
        record = dict(
            status="complete",
            binding=dict(binding, pair=pair),
            pair=pair,
            model=args.model,
            depth=args.depth,
            seed=args.seed,
            training_mode="untrained",
            part=category_for_index(pair),
            carrier_order=max(receipt["base_carrier_orders"]),
            cell_scale=scale.as_dict() if scale else None,
            epochs=0,
            optimizer_steps=0,
            loss_history=[],
            last_loss=None,
            training_seconds=0.0,
            preprocessing_seconds=preparation,
            evaluation_seconds=evaluation_seconds,
            seconds=time.monotonic() - started,
            finite=True,
            separated=separated,
            reliable=reliable,
            passed=separated and reliable,
            t2_main=float(first),
            t2_reliability=float(own),
            diagnostics=diagnostics,
            canonical_protocol=False,
            gpu=torch.cuda.get_device_name(device) if cuda else None,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
            completed_unix=time.time(),
            artifacts={
                name: file_sha256(directory / name)
                for name in ("weights.pt", "embeddings.npz", "cohorts.json")
            },
        )
        if (
            cuda
            and max(record["cuda_peak_allocated_bytes"], record["cuda_peak_reserved_bytes"])
            > limits.hard_device_bytes
        ):
            raise MemoryError("observed CUDA peak exceeds the fixed device budget")
        atomic_json(directory / "result.json", record)
        progress(dict(phase="complete", passed=record["passed"], reliable=reliable))
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in (
                        "status",
                        "model",
                        "depth",
                        "seed",
                        "pair",
                        "passed",
                        "reliable",
                        "t2_main",
                        "t2_reliability",
                        "seconds",
                    )
                }
            ),
            flush=True,
        )
        del encoder, cohorts, embeddings, statistics
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
