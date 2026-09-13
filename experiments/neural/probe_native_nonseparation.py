"""Isolated, untrained native-ILG ablations; never overwrite production cells.

Small cohorts are exploratory diagnostics, not BREC results. Use --relabelings
32 for independent full main and own-control evaluation. All variants, including
negatives, are retained. Frequency/normalization changes share original weights;
depth changes retain the common layers, readouts and graph-head input blocks.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.brec.common import load_brec_artifact
from experiments.neural.run_canonical_fourier import (
    OFFICIAL_SHA256,
    atomic_json,
    construct_encoder,
    prepare_views,
    worker_sources,
)
from experiments.neural.run_canonical_ilg import score_embeddings
from ilg_tower.neural.cell_scale import apply_cell_scale
from ilg_tower.neural.layers import Sine
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder

VARIANTS = {
    "baseline": {},
    "seed200": {"seed": 200},
    "seed300": {"seed": 300},
    "sin1": {"frequency": 1.0},
    "sin2p5": {"frequency": 2.5},
    "ref256": {"reference_order": 256},
    "layers4": {"layers": 4},
    "layers6": {"layers": 6},
    "hiddenln": {"hidden_norm": True},
    "sin10": {"frequency": 10.0},
    "sin20": {"frequency": 20.0},
    "sin40": {"frequency": 40.0},
    "ref4096": {"reference_order": 4096},
    "ref16384": {"reference_order": 16384},
    "message10": {"message_frequency": 10.0},
    "unscaled": {"reference_order": 1073741824},
    "unscale_messages": {"scale_override": "messages"},
    "unscale_head": {"scale_override": "head"},
    "plain": {"atomic_first_layer": False, "cache_joint_operands": False},
}


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_variant(pair, name, carrier_order, baseline_state=None):
    spec = dict(seed=100, frequency=5.0, layers=5, reference_order=1024, hidden_norm=False)
    spec.update(VARIANTS[name])
    if "scale_override" in spec and baseline_state is None:
        raise ValueError("selective scaling ablations require archived baseline weights")
    # Exactly the frozen runner's pair+2 model-construction sequence.
    torch.manual_seed(spec["seed"])
    for _ in range(pair + 2):
        base = construct_encoder("jointilg3")
    base.double()
    if spec["seed"] == 100 and baseline_state is not None:
        # Anchor ablations to the archived weights, including platform-specific
        # FP32 normal initialization. Undo only the exact dyadic cell scale.
        profile = apply_cell_scale(base, carrier_order=carrier_order, reference_order=1024)
        base.load_state_dict({k.removeprefix("encoder."): v for k, v in baseline_state.items()})
        with torch.no_grad():
            parameters = dict(base.named_parameters())
            for key, factor in profile.parameter_scales:
                parameters[key].div_(factor)
        del base._cell_scale_profile
    if spec["layers"] == 5:
        model = base
    else:
        model = construct_encoder("jointilg3", layers=spec["layers"]).double()
        old, new = base.state_dict(), model.state_dict()
        for key in new:
            if key in old and old[key].shape == new[key].shape:
                new[key] = old[key].clone()
        # The head concatenates initialization, each layer, then object pooling.
        key = "graph_readout.net.0.weight"
        common = (min(5, spec["layers"]) + 1) * 16
        new[key][:, :common] = old[key][:, :common]
        new[key][:, -16:] = old[key][:, -16:]
        model.load_state_dict(new)
    if spec["hidden_norm"]:
        model.norms = nn.ModuleList(nn.LayerNorm(16) for _ in model.layers)
        model.normalization = "layernorm"
    for module in model.modules():
        if isinstance(module, Sine):
            module.frequency = spec["frequency"]
    model.activation_frequency = spec["frequency"]
    if "message_frequency" in spec:
        for layer in model.layers:
            layer.message_activation.frequency = spec["message_frequency"]
    model.double()
    scale = apply_cell_scale(
        model, carrier_order=carrier_order, reference_order=spec["reference_order"]
    )
    record = scale.as_dict()
    if "scale_override" in spec:
        parameters, factors = dict(model.named_parameters()), dict(scale.parameter_scales)
        selected = {
            key: 1.0 / factor
            for key, factor in factors.items()
            if (spec["scale_override"] == "messages" and ".message_second." in key)
            or (spec["scale_override"] == "head" and key == "graph_readout.net.0.weight")
        }
        with torch.no_grad():
            for key, inverse in selected.items():
                parameters[key].mul_(inverse)
        record = dict(
            profile="selective-undo-of-fixed-cell-dyadic-init-v1",
            base_conditioning=record,
            override=spec["scale_override"],
            undo_factors=selected,
            parameter_scales={
                key: 1.0 if key in selected else factors.get(key, 1.0) for key in parameters
            },
        )
    return model, spec, record


def signal(values):
    values = np.asarray(values, dtype=np.float64)
    differences = values[0::2] - values[1::2]
    mean = differences.mean(axis=0)
    return {
        "mean_difference_norm": float(np.linalg.norm(mean)),
        "difference_rms": float(np.sqrt(np.mean(np.sum(differences**2, axis=1)))),
        "centered_difference_rms": float(
            np.sqrt(np.mean(np.sum((differences - mean) ** 2, axis=1)))
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, nargs="+", required=True)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", required=True)
    p.add_argument("--relabelings", type=int, choices=(2, 4, 32), default=2)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--device-gb", type=float, default=28)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (args.out / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if file_sha256(args.data) != OFFICIAL_SHA256:
        raise ValueError("official cohort data checksum mismatch")
    binding = dict(
        scope="exploratory nonseparation study; not pooled with production",
        pairs=args.pairs,
        variants={k: VARIANTS[k] for k in args.variants},
        relabelings=args.relabelings,
        data_sha256=file_sha256(args.data),
        artifact_sha256=file_sha256(args.artifact),
        sources=worker_sources(),
        probe_sha256=file_sha256(Path(__file__)),
        torch=str(torch.__version__),
        device_gb=args.device_gb,
        gpu=torch.cuda.get_device_name(0),
        baseline_weights={
            str(pair): file_sha256(args.baseline_root / f"pair{pair}" / "weights.pt")
            for pair in args.pairs
        },
    )
    bp = args.out / "binding.json"
    if bp.exists() and json.loads(bp.read_text()) != binding:
        raise ValueError("incompatible study output binding")
    atomic_json(bp, binding)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        args.device_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory
    )
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(args.device_gb * 1e9),
        hard_device_bytes=int(args.device_gb * 1e9),
        max_cpu_plan_bytes=64_000_000_000,
        max_orbitals=160_000_000,
    )
    raw = np.load(args.data, allow_pickle=True)
    roots = load_brec_artifact(args.artifact)
    for pair in args.pairs:
        views, families, receipt = prepare_views(
            raw,
            roots[pair],
            pair,
            relabelings=args.relabelings,
            limits=limits,
            cache_dir=args.cache,
        )
        atomic_json(args.out / f"pair{pair}-cohorts.json", receipt)
        for name in args.variants:
            dest = args.out / f"pair{pair}" / name
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / "result.json").exists():
                saved = json.loads((dest / "result.json").read_text())
                for file, sha in saved["artifacts"].items():
                    if file_sha256(dest / file) != sha:
                        raise ValueError("completed study artifact mismatch")
                continue
            baseline_state = torch.load(
                args.baseline_root / f"pair{pair}" / "weights.pt",
                map_location="cpu",
                weights_only=True,
            )
            encoder, spec, scale = build_variant(
                pair, name, max(receipt["base_carrier_orders"]), baseline_state
            )
            digest = state_digest(encoder)
            torch.save(encoder.state_dict(), dest / "weights.pt")
            model = (
                StreamingEncoder(
                    encoder,
                    row_chunk_size=524288,
                    channel_chunk_size=1,
                    atomic_first_layer=spec.get("atomic_first_layer", True),
                    cache_joint_operands=spec.get("cache_joint_operands", True),
                )
                .to("cuda")
                .eval()
            )
            head_inputs, captured = {}, []
            hook = encoder.graph_readout.register_forward_pre_hook(
                lambda _module, inputs, captured=captured: captured.append(
                    inputs[0].detach().cpu().numpy().copy()
                )
            )
            outputs, raw_outputs, statistics, diagnostics = {}, {}, {}, {}
            torch.cuda.reset_peak_memory_stats()
            run_start = time.monotonic()
            with torch.no_grad():
                for cohort, backends in views.items():
                    values, unnormalized, traces = [], [], []
                    for index, backend in enumerate(backends):
                        captured.clear()
                        value = model(backend)
                        values.append(F.layer_norm(value, value.shape[-1:], eps=1e-5).cpu())
                        unnormalized.append(value.cpu())
                        traces.append(captured[-1])
                        atomic_json(
                            args.out / "live.json",
                            dict(
                                pair=pair,
                                variant=name,
                                cohort=cohort,
                                completed=index + 1,
                                total=len(backends),
                                elapsed=time.monotonic() - run_start,
                                updated_unix=time.time(),
                            ),
                        )
                    values = torch.stack(values)
                    stat, diag = score_embeddings(values.to("cuda"))
                    statistics[cohort] = float(stat)
                    diagnostics[cohort] = diag
                    outputs[cohort] = values.numpy()
                    raw_outputs[cohort] = torch.stack(unnormalized).numpy()
                    head_inputs[cohort] = np.asarray(traces)
            hook.remove()
            np.savez(dest / "embeddings.npz", **outputs)
            np.savez(dest / "raw-embeddings.npz", **raw_outputs)
            np.savez(dest / "head-inputs.npz", **head_inputs)
            main_t2, own_t2 = statistics["main"], statistics["reliability"]
            finite = (
                all(np.isfinite(a).all() for a in outputs.values())
                and np.isfinite([main_t2, own_t2]).all()
            )
            passed = bool(
                finite
                and main_t2 > 72.34
                and own_t2 < 72.34
                and abs(main_t2 - own_t2) > 1e-6 + 1e-5 * abs(own_t2)
            )
            record = dict(
                pair=pair,
                variant=name,
                spec=spec,
                cell_scale=scale,
                weights_sha256=digest,
                seconds=time.monotonic() - run_start,
                t2_main=main_t2,
                t2_reliability=own_t2,
                finite=bool(finite),
                full_brec_controls=args.relabelings == 32,
                full_control_pass=passed if args.relabelings == 32 else None,
                signals={k: signal(v) for k, v in outputs.items()},
                diagnostics=diagnostics,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                artifacts={
                    f: file_sha256(dest / f)
                    for f in (
                        "weights.pt",
                        "embeddings.npz",
                        "raw-embeddings.npz",
                        "head-inputs.npz",
                    )
                },
            )
            atomic_json(dest / "result.json", record)
            print(json.dumps(record), flush=True)
            del model, encoder
            gc.collect()
            torch.cuda.empty_cache()
        del views, families
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(args.out / "complete.json", dict(completed_unix=time.time()))


if __name__ == "__main__":
    main()
