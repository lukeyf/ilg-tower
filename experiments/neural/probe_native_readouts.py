"""Compare native readouts at fixed sin(5x), weights, recurrence and cohorts.

Four heads share every independently executed graph forward. No production
result is changed. Small cohorts are screening only; --relabelings32 is the
full BREC main/own-control experiment (spelled --relabelings 32 on the CLI).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.brec.common import load_brec_artifact
from experiments.neural import native_readout_diagnostics as rd
from experiments.neural import probe_native_nonseparation as probes
from experiments.neural.run_canonical_fourier import (
    OFFICIAL_SHA256,
    atomic_json,
    prepare_views,
    worker_sources,
)
from experiments.neural.run_canonical_ilg import score_embeddings
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument(
        "--variant", choices=("baseline", "ref4096", "ref16384", "unscaled"), default="baseline"
    )
    parser.add_argument("--relabelings", type=int, choices=(2, 4, 32), default=2)
    for name in ("data", "artifact", "cache", "baseline-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device-gb", type=float, default=28)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if file_sha256(a.data) != OFFICIAL_SHA256:
        raise ValueError("official cohort checksum mismatch")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        a.device_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory
    )
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(a.device_gb * 1e9),
        hard_device_bytes=int(a.device_gb * 1e9),
        max_cpu_plan_bytes=64_000_000_000,
        max_orbitals=160_000_000,
    )
    binding = dict(
        scope="exploratory fixed-sin5 readout study",
        pair=a.pair,
        variant=a.variant,
        relabelings=a.relabelings,
        torch=str(torch.__version__),
        source_manifest=worker_sources(),
        probe_sha256=file_sha256(Path(__file__)),
        helper_sha256=file_sha256(Path(rd.__file__)),
        construction_sha256=file_sha256(Path(probes.__file__)),
        data_sha256=file_sha256(a.data),
        artifact_sha256=file_sha256(a.artifact),
        anchor_sha256=file_sha256(a.baseline_root / f"pair{a.pair}" / "weights.pt"),
    )
    atomic_json(a.out / "binding.json", binding)
    raw = np.load(a.data, allow_pickle=True)
    roots = load_brec_artifact(a.artifact)
    views, families, receipt = prepare_views(
        raw, roots[a.pair], a.pair, relabelings=a.relabelings, limits=limits, cache_dir=a.cache
    )
    atomic_json(a.out / "cohorts.json", receipt)
    saved = torch.load(
        a.baseline_root / f"pair{a.pair}" / "weights.pt", map_location="cpu", weights_only=True
    )
    encoder, spec, scale = probes.build_variant(
        a.pair, a.variant, max(receipt["base_carrier_orders"]), saved
    )
    torch.save(encoder.state_dict(), a.out / "weights.pt")
    model = (
        StreamingEncoder(
            encoder,
            row_chunk_size=524288,
            channel_chunk_size=1,
            atomic_first_layer=True,
            cache_joint_operands=True,
        )
        .to("cuda")
        .eval()
    )
    torch.cuda.reset_peak_memory_stats()
    outputs, summaries, statistics, diagnostics = {}, {}, {}, {}
    started = time.monotonic()
    with torch.no_grad():
        for cohort, backends in views.items():
            predictions, traces = {}, {}
            for i, backend in enumerate(backends):
                value = rd.readout_diagnostics(
                    encoder, backend, lambda backend=backend: model(backend)
                )
                for name, vector in value["outputs"].items():
                    normalized = F.layer_norm(vector, vector.shape[-1:], eps=1e-5)
                    predictions.setdefault(name, []).append(normalized.cpu().numpy())
                for name, vector in value["summaries"].items():
                    traces.setdefault(name, []).append(vector.cpu().numpy())
                if i == 0:
                    torch.save(value["head"], a.out / "split-head.pt")
                atomic_json(
                    a.out / "live.json",
                    dict(
                        pair=a.pair,
                        cohort=cohort,
                        completed=i + 1,
                        total=len(backends),
                        elapsed=time.monotonic() - started,
                        updated_unix=time.time(),
                    ),
                )
            for name, vectors in predictions.items():
                key = name + "__" + cohort
                outputs[key] = np.asarray(vectors)
                stat, diag = score_embeddings(torch.from_numpy(outputs[key]).cuda())
                statistics[key], diagnostics[key] = float(stat), diag
            summaries.update({name + "__" + cohort: np.asarray(v) for name, v in traces.items()})
            np.savez(a.out / "embeddings.npz", **outputs)
            np.savez(a.out / "summaries.npz", **summaries)
    modes = {}
    for name in value["outputs"]:
        main, own = statistics[name + "__main"], statistics[name + "__reliability"]
        finite = bool(
            np.isfinite([main, own]).all()
            and all(np.isfinite(outputs[name + "__" + cohort]).all() for cohort in views)
        )
        passed = (
            finite and main > 72.34 and own < 72.34 and abs(main - own) > 1e-6 + 1e-5 * abs(own)
        )
        modes[name] = dict(
            t2_main=main,
            t2_reliability=own,
            finite=finite,
            full_control_pass=bool(passed) if a.relabelings == 32 else None,
            signals={cohort: probes.signal(outputs[name + "__" + cohort]) for cohort in views},
        )
    record = dict(
        pair=a.pair,
        variant=a.variant,
        spec=spec,
        cell_scale=scale,
        full_brec_controls=a.relabelings == 32,
        modes=modes,
        diagnostics=diagnostics,
        seconds=time.monotonic() - started,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        artifacts={
            name: file_sha256(a.out / name)
            for name in (
                "weights.pt",
                "split-head.pt",
                "embeddings.npz",
                "summaries.npz",
                "cohorts.json",
            )
        },
    )
    atomic_json(a.out / "result.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
