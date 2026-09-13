"""Balanced shared-GPU timing of matched native sin5 parameter scales.

One stored graph is reused for timing only. This is not a separation experiment.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments._provenance import file_sha256
from experiments.brec.common import load_brec_artifact
from experiments.neural import probe_native_nonseparation as probes
from experiments.neural.run_canonical_fourier import (
    OFFICIAL_SHA256,
    atomic_json,
    prepare_views,
    worker_sources,
)
from ilg_tower.neural.matrix_backend import MatrixBackendLimits
from ilg_tower.neural.streaming_executor import StreamingEncoder

VARIANTS = ("baseline", "unscale_messages", "unscaled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, default=340)
    parser.add_argument("--device-gb", type=float, default=8)
    for name in ("data", "artifact", "cache", "baseline-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    if file_sha256(a.data) != OFFICIAL_SHA256:
        raise ValueError("official graph data checksum mismatch")
    total = torch.cuda.get_device_properties(0).total_memory
    if not 0 < a.device_gb * 1e9 <= total:
        raise ValueError("device budget must be positive and at most physical capacity")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(a.device_gb * 1e9 / total)
    anchor = a.baseline_root / f"pair{a.pair}" / "weights.pt"
    limits = MatrixBackendLimits(
        preferred_device_bytes=int(a.device_gb * 1e9),
        hard_device_bytes=int(a.device_gb * 1e9),
        max_cpu_plan_bytes=64_000_000_000, max_orbitals=160_000_000,
    )
    binding = dict(
        scope="speed only; shared GPU; no separation claim", pair=a.pair,
        shared_gpu=True, device_gb=a.device_gb, torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
        data_sha256=file_sha256(a.data), artifact_sha256=file_sha256(a.artifact),
        anchor_sha256=file_sha256(anchor), source_manifest=worker_sources(),
        probe_sha256=file_sha256(Path(__file__)),
        construction_sha256=file_sha256(Path(probes.__file__)),
        execution=dict(dtype="float64", width=16, layers=5, frequency=5,
                       row_chunk_size=524288, channel_chunk_size=1,
                       atomic_first_layer=True, cache_joint_operands=True, threads=4),
    )
    atomic_json(a.out / "binding.json", binding)
    views, families, receipt = prepare_views(
        np.load(a.data, allow_pickle=True), load_brec_artifact(a.artifact)[a.pair],
        a.pair, relabelings=2, limits=limits, cache_dir=a.cache,
    )
    backend, order = views["main"][0], max(receipt["base_carrier_orders"])
    atomic_json(a.out / "cohorts.json", receipt)
    saved = torch.load(anchor, map_location="cpu", weights_only=True)
    models, profiles = {}, {}
    for name in VARIANTS:
        encoder, spec, scale = probes.build_variant(a.pair, name, order, saved)
        profiles[name] = dict(
            spec=spec, cell_scale=scale, weights_sha256=probes.state_digest(encoder)
        )
        torch.save(encoder.state_dict(), a.out / f"weights-{name}.pt")
        models[name] = StreamingEncoder(
            encoder, row_chunk_size=524288, channel_chunk_size=1,
            atomic_first_layer=True, cache_joint_operands=True,
        ).to("cuda").eval()

    @torch.no_grad()
    def measure(name, phase, position):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        value = models[name](backend)
        value = F.layer_norm(value, (16,), eps=1e-5)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite timing output")
        return dict(variant=name, phase=phase, position=position, seconds=elapsed,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())

    warmups = [measure(name, "warmup", i) for i, name in enumerate(VARIANTS)]
    rotations = [VARIANTS[i:] + VARIANTS[:i] for i in range(3)]
    orders = rotations + [tuple(reversed(order)) for order in rotations]
    samples = []
    for order in orders:
        for name in order:
            samples.append(measure(name, "timed", len(samples)))
            atomic_json(
                a.out / "live.json", dict(completed=len(samples), total=18, last=samples[-1])
            )
    summary = {}
    for name in VARIANTS:
        rows = [row for row in samples if row["variant"] == name]
        times = [row["seconds"] for row in rows]
        summary[name] = dict(samples=len(rows), median_seconds=statistics.median(times),
                             mean_seconds=statistics.mean(times),
                             peak_reserved_bytes=max(row["peak_reserved_bytes"] for row in rows),
                             peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in rows))
    result = dict(binding=binding, profiles=profiles, timed_orders=orders, warmups=warmups,
                  samples=samples, summary=summary, timed_graph=receipt["main"][0],
                  completed_unix=time.time(),
                  artifacts={p.name:file_sha256(p) for p in a.out.glob("weights-*.pt")})
    atomic_json(a.out / "result.json", result)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
