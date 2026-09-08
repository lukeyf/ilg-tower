"""Audit degree-conditioned first-layer plans; not a full-model BREC run."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact, to_indexed_graph
from experiments.neural.probe_finite_round_cpu import first_layers
from ilg_tower.neural.finite_round_plan import plan_from_irregular_r3_prefix
from ilg_tower.neural.irregular_line_prefix import compile_irregular_r3_prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="333,345,352")
    parser.add_argument("--all-irregular", action="store_true")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--token-chunk-size", type=int, default=4096)
    parser.add_argument("--activation", choices=("sine5", "original"), default="sine5")
    parser.add_argument("--output", type=Path, required=True, help="Use .json.gz for full censuses")
    args = parser.parse_args()
    if args.width < 1 or args.token_chunk_size < 1:
        parser.error("width and token chunk size must be positive")
    selected = (
        list(range(400)) if args.all_irregular else [int(value) for value in args.pairs.split(",")]
    )
    if any(index < 0 or index >= 400 for index in selected):
        parser.error("pair index must lie in [0,400)")
    project_root = Path(__file__).resolve().parents[2]
    paths = [
        "experiments/neural/probe_irregular_prefix_cpu.py",
        "experiments/neural/probe_finite_round_cpu.py",
        "experiments/brec/common.py",
        "src/ilg_tower/neural/irregular_line_prefix.py",
        "src/ilg_tower/neural/finite_round_plan.py",
        "src/ilg_tower/neural/finite_round_executor.py",
        "src/ilg_tower/neural/backbones.py",
        "src/ilg_tower/neural/joint_ilg3.py",
        "src/ilg_tower/neural/layers.py",
        "src/ilg_tower/graphs.py",
    ]

    def hashes():
        return {p: hashlib.sha256((project_root / p).read_bytes()).hexdigest() for p in paths}

    source_before = hashes()
    torch.set_num_threads(1)
    dataset = load_brec_artifact()
    rss_scale = 1 if platform.system() == "Darwin" else 1024

    def peak_rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale

    initial_rss = peak_rss()
    started = perf_counter()
    completed = 0
    records = []
    for position, pair in enumerate(selected):
        for side, graph in enumerate(dataset[pair]):
            root = to_indexed_graph(graph)
            if args.all_irregular and len(set(root.degrees.tolist())) <= 1:
                records.append({"pair": pair, "side": side, "status": "regular_root_skipped"})
                continue
            prefix = compile_irregular_r3_prefix(root)
            plan = plan_from_irregular_r3_prefix(prefix)
            records.append(
                {
                    "pair": pair,
                    "side": side,
                    "status": "first_round_compiled",
                    "prefix": prefix.to_dict(),
                    "runtime_plan_bytes": plan.runtime_tensor_bytes,
                    "neural_first_layer": (
                        first_layers(
                            plan,
                            args.width,
                            chunk=args.token_chunk_size,
                            sine_backbones=args.activation == "sine5",
                        )
                        if plan.order
                        else []
                    ),
                }
            )
            completed += 1
            if completed % 32 == 0:
                print(
                    json.dumps(
                        {
                            "progress": "first-layer CPU census",
                            "compiled_sides": completed,
                            "graph_sides_considered": 2 * position + side + 1,
                            "total_selected_graph_sides": 2 * len(selected),
                            "elapsed_seconds": perf_counter() - started,
                        }
                    ),
                    flush=True,
                )
    if hashes() != source_before:
        raise RuntimeError("source changed during the probe; refusing an ambiguous receipt")
    result = {
        "schema": "ilg-tower-irregular-r3-first-layer-cpu-v1",
        "scope": "First layer only; no complete model, optimizer, GPU or BREC score",
        "brec_sha256": BREC_ARTIFACT_SHA256,
        "configuration": {
            "pairs": selected,
            "width": args.width,
            "activation": args.activation,
            "activation_scope": (
                "all ReLU modules replaced by sine5 in PPGN++/G2N2; native joint sine5"
                if args.activation == "sine5"
                else "original ReLU PPGN++/G2N2; native joint sine5"
            ),
            "token_chunk_size": args.token_chunk_size,
            "parameter_seed": 901,
            "cpu_threads": 1,
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "process_memory": {
            "peak_rss_before_census_bytes": initial_rss,
            "peak_rss_through_census_bytes": peak_rss(),
            "scope": (
                "Process lifetime high-water marks through census, including Torch, dataset "
                "and all records; excludes subsequent result serialization"
            ),
        },
        "source_sha256": source_before,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".gz":
        with (
            args.output.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8") as handle,
        ):
            json.dump(result, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
    else:
        with args.output.open("w") as handle:
            json.dump(result, handle, sort_keys=True, indent=2)
            handle.write("\n")
    compiled = [r for r in records if r["status"] == "first_round_compiled"]
    print(
        json.dumps(
            {
                "compiled_sides": len(compiled),
                "first_layer_checks": sum(len(r["neural_first_layer"]) for r in compiled),
                "maximum_runtime_plan_bytes": max(
                    (r["runtime_plan_bytes"] for r in compiled), default=0
                ),
                "scope": result["scope"],
            }
        )
    )


if __name__ == "__main__":
    main()
