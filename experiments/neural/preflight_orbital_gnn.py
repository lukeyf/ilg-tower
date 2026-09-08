"""Build bounded orbital neural plans and report honest per-graph capacity.

This is structural preparation plus an activation estimate, not a CUDA memory
measurement or a neural discrimination result. The default cohort is the 39
BREC pairs with certified minimum line depth three in the local exact ledger.
Use --indices all to attempt every fixed-depth BREC pair, retaining failures.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import subprocess
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from experiments.brec.common import BREC_DEFAULT_PATH, load_brec_artifact, to_indexed_graph
from ilg_tower.neural.matrix_backend import MatrixBackendLimits, build_line_backend


def _prepare_worker(queue, graph, depth, limits, cache_dir, hidden_dim, layers):
    started = perf_counter()
    try:
        backend = build_line_backend(
            graph, depth=depth, kind="orbital", limits=limits, cache_dir=cache_dir
        )
        record = {
            "status": "prepared",
            "root_digest": backend.root_digest,
            "capacity": backend.check_training_budget(hidden_dim, layers),
        }
    except Exception as error:
        record = {
            "status": "limited_or_failed",
            "error_type": type(error).__name__,
            "reason": str(error),
        }
    record["preparation_seconds"] = perf_counter() - started
    queue.put(record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--indices", default="hard")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-cpu-plan-bytes", type=int, default=8_000_000_000)
    parser.add_argument("--max-orbitals", type=int, default=2_000_000)
    parser.add_argument("--max-tower-vertices", type=int, default=250_000)
    parser.add_argument("--max-tower-edges", type=int, default=2_000_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-graph-timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.per_graph_timeout <= 0:
        raise ValueError("per-graph-timeout must be positive")
    if args.indices == "hard":
        ledger = json.loads(Path("results/brec_min_depth_ledger.json").read_text())
        indices = [item["index"] for item in ledger["pairs"] if item["minimum_depth"] == 3]
    elif args.indices == "all":
        indices = list(range(400))
    else:
        indices = [int(value) for value in args.indices.split(",")]
    if any(index < 0 or index >= 400 for index in indices):
        raise ValueError("indices must lie in 0..399")
    limits = MatrixBackendLimits(
        max_cpu_plan_bytes=args.max_cpu_plan_bytes,
        max_orbitals=args.max_orbitals,
        max_tower_vertices=args.max_tower_vertices,
        max_tower_edges=args.max_tower_edges,
    )
    dataset = load_brec_artifact(args.dataset)
    records = []
    started = perf_counter()
    sides = (0, 1) if args.side == "both" else (0,) if args.side == "left" else (1,)
    source_files = (
        Path("experiments/neural/preflight_orbital_gnn.py"),
        Path("src/ilg_tower/neural/matrix_backend.py"),
        Path("experiments/brec/audit_orbital_depth.py"),
        Path("experiments/brec/audit_streamed_orbital_depth.py"),
    )
    cpu_model = platform.processor()
    if platform.system() == "Darwin":
        cpu_model = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            or cpu_model
        )
    report = {
        "schema": "ilg-tower-orbital-neural-preflight-v1",
        "scope": "CPU plan construction and estimated one-graph neural activations; no GPU run",
        "settings": {
            "indices": indices,
            "depth": args.depth,
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "dtype": "float32",
            "limits": asdict(limits),
            "per_graph_timeout_seconds": args.per_graph_timeout,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_model": cpu_model,
            "cuda_available": torch.cuda.is_available(),
        },
        "source_sha256": {
            str(path): sha256(path.read_bytes()).hexdigest() for path in source_files
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index in indices:
        for side in sides:
            before = perf_counter()
            graph = to_indexed_graph(dataset[index, side])
            record = {
                "index": index,
                "side": side,
                "root_vertices": graph.order,
                "root_edges": graph.edge_count,
            }
            context = multiprocessing.get_context("spawn")
            queue = context.Queue()
            process = context.Process(
                target=_prepare_worker,
                args=(
                    queue,
                    graph,
                    args.depth,
                    limits,
                    args.cache_dir,
                    args.hidden_dim,
                    args.layers,
                ),
            )
            process.start()
            process.join(args.per_graph_timeout)
            if process.is_alive():
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join()
                record.update(status="preparation_timeout", reason="per-graph time limit reached")
            elif process.exitcode != 0:
                record.update(status="worker_failed", reason=f"worker exit code {process.exitcode}")
            else:
                record.update(queue.get(timeout=5))
            queue.close()
            process.close()
            record["wall_seconds_including_worker_start"] = perf_counter() - before
            records.append(record)
            report["elapsed_seconds"] = perf_counter() - started
            report["status_counts"] = dict(Counter(item["status"] for item in records))
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
