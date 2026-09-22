"""Measure elapsed time on CPU and process memory for one WL round on controlled graphs.

Run as ``python -m experiments.complexity_tradeoff.benchmark_synthetic_cost``.
Every graph is compared jointly with an independently relabelled copy. These
measurements describe execution cost, not graph-separation ability.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

# Apply before importing numerical libraries, including in fresh workers.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
METHODS = ("root3", "root4", "ilg1", "ilg2", "ilg3")


def settings() -> list[dict]:
    grid = []
    for n in (16, 24, 32, 48, 64):
        for family in ("random_regular", "uniform_gnm"):
            grid.append(dict(sweep="size", family=family, n=n, d=4, delta=None))
    for d in (2, 3, 4, 5, 6):
        for family in ("random_regular", "uniform_gnm"):
            grid.append(dict(sweep="density", family=family, n=24, d=d, delta=None))
    for delta in range(4):
        grid.append(dict(sweep="variance", family="two_degree", n=32, d=4, delta=delta))
    return grid


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def rss_peak() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def worker(input_path: Path, output_path: Path, method: str) -> None:
    import networkx as nx
    import psutil
    from ilg_tower.coherent import PairKernelConfig
    from ilg_tower.exact import (ResourceLimitError, ResourceLimits, _joint_fwl,
                                _stream_line_top, root_loss_ledger)
    from ilg_tower.graphs import GraphResourceError, index_graph

    case = json.loads(input_path.read_text())
    graph = nx.from_graph6_bytes(case["graph6"].encode("ascii"))
    nodes = list(range(len(graph)))
    permutation = nodes.copy()
    random.Random(10_000_019 + case["seed"]).shuffle(permutation)
    relabelled = nx.relabel_nodes(graph, dict(zip(nodes, permutation)), copy=True)
    edges = [list(graph.edges()), list(relabelled.edges())]
    limits = ResourceLimits(max_vertices=None, max_edges=None, max_states=None,
                            max_color_lookups_per_round=None, max_atomic_checks=None,
                            max_signature_bytes=None, memory_budget_mb=None)
    result = dict(status="error", baseline_rss_bytes=psutil.Process().memory_info().rss,
                  baseline_peak_rss_bytes=rss_peak(), indexing_seconds=0.0,
                  construction_seconds=0.0, refinement_seconds=0.0)
    start, cpu_start = time.perf_counter(), time.process_time()
    end = cpu_end = measured_peak = None
    phase = "indexing"
    phase_start = start
    try:
        indexed = [index_graph(edge_list, nodes=nodes) for edge_list in edges]
        result["indexing_seconds"] = time.perf_counter() - phase_start
        if method.startswith("ilg"):
            phase, phase_start = "construction", time.perf_counter()
            depth = int(method[3:])
            ledgers = [root_loss_ledger(item, depth=depth) for item in indexed]
            tops = [_stream_line_top(item, depth, limits) for item in indexed]
            indexed = [top[0] for top in tops]
            endpoints = [top[1] for top in tops]
            result["line_orders"] = [stat.vertices for stat in tops[0][2]]
            result["construction_seconds"] = time.perf_counter() - phase_start
            paper_k = 3
        else:
            paper_k, endpoints = int(method[4:]), None
        result["carrier_order"] = indexed[0].order
        assert indexed[0].order == indexed[1].order
        # Both graph color arrays are uint64 in this executor. This is a
        # necessary allocation, not an estimated workspace or runtime cost.
        minimum_bytes = 2 * indexed[0].order ** (paper_k - 1) * 8
        result["minimum_color_array_bytes"] = minimum_bytes
        if case["rss_mib"] is not None and minimum_bytes > case["rss_mib"] * 2**20:
            result.update(status="array_lower_bound",
                          reason="Two required uint64 color arrays alone exceed the RSS budget")
            return
        phase, phase_start = "refinement", time.perf_counter()
        comparison = _joint_fwl(indexed, paper_k=paper_k, rounds=1, limits=limits,
                                pair_kernel=PairKernelConfig(),
                                pair_vertex_endpoints=endpoints)
        end, cpu_end, measured_peak = time.perf_counter(), time.process_time(), rss_peak()
        result["refinement_seconds"] = end - phase_start
        if method.startswith("ilg") and ledgers[0] != ledgers[1]:
            raise AssertionError("Relabelling changed the root loss ledger")
        if comparison.distinguished or comparison.rounds_executed != 1:
            raise AssertionError("Required exactly one round with no false separation")
        result.update(status="completed", rounds=comparison.rounds_executed,
                      distinguished=comparison.distinguished, backend=comparison.backend,
                      stop_reason=comparison.stop_reason,
                      trace=[dict(round=row.round_index, colors=row.colors,
                                  incoming_colors=row.incoming_colors,
                                  kernel=row.pair_kernel, accumulator=row.count_accumulator,
                                  row_chunk_size=row.pair_row_chunk_size,
                                  unique_signature_bytes=row.unique_signature_bytes,
                                  route_reason=row.pair_route_reason)
                             for row in comparison.round_trace])
    except (ResourceLimitError, GraphResourceError) as error:
        result.update(status="resource_guard", reason=str(error), phase=phase)
    except Exception as error:
        result.update(status="error", reason=f"{type(error).__name__}: {error}", phase=phase)
    finally:
        end = time.perf_counter() if end is None else end
        cpu_end = time.process_time() if cpu_end is None else cpu_end
        if result["status"] != "completed":
            result[phase + "_seconds"] = end - phase_start
        result.update(total_seconds=end - start, cpu_seconds=cpu_end - cpu_start,
                      peak_rss_bytes=rss_peak() if measured_peak is None else measured_peak)
        atomic_json(output_path, result)


def run_cell(case: dict, method: str, wall: float | None, rss_mib: int | None) -> dict:
    import psutil

    with tempfile.TemporaryDirectory(prefix="ilg-cost-") as directory:
        folder = Path(directory)
        input_path, output_path = folder / "input.json", folder / "result.json"
        input_path.write_text(json.dumps({**case, "rss_mib": rss_mib}))
        command = [sys.executable, "-m", "experiments.complexity_tradeoff.benchmark_synthetic_cost",
                   "--worker", str(input_path), "--worker-output", str(output_path),
                   "--method", method]
        start, peak, stopped = time.perf_counter(), 0, None
        with (folder / "stderr.txt").open("w+") as errors:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errors)
            monitor = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    peak = max(peak, monitor.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                if rss_mib is not None and peak > rss_mib * 2**20:
                    stopped = "rss_limit"
                elif wall is not None and time.perf_counter() - start > wall:
                    stopped = "time_limit"
                if stopped:
                    process.terminate()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    break
                time.sleep(0.02)
            process.wait()
            elapsed = time.perf_counter() - start
            if stopped:
                result = dict(status=stopped, total_seconds=None, cpu_seconds=None,
                              peak_rss_bytes=None, rounds=None)
            elif output_path.exists():
                result = json.loads(output_path.read_text())
            else:
                errors.seek(0)
                result = dict(status="error", reason=errors.read()[-2000:],
                              returncode=process.returncode)
        result.update(method=method, sampled_peak_rss_bytes=peak,
                      process_elapsed_seconds=elapsed)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/cost/synthetic_cost.json")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "root5"), default=list(METHODS))
    parser.add_argument("--wall-seconds", type=float, help="Optional process-time limit; disabled by default")
    parser.add_argument("--rss-mib", type=int, help="Optional process-memory limit; disabled by default")
    parser.add_argument("--cpu-model", default=platform.processor(), help="Verified CPU model for metadata")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=(*METHODS, "root5"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.worker_output, args.method)
        return
    if args.seeds < 1 or (args.wall_seconds is not None and args.wall_seconds <= 0) or (args.rss_mib is not None and args.rss_mib <= 0):
        parser.error("Seeds and any explicit limits must be positive")
    import networkx as nx
    import numpy as np
    import psutil
    from experiments.complexity_tradeoff.synthetic_growth import counts, generate

    grid = settings()
    if args.pilot:
        grid = [row for row in grid if (row["sweep"] == "size" and row["n"] in (16, 32))
                or (row["sweep"] == "density" and row["d"] == 6)]
    seeds = [0] if args.pilot else list(range(args.seeds))
    protocol = dict(version=3, settings=grid, seeds=seeds, methods=args.methods,
                    design="Ranges selected using preliminary feasibility pilots, then fixed before the full sweep; all seeds and methods retained",
                    rounds=1, wall_seconds=args.wall_seconds, rss_mib=args.rss_mib,
                    signature_limit_mib=None, core_array_budget_mib=None,
                    mandatory_array_guard="Disabled by default; with an explicit RSS cap, skip only if the two required uint64 color arrays alone exceed it",
                    comparison="Graph and independently relabelled copy; no false separation allowed",
                    timing="Indexing, root loss ledger, line construction, initial colors, and one refinement round; generation, imports, and relabelling excluded",
                    process_limits="No process-time or RSS caps by default; explicit limits include interpreter and imports",
                    memory="Absolute process RSS peak, including interpreter; baseline RSS also recorded; sampled every 20 ms",
                    execution="Fresh process per cell, sequential, one numerical-library thread; method order rotated by setting and seed",
                    warmup="One discarded fresh-process cycle-8 run per method per invocation; measured workers have no local warmup",
                    scope="Fixed-round execution costs; not separation thresholds or stable-refinement times",
                    pair_kernel="Production adaptive defaults; root4/root5 use generic tuple refinement")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".jsonl")
    previous = json.loads(args.output.read_text()) if args.output.exists() else None
    if previous and previous["protocol"] != protocol:
        parser.error("Output uses a different experimental protocol; choose a new output path")
    records = ([json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
               if journal.exists() else (previous["records"] if previous else []))
    if records and not previous:
        parser.error("Checkpoint journal has no protocol summary; choose a new output path")
    if records and not journal.exists():
        journal.write_text("".join(json.dumps(row) + "\n" for row in records))
    done = {(row["setting_index"], row["seed"], row["method"]) for row in records}
    payload = dict(schema_version=1, protocol=protocol,
                   hardware=dict(platform=platform.platform(), machine=platform.machine(),
                                 processor=platform.processor(), cpu_model=args.cpu_model,
                                 physical_cores=psutil.cpu_count(logical=False),
                                 logical_cores=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total),
                   software=dict(python=platform.python_version(), numpy=np.__version__, networkx=nx.__version__,
                                 psutil=psutil.__version__), records=records)
    if previous and any(previous[field] != payload[field] for field in ("hardware", "software")):
        parser.error("Output uses different hardware or software metadata; choose a new output path")
    payload["status_counts"] = dict(Counter(row["status"] for row in records))
    atomic_json(args.output, payload)
    warmup = dict(graph6=nx.to_graph6_bytes(nx.cycle_graph(8), header=False).decode().strip(), seed=0)
    for method in args.methods:
        result = run_cell(warmup, method, args.wall_seconds, args.rss_mib)
        if result["status"] != "completed":
            raise RuntimeError(f"Warmup failed for {method}: {result}")
    total = len(grid) * len(seeds) * len(args.methods)
    for index, setting in enumerate(grid):
        for seed in seeds:
            graph = generate(setting, seed)
            stats, _ = counts(graph)
            case = dict(setting_index=index, setting=setting, seed=seed, graph_stats=stats,
                        graph6=nx.to_graph6_bytes(graph, header=False).decode().strip())
            offset = (index + seed) % len(args.methods)
            for method in args.methods[offset:] + args.methods[:offset]:
                if (index, seed, method) in done:
                    continue
                result = {**case, **run_cell(case, method, args.wall_seconds, args.rss_mib)}
                with journal.open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
                records.append(result)
                payload["status_counts"] = dict(Counter(row["status"] for row in records))
                atomic_json(args.output, payload)
                print(f"{len(records)}/{total} setting={index} seed={seed} {method} "
                      f"{result['status']} process={result['process_elapsed_seconds']:.2f}s", flush=True)
                if result["status"] == "error":
                    raise RuntimeError(f"Benchmark error: {result.get('reason')}")
    journal.unlink(missing_ok=True)
    print(f"Wrote {len(records)} cells to {args.output}")


if __name__ == "__main__":
    main()
