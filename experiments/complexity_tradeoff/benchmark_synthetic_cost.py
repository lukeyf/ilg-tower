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
from contextlib import suppress
from pathlib import Path

# Apply before importing numerical libraries, including in fresh workers.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"
# The parent may already have started, but every fresh worker inherits this.
os.environ["PYTHONHASHSEED"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
METHODS = ("root3", "root4", "ilg1", "ilg2")
CASE_ORDER_SEED = 230923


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


def host_snapshot() -> dict:
    """Cumulative host counters; unavailable platform counters remain null."""
    import psutil

    result = dict(cpu_times=None, available_memory_bytes=None, swap=None)
    unavailable = (OSError, AttributeError, NotImplementedError, psutil.Error)
    try:
        cpu = psutil.cpu_times()
        result["cpu_times"] = {name: getattr(cpu, name, 0.0) for name in ("user", "system", "nice")}
    except unavailable:
        pass
    result["sampled_at_monotonic_seconds"] = time.perf_counter()
    with suppress(unavailable):
        result["available_memory_bytes"] = psutil.virtual_memory().available
    try:
        swap = psutil.swap_memory()
        result["swap"] = {"used_bytes": swap.used, "in_bytes": swap.sin, "out_bytes": swap.sout}
    except unavailable:
        pass
    return result


def worker(input_path: Path, output_path: Path, method: str) -> None:
    import networkx as nx
    import psutil

    from ilg_tower.exact import ResourceLimits, _joint_fwl, _stream_line_top, root_loss_ledger
    from ilg_tower.graphs import index_graph

    case = json.loads(input_path.read_text())
    graph = nx.from_graph6_bytes(case["graph6"].encode("ascii"))
    nodes = list(range(len(graph)))
    permutation = nodes.copy()
    random.Random(10_000_019 + case["seed"]).shuffle(permutation)
    relabelled = nx.relabel_nodes(graph, dict(zip(nodes, permutation, strict=True)), copy=True)
    edges = [list(graph.edges()), list(relabelled.edges())]
    limits = ResourceLimits(
        max_vertices=None,
        max_edges=None,
        max_states=None,
        max_color_lookups_per_round=None,
        max_atomic_checks=None,
        max_signature_bytes=None,
        memory_budget_mb=None,
    )
    result = dict(
        status="error",
        baseline_rss_bytes=psutil.Process().memory_info().rss,
        baseline_peak_rss_bytes=rss_peak(),
        indexing_seconds=0.0,
        construction_seconds=0.0,
        refinement_seconds=0.0,
    )
    usage_start = resource.getrusage(resource.RUSAGE_SELF)
    start, cpu_start = time.perf_counter(), time.process_time()
    end = cpu_end = measured_peak = None
    usage_end = None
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
        phase, phase_start = "refinement", time.perf_counter()
        comparison = _joint_fwl(
            indexed,
            paper_k=paper_k,
            rounds=1,
            limits=limits,
            refinement_backend="shared-multiset",
            pair_vertex_endpoints=endpoints,
        )
        end, cpu_end, measured_peak = time.perf_counter(), time.process_time(), rss_peak()
        usage_end = resource.getrusage(resource.RUSAGE_SELF)
        result["refinement_seconds"] = end - phase_start
        if method.startswith("ilg") and ledgers[0] != ledgers[1]:
            raise AssertionError("Relabelling changed the root loss ledger")
        if comparison.distinguished or comparison.rounds_executed != 1:
            raise AssertionError("Required exactly one round with no false separation")
        result.update(
            status="completed",
            rounds=comparison.rounds_executed,
            distinguished=comparison.distinguished,
            backend=comparison.backend,
            stop_reason=comparison.stop_reason,
            trace=[
                dict(
                    round=row.round_index,
                    colors=row.colors,
                    incoming_colors=row.incoming_colors,
                    kernel=row.pair_kernel,
                    accumulator=row.count_accumulator,
                    row_chunk_size=row.pair_row_chunk_size,
                    unique_signature_bytes=row.unique_signature_bytes,
                    route_reason=row.pair_route_reason,
                )
                for row in comparison.round_trace
            ],
        )
    except Exception as error:
        result.update(status="error", reason=f"{type(error).__name__}: {error}", phase=phase)
    finally:
        end = time.perf_counter() if end is None else end
        cpu_end = time.process_time() if cpu_end is None else cpu_end
        usage_end = resource.getrusage(resource.RUSAGE_SELF) if usage_end is None else usage_end
        if result["status"] != "completed":
            result[phase + "_seconds"] = end - phase_start
        result.update(
            total_seconds=end - start,
            cpu_seconds=cpu_end - cpu_start,
            peak_rss_bytes=rss_peak() if measured_peak is None else measured_peak,
            measured_region_resources=dict(
                minor_page_faults=usage_end.ru_minflt - usage_start.ru_minflt,
                major_page_faults=usage_end.ru_majflt - usage_start.ru_majflt,
                involuntary_context_switches=usage_end.ru_nivcsw - usage_start.ru_nivcsw,
            ),
        )
        atomic_json(output_path, result)


def run_cell(case: dict, method: str) -> dict:
    import psutil

    with tempfile.TemporaryDirectory(prefix="ilg-cost-") as directory:
        folder = Path(directory)
        input_path, output_path = folder / "input.json", folder / "result.json"
        input_path.write_text(json.dumps(case))
        command = [
            sys.executable,
            "-m",
            "experiments.complexity_tradeoff.benchmark_synthetic_cost",
            "--worker",
            str(input_path),
            "--worker-output",
            str(output_path),
            "--method",
            method,
        ]
        before = host_snapshot()
        child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        supervisor_start = time.process_time()
        start, peak = time.perf_counter(), 0
        with (folder / "stderr.txt").open("w+") as errors:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errors)
            monitor = psutil.Process(process.pid)
            while process.poll() is None:
                try:
                    peak = max(peak, monitor.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.02)
            process.wait()
            elapsed = time.perf_counter() - start
            supervisor_cpu = time.process_time() - supervisor_start
            child_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            after = host_snapshot()
            if output_path.exists():
                result = json.loads(output_path.read_text())
            else:
                errors.seek(0)
                result = dict(
                    status="error", reason=errors.read()[-2000:], returncode=process.returncode
                )
        worker_cpu = (child_after.ru_utime + child_after.ru_stime) - (
            child_before.ru_utime + child_before.ru_stime
        )
        host_busy = None
        if before["cpu_times"] is not None and after["cpu_times"] is not None:
            host_busy = sum(after["cpu_times"].values()) - sum(before["cpu_times"].values())
        host_window = after["sampled_at_monotonic_seconds"] - before["sampled_at_monotonic_seconds"]
        result.update(
            method=method,
            sampled_peak_rss_bytes=peak,
            process_elapsed_seconds=elapsed,
            host_activity=dict(
                before=before,
                after=after,
                window_seconds=host_window,
                system_busy_cpu_seconds=host_busy,
                worker_lifetime_cpu_seconds=worker_cpu,
                supervisor_cpu_seconds=supervisor_cpu,
                external_busy_cores=(
                    None
                    if host_busy is None
                    else max(0.0, host_busy - worker_cpu - supervisor_cpu) / host_window
                ),
            ),
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/cost/synthetic_cost.json")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=5,
        help="Independent fresh-process measurements of each graph and method",
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--cpu-model", default=platform.processor(), help="Verified CPU model for metadata"
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.worker_output, args.method)
        return
    if args.seeds < 1:
        parser.error("Seeds must be positive")
    if args.repetitions < 1:
        parser.error("Repetitions must be positive")
    if len(args.methods) != len(set(args.methods)):
        parser.error("Each method must be listed only once")
    import networkx as nx
    import numpy as np
    import psutil

    from experiments.complexity_tradeoff.graph_families import counts, generate

    grid = settings()
    seeds = list(range(args.seeds))
    protocol = dict(
        version=5,
        settings=grid,
        seeds=seeds,
        methods=args.methods,
        repetitions=args.repetitions,
        case_order_seed=CASE_ORDER_SEED,
        python_hash_seed=0,
        design="Ranges fixed before measurement; all settings, seeds and methods retained",
        rounds=1,
        comparison="Graph and independently relabelled copy; no false separation allowed",
        timing=(
            "Indexing, root loss ledger, line construction, initial colors, and one refinement "
            "round; generation, imports, and relabelling excluded"
        ),
        process_limits="No process-time or memory limits",
        memory=(
            "Absolute process RSS peak, including interpreter; baseline RSS also recorded; "
            "sampled every 20 ms"
        ),
        execution=(
            "Fresh process per measurement, sequential, one numerical-library thread; "
            "repetitions outermost; graph cases shuffled with case_order_seed + repetition; "
            "method order rotated by setting index + graph seed + repetition"
        ),
        aggregation=(
            "Retain all raw repetitions; summarize each graph/method by its median before "
            "comparing graph seeds"
        ),
        host_monitoring=(
            "Host user/system/nice CPU, available memory and swap before and after each worker; "
            "subtract worker and supervisor CPU from host CPU to estimate external busy cores, "
            "not proof of no contention"
        ),
        warmup=(
            "One discarded fresh-process cycle-8 run per method per invocation; "
            "measured workers have no local warmup"
        ),
        scope="Fixed-round execution costs; not separation thresholds or stable-refinement times",
        refinement_backend="shared-multiset",
        wl_convention="Root 3-WL and ILG use 2-FWL; root 4-WL uses 3-FWL",
        implementation=(
            "Shared batched atomic initialization and sorted-multiset refinement with the same "
            "workspace policy for both FWL dimensions"
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".jsonl")
    previous = json.loads(args.output.read_text()) if args.output.exists() else None
    if previous and previous["protocol"] != protocol:
        parser.error("Output uses a different experimental protocol; choose a new output path")
    records = (
        [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
        if journal.exists()
        else (previous["records"] if previous else [])
    )
    if records and not previous:
        parser.error("Checkpoint journal has no protocol summary; choose a new output path")
    records = [row for row in records if row["status"] == "completed"]
    done = {
        (row["setting_index"], row["seed"], row["method"], row["repetition"]) for row in records
    }
    expected = {
        (index, seed, method, repetition)
        for index in range(len(grid))
        for seed in seeds
        for method in args.methods
        for repetition in range(args.repetitions)
    }
    if len(done) != len(records):
        parser.error("Checkpoint contains duplicate completed cells")
    if not done <= expected:
        parser.error("Checkpoint contains completed cells outside the requested grid")
    payload = dict(
        schema_version=1,
        protocol=protocol,
        hardware=dict(
            platform=platform.platform(),
            machine=platform.machine(),
            processor=platform.processor(),
            cpu_model=args.cpu_model,
            physical_cores=psutil.cpu_count(logical=False),
            logical_cores=psutil.cpu_count(),
            ram_bytes=psutil.virtual_memory().total,
        ),
        software=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            networkx=nx.__version__,
            psutil=psutil.__version__,
        ),
        records=records,
    )
    if previous and any(previous[field] != payload[field] for field in ("hardware", "software")):
        parser.error(
            "Output uses different hardware or software metadata; choose a new output path"
        )
    cases = []
    for index, setting in enumerate(grid):
        for seed in seeds:
            graph = generate(setting, seed)
            stats, _ = counts(graph)
            cases.append(dict(
                setting_index=index,
                setting=setting,
                seed=seed,
                graph_stats=stats,
                graph6=nx.to_graph6_bytes(graph, header=False).decode().strip(),
            ))
    case_lookup = {(case["setting_index"], case["seed"]): case for case in cases}
    for record in records:
        case = case_lookup[record["setting_index"], record["seed"]]
        if any(record.get(field) != case[field] for field in ("setting", "graph6", "graph_stats")):
            parser.error("Checkpoint graph identity disagrees with the requested setting and seed")
    journal_temporary = journal.with_suffix(".jsonl.tmp")
    journal_temporary.write_text("".join(json.dumps(row) + "\n" for row in records))
    journal_temporary.replace(journal)
    payload["status_counts"] = dict(Counter(row["status"] for row in records))
    atomic_json(args.output, payload)
    warmup = dict(
        graph6=nx.to_graph6_bytes(nx.cycle_graph(8), header=False).decode().strip(), seed=0
    )
    for method in args.methods:
        result = run_cell(warmup, method)
        if result["status"] != "completed":
            raise RuntimeError(f"Warmup failed for {method}: {result}")
    total = len(expected)
    for repetition in range(args.repetitions):
        ordered_cases = cases.copy()
        random.Random(CASE_ORDER_SEED + repetition).shuffle(ordered_cases)
        for graph_case in ordered_cases:
            case = {**graph_case, "repetition": repetition}
            index, seed = case["setting_index"], case["seed"]
            offset = (index + seed + repetition) % len(args.methods)
            for method in args.methods[offset:] + args.methods[:offset]:
                if (index, seed, method, repetition) in done:
                    continue
                result = {**case, **run_cell(case, method)}
                with journal.open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
                records.append(result)
                print(
                    f"{len(records)}/{total} repetition={repetition} "
                    f"setting={index} seed={seed} {method} "
                    f"{result['status']} process={result['process_elapsed_seconds']:.2f}s",
                    flush=True,
                )
                if result["status"] == "error":
                    payload["status_counts"] = dict(Counter(row["status"] for row in records))
                    atomic_json(args.output, payload)
                    raise RuntimeError(f"Benchmark error: {result.get('reason')}")
    payload["status_counts"] = dict(Counter(row["status"] for row in records))
    atomic_json(args.output, payload)
    completed = {
        (row["setting_index"], row["seed"], row["method"], row["repetition"])
        for row in records
        if row["status"] == "completed"
    }
    if completed != expected or len(records) != len(expected):
        raise RuntimeError("Benchmark finished without exactly one completed result per cell")
    journal.unlink(missing_ok=True)
    print(f"Wrote {len(records)} cells to {args.output}")


if __name__ == "__main__":
    main()
