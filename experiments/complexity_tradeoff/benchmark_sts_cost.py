"""Fresh-process CPU timings for the STS(13) comparison, without a GPU.

Measure known sufficient settings separately from increasing-parameter search.
All timed algorithms start from the same independently relabeled root graphs.
Imports, graph generation, checks and serialization are outside the timer;
indexing, atomics, exact refinement and ILG construction are inside it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THREAD_ENV = {
    name: "1"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    )
}
CASES = [(method, mode) for mode in ("fixed", "search") for method in ("fwl3", "feng22", "ilg2")]
CASES.append(("ilg2_multiset", "fixed"))


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def worker(method, mode, seed, control):
    # The parent sets thread controls before this process starts/imports NumPy.
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import networkx as nx
    import numpy as np

    from experiments.complexity_tradeoff import run_feng22_witnesses as feng
    from ilg_tower.coherent import PairKernelConfig
    from ilg_tower.exact import compare_ilg_endpoint, compare_ilg_tower, compare_paper_wl

    graphs = feng.sts_pair()
    if control:
        graphs = (graphs[0], graphs[0].copy())
    rng = np.random.default_rng(seed)
    graphs = tuple(
        nx.relabel_nodes(
            g, dict(zip(sorted(g, key=repr), rng.permutation(len(g)).tolist(), strict=True))
        )
        for g in graphs
    )
    # Match Feng's indexing: NetworkX insertion order would undo relabeling.
    kwargs = dict(left_nodes=sorted(graphs[0], key=repr), right_nodes=sorted(graphs[1], key=repr))
    edges = (graphs[0].edges(), graphs[1].edges())
    baseline_peak = rss_bytes()
    started, cpu_started = time.perf_counter(), time.process_time()
    baseline = None
    if mode == "search" and method != "ilg2":
        baseline = compare_paper_wl(*edges, paper_k=3, **kwargs)
    baseline_seconds = time.perf_counter() - started if baseline is not None else 0.0
    if method == "fwl3":
        raw = compare_paper_wl(*edges, paper_k=4, **kwargs)
        terminal = raw
    elif method == "feng22":
        raw = feng.run(graphs)
        terminal = None
    elif mode == "search":
        raw = compare_ilg_tower(*edges, max_depth=2, **kwargs)
        terminal = raw.levels[-1].comparison
    else:
        kernel = PairKernelConfig(backend="multiset" if method.endswith("multiset") else "adaptive")
        raw = compare_ilg_endpoint(*edges, max_depth=2, pair_kernel=kernel, **kwargs)
        terminal = raw.top_comparison
    wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
    peak = rss_bytes()
    # All checks and result formatting below are deliberately outside timing.
    if baseline is not None:
        assert baseline.stable and not baseline.distinguished
    if method == "feng22":
        separated = raw["first_separating_round"] is not None
        stable = raw["stable_round"] is not None
        trace = [x["joint_colors"] for x in raw["trace"]]
        rounds = raw["first_separating_round"] or raw["stable_round"]
        backend = "exact-nested-multisets-numpy-unique"
    else:
        assert terminal is not None
        separated, stable = terminal.distinguished, terminal.stable
        trace = [x.colors for x in terminal.round_trace]
        rounds = terminal.rounds_executed
        backend = [x.pair_kernel for x in terminal.round_trace]
    assert separated or stable, "An unfinished run is not a valid comparison"
    assert separated != control, "Unexpected exact decision or false-positive control"
    if not control:
        expected = {
            "fwl3": [14, 67, 101],
            "feng22": [3, 9, 26],
            "ilg2": [3, 7, 41],
            "ilg2_multiset": [3, 7, 41],
        }
        assert trace == expected[method] and rounds == 2
    if mode == "search" and method == "ilg2":
        assert raw.first_separating_depth == (None if control else 2)
    return {
        "method": method,
        "mode": mode,
        "seed": seed,
        "isomorphic_control": control,
        "status": "separated" if separated else "stable_equal",
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "baseline_refinement_seconds": baseline_seconds,
        "process_peak_rss_bytes": peak,
        "pretimer_peak_rss_bytes": baseline_peak,
        "first_separating_round": rounds if separated else None,
        "terminal_color_trace": trace,
        "backend": backend,
        "search_levels": (
            [level.to_dict() for level in raw.levels]
            if mode == "search" and method == "ilg2"
            else None
        ),
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "networkx": nx.__version__,
        },
    }


def child(method, mode, seed, *, control=False, timeout=60):
    env = {**os.environ, **THREAD_ENV, "PYTHONHASHSEED": "0"}
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--method",
        method,
        "--mode",
        mode,
        "--seed",
        str(seed),
    ]
    if control:
        command.append("--control")
    try:
        output = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return dict(method=method, mode=mode, seed=seed, status="timeout")
    if output.returncode:
        return dict(
            method=method, mode=mode, seed=seed, status="error", error=output.stderr[-6000:]
        )
    return json.loads(output.stdout)


def main(args):
    if args.worker:
        print(json.dumps(worker(args.method, args.mode, args.seed, args.control)))
        return
    rows = []
    controls = [
        child(method, "fixed", 991, control=True)
        for method in ("fwl3", "feng22", "ilg2", "ilg2_multiset")
    ]
    assert all(x["status"] == "stable_equal" for x in controls), controls
    warmup = [child(method, mode, 990) for method, mode in CASES]
    assert all(x["status"] == "separated" for x in warmup), warmup
    for repetition in range(3):
        # Rotate the order; benchmark children are never run concurrently.
        order = CASES[repetition:] + CASES[:repetition]
        for method, mode in order:
            row = child(method, mode, 100 + repetition)
            rows.append(row)
            print(
                method,
                mode,
                repetition + 1,
                row["status"],
                round(row.get("wall_seconds", 0), 4),
                flush=True,
            )
    summary = []
    for method, mode in CASES:
        selected = [x for x in rows if x["method"] == method and x["mode"] == mode]
        ok = [x for x in selected if x["status"] == "separated"]
        summary.append(
            {
                "method": method,
                "mode": mode,
                "completed": len(ok),
                "median_wall_seconds": statistics.median(x["wall_seconds"] for x in ok)
                if ok
                else None,
                "median_cpu_seconds": statistics.median(x["cpu_seconds"] for x in ok)
                if ok
                else None,
                "max_peak_rss_bytes": max((x["process_peak_rss_bytes"] for x in ok), default=None),
                "median_peak_rss_bytes": statistics.median(x["process_peak_rss_bytes"] for x in ok)
                if ok
                else None,
            }
        )
    source_paths = [Path(__file__), Path(__file__).with_name("run_feng22_witnesses.py")]
    source_paths += [
        ROOT / "src/ilg_tower" / name
        for name in ("exact.py", "coherent.py", "graphs.py", "growth.py")
    ]
    result = {
        "schema": "ilg-tower.sts-local-cost.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "code_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "hardware": {
            "cpu": args.cpu,
            "physical_ram_bytes": args.ram_bytes,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "protocol": {
            "thread_environment": THREAD_ENV,
            "pythonhashseed": "0",
            "measured_repetitions": 3,
            "fresh_child_per_cell": True,
            "timed": "root indexing, atomics, exact refinement and decisions, ILG construction",
            "excluded": (
                "imports, common witness generation/relabeling, correctness "
                "assertions, serialization"
            ),
            "rss": (
                "whole-process peak from getrusage; includes "
                "interpreter/imports/input; never subtract baseline"
            ),
            "fixed": "known sufficient k=3, t=2 or r=2; ILG uses production endpoint executor",
            "search": (
                "includes common root2FWL and lower settings; ILG incrementally tests depths0,1,2"
            ),
            "implementations": (
                "FWL generic sorted signatures; Feng vectorized nested multisets; "
                "ILG exact adaptive count kernels; multiset sensitivity separate"
            ),
            "timeout_seconds": 60,
            "gpu_used": False,
        },
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in source_paths
        },
        "controls": controls,
        "warmup": warmup,
        "measurements": rows,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    assert all(x["completed"] == 3 for x in summary), "Incomplete cells retained in artifact"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", choices=["fwl3", "feng22", "ilg2", "ilg2_multiset"])
    parser.add_argument("--mode", choices=["fixed", "search"], default="fixed")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--cpu", default="unrecorded")
    parser.add_argument("--ram-bytes", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "publication/evidence/sts_local_cost_v1.json"
    )
    main(parser.parse_args())
