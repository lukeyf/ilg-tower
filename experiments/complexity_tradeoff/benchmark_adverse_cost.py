"""Fresh-process exact CPU comparisons on two adverse ILG cost witnesses.

Use the complement of the STS(13) incidence pair and BREC333. Graph generation
and relabeling are excluded from timing; root indexing, initialization, exact
refinement and line construction are included. No neural models or GPU are used.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.complexity_tradeoff.benchmark_sts_cost import THREAD_ENV, rss_bytes  # noqa: E402

DEPTHS = {"sts_complement": 1, "brec333": 3}
CASES = [(witness, method) for witness in DEPTHS for method in ("fwl3", "feng22", "ilg")]
EXPECTED = {
    "sts_complement": {"fwl3": [14, 67, 101], "feng22": [3, 9, 26], "ilg": [3, 40, 176]},
    "brec333": {
        "fwl3": [14, 164, 2763, 4571],
        "feng22": [3, 88, 172],
        "ilg": [3, 84, 1694, 5151, 7066],
    },
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def worker(args):
    # The parent controls numerical-library threads before this process starts.
    import networkx as nx
    import numpy as np

    from experiments.complexity_tradeoff import run_feng22_witnesses as feng
    from ilg_tower.exact import ResourceLimits, compare_ilg_endpoint, compare_paper_wl

    payload = json.loads(args.inputs.read_text())[args.witness]
    graphs = []
    for side in payload["graphs"]:
        graph = nx.Graph()
        graph.add_nodes_from(range(side["vertices"]))
        graph.add_edges_from(side["edges"])
        graphs.append(graph)
    if args.control:
        graphs[1] = graphs[0].copy()
    rng = np.random.default_rng(args.seed)
    graphs = tuple(
        nx.relabel_nodes(
            g, dict(zip(sorted(g, key=repr), rng.permutation(len(g)).tolist(), strict=True))
        )
        for g in graphs
    )
    edges = (graphs[0].edges(), graphs[1].edges())
    kwargs = dict(
        left_nodes=sorted(graphs[0], key=repr),
        right_nodes=sorted(graphs[1], key=repr),
        limits=ResourceLimits(max_color_lookups_per_round=None),
    )
    baseline_peak = rss_bytes()
    started, cpu_started = time.perf_counter(), time.process_time()
    if args.method == "fwl3":
        raw = compare_paper_wl(*edges, paper_k=4, **kwargs)
        terminal = raw
    elif args.method == "feng22":
        raw = feng.run(graphs)
        terminal = None
    else:
        depth = args.depth if args.depth is not None else DEPTHS[args.witness]
        raw = compare_ilg_endpoint(*edges, max_depth=depth, **kwargs)
        terminal = raw.top_comparison
    wall, cpu = time.perf_counter() - started, time.process_time() - cpu_started
    peak = rss_bytes()
    # Post-run decision checks and serialization do not contribute to timing.
    if args.method == "feng22":
        separated = raw["first_separating_round"] is not None
        stable = raw["stable_round"] is not None
        trace = [row["joint_colors"] for row in raw["trace"]]
        first = raw["first_separating_round"]
        backend = "exact-nested-multisets-numpy-unique"
    else:
        assert terminal is not None, "Both roots must have matching loss ledgers"
        separated, stable = terminal.distinguished, terminal.stable
        trace = [row.colors for row in terminal.round_trace]
        first = terminal.first_separating_round
        backend = [row.pair_kernel for row in terminal.round_trace]
    assert separated or stable, "Incomplete refinement is not a decision"
    lower_check = args.depth is not None and args.depth < DEPTHS[args.witness]
    expect_equal = args.control or lower_check
    assert separated != expect_equal, "Unexpected decision or false-positive control"
    if not expect_equal:
        assert trace == EXPECTED[args.witness][args.method], trace
    return {
        "witness": args.witness,
        "method": args.method,
        "seed": args.seed,
        "line_depth": depth if args.method == "ilg" else None,
        "isomorphic_control": args.control,
        "status": "separated" if separated else "stable_equal",
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "process_peak_rss_bytes": peak,
        "pretimer_peak_rss_bytes": baseline_peak,
        "first_separating_round": first,
        "terminal_color_trace": trace,
        "backend": backend,
        "resource_limits": asdict(kwargs["limits"]),
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "networkx": nx.__version__,
        },
    }


def child(inputs, witness, method, seed, *, control=False, depth=None):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--inputs",
        str(inputs),
        "--witness",
        witness,
        "--method",
        method,
        "--seed",
        str(seed),
    ]
    if control:
        command.append("--control")
    if depth is not None:
        command += ["--depth", str(depth)]
    env = {**os.environ, **THREAD_ENV, "PYTHONHASHSEED": "0"}
    try:
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired:
        return dict(witness=witness, method=method, seed=seed, status="timeout")
    if result.returncode:
        return dict(
            witness=witness, method=method, seed=seed, status="error", error=result.stderr[-6000:]
        )
    return json.loads(result.stdout)


def prepare_inputs():
    # Dataset loading occurs once outside all benchmark workers and RSS records.
    import networkx as nx

    from experiments.brec.common import BREC_ARTIFACT_SHA256, load_brec_artifact
    from experiments.complexity_tradeoff.run_feng22_witnesses import sts_pair

    dataset = load_brec_artifact(ROOT / ".cache/brec/brec_nonGNN.npy")
    pairs = {
        "sts_complement": tuple(nx.complement(g) for g in sts_pair()),
        "brec333": tuple(dataset[333, side] for side in range(2)),
    }
    payload = {}
    for name, graphs in pairs.items():
        sides = []
        for graph in graphs:
            labels = {v: i for i, v in enumerate(sorted(graph, key=repr))}
            edges = sorted(sorted((labels[u], labels[v])) for u, v in graph.edges())
            sides.append(
                {
                    "vertices": len(graph),
                    "edge_count": len(edges),
                    "edges": edges,
                    "edge_list_sha256": sha256(
                        json.dumps(edges, separators=(",", ":")).encode()
                    ).hexdigest(),
                }
            )
        payload[name] = {"graphs": sides, "first_separating_line_depth": DEPTHS[name]}
    assert [(s["vertices"], s["edge_count"]) for s in payload["sts_complement"]["graphs"]] == [
        (39, 663)
    ] * 2
    assert [(s["vertices"], s["edge_count"]) for s in payload["brec333"]["graphs"]] == [
        (46, 66)
    ] * 2
    return payload, BREC_ARTIFACT_SHA256


def main(args):
    if args.worker:
        print(json.dumps(worker(args)))
        return
    os.environ.update(THREAD_ENV)
    payload, dataset_hash = prepare_inputs()
    controls, warmups, measurements, lower_checks = [], [], [], []
    with tempfile.TemporaryDirectory(prefix="ilg-adverse-cost-") as temporary:
        inputs = Path(temporary) / "inputs.json"
        inputs.write_text(json.dumps(payload, sort_keys=True))
        for witness, method in CASES:
            row = child(inputs, witness, method, 991, control=True)
            controls.append(row)
            print("control", witness, method, row["status"], flush=True)
        for witness in DEPTHS:
            for depth in range(DEPTHS[witness]):
                row = child(inputs, witness, "ilg", 992, depth=depth)
                lower_checks.append(row)
                print("lower", witness, depth, row["status"], flush=True)
        for witness, method in CASES:
            row = child(inputs, witness, method, 990)
            warmups.append(row)
            print("warmup", witness, method, row["status"], flush=True)
        for repetition in range(3):
            for witness, method in CASES[repetition:] + CASES[:repetition]:
                row = child(inputs, witness, method, 100 + repetition)
                measurements.append(row)
                print(
                    "measured",
                    witness,
                    method,
                    repetition + 1,
                    row["status"],
                    round(row.get("wall_seconds", 0), 4),
                    flush=True,
                )
    summary = []
    for witness, method in CASES:
        selected = [
            row for row in measurements if row["witness"] == witness and row["method"] == method
        ]
        ok = [row for row in selected if row["status"] == "separated"]
        summary.append(
            {
                "witness": witness,
                "method": method,
                "completed": len(ok),
                "median_wall_seconds": statistics.median(row["wall_seconds"] for row in ok)
                if ok
                else None,
                "median_cpu_seconds": statistics.median(row["cpu_seconds"] for row in ok)
                if ok
                else None,
                "median_peak_rss_bytes": statistics.median(
                    row["process_peak_rss_bytes"] for row in ok
                )
                if ok
                else None,
                "max_peak_rss_bytes": max(
                    (row["process_peak_rss_bytes"] for row in ok), default=None
                ),
            }
        )
    paths = [
        Path(__file__),
        Path(__file__).with_name("benchmark_sts_cost.py"),
        Path(__file__).with_name("run_feng22_witnesses.py"),
        ROOT / "experiments/brec/common.py",
        ROOT / "experiments/_provenance.py",
    ]
    paths += [
        ROOT / "src/ilg_tower" / name
        for name in ("exact.py", "coherent.py", "graphs.py", "growth.py")
    ]
    result = {
        "schema": "ilg-tower.adverse-local-cost.v1",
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
            "serial_execution": True,
            "timeout_seconds": 60,
            "gpu_used": False,
            "timed": (
                "root indexing, atomic initialization, exact refinement and "
                "decisions, ILG construction"
            ),
            "excluded": (
                "imports, common graph generation/loading/relabeling, correctness "
                "assertions, serialization"
            ),
            "rss": (
                "whole-process peak getrusage including "
                "interpreter/imports/input; pretimer peak recorded but never "
                "subtracted"
            ),
            "dataset_loading": (
                "parent verifies full pinned dataset once; workers load only "
                "extracted graph edge lists"
            ),
            "fixed_parameters": (
                "root3FWL, Feng22, ILG endpoint r1 for complemented STS and r3 for BREC333"
            ),
            "parameter_search": (
                "not timed; independent complete lower-depth checks included separately"
            ),
            "limits": (
                "same ResourceLimits(max_color_lookups_per_round=None) for all "
                "core calls; other guards retained; Feng has its own exact uint64 "
                "palette guard"
            ),
            "implementations": (
                "FWL generic sorted signatures; Feng vectorized nested multisets; "
                "ILG exact adaptive counting"
            ),
        },
        "dataset_sha256": dataset_hash,
        "inputs": payload,
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in paths},
        "controls": controls,
        "lower_depth_checks": lower_checks,
        "warmup": warmups,
        "measurements": measurements,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    assert all(row["status"] == "stable_equal" for row in controls + lower_checks), (
        "Invalid control or incomplete lower check retained"
    )
    assert all(row["status"] == "separated" for row in warmups), "Incomplete warmup retained"
    assert all(row["completed"] == 3 for row in summary), "Incomplete measurement retained"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", default="unrecorded")
    parser.add_argument("--ram-bytes", type=int)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--witness", choices=list(DEPTHS))
    parser.add_argument("--method", choices=["fwl3", "feng22", "ilg"])
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--depth", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "publication/evidence/adverse_local_cost_v1.json"
    )
    main(parser.parse_args())
