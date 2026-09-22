#!/usr/bin/env python3
"""Measure exact line-graph growth on a fixed grid of synthetic simple graphs.

The counts describe stored colors and replacement tuples in direct WL
refinement, not elapsed time, peak memory, or graph-separation ability.
Run from the repository root with
``python -m experiments.complexity_tradeoff.synthetic_growth``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import networkx as nx


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "publication/evidence/synthetic_growth_v1.json"
SEEDS = tuple(range(20))


def settings() -> list[dict]:
    """Predeclared design; no setting depends on a measured outcome."""
    grid = []
    for n in (32, 64, 128, 256, 512):
        for family in ("random_regular", "uniform_gnm"):
            grid.append(dict(sweep="size", family=family, n=n, d=4, delta=None))
    for n in (64, 128, 256):
        for denominator in (32, 16, 8, 4, 2):
            d = n // denominator
            for family in ("random_regular", "uniform_gnm"):
                grid.append(dict(sweep="density", family=family, n=n, d=d, delta=None))
    for n in (64, 128, 256):
        for d in (4, 8):
            for delta in range(d - 1):
                grid.append(dict(sweep="variance", family="two_degree", n=n, d=d, delta=delta))
    return grid


def generate(setting: dict, seed: int) -> nx.Graph:
    n, d, family = setting["n"], setting["d"], setting["family"]
    if family == "random_regular":
        graph = nx.random_regular_graph(d, n, seed=seed)
    elif family == "uniform_gnm":
        graph = nx.gnm_random_graph(n, n * d // 2, seed=seed)
    else:
        delta = setting["delta"]
        degrees = [d - delta] * (n // 2) + [d + delta] * (n // 2)
        graph = nx.havel_hakimi_graph(degrees)
        edges = graph.number_of_edges()
        # The same successful-swap budget is used for every realization.
        nx.double_edge_swap(graph, nswap=10 * edges, max_tries=100 * edges, seed=seed)
    return graph


def counts(graph: nx.Graph) -> tuple[dict, dict]:
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    degree = dict(graph.degree())
    values = list(degree.values())
    n2 = sum(math.comb(value, 2) for value in values)
    n3 = sum(math.comb(degree[u] + degree[v] - 2, 2) for u, v in graph.edges())
    orders = [n, m, n2, n3]
    mean = 2 * m / n
    stats = {
        "connected": nx.is_connected(graph),
        "component_count": nx.number_connected_components(graph),
        "edges": m,
        "degree_min": min(values),
        "degree_max": max(values),
        "degree_mean": mean,
        "degree_variance": sum((value - mean) ** 2 for value in values) / n,
        "edge_degree_product": sum(degree[u] * degree[v] for u, v in graph.edges()),
        "orders": orders,
        "line": {
            "stored_colors": [order**2 for order in orders],
            "replacement_tuples": [order**3 for order in orders],
        },
    }
    return stats, degree


def validate_counts(graph: nx.Graph, stats: dict, degree: dict) -> None:
    """Check formulas by an explicit first line graph on seed-zero cases."""
    n, m, n2, n3 = stats["orders"]
    if n2 < 50_000:
        first = nx.line_graph(graph)
        assert first.number_of_nodes() == m
        assert first.number_of_edges() == n2
        assert sum(math.comb(value, 2) for _, value in first.degree()) == n3
    if len(set(degree.values())) == 1:
        d = next(iter(degree.values()))
        assert m == n * d // 2
        assert n2 == n * d * (d - 1) // 2
        assert n3 == m * math.comb(2 * d - 2, 2)


def record(setting: dict, seed: int) -> tuple[dict, int]:
    graph = generate(setting, seed)
    assert len(graph) == setting["n"] and not graph.is_multigraph()
    assert graph.number_of_edges() == setting["n"] * setting["d"] // 2
    assert nx.number_of_selfloops(graph) == 0
    if setting["family"] == "random_regular":
        assert all(value == setting["d"] for _, value in graph.degree())
    elif setting["family"] == "two_degree":
        low = setting["d"] - setting["delta"]
        high = setting["d"] + setting["delta"]
        assert sorted(value for _, value in graph.degree()) == sorted(
            [low] * (setting["n"] // 2) + [high] * (setting["n"] // 2)
        )
    stats, degree = counts(graph)
    complement = nx.complement(graph)
    complement_stats, complement_degree = counts(complement)
    if seed == 0:
        validate_counts(graph, stats, degree)
        validate_counts(complement, complement_stats, complement_degree)
    n = setting["n"]
    row = {
        "sweep": setting["sweep"],
        "family": setting["family"],
        "seed": seed,
        "n": n,
        "target_mean_degree": setting["d"],
        "delta": setting["delta"],
        "graph6": nx.to_graph6_bytes(graph, header=False).decode("ascii").strip(),
        **stats,
        "root_wl": {
            str(k): {"stored_colors": n ** (k - 1), "replacement_tuples": n**k}
            for k in range(3, 7)
        },
        "complement": complement_stats,
    }
    return row, int(seed == 0) * (int(stats["orders"][2] < 50_000) + int(complement_stats["orders"][2] < 50_000))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="Use the first N fixed seeds (0..19).")
    args = parser.parse_args()
    if not 1 <= args.seeds <= len(SEEDS):
        parser.error("--seeds must be between 1 and 20")
    grid = settings()
    rows = []
    explicit_checks = 0
    for index, setting in enumerate(grid, start=1):
        for seed in SEEDS[: args.seeds]:
            row, checks = record(setting, seed)
            rows.append(row)
            explicit_checks += checks
        print(f"{index}/{len(grid)} settings; {len(rows)} graphs", flush=True)
    payload = {
        "schema_version": 1,
        "protocol": {
            "settings": grid,
            "seeds": list(SEEDS[: args.seeds]),
            "variance_sequence": "n/2 vertices of degree d-delta; n/2 of degree d+delta",
            "two_degree_construction": "Havel-Hakimi followed by 10*m successful degree-preserving swaps, at most 100*m attempts; disconnected graphs retained; this is not a uniform sample of degree-sequence realizations",
            "sampling": "uniform_gnm uses NetworkX gnm_random_graph with exactly n*d/2 edges; random_regular uses random_regular_graph",
            "counts": "N0=n, N1=m, N2=sum_v binom(deg(v),2), N3=sum_uv binom(deg(u)+deg(v)-2,2)",
            "root_wl_convention": "Paper k-WL uses (k-1)-FWL; direct states n^(k-1), replacement tuples n^k",
            "line_convention": "Direct 3-WL on L^r(G): pair states N_r^2, replacement triples N_r^3",
            "scope": "Exact combinatorial counts; not measured execution time, memory, or separation",
        },
        "software": {"python": platform.python_version(), "networkx": nx.__version__},
        "validation": {"seed_zero_explicit_line_graph_checks": explicit_checks},
        "records": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(rows)} records and {explicit_checks} explicit line checks to {args.output}")


if __name__ == "__main__":
    main()
