"""Audit exact BREC line-tower orders without materializing line graphs.

For a simple graph, the orders through depth three follow from the root edge
list and root degrees.  This audit therefore covers all 800 main graphs even
when ``L^3(G)`` has more than a million vertices.  The separate
``_audit_graph`` helper remains available for bounded materialization checks.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    runtime_metadata,
    source_manifest,
)
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_DEFAULT_PATH,
    category_for_index,
    load_brec_artifact,
    select_main_indices,
    subcategory_for_index,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-brec-growth-v2"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/audit_growth.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/growth.py",
)


def _audit_graph(
    graph: Any,
    *,
    max_depth: int,
    paper_ks: tuple[int, ...],
    max_vertices: int,
    max_edges: int,
) -> dict[str, Any]:
    """Materialize a bounded prefix; kept separate from the all-BREC audit."""

    from ilg_tower.graphs import GraphResourceError, LineGraphLimits, line_graph_once
    from ilg_tower.growth import estimate_fwl_resources

    limits = LineGraphLimits(max_vertices=max_vertices, max_edges=max_edges)
    levels: list[dict[str, Any]] = []
    current = graph
    truncated: dict[str, Any] | None = None
    for depth in range(max_depth + 1):
        degrees = tuple(map(int, current.degrees))
        degree_sum = sum(degrees)
        next_edges = sum(value * (value - 1) // 2 for value in degrees)
        levels.append(
            {
                "depth": depth,
                "vertices": current.order,
                "edges": current.edge_count,
                "degree_sum": degree_sum,
                "degree_square_sum": sum(value * value for value in degrees),
                "mean_degree": degree_sum / current.order if current.order else 0.0,
                "max_degree": max(degrees, default=0),
                "next_vertices": current.edge_count,
                "next_edges": next_edges,
                "fwl_resources": {
                    str(k): estimate_fwl_resources(current.order, paper_k=k).to_dict()
                    for k in paper_ks
                },
            }
        )
        if depth == max_depth:
            break
        try:
            current = line_graph_once(current, limits=limits)
        except GraphResourceError as exc:
            truncated = {
                "requested_depth": depth + 1,
                "predicted_vertices": current.edge_count,
                "predicted_edges": next_edges,
                "reason": str(exc),
            }
            break
    return {"levels": levels, "truncated": truncated}


def analytic_orders_through_three(graph: Any) -> tuple[int, int, int, int]:
    """Return ``|V(L^r(G))|`` for ``r=0,1,2,3`` from simple-root data."""

    if hasattr(graph, "is_multigraph") and graph.is_multigraph():
        raise ValueError("analytic line-order identities require a simple loopless graph")
    nodes = tuple(graph.nodes())
    edges = tuple(tuple(edge) for edge in graph.edges())
    if any(left == right for left, right in edges):
        raise ValueError("analytic line-order identities require a simple loopless graph")
    degrees = {node: int(graph.degree(node)) for node in nodes}
    if sum(degrees.values()) != 2 * len(edges):
        raise ValueError("analytic line-order identities require a simple loopless graph")
    n0 = len(nodes)
    n1 = len(edges)
    n2 = sum(degree * (degree - 1) // 2 for degree in degrees.values())
    n3 = sum(
        (degrees[left] + degrees[right] - 2) * (degrees[left] + degrees[right] - 3) // 2
        for left, right in edges
    )
    return n0, n1, n2, n3


def _analytic_graph(graph: Any, *, max_depth: int, paper_ks: tuple[int, ...]) -> dict[str, Any]:
    orders = analytic_orders_through_three(graph)[: max_depth + 1]
    levels = []
    for depth, vertices in enumerate(orders):
        next_order = orders[depth + 1] if depth + 1 < len(orders) else None
        levels.append(
            {
                "depth": depth,
                "vertices": vertices,
                "edges": next_order,
                "fwl_resources": {
                    str(k): _exact_fwl_resources(vertices, paper_k=k) for k in paper_ks
                },
            }
        )
    return {"orders": list(orders), "levels": levels, "truncated": None}


def _exact_fwl_resources(vertices: int, *, paper_k: int) -> dict[str, Any]:
    """Return arbitrary-precision structural counts, even beyond backend limits."""

    arity = paper_k - 1
    tuple_states = vertices**arity
    replacement_messages = tuple_states * vertices
    return {
        "paper_k": paper_k,
        "arity": arity,
        "vertices": vertices,
        "tuple_states": tuple_states,
        "replacement_messages_per_round": replacement_messages,
        "color_lookups_per_round": replacement_messages * arity,
        # Match ``estimate_fwl_resources`` while keeping arbitrary-precision
        # integer counts after NumPy's materialized-index limit is crossed.
        "estimated_core_bytes": (
            tuple_states * 5 * 8 + vertices * vertices + (vertices + arity) * 8
        ),
        "reference_signature_bytes_upper_bound": (tuple_states * 8 * (1 + vertices * arity)),
        "numpy_index_compatible": tuple_states <= sys.maxsize,
    }


def _nearest_rank(values: list[int], quantile: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def _proxy_counts(records: list[dict[str, Any]], depth: int) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    by_category: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        for side in (record["left"], record["right"]):
            n0 = int(side["orders"][0])
            nr = int(side["orders"][depth])
            state = nr**2 < n0**3
            work = nr**3 < n0**4
            counts["graphs"] += 1
            counts["cheaper_pair_state"] += state
            counts["cheaper_dense_work"] += work
            category = record["category"]
            by_category[category]["graphs"] += 1
            by_category[category]["cheaper_pair_state"] += state
            by_category[category]["cheaper_dense_work"] += work

    def row(counter: Counter[str]) -> dict[str, int | float]:
        total = counter["graphs"]
        state = counter["cheaper_pair_state"]
        work = counter["cheaper_dense_work"]
        return {
            "graphs": total,
            "cheaper_pair_state": state,
            "cheaper_pair_state_fraction": state / total if total else 0.0,
            "cheaper_dense_work": work,
            "cheaper_dense_work_fraction": work / total if total else 0.0,
        }

    return {
        "depth": depth,
        "comparison": {
            "pair_state": "n_r^2 < n_0^3",
            "dense_work": "n_r^3 < n_0^4",
        },
        "scope": "exact structural counts, not measured runtime",
        "overall": row(counts),
        "by_category": {
            category: row(counter) for category, counter in sorted(by_category.items())
        },
    }


def _summary(records: list[dict[str, Any]], max_depth: int) -> dict[str, Any]:
    category_counts = Counter(record["category"] for record in records)
    depth_rows: list[dict[str, Any]] = []
    for depth in range(max_depth + 1):
        values = [
            int(side["orders"][depth])
            for record in records
            for side in (record["left"], record["right"])
        ]
        depth_rows.append(
            {
                "depth": depth,
                "graphs_reached": len(values),
                "min_vertices": min(values),
                "median_vertices": statistics.median(values),
                "p90_vertices": _nearest_rank(values, 0.90),
                "p95_vertices": _nearest_rank(values, 0.95),
                "max_vertices": max(values),
            }
        )
    crossover = [_proxy_counts(records, depth) for depth in (1, 2) if depth <= max_depth]
    return {
        "pairs": len(records),
        "graphs": 2 * len(records),
        "category_counts": dict(sorted(category_counts.items())),
        "truncated_graphs": 0,
        "quantile_conventions": {
            "median": "average of the two middle values for an even sample",
            "p90_p95": "nearest-rank: sorted[ceil(q*n)-1]",
        },
        "by_depth": depth_rows,
        "root_paper4_vs_ilgr_paper3_structural_proxies": crossover,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/brec_growth.json"))
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--paper-k", type=int, nargs="+", default=(3, 4))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=400)
    parser.add_argument("--category", action="append", dest="categories")
    return parser


def _configured_parser(
    argv: list[str] | None,
) -> tuple[argparse.ArgumentParser, list[str], dict[str, Any] | None]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    known, _ = preliminary.parse_known_args(arguments)
    parser = build_parser()
    if known.config is None:
        return parser, arguments, None
    with known.config.open("rb") as handle:
        config = tomllib.load(handle)
    expected = {
        "schema_version",
        "experiment_id",
        "mode",
        "brec_path",
        "brec_sha256",
        "start",
        "end",
        "max_depth",
        "paper_k",
        "output",
    }
    if set(config) != expected:
        raise ValueError(
            f"growth config keys must be exactly {sorted(expected)}, got {sorted(config)}"
        )
    if config["schema_version"] != 1:
        raise ValueError("unsupported growth config schema")
    if config["mode"] != "analytic_orders_through_3":
        raise ValueError("growth config mode must be 'analytic_orders_through_3'")
    if config["brec_sha256"] != BREC_ARTIFACT_SHA256:
        raise ValueError("growth config does not pin the official BREC artifact")
    for key, minimum in {"start": 0, "end": 0, "max_depth": 0}.items():
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if (
        not isinstance(config["paper_k"], list)
        or not config["paper_k"]
        or any(type(value) is not int or value < 3 for value in config["paper_k"])
    ):
        raise ValueError("paper_k must be a nonempty array of integers >= 3")
    if not isinstance(config["brec_path"], str) or not isinstance(config["output"], str):
        raise ValueError("brec_path and output must be strings")
    parser.set_defaults(
        brec_path=Path(config["brec_path"]),
        output=Path(config["output"]),
        max_depth=config["max_depth"],
        paper_k=config["paper_k"],
        start=config["start"],
        end=config["end"],
    )
    return parser, arguments, config


def main(argv: list[str] | None = None) -> int:
    parser, arguments, config = _configured_parser(argv)
    args = parser.parse_args(arguments)
    if not 0 <= args.max_depth <= 3:
        raise ValueError("analytic audit supports --max-depth only in [0, 3]")
    paper_ks = tuple(sorted(set(args.paper_k)))
    if any(value < 3 for value in paper_ks):
        raise ValueError("paper k must be at least 3")
    indices = select_main_indices(start=args.start, end=args.end, categories=args.categories)
    if not indices:
        raise ValueError("BREC growth selection is empty")
    dataset = load_brec_artifact(args.brec_path)
    settings = {
        "mode": "analytic_orders_through_3",
        "max_depth": args.max_depth,
        "paper_ks": paper_ks,
        "indices": indices,
    }
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    for index in indices:
        left, right = dataset[index]
        records.append(
            {
                "index": index,
                "category": category_for_index(index),
                "subcategory": subcategory_for_index(index),
                "left": _analytic_graph(left, max_depth=args.max_depth, paper_ks=paper_ks),
                "right": _analytic_graph(right, max_depth=args.max_depth, paper_ks=paper_ks),
            }
        )
    payload = {
        "schema": SCHEMA,
        "experiment": {
            "id": config["experiment_id"] if config else "cli-brec-growth-audit",
            "claim_scope": "structural_audit",
        },
        "config": config,
        "config_sha256": canonical_sha256(config) if config else None,
        "dataset": {
            "path": str(args.brec_path),
            "sha256": BREC_ARTIFACT_SHA256,
            "main_pairs": 400,
        },
        "selection": {
            "start": args.start,
            "end": args.end,
            "categories": args.categories,
            "indices": indices,
            "expected_pairs": len(indices),
        },
        "settings": settings,
        "settings_sha256": canonical_sha256(settings),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": runtime_metadata(),
        "elapsed_seconds": time.perf_counter() - started,
        "summary": _summary(records, args.max_depth),
        "results": records,
    }
    atomic_write_json(args.output, payload)
    print(f"audited {2 * len(records)} BREC graphs through r={args.max_depth}; wrote {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
