"""Measure structural depth versus WL-dimension resource growth.

The benchmark includes bounded-degree, hub-heavy, and dense graph families.
It reports construction time separately from exact materialized FWL state and
replacement-message counts; it does not confuse those deterministic proxies
with end-to-end neural wall time.
"""

from __future__ import annotations

import argparse
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    runtime_metadata,
    source_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-synthetic-growth-v1"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/scaling/run_growth.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/growth.py",
)


def _path_edges(order: int) -> tuple[tuple[int, int], ...]:
    return tuple((vertex, vertex + 1) for vertex in range(order - 1))


def _cycle_edges(order: int) -> tuple[tuple[int, int], ...]:
    if order < 3:
        raise ValueError("cycles need at least three vertices")
    return tuple((vertex, (vertex + 1) % order) for vertex in range(order))


def _star_edges(order: int) -> tuple[tuple[int, int], ...]:
    return tuple((0, leaf) for leaf in range(1, order))


def _complete_edges(order: int) -> tuple[tuple[int, int], ...]:
    return tuple((left, right) for left in range(order) for right in range(left + 1, order))


def _cubic_prism_edges(order: int) -> tuple[tuple[int, int], ...]:
    if order < 6 or order % 2:
        raise ValueError("cubic_prism orders must be even and at least six")
    half = order // 2
    edges: list[tuple[int, int]] = []
    for offset in (0, half):
        for vertex in range(half):
            edges.append((offset + vertex, offset + (vertex + 1) % half))
    edges.extend((vertex, half + vertex) for vertex in range(half))
    return tuple(edges)


FAMILIES: dict[str, Callable[[int], tuple[tuple[int, int], ...]]] = {
    "path": _path_edges,
    "cycle": _cycle_edges,
    "star": _star_edges,
    "complete": _complete_edges,
    "cubic_prism": _cubic_prism_edges,
}


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    required = {
        "schema_version",
        "experiment_id",
        "families",
        "orders",
        "max_depth",
        "paper_k",
        "max_vertices",
        "max_edges",
        "output",
    }
    if set(raw) != required:
        raise ValueError(
            f"scaling config keys must be exactly {sorted(required)}, got {sorted(raw)}"
        )
    if raw["schema_version"] != 1:
        raise ValueError("unsupported scaling config schema")
    if not isinstance(raw["families"], list) or not raw["families"]:
        raise ValueError("families must be a nonempty array")
    unknown = set(raw["families"]) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown graph families: {sorted(unknown)}")
    for key, minimum in (("max_depth", 0), ("max_vertices", 1), ("max_edges", 0)):
        if type(raw[key]) is not int or raw[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key, minimum in (("orders", 1), ("paper_k", 3)):
        value = raw[key]
        if (
            not isinstance(value, list)
            or not value
            or any(type(item) is not int or item < minimum for item in value)
        ):
            raise ValueError(f"{key} must be a nonempty integer array >= {minimum}")
    return raw


def _effective_root_exponents(
    vertices: int, tuple_states: int, messages: int
) -> dict[str, float | None]:
    """Map tower cost back to root-base exponents for plotting."""

    import math

    if vertices <= 1:
        return {"state_exponent": None, "message_exponent": None}
    denominator = math.log(vertices)
    return {
        "state_exponent": math.log(max(tuple_states, 1)) / denominator,
        "message_exponent": math.log(max(messages, 1)) / denominator,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/scaling.toml"))
    parser.add_argument("--output", type=Path, help="Override the config output path.")
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    output = args.output or Path(config["output"])

    from ilg_tower.graphs import (
        GraphResourceError,
        LineGraphLimits,
        index_graph,
        line_graph_once,
    )
    from ilg_tower.growth import estimate_fwl_resources

    limits = LineGraphLimits(
        max_vertices=config["max_vertices"],
        max_edges=config["max_edges"],
    )
    records: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for family_name in config["families"]:
        edge_factory = FAMILIES[family_name]
        for order in config["orders"]:
            try:
                graph = index_graph(edge_factory(order), nodes=range(order))
            except ValueError as exc:
                records.append({"family": family_name, "order": order, "skipped": str(exc)})
                continue
            started = time.perf_counter()
            truncation = None
            levels = []
            current = graph
            for depth in range(config["max_depth"] + 1):
                degrees = tuple(map(int, current.degrees))
                degree_sum = sum(degrees)
                degree_square_sum = sum(value * value for value in degrees)
                resources = {}
                for paper_k in config["paper_k"]:
                    estimate = estimate_fwl_resources(current.order, paper_k=paper_k)
                    estimate_dict = estimate.to_dict()
                    estimate_dict["effective_transformed_exponents"] = _effective_root_exponents(
                        graph.order,
                        estimate.tuple_states,
                        estimate.replacement_messages_per_round,
                    )
                    resources[str(paper_k)] = estimate_dict
                mean_degree = degree_sum / current.order if current.order else 0.0
                levels.append(
                    {
                        "depth": depth,
                        "vertices": current.order,
                        "edges": current.edge_count,
                        "degree_sum": degree_sum,
                        "degree_square_sum": degree_square_sum,
                        "mean_degree": mean_degree,
                        "degree_variance": (
                            degree_square_sum / current.order - mean_degree**2
                            if current.order
                            else 0.0
                        ),
                        "max_degree": max(degrees, default=0),
                        "next_vertices": current.edge_count,
                        "next_edges": sum(value * (value - 1) // 2 for value in degrees),
                        "next_vertex_multiplier": (
                            current.edge_count / current.order if current.order else 0.0
                        ),
                        "fwl_resources": resources,
                    }
                )
                if depth == config["max_depth"]:
                    break
                try:
                    current = line_graph_once(current, limits=limits)
                except GraphResourceError as exc:
                    truncation = {
                        "requested_depth": depth + 1,
                        "reason": str(exc),
                    }
                    break
            elapsed = time.perf_counter() - started
            records.append(
                {
                    "family": family_name,
                    "order": order,
                    "root_edges": graph.edge_count,
                    "construction_seconds": elapsed,
                    "levels": levels,
                    "truncated": truncation,
                }
            )
    payload = {
        "schema": SCHEMA,
        "config": config,
        "config_sha256": canonical_sha256(config),
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": runtime_metadata(),
        "elapsed_seconds": time.perf_counter() - started_all,
        "records": records,
    }
    atomic_write_json(output, payload)
    print(f"wrote {len(records)} scaling records to {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
