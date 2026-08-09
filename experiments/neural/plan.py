"""Preflight a runnable neural ILG tower config against BREC graph sizes.

The planner tests one cumulative level at a time.  It selects the longest
feasible prefix and checks the next level's exact size and pair-state budgets
before allocating that line graph.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from experiments._provenance import atomic_write_json, runtime_metadata, source_manifest
from experiments.brec.common import (
    BREC_ARTIFACT_SHA256,
    BREC_MAIN_PAIR_COUNT,
    category_for_index,
    load_brec_artifact,
    select_main_indices,
    subcategory_for_index,
    to_indexed_graph,
)
from experiments.neural.config import load_neural_config

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "ilg-tower-neural-plan-v2"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/neural/config.py",
    "experiments/neural/plan.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/growth.py",
)


def _resource_rows(graphs: list[Any], paper_k: int) -> list[dict[str, Any]]:
    from ilg_tower.growth import estimate_fwl_resources

    return [estimate_fwl_resources(graph.order, paper_k=paper_k).to_dict() for graph in graphs]


def _budget_reason(graphs: list[Any], resources: list[dict[str, Any]], tower: Any) -> str | None:
    if max(graph.order for graph in graphs) > tower.max_vertices:
        return "vertex budget"
    if max(graph.edge_count for graph in graphs) > tower.max_line_edges:
        return "line-edge budget"
    if max(row["tuple_states"] for row in resources) > tower.max_tuple_states:
        return "tuple-state budget"
    if (
        sum(row["replacement_messages_per_round"] for row in resources)
        > tower.max_replacement_messages
    ):
        return "replacement-message budget"
    return None


def _growth_row(graph: Any, depth: int, resources: dict[str, Any]) -> dict[str, Any]:
    degrees = tuple(map(int, graph.degrees))
    next_edges = sum(degree * (degree - 1) // 2 for degree in degrees)
    return {
        "depth": depth,
        "vertices": graph.order,
        "edges": graph.edge_count,
        "max_degree": max(degrees, default=0),
        "next_vertices": graph.edge_count,
        "next_edges": next_edges,
        "fwl_resources": resources,
    }


def _plan_pair(index: int, left: Any, right: Any, *, config: Any) -> dict[str, Any]:
    from ilg_tower.graphs import LineGraphLimits, line_graph_once
    from ilg_tower.growth import estimate_fwl_resources

    tower = config.tower
    maximum = max(tower.depths)
    current = [to_indexed_graph(left), to_indexed_graph(right)]
    growth: list[list[dict[str, Any]]] = [[], []]
    accepted: list[int] = []
    rejected: dict[str, str] = {}
    preflight: dict[str, Any] = {}
    limits = LineGraphLimits(
        max_vertices=tower.max_vertices,
        max_edges=tower.max_line_edges,
    )

    for depth in range(maximum + 1):
        resources = _resource_rows(current, tower.paper_k)
        for side, (graph, estimate) in enumerate(zip(current, resources, strict=True)):
            growth[side].append(_growth_row(graph, depth, estimate))
        reason = _budget_reason(current, resources, tower)
        if reason is not None:
            for blocked in range(depth, maximum + 1):
                rejected[str(blocked)] = reason if blocked == depth else "blocked by prefix"
            break
        accepted.append(depth)
        if depth == maximum:
            break

        next_vertices = [graph.edge_count for graph in current]
        next_edges = [
            sum(int(degree) * (int(degree) - 1) // 2 for degree in graph.degrees)
            for graph in current
        ]
        next_resources = [
            estimate_fwl_resources(vertices, paper_k=tower.paper_k).to_dict()
            for vertices in next_vertices
        ]
        preflight[str(depth + 1)] = {
            "vertices": next_vertices,
            "edges": next_edges,
            "fwl_resources": next_resources,
        }
        if max(next_vertices) > tower.max_vertices:
            next_reason = "vertex budget"
        elif max(next_edges) > tower.max_line_edges:
            next_reason = "line-edge budget"
        elif max(row["tuple_states"] for row in next_resources) > tower.max_tuple_states:
            next_reason = "tuple-state budget"
        elif (
            sum(row["replacement_messages_per_round"] for row in next_resources)
            > tower.max_replacement_messages
        ):
            next_reason = "replacement-message budget"
        else:
            next_reason = None
        if next_reason is not None:
            for blocked in range(depth + 1, maximum + 1):
                rejected[str(blocked)] = (
                    next_reason if blocked == depth + 1 else "blocked by prefix"
                )
            break
        current = [line_graph_once(graph, limits=limits) for graph in current]

    requested = list(tower.depths)
    # Schema validation makes cumulative depths exactly 0..maximum.  Keeping
    # the intersection explicit makes the record robust to future schemas.
    accepted = [depth for depth in accepted if depth in tower.depths]
    complete_prefix = accepted == requested[: len(accepted)]
    feasible = (
        bool(accepted) and complete_prefix and (tower.adaptive_depth or accepted == requested)
    )
    return {
        "index": index,
        "category": category_for_index(index),
        "subcategory": subcategory_for_index(index),
        "accepted_depths": accepted,
        "selected_max_depth": max(accepted) if feasible else None,
        "feasible": feasible,
        "rejected_depths": rejected,
        "preflight": preflight,
        "growth": {"left": growth[0], "right": growth[1]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/brec_neural_optimized.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/brec_neural_plan.json"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=BREC_MAIN_PAIR_COUNT)
    parser.add_argument("--category", action="append", dest="categories")
    args = parser.parse_args(argv)

    config = load_neural_config(args.config)
    if config.status != "exploratory" or config.model is None:
        raise ValueError("the neural planner accepts runnable exploratory configs only")
    if not config.tower.cumulative:
        raise ValueError("the adaptive planner requires a cumulative tower")
    if config.dataset.name != "BREC":
        raise ValueError("the BREC planner requires dataset.name='BREC'")
    if config.dataset.sha256 != BREC_ARTIFACT_SHA256:
        raise ValueError("neural config does not pin the official BREC artifact")
    if config.dataset.main_pairs != BREC_MAIN_PAIR_COUNT:
        raise ValueError("neural config must declare all 400 BREC main pairs")
    indices = select_main_indices(start=args.start, end=args.end, categories=args.categories)
    if not indices:
        raise ValueError("BREC neural-plan selection is empty")
    dataset = load_brec_artifact(config.dataset.artifact)
    started = time.perf_counter()
    plans = [
        _plan_pair(index, dataset[index, 0], dataset[index, 1], config=config) for index in indices
    ]
    payload = {
        "schema": SCHEMA,
        "experiment": {"id": config.experiment_id, "status": config.status},
        "config": config.to_dict(),
        "config_sha256": config.sha256,
        "selection": {
            "start": args.start,
            "end": args.end,
            "categories": args.categories,
            "indices": indices,
            "expected_pairs": len(indices),
        },
        "source": source_manifest(SOURCE_PATHS, root=REPO_ROOT),
        "runtime": runtime_metadata(),
        "elapsed_seconds": time.perf_counter() - started,
        "summary": {
            "selected_pairs": len(plans),
            "feasible_pairs": sum(plan["feasible"] for plan in plans),
            "infeasible_pairs": sum(not plan["feasible"] for plan in plans),
            "selected_max_depth_counts": {
                str(depth): sum(plan["selected_max_depth"] == depth for plan in plans)
                for depth in config.tower.depths
            },
        },
        "plans": plans,
    }
    atomic_write_json(args.output, payload)
    print(
        f"planned {len(plans)} pairs; {payload['summary']['feasible_pairs']} fit; "
        f"wrote {args.output}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
