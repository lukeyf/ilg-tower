"""Small JSON CLI for the exact reference implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .coherent import PairKernelConfig
from .exact import (
    ResourceLimits,
    compare_ilg_endpoint,
    compare_ilg_tower,
    compare_ilg_wl,
    compare_paper_wl,
)
from .graphs import index_graph
from .growth import forecast_growth


def _read_graph(path: str) -> tuple[list[tuple[Any, Any]], list[Any] | None]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "edges" not in payload:
        raise ValueError("graph JSON must be an object with an 'edges' field")
    edges_raw = payload["edges"]
    if not isinstance(edges_raw, list):
        raise ValueError("edges must be a list")
    edges: list[tuple[Any, Any]] = []
    for edge in edges_raw:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError("each edge must be a two-element JSON list")
        edges.append((edge[0], edge[1]))
    nodes = payload.get("nodes")
    if nodes is not None and not isinstance(nodes, list):
        raise ValueError("nodes must be a list when supplied")
    return edges, nodes


def _limits(arguments: argparse.Namespace) -> ResourceLimits:
    return ResourceLimits(
        max_vertices=arguments.max_vertices,
        max_edges=arguments.max_edges,
        max_states=arguments.max_states,
        max_color_lookups_per_round=arguments.max_color_lookups_per_round,
        max_atomic_checks=arguments.max_atomic_checks,
        max_signature_bytes=arguments.max_signature_bytes,
        max_recorded_histogram_entries=arguments.max_recorded_histogram_entries,
        memory_budget_mb=arguments.memory_budget_mb,
    )


def _add_limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-vertices", type=int, default=250_000)
    parser.add_argument("--max-edges", type=int, default=8_000_000)
    parser.add_argument("--max-states", type=int, default=5_000_000)
    parser.add_argument("--max-color-lookups-per-round", type=int, default=500_000_000)
    parser.add_argument("--max-atomic-checks", type=int, default=10_000_000)
    parser.add_argument("--max-signature-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--max-recorded-histogram-entries", type=int, default=4_096)
    parser.add_argument("--memory-budget-mb", type=int, default=2048)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ilg-tower")
    subparsers = parser.add_subparsers(dest="command", required=True)

    growth = subparsers.add_parser("growth", help="forecast exact line-level sizes")
    growth.add_argument("graph")
    growth.add_argument("--depth", type=int, default=2)
    growth.add_argument("--paper-k", type=int, default=3)
    _add_limits(growth)

    compare = subparsers.add_parser("compare", help="compare two graph JSON files")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--paper-k", type=int, default=3)
    compare.add_argument("--depth", type=int, default=0)
    compare.add_argument("--rounds", type=int)
    compare.add_argument(
        "--signature",
        choices=("endpoint", "root", "exact-depth", "cumulative"),
        default="endpoint",
        help=(
            "endpoint computes the stable paper-3 root-loss ledger plus one "
            "top-level WL signature; cumulative retains the per-depth history"
        ),
    )
    compare.add_argument("--no-early-stop", action="store_true")
    compare.add_argument(
        "--pair-kernel",
        choices=("adaptive", "count", "multiset"),
        default="adaptive",
        help="Exact paper-3 round route; adaptive switches by incoming color count.",
    )
    compare.add_argument("--count-color-limit", type=int, default=8)
    compare.add_argument("--pair-row-chunk-size", type=int, default=32)
    compare.add_argument(
        "--count-accumulator",
        choices=("auto", "float64", "uint64"),
        default="auto",
    )
    _add_limits(compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "growth":
        edges, nodes = _read_graph(arguments.graph)
        graph = index_graph(edges, nodes=nodes)
        result = forecast_growth(
            graph,
            arguments.depth,
            limits=_limits(arguments).line_graph_limits,
        ).to_dict(paper_k=arguments.paper_k)
    else:
        left, left_nodes = _read_graph(arguments.left)
        right, right_nodes = _read_graph(arguments.right)
        common = {
            "left_nodes": left_nodes,
            "right_nodes": right_nodes,
            "paper_k": arguments.paper_k,
            "rounds": arguments.rounds,
            "limits": _limits(arguments),
            "pair_kernel": PairKernelConfig(
                backend=arguments.pair_kernel,
                count_color_limit=arguments.count_color_limit,
                row_chunk_size=arguments.pair_row_chunk_size,
                accumulator=arguments.count_accumulator,
            ),
        }
        if arguments.signature == "endpoint":
            if arguments.rounds is not None:
                raise ValueError("finite --rounds are incompatible with endpoint reduction")
            if arguments.no_early_stop:
                raise ValueError("--no-early-stop applies only to cumulative history execution")
            result = compare_ilg_endpoint(
                left,
                right,
                left_nodes=left_nodes,
                right_nodes=right_nodes,
                paper_k=arguments.paper_k,
                max_depth=arguments.depth,
                limits=common["limits"],
                pair_kernel=common["pair_kernel"],
            ).to_dict()
        elif arguments.signature == "root":
            result = compare_paper_wl(left, right, **common).to_dict()
        elif arguments.signature == "exact-depth":
            result = compare_ilg_wl(
                left,
                right,
                line_depth=arguments.depth,
                **common,
            ).to_dict()
        else:
            result = compare_ilg_tower(
                left,
                right,
                max_depth=arguments.depth,
                early_stop=not arguments.no_early_stop,
                **common,
            ).to_dict()
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
