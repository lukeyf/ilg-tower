"""Run resumable exact ILG^r--paper-k-WL comparisons on BREC.

Pair records are atomic and bound to the expected pair identity, category,
configuration, settings, dataset, and source.  Finite-round non-separation is
``round_limit`` (unresolved), never evidence of equivalence.  A ``--pair-index``
worker writes only its pair record; an aggregate report is produced separately.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from experiments._provenance import (
    atomic_write_json,
    canonical_sha256,
    content_sha256,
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
    verify_brec_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAIR_SCHEMA = "ilg-tower-brec-exact-pair-v3"
REPORT_SCHEMA = "ilg-tower-brec-exact-report-v3"
SOURCE_PATHS = (
    "experiments/_provenance.py",
    "experiments/brec/common.py",
    "experiments/brec/run_exact.py",
    "src/ilg_tower/graphs.py",
    "src/ilg_tower/growth.py",
    "src/ilg_tower/coherent.py",
    "src/ilg_tower/exact.py",
)


def _graph_payload(graph: Any) -> tuple[tuple[Any, ...], tuple[tuple[Any, Any], ...]]:
    return tuple(graph.nodes()), tuple(tuple(edge) for edge in graph.edges())


def _evaluate_pair(task: dict[str, Any]) -> dict[str, Any]:
    from ilg_tower.coherent import PairKernelConfig
    from ilg_tower.exact import (
        ResourceLimitError,
        ResourceLimits,
        compare_ilg_tower,
        compare_ilg_wl,
    )
    from ilg_tower.graphs import GraphResourceError

    limits = ResourceLimits(**task["limits"])
    pair_kernel = PairKernelConfig(**task.get("pair_kernel", {}))
    started = time.perf_counter()
    base = {
        "index": task["index"],
        "category": task["category"],
        "subcategory": task["subcategory"],
    }
    try:
        if task["settings"]["signature"] == "cumulative":
            result = compare_ilg_tower(
                task["left_edges"],
                task["right_edges"],
                left_nodes=task["left_nodes"],
                right_nodes=task["right_nodes"],
                paper_k=task["settings"]["paper_k"],
                max_depth=task["settings"]["line_depth"],
                rounds=task["settings"]["rounds"],
                early_stop=task["settings"]["early_stop"],
                limits=limits,
                pair_kernel=pair_kernel,
            )
        else:
            result = compare_ilg_wl(
                task["left_edges"],
                task["right_edges"],
                left_nodes=task["left_nodes"],
                right_nodes=task["right_nodes"],
                paper_k=task["settings"]["paper_k"],
                line_depth=task["settings"]["line_depth"],
                rounds=task["settings"]["rounds"],
                limits=limits,
                pair_kernel=pair_kernel,
            )
        distinguished = bool(result.distinguished)
        finite_unresolved = task["settings"]["rounds"] is not None and not distinguished
        return {
            **base,
            "status": "round_limit" if finite_unresolved else "ok",
            "distinguished": None if finite_unresolved else distinguished,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
            "oracle": result.to_dict(),
        }
    except (ResourceLimitError, GraphResourceError) as exc:
        return {
            **base,
            "status": "resource_limit",
            "distinguished": None,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
            "error": str(exc),
        }
    except Exception as exc:  # pragma: no cover - defensive worker boundary
        return {
            **base,
            "status": "error",
            "distinguished": None,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": runtime_metadata(),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _pair_path(output_dir: Path, index: int) -> Path:
    return output_dir / "pairs" / f"pair_{index:06d}.json"


def _valid_result(
    result: Any,
    *,
    expected_index: int,
    expected_category: str,
    expected_subcategory: str,
    finite_rounds: bool,
) -> bool:
    if not isinstance(result, dict):
        return False
    if (
        result.get("index") != expected_index
        or result.get("category") != expected_category
        or result.get("subcategory") != expected_subcategory
        or not isinstance(result.get("runtime"), dict)
    ):
        return False
    status = result.get("status")
    verdict = result.get("distinguished")
    # Generic exceptions are diagnostic records, never reusable cache hits.
    if status == "error":
        return False
    if status == "ok":
        if type(verdict) is not bool or not isinstance(result.get("oracle"), dict):
            return False
        # A bounded run may certify distinction, but may not certify failure.
        return not finite_rounds or verdict is True
    if status == "round_limit":
        return finite_rounds and verdict is None and isinstance(result.get("oracle"), dict)
    if status == "resource_limit":
        return verdict is None and isinstance(result.get("error"), str)
    return False


def _load_valid_pair(
    path: Path,
    *,
    expected_index: int,
    expected_category: str,
    expected_subcategory: str,
    settings: dict[str, Any],
    settings_sha256: str,
    source_sha256: str,
    config_sha256: str | None,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        payload.get("schema") != PAIR_SCHEMA
        or payload.get("content_sha256") != content_sha256(payload)
        or payload.get("settings") != settings
        or payload.get("settings_sha256") != settings_sha256
        or payload.get("source_sha256") != source_sha256
        or payload.get("dataset_sha256") != BREC_ARTIFACT_SHA256
        or payload.get("config_sha256") != config_sha256
    ):
        return None
    result = payload.get("result")
    if not _valid_result(
        result,
        expected_index=expected_index,
        expected_category=expected_category,
        expected_subcategory=expected_subcategory,
        finite_rounds=settings["rounds"] is not None,
    ):
        return None
    return result


def _write_pair(
    output_dir: Path,
    result: dict[str, Any],
    *,
    settings: dict[str, Any],
    settings_sha256: str,
    source: dict[str, Any],
    experiment: dict[str, Any],
    config: dict[str, Any] | None,
    config_sha256: str | None,
    selection: dict[str, Any],
) -> None:
    atomic_write_json(
        _pair_path(output_dir, int(result["index"])),
        {
            "schema": PAIR_SCHEMA,
            "dataset_sha256": BREC_ARTIFACT_SHA256,
            "settings": settings,
            "settings_sha256": settings_sha256,
            "source": source,
            "source_sha256": source["sha256"],
            "experiment": experiment,
            "config": config,
            "config_sha256": config_sha256,
            "selection": selection,
            "result": result,
        },
    )


def _summarize(results: list[dict[str, Any]], *, expected_pairs: int) -> dict[str, Any]:
    statuses = Counter(result["status"] for result in results)
    category: dict[str, Counter[str]] = defaultdict(Counter)
    for result in results:
        verdict = (
            "unresolved"
            if result["distinguished"] is None
            else "distinguished"
            if result["distinguished"]
            else "not_distinguished"
        )
        category[result["category"]][verdict] += 1
    unresolved = sum(result["distinguished"] is None for result in results)
    missing = expected_pairs - len(results)
    records_complete = missing == 0
    resolved_complete = records_complete and unresolved == 0
    return {
        "expected_pairs": expected_pairs,
        "recorded_pairs": len(results),
        "missing_pairs": missing,
        "records_complete": records_complete,
        "resolved_complete": resolved_complete,
        "complete": resolved_complete,
        "status_counts": dict(sorted(statuses.items())),
        "distinguished": sum(result["distinguished"] is True for result in results),
        "not_distinguished": sum(result["distinguished"] is False for result in results),
        "unresolved": unresolved,
        "by_category": {
            name: dict(sorted(counts.items())) for name, counts in sorted(category.items())
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--brec-path", type=Path, default=BREC_DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/brec_exact"))
    parser.add_argument("--paper-k", type=int, default=3)
    parser.add_argument("--line-depth", type=int, default=2)
    parser.add_argument("--signature", choices=("cumulative", "exact-depth"), default="cumulative")
    parser.add_argument("--rounds", default="stable", help="'stable' or a nonnegative round count")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=400)
    parser.add_argument("--pair-index", type=int)
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-vertices", type=int, default=250_000)
    parser.add_argument("--max-edges", type=int, default=8_000_000)
    parser.add_argument("--max-states", type=int, default=5_000_000)
    parser.add_argument("--max-color-lookups", type=int, default=500_000_000)
    parser.add_argument("--max-signature-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--memory-budget-mb", type=int, default=2048)
    parser.add_argument(
        "--pair-kernel",
        choices=("adaptive", "count", "multiset"),
        default="adaptive",
    )
    parser.add_argument("--count-color-limit", type=int, default=8)
    parser.add_argument("--pair-row-chunk-size", type=int, default=32)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument(
        "--fail-on-unresolved",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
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
        "claim_scope",
        "fail_on_unresolved",
        "brec_path",
        "brec_sha256",
        "paper_k",
        "line_depth",
        "signature",
        "rounds",
        "early_stop",
        "start",
        "end",
        "workers",
        "max_vertices",
        "max_edges",
        "max_states",
        "max_color_lookups_per_round",
        "max_signature_bytes",
        "memory_budget_mb",
        "pair_kernel",
        "count_color_limit",
        "pair_row_chunk_size",
        "output_dir",
    }
    if set(config) != expected:
        raise ValueError(
            f"exact config keys must be exactly {sorted(expected)}, got {sorted(config)}"
        )
    if config["schema_version"] != 2:
        raise ValueError("unsupported exact config schema")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"]:
        raise ValueError("experiment_id must be a nonempty string")
    if config["claim_scope"] != "budgeted_partial":
        raise ValueError("the committed exact config must label claim_scope='budgeted_partial'")
    if type(config["fail_on_unresolved"]) is not bool:
        raise ValueError("fail_on_unresolved must be Boolean")
    if config["brec_sha256"] != BREC_ARTIFACT_SHA256:
        raise ValueError("exact config does not pin the official BREC artifact")
    for key, minimum in {
        "paper_k": 3,
        "line_depth": 0,
        "start": 0,
        "end": 0,
        "workers": 1,
        "max_vertices": 1,
        "max_edges": 1,
        "max_states": 1,
        "max_color_lookups_per_round": 1,
        "max_signature_bytes": 1,
        "memory_budget_mb": 1,
        "count_color_limit": 0,
        "pair_row_chunk_size": 1,
    }.items():
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if config["signature"] not in {"cumulative", "exact-depth"}:
        raise ValueError("signature must be 'cumulative' or 'exact-depth'")
    if type(config["early_stop"]) is not bool:
        raise ValueError("early_stop must be Boolean")
    if config["rounds"] != "stable" and (type(config["rounds"]) is not int or config["rounds"] < 0):
        raise ValueError("rounds must be 'stable' or a nonnegative integer")
    if config["pair_kernel"] not in {"adaptive", "count", "multiset"}:
        raise ValueError("pair_kernel must be adaptive, count, or multiset")
    if not isinstance(config["brec_path"], str) or not isinstance(config["output_dir"], str):
        raise ValueError("brec_path and output_dir must be strings")
    parser.set_defaults(
        brec_path=Path(config["brec_path"]),
        output_dir=Path(config["output_dir"]),
        paper_k=config["paper_k"],
        line_depth=config["line_depth"],
        signature=config["signature"],
        rounds=config["rounds"],
        no_early_stop=not config["early_stop"],
        start=config["start"],
        end=config["end"],
        workers=config["workers"],
        max_vertices=config["max_vertices"],
        max_edges=config["max_edges"],
        max_states=config["max_states"],
        max_color_lookups=config["max_color_lookups_per_round"],
        max_signature_bytes=config["max_signature_bytes"],
        memory_budget_mb=config["memory_budget_mb"],
        pair_kernel=config["pair_kernel"],
        count_color_limit=config["count_color_limit"],
        pair_row_chunk_size=config["pair_row_chunk_size"],
        fail_on_unresolved=config["fail_on_unresolved"],
    )
    return parser, arguments, config


def _parse_rounds(value: str | int) -> int | None:
    if value == "stable":
        return None
    if type(value) is int:
        if value < 0:
            raise ValueError("--rounds must be nonnegative")
        return value
    try:
        rounds = int(value)
    except ValueError as exc:
        raise ValueError("--rounds must be 'stable' or a nonnegative integer") from exc
    if rounds < 0:
        raise ValueError("--rounds must be nonnegative")
    return rounds


def _integer_nth_root(value: int, exponent: int) -> int:
    if value < 0 or exponent < 1:
        raise ValueError("integer root needs a nonnegative value and positive exponent")
    low, high = 0, value + 1
    while low + 1 < high:
        middle = (low + high) // 2
        if middle**exponent <= value:
            low = middle
        else:
            high = middle
    return low


def _effective_vertex_cap(
    *,
    paper_k: int,
    pair_kernel: str,
    max_vertices: int,
    max_states: int,
    max_color_lookups: int,
) -> int:
    """Pre-construction vertex cap for the routes known before refinement."""

    arity = paper_k - 1
    caps = [max_vertices, _integer_nth_root(max_states, arity)]
    if arity != 2 or pair_kernel == "multiset":
        # A joint comparison sums the multiset lookup work of both sides; use
        # the worst-case equal-order bound.  Adaptive paper-3 requests defer
        # this cap until a round actually selects or falls back to multiset.
        caps.append(
            _integer_nth_root(
                max_color_lookups // (2 * arity),
                arity + 1,
            )
        )
    return min(caps)


def main(argv: list[str] | None = None) -> int:
    parser, arguments, raw_config = _configured_parser(argv)
    args = parser.parse_args(arguments)
    if args.paper_k < 3 or args.line_depth < 0 or args.workers < 1:
        raise ValueError("paper-k>=3, line-depth>=0, and workers>=1 are required")
    for name in (
        "max_vertices",
        "max_edges",
        "max_states",
        "max_color_lookups",
        "max_signature_bytes",
        "memory_budget_mb",
        "pair_row_chunk_size",
    ):
        value = getattr(args, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")
    if type(args.count_color_limit) is not int or args.count_color_limit < 0:
        raise ValueError("--count-color-limit must be a nonnegative integer")
    if args.aggregate_only and args.pair_index is not None:
        raise ValueError("--aggregate-only and --pair-index are mutually exclusive")
    if args.aggregate_only and args.rerun:
        raise ValueError("--aggregate-only cannot be combined with --rerun")
    rounds = _parse_rounds(args.rounds)
    indices = select_main_indices(start=args.start, end=args.end, categories=args.categories)
    if not indices:
        raise ValueError("BREC exact selection is empty")
    if args.pair_index is not None:
        if args.pair_index not in indices:
            raise ValueError("--pair-index is outside the selected range/categories")
        indices = (args.pair_index,)

    declared_limits = {
        "max_vertices": args.max_vertices,
        "max_edges": args.max_edges,
        "max_states": args.max_states,
        "max_color_lookups_per_round": args.max_color_lookups,
        "max_signature_bytes": args.max_signature_bytes,
        "memory_budget_mb": args.memory_budget_mb,
    }
    effective_limits = {
        **declared_limits,
        "max_vertices": _effective_vertex_cap(
            paper_k=args.paper_k,
            pair_kernel=args.pair_kernel,
            max_vertices=args.max_vertices,
            max_states=args.max_states,
            max_color_lookups=args.max_color_lookups,
        ),
    }
    settings = {
        "paper_k": args.paper_k,
        "line_depth": args.line_depth,
        "signature": args.signature,
        "rounds": rounds,
        "early_stop": not args.no_early_stop,
        "finite_round_nonseparation": "unresolved",
        "declared_limits": declared_limits,
        "limits": effective_limits,
        "pair_kernel": {
            "backend": args.pair_kernel,
            "count_color_limit": args.count_color_limit,
            "row_chunk_size": args.pair_row_chunk_size,
        },
    }
    settings_sha256 = canonical_sha256(settings)
    source = source_manifest(SOURCE_PATHS, root=REPO_ROOT)
    config_record = None if raw_config is None else {"path": str(args.config), "raw": raw_config}
    config_sha256 = canonical_sha256(raw_config) if raw_config is not None else None
    experiment = {
        "id": raw_config["experiment_id"] if raw_config else "cli-brec-exact",
        "claim_scope": raw_config["claim_scope"] if raw_config else "diagnostic",
    }
    selection = {
        "start": args.start,
        "end": args.end,
        "categories": args.categories,
        "pair_index": args.pair_index,
        "indices": indices,
        "expected_pairs": len(indices),
    }

    verify_brec_artifact(args.brec_path)
    results: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for index in indices:
        cached = None
        if not args.rerun:
            cached = _load_valid_pair(
                _pair_path(args.output_dir, index),
                expected_index=index,
                expected_category=category_for_index(index),
                expected_subcategory=subcategory_for_index(index),
                settings=settings,
                settings_sha256=settings_sha256,
                source_sha256=source["sha256"],
                config_sha256=config_sha256,
            )
        if cached is None:
            missing.append(index)
        else:
            results[index] = cached

    pending: list[dict[str, Any]] = []
    if not args.aggregate_only and missing:
        dataset = load_brec_artifact(args.brec_path)
        for index in missing:
            left_nodes, left_edges = _graph_payload(dataset[index, 0])
            right_nodes, right_edges = _graph_payload(dataset[index, 1])
            pending.append(
                {
                    "index": index,
                    "category": category_for_index(index),
                    "subcategory": subcategory_for_index(index),
                    "left_nodes": left_nodes,
                    "left_edges": left_edges,
                    "right_nodes": right_nodes,
                    "right_edges": right_edges,
                    "settings": settings,
                    "limits": settings["limits"],
                    "pair_kernel": settings["pair_kernel"],
                }
            )

    started = time.perf_counter()
    if args.workers == 1:
        completed = map(_evaluate_pair, pending)
        for result in completed:
            results[int(result["index"])] = result
            _write_pair(
                args.output_dir,
                result,
                settings=settings,
                settings_sha256=settings_sha256,
                source=source,
                experiment=experiment,
                config=config_record,
                config_sha256=config_sha256,
                selection=selection,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_evaluate_pair, task): task["index"] for task in pending}
            for future in as_completed(futures):
                result = future.result()
                results[int(result["index"])] = result
                _write_pair(
                    args.output_dir,
                    result,
                    settings=settings,
                    settings_sha256=settings_sha256,
                    source=source,
                    experiment=experiment,
                    config=config_record,
                    config_sha256=config_sha256,
                    selection=selection,
                )

    ordered = [results[index] for index in indices if index in results]
    summary = _summarize(ordered, expected_pairs=len(indices))
    missing_indices = [index for index in indices if index not in results]
    if args.pair_index is None:
        report = {
            "schema": REPORT_SCHEMA,
            "experiment": experiment,
            "config": config_record,
            "config_sha256": config_sha256,
            "dataset": {
                "path": str(args.brec_path),
                "sha256": BREC_ARTIFACT_SHA256,
                "main_pairs": 400,
            },
            "selection": selection,
            "completeness": {
                "missing_indices": missing_indices,
                "records_complete": summary["records_complete"],
                "resolved_complete": summary["resolved_complete"],
            },
            "settings": settings,
            "settings_sha256": settings_sha256,
            "source": source,
            "runtime": runtime_metadata(),
            "new_pairs_executed": len(pending),
            "aggregate_only": args.aggregate_only,
            "elapsed_seconds": time.perf_counter() - started,
            "summary": summary,
            "results": ordered,
        }
        report_path = args.output_dir / "report.json"
        atomic_write_json(report_path, report)
        print(
            f"{summary['distinguished']}/{summary['expected_pairs']} distinguished; "
            f"{summary['unresolved'] + summary['missing_pairs']} unresolved or missing; "
            f"wrote {report_path}"
        )
    else:
        print(
            f"wrote pair record {_pair_path(args.output_dir, args.pair_index)}; no aggregate report"
        )

    unresolved_or_missing = summary["unresolved"] + summary["missing_pairs"]
    if args.fail_on_unresolved and unresolved_or_missing:
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
