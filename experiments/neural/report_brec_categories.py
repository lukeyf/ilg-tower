"""Report BREC categories, exact depth bounds, and paired learned gains/losses.

This is a reporting layer over the frozen training receipts. It performs no
inference, never fills a missing run with a failure, and never pools protocols.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from experiments._provenance import atomic_write_json, source_manifest
from experiments.brec.common import BREC_FINE_SUBCATEGORIES
from experiments.neural.summarize_brec import (
    DEFAULT_SEEDS,
    _checked_json,
    _indices,
    summarize_results,
)

REPORT_SCHEMA = "ilg-tower-brec-category-report-v1"
BREC_METADATA_SOURCE = (
    "https://github.com/GraphPKU/BREC/blob/d09e8c349a8bbc0882d2932f7b37b2726f576ce9/README.md"
)
# The release stores the last two Regular subgroups after CFI. Keep the
# original release-segment API unchanged: these are the four paper categories.
PAPER_CATEGORIES = {
    "Basic": tuple(range(60)),
    "Regular": (*range(60, 160), *range(360, 400)),
    "Extension": tuple(range(160, 260)),
    "CFI": tuple(range(260, 360)),
}
SUBCATEGORIES = {item.name: tuple(range(item.start, item.end)) for item in BREC_FINE_SUBCATEGORIES}
TOTAL = {"Total": tuple(range(400))}
STATUS_KEYS = ("completed", "missing", "running", "resource_limited", "failed", "not_scheduled")


def paper_category_for_index(index):
    if type(index) is not int or index not in range(400):
        raise ValueError("paper categories require a BREC main-pair index in [0, 400)")
    return next(name for name, pairs in PAPER_CATEGORIES.items() if index in pairs)


def _bounds(record):
    """Validate ledger bounds without pretending to replay their proof sources."""
    result = {}
    for item in record["pairs"]:
        index = item["index"]
        status = item["status"]
        if status not in ("exact_minimum", "interval", "lower_bound", "unresolved"):
            raise ValueError(f"unknown exact-ledger status for pair {index}")
        minimum = item.get("minimum_depth")
        lower = item.get("lower_bound", minimum if status == "exact_minimum" else 0)
        upper = item.get("upper_bound", minimum if status == "exact_minimum" else None)
        if type(lower) is not int or lower < 0:
            raise ValueError(f"invalid lower bound for pair {index}")
        if upper is not None and (type(upper) is not int or upper < lower):
            raise ValueError(f"invalid upper bound for pair {index}")
        if status == "exact_minimum":
            if type(minimum) is not int or minimum < 0 or lower != minimum or upper != minimum:
                raise ValueError(f"inconsistent exact minimum for pair {index}")
        elif minimum is not None:
            raise ValueError(f"non-exact ledger row has a minimum for pair {index}")
        if status == "interval" and (upper is None or lower >= upper):
            raise ValueError(f"invalid interval for pair {index}")
        if status in ("lower_bound", "unresolved") and upper is not None:
            raise ValueError(f"unexpected finite upper bound for pair {index}")
        result[index] = lower, upper, minimum
    return result


def _exact_row(bounds, *, name, pairs, depth):
    available, unavailable, unknown, newly = [], [], [], []
    for pair in pairs:
        lower, upper, minimum = bounds.get(pair, (0, None, None))
        if upper is not None and upper <= depth:
            available.append(pair)
        elif lower > depth:
            unavailable.append(pair)
        else:
            unknown.append(pair)
        if minimum == depth:
            newly.append(pair)
    return {
        "category": name,
        "depth": depth,
        "pair_count": len(pairs),
        "certified_available_count": len(available),
        "certified_available_pairs": available,
        "certified_unavailable_count": len(unavailable),
        "unknown_count": len(unknown),
        "unknown_pairs": unknown,
        "classification_complete": not unknown,
        "exact_newly_accessible_count": len(newly),
        "exact_newly_accessible_pairs": newly,
        "newly_accessible_count_complete": all(
            (upper is not None and upper < depth) or lower > depth or minimum == depth
            for lower, upper, minimum in (bounds.get(pair, (0, None, None)) for pair in pairs)
        ),
    }


def _category_row(cells, *, name, pairs, scheduled_pairs, seed, depth, scheduled_depths):
    entries = {pair: cells.get((seed, depth, pair)) for pair in pairs}
    counts = Counter(
        "not_scheduled"
        if pair not in scheduled_pairs or depth not in scheduled_depths
        else item["status"]
        if item
        else "missing"
        for pair, item in entries.items()
    )
    completed = {
        pair: item for pair, item in entries.items() if item and item["status"] == "completed"
    }
    passes = sorted(pair for pair, item in completed.items() if item["raw_rpc"]["passed"])
    reliability_failures = sum(not item["raw_rpc"]["reliable"] for item in completed.values())
    noncanonical = sum(
        item.get("canonical_schedule") is not True or item.get("canonical_rpc_shape") is not True
        for item in completed.values()
    )
    complete = len(completed) == len(pairs) and not counts["not_scheduled"]
    if not complete:
        score_status = "incomplete_category"
    elif noncanonical:
        score_status = "noncanonical_protocol"
    elif reliability_failures:
        score_status = "reliability_failed"
    else:
        score_status = "complete"
    return {
        "category": name,
        "seed": seed,
        "depth": depth,
        "pair_count": len(pairs),
        "status_counts": {key: counts[key] for key in STATUS_KEYS},
        "complete": complete,
        "observed_raw_passed_count": len(passes),
        "observed_raw_passed_pairs": passes,
        "observed_raw_not_passed_count": len(completed) - len(passes),
        "raw_reliability_failed_count": reliability_failures,
        "noncanonical_completed_count": noncanonical,
        "score_status": score_status,
        "raw_score_count": len(passes) if score_status == "complete" else None,
    }


def _paired_row(cells, current, previous, *, pairs):
    seed, depth = current["seed"], current["depth"]
    paired, gained, lost, retained, neither = [], [], [], [], []
    for pair in pairs:
        before, after = cells.get((seed, depth - 1, pair)), cells.get((seed, depth, pair))
        if (
            not before
            or not after
            or before["status"] != "completed"
            or after["status"] != "completed"
        ):
            continue
        paired.append(pair)
        old, new = before["raw_rpc"]["passed"], after["raw_rpc"]["passed"]
        (retained if old and new else lost if old else gained if new else neither).append(pair)
    eligible = current["score_status"] == previous["score_status"] == "complete"
    return {
        "previous_depth": depth - 1,
        "paired_completed_count": len(paired),
        "unpaired_count": len(pairs) - len(paired),
        "observed_gained_count": len(gained),
        "observed_gained_pairs": gained,
        "observed_lost_count": len(lost),
        "observed_lost_pairs": lost,
        "observed_retained_count": len(retained),
        "observed_neither_count": len(neither),
        "observed_net_gain": len(gained) - len(lost),
        "score_status": "complete" if eligible else "incomplete_or_ineligible_comparison",
        "gained_score_count": len(gained) if eligible else None,
        "lost_score_count": len(lost) if eligible else None,
        "previous_status_counts": previous["status_counts"],
    }


def _statistics(rows, *, name, depth):
    selected = [row for row in rows if row["category"] == name and row["depth"] == depth]
    complete = all(row["score_status"] == "complete" for row in selected)
    item = {
        "category": name,
        "depth": depth,
        "pair_count": selected[0]["pair_count"],
        "declared_seeds": len(selected),
        "completed_seeds": sum(row["complete"] for row in selected),
        "eligible_seeds": sum(row["score_status"] == "complete" for row in selected),
        "score_status": "complete" if complete else "incomplete_or_ineligible_seeds",
        "raw_mean_count": None,
        "raw_sample_std_count": None,
        "paired_complete_seeds": 0,
        "paired_gained_mean_count": None,
        "paired_gained_sample_std_count": None,
        "paired_lost_mean_count": None,
        "paired_lost_sample_std_count": None,
    }
    if complete:
        values = [row["raw_score_count"] for row in selected]
        item["raw_mean_count"] = statistics.mean(values)
        item["raw_sample_std_count"] = statistics.stdev(values) if len(values) > 1 else None
    if depth:
        paired = [row["paired_previous_depth"] for row in selected]
        item["paired_complete_seeds"] = sum(row["score_status"] == "complete" for row in paired)
        if all(row["score_status"] == "complete" for row in paired):
            for kind in ("gained", "lost"):
                values = [row[f"{kind}_score_count"] for row in paired]
                item[f"paired_{kind}_mean_count"] = statistics.mean(values)
                item[f"paired_{kind}_sample_std_count"] = (
                    statistics.stdev(values) if len(values) > 1 else None
                )
    return item


def summarize_categories(
    results_dir,
    *,
    ledger_path,
    pair_indices=tuple(range(400)),
    seeds=DEFAULT_SEEDS,
    depths=(0, 1, 2, 3),
    exact_depths=(0, 1, 2, 3, 4, 5, 6),
    expected_config=None,
    expected_source_sha256=None,
):
    """Build complete-category scores and explicitly partial observations.

    Counts use raw RPC only. Historical source manifests remain separate;
    category labels are derived from pinned indices, not free-form receipts.
    """
    base = summarize_results(
        results_dir,
        ledger_path=ledger_path,
        pair_indices=pair_indices,
        seeds=seeds,
        depths=depths,
        expected_config=expected_config,
        expected_source_sha256=expected_source_sha256,
    )
    exact_depths = _indices(exact_depths, "exact depths")
    ledger = _checked_json(ledger_path)
    if ledger["content_sha256"] != base["ledger"]["content_sha256"]:
        raise ValueError("exact ledger changed while reporting")
    bounds = _bounds(ledger)
    cells = {group["group_id"]: {} for group in base["groups"]}
    for receipt in base["input_receipts"]:
        record = _checked_json(Path(results_dir) / receipt["path"])
        if record["content_sha256"] != receipt["content_sha256"]:
            raise ValueError("training receipt changed while reporting")
        key = record["config"]["seed"], record["config"]["depth"], record["pair_index"]
        cells[receipt["group_id"]][key] = record
    scheduled_pairs = set(base["declared_pair_indices"])
    seeds, depths = base["declared_seeds"], base["declared_depths"]
    partitions = {"paper_categories": PAPER_CATEGORIES | TOTAL, "subcategories": SUBCATEGORIES}
    groups = []
    for group in base["groups"]:
        output = {
            key: value for key, value in group.items() if key not in ("rows", "seed_statistics")
        }
        for partition, categories in partitions.items():
            rows = []
            for name, pairs in categories.items():
                for depth in depths:
                    for seed in seeds:
                        kwargs = {
                            "name": name,
                            "pairs": pairs,
                            "scheduled_pairs": scheduled_pairs,
                            "seed": seed,
                            "scheduled_depths": depths,
                        }
                        current = _category_row(cells[group["group_id"]], depth=depth, **kwargs)
                        current["paired_previous_depth"] = None
                        if depth:
                            previous = _category_row(
                                cells[group["group_id"]], depth=depth - 1, **kwargs
                            )
                            current["paired_previous_depth"] = _paired_row(
                                cells[group["group_id"]], current, previous, pairs=pairs
                            )
                        rows.append(current)
            output[partition] = {
                "rows": rows,
                "seed_statistics": [
                    _statistics(rows, name=name, depth=depth)
                    for name in categories
                    for depth in depths
                ],
            }
        groups.append(output)
    return {
        "schema": REPORT_SCHEMA,
        "report_source": source_manifest(
            [
                Path(__file__),
                "experiments/neural/summarize_brec.py",
                "experiments/brec/common.py",
                "experiments/_provenance.py",
            ],
            root=Path(__file__).resolve().parents[2],
        ),
        **{
            key: base[key]
            for key in (
                "dataset_sha256",
                "declared_pair_indices",
                "declared_seeds",
                "declared_depths",
                "full_400_pair_study",
                "ledger",
                "input_receipts",
                "ignored_outside_declared_scope",
            )
        },
        "metadata_source": BREC_METADATA_SOURCE,
        "paper_category_sizes": {name: len(pairs) for name, pairs in PAPER_CATEGORIES.items()},
        "subcategory_sizes": {name: len(pairs) for name, pairs in SUBCATEGORIES.items()},
        "exact_depths": list(exact_depths),
        "exact_profile": {
            partition: [
                _exact_row(bounds, name=name, pairs=pairs, depth=depth)
                for name, pairs in categories.items()
                for depth in exact_depths
            ]
            for partition, categories in partitions.items()
        },
        "groups": groups,
        "reporting_policy": (
            "A raw category score requires every category pair completed under the canonical "
            "schedule/RPC shape and no reliability failures. Seed means and sample SD require "
            "every declared seed eligible. Total requires all 400 pairs per seed. "
            "Missing, running, "
            "resource-limited, failed and out-of-scope cells remain separate. Paired gains AND "
            "losses compare the same seed/protocol at r-1 and r on jointly completed pairs; "
            "partial paired observations are not category scores. No learned monotonicity is "
            "assumed. Exact access counts concern the ledger's full expressivity family, not "
            "the capacity or optimization success of a finite trained model. Ridge diagnostics "
            "never enter these tables. Ledger proof sources are not rerun by this reporter."
        ),
    }


def _tex(text):
    escapes = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "~": r"\~{}",
        "^": r"\^{}",
    }
    return "".join(escapes.get(char, char) for char in str(text))


def _estimate(mean, deviation):
    if mean is None:
        return r"\textemdash"
    value = f"{mean:g}"
    return value if deviation is None else rf"${value}\,\pm\,{deviation:.2f}$"


def render_main_latex(report):
    """Depth rows with model blocks and subgroup columns inside four main groups."""
    columns = (
        ("paper_categories", "Basic"),
        ("subcategories", "Simple_Regular"),
        ("subcategories", "Strongly_Regular"),
        ("subcategories", "4-Vertex_Condition"),
        ("subcategories", "Distance_Regular"),
        ("paper_categories", "Extension"),
        ("subcategories", "CFI_1WL"),
        ("subcategories", "CFI_3WL"),
        ("subcategories", "CFI_4WL"),
        ("paper_categories", "Total"),
    )
    lines = [
        "% Generated from checked receipts. Means; Total includes sample SD across declared seeds.",
        "% A dash is incomplete/ineligible, never a measured zero. Gains/losses compare r-1.",
        r"\begin{tabular}{" + "r" * 12 + "}",
        r"\hline",
        r"$r$ & Basic & \multicolumn{4}{c}{Regular} & Extension & "
        r"\multicolumn{3}{c}{CFI} & Total & Gained/Lost \\",
        r" & 60 & Simple 50 & SR 50 & 4VC 20 & DR 20 & 100 & "
        r"1-WL 60 & 3-WL 20 & 4-WL 20 & 400 & \\",
        r"\hline",
    ]
    exact = {
        (partition, row["category"], row["depth"]): row
        for partition, rows in report["exact_profile"].items()
        for row in rows
    }
    lines.append(r"\multicolumn{12}{l}{Exact stable 3-WL family} \\")
    for depth in report["exact_depths"]:
        values = []
        for partition, name in columns:
            item = exact[partition, name, depth]
            count = str(item["certified_available_count"])
            values.append(count if item["classification_complete"] else rf"$\geq {count}$")
        total = exact["paper_categories", "Total", depth]
        if depth:
            gained = str(total["exact_newly_accessible_count"])
            if not total["newly_accessible_count_complete"]:
                gained = r"\geq " + gained
            # Exact access is nested by definition; learned runs are not.
            change = rf"${gained}/0$"
        else:
            change = r"\textemdash"
        lines.append(f"{depth} & " + " & ".join(values) + f" & {change}" + r" \\")
    lines.append(r"\hline")
    for group in report["groups"]:
        stats = {
            (partition, row["category"], row["depth"]): row
            for partition in ("paper_categories", "subcategories")
            for row in group[partition]["seed_statistics"]
        }
        lines.append(
            f"% Group {group['group_id']}; config {json.dumps(group['config'], sort_keys=True)}"
        )
        lines.append(f"% Declared seeds: {report['declared_seeds']}")
        backbone = group["config"].get("backbone", "unspecified")
        label = _tex(
            {
                "ppgnpp": "PPGN++",
                "g2n2": "G2N2",
                "cospppgnpp": "CoSp-PPGN++",
                "jointilg3": "ILG^r-3-GNN (joint messages)",
            }.get(backbone, backbone)
        )
        lines.append(r"\multicolumn{12}{l}{" + label + r"} \\")
        for depth in report["declared_depths"]:
            values = [
                _estimate(
                    stats[partition, name, depth]["raw_mean_count"],
                    stats[partition, name, depth]["raw_sample_std_count"]
                    if name == "Total"
                    else None,
                )
                for partition, name in columns
            ]
            total = stats["paper_categories", "Total", depth]
            change = r"\textemdash"
            if total["paired_gained_mean_count"] is not None:
                change = "/".join(
                    f"{total[f'paired_{kind}_mean_count']:g}" for kind in ("gained", "lost")
                )
            lines.append(f"{depth} & " + " & ".join(values) + f" & {change}" + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines).rstrip() + "\n"


def render_compact_main_latex(report):
    """Learned depth rows with four paper families, without extra section rows.

    This changes presentation only: every cell uses the same complete-category
    statistics as the detailed table. Exact profiles and paired transitions
    remain available in the JSON and detailed renderers.
    """
    names = (*PAPER_CATEGORIES, "Total")
    lines = [
        "% Generated from checked receipts. Means; Total includes sample SD across declared seeds.",
        "% A dash is incomplete/ineligible, never a measured zero. Exact profiles are separate.",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\hline",
        r"Model & $r$ & Basic & Regular & Extension & CFI & Total \\",
        r" & & (60) & (140) & (100) & (100) & (400) \\",
        r"\hline",
    ]
    labels = {
        "ppgnpp": "PPGN++",
        "g2n2": r"G$^2$N$^2$",
        "cospppgnpp": "CoSp-PPGN++",
        "jointilg3": r"ILG$^r$-$3$-GNN",
    }
    for group in report["groups"]:
        identity = {
            key: group[key]
            for key in (
                "config",
                "limits",
                "source_manifest",
                "torch_version",
                "cuda_runtime_version",
            )
        }
        lines.extend(
            [
                f"% Group {group['group_id']}; identity {json.dumps(identity, sort_keys=True)}",
                f"% Declared seeds: {report['declared_seeds']}",
            ]
        )
        stats = {
            (row["category"], row["depth"]): row
            for row in group["paper_categories"]["seed_statistics"]
        }
        backbone = group["config"].get("backbone", "unspecified")
        label = labels.get(backbone, _tex(backbone))
        for index, depth in enumerate(report["declared_depths"]):
            values = [
                _estimate(
                    stats[name, depth]["raw_mean_count"],
                    stats[name, depth]["raw_sample_std_count"] if name == "Total" else None,
                )
                for name in names
            ]
            lines.append(
                f"{label if index == 0 else ''} & {depth} & " + " & ".join(values) + r" \\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines).rstrip() + "\n"


def render_appendix_latex(report):
    """Twelve-subcategory by depth grids for exact access and each model group."""
    lines = [
        "% Exact entries: certified available count (exact newly accessible count).",
        "% A >= prefix marks a lower bound, not a fully resolved count.",
    ]
    exact = {
        (row["category"], row["depth"]): row for row in report["exact_profile"]["subcategories"]
    }
    depths = report["exact_depths"]
    lines += [
        r"\begin{tabular}{lr" + "r" * len(depths) + "}",
        r"\hline",
        "Exact family & Pairs & " + " & ".join(f"$r={d}$" for d in depths) + r" \\",
        r"\hline",
    ]
    for name, pairs in SUBCATEGORIES.items():
        values = []
        for depth in depths:
            row = exact[name, depth]
            available = str(row["certified_available_count"])
            newly = str(row["exact_newly_accessible_count"])
            if not row["classification_complete"]:
                available = r"\geq " + available
            if not row["newly_accessible_count_complete"]:
                newly = r"\geq " + newly
            values.append(rf"${available}\;({newly})$")
        lines.append(f"{_tex(name)} & {len(pairs)} & " + " & ".join(values) + r" \\")
    lines += [r"\hline", r"\end{tabular}", ""]
    for group in report["groups"]:
        stats = {
            (row["category"], row["depth"]): row
            for row in group["subcategories"]["seed_statistics"]
        }
        lines += [
            f"% Model {group['config'].get('backbone')}; group {group['group_id']}",
            f"% Declared seeds: {report['declared_seeds']}",
            r"\begin{tabular}{lr" + "r" * len(report["declared_depths"]) + "}",
            r"\hline",
            "Category & Pairs & "
            + " & ".join(f"$r={d}$" for d in report["declared_depths"])
            + r" \\",
            r"\hline",
        ]
        for name, pairs in SUBCATEGORIES.items():
            values = [
                _estimate(
                    stats[name, depth]["raw_mean_count"], stats[name, depth]["raw_sample_std_count"]
                )
                for depth in report["declared_depths"]
            ]
            lines.append(f"{_tex(name)} & {len(pairs)} & " + " & ".join(values) + r" \\")
        lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--ledger", type=Path, default=Path("results/brec_min_depth_ledger.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--main-latex", type=Path)
    parser.add_argument(
        "--compact-main",
        action="store_true",
        help="use four paper categories and learned-only rows in the main LaTeX table",
    )
    parser.add_argument("--appendix-latex", type=Path)
    parser.add_argument("--pair-indices", type=int, nargs="+", default=list(range(400)))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--exact-depths", type=int, nargs="+", default=list(range(7)))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source-sha256")
    args = parser.parse_args(argv)
    report = summarize_categories(
        args.results_dir,
        ledger_path=args.ledger,
        pair_indices=args.pair_indices,
        seeds=args.seeds,
        depths=args.depths,
        exact_depths=args.exact_depths,
        expected_config=json.loads(args.config.read_text()) if args.config else None,
        expected_source_sha256=args.source_sha256,
    )
    main_latex = args.main_latex or args.output.with_suffix(".tex")
    appendix_latex = args.appendix_latex or args.output.with_name(
        args.output.stem + "_appendix.tex"
    )
    outputs = [args.output.resolve(), main_latex.resolve(), appendix_latex.resolve()]
    protected = {args.ledger.resolve()} | {
        (args.results_dir / item["path"]).resolve() for item in report["input_receipts"]
    }
    if args.config:
        protected.add(args.config.resolve())
    if len(set(outputs)) != len(outputs) or set(outputs) & protected:
        raise ValueError("report outputs must be distinct and cannot overwrite an input")
    atomic_write_json(args.output, report)
    for path, rendered in (
        (
            main_latex,
            render_compact_main_latex(report) if args.compact_main else render_main_latex(report),
        ),
        (appendix_latex, render_appendix_latex(report)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
