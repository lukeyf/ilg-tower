"""Plot measured seconds and process memory, with incomplete cells visible."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ilg-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METHODS = [
    ("root3", "Root $3$-WL", "#AAAAAA"),
    ("root4", "Root $4$-WL", "#333333"),
    ("root5", "Root $5$-WL", "#8A8A55"),
    ("ilg1", "ILG, $r=1$", "#2B3A55"),
    ("ilg2", "ILG, $r=2$", "#477C91"),
    ("ilg3", "ILG, $r=3$", "#9A5548"),
]


def xvalue(record: dict, sweep: str) -> float:
    if sweep == "variance":
        return record["graph_stats"]["degree_variance"]
    return record["setting"]["n" if sweep == "size" else "d"]


def draw(data: dict, output: Path) -> None:
    seeds = data["protocol"]["seeds"]
    expected = len(seeds)
    selected_methods = [m for m in METHODS if m[0] in data["protocol"]["methods"]]
    records = data["records"]
    completed_peaks = [r["peak_rss_bytes"] / 2**20 for r in records
                       if r["status"] == "completed"]
    memory_lower = min(40, min(completed_peaks, default=40) * 0.85)
    memory_upper = max(data["protocol"]["rss_mib"], max(completed_peaks, default=0)) * 1.08
    expected_records = len(data["protocol"]["settings"]) * expected * len(selected_methods)
    if len(records) != expected_records:
        raise ValueError("Finish the measurement grid before rendering its publication figure")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 5.2))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.20, top=0.765,
                        wspace=0.34, hspace=0.40)
    titles = ["A  Graph size", "B  Mean degree", "C  Degree variation"]
    subtitles = ["Mean degree 4", "$n=32$", "$n=32$; mean degree 8"]
    xlabels = ["Vertices $n$", "Mean degree $2m/n$", r"Degree variance $\sigma_d^2$"]
    for col, sweep in enumerate(["size", "density", "variance"]):
        subset = [r for r in records if r["setting"]["sweep"] == sweep]
        xs = sorted({xvalue(r, sweep) for r in subset})
        families = ["uniform_gnm", "random_regular"] if col < 2 else ["two_degree"]
        for mi, (method, _, color) in enumerate(selected_methods):
            for family in families:
                groups = [
                    [r for r in subset if r["method"] == method
                     and r["setting"]["family"] == family and xvalue(r, sweep) == x]
                    for x in xs
                ]
                if any(len(group) != expected for group in groups):
                    raise ValueError(f"Missing measurements for {sweep}, {method}, {family}")
                complete = np.asarray([all(r["status"] == "completed" for r in g) for g in groups])
                regular = family == "random_regular"
                all_storage_excluded = all(
                    r["status"] == "array_lower_bound" for group in groups for r in group
                )
                for row, (key, divisor) in enumerate([("total_seconds", 1), ("peak_rss_bytes", 2**20)]):
                    ax = axes[row, col]
                    quantiles = np.asarray([
                        np.quantile([r[key] / divisor for r in group], [0.1, 0.5, 0.9])
                        if ok else [np.nan] * 3
                        for group, ok in zip(groups, complete, strict=True)
                    ], dtype=float)
                    ax.plot(xs, quantiles[:, 1], color=color, linewidth=1.3,
                            linestyle=(0, (3, 2)) if regular else "-",
                            marker="s" if regular else "o", markersize=2.5,
                            markerfacecolor="white" if regular else color)
                    if not regular:
                        ax.fill_between(xs, quantiles[:, 0], quantiles[:, 2],
                                        color=color, alpha=0.12, linewidth=0)
                # One status row serves both metrics; exclusions carry no y-value.
                ax = axes[0, col]
                if all_storage_excluded and len(families) == 1:
                    name = f"$r={method[3:]}$" if method.startswith("ilg") else f"Root ${method[4:]}$-WL"
                    ax.text(0, 1.045, f"{name}: required arrays exceed budget",
                            transform=ax.transAxes, fontsize=8.1, color=color)
                else:
                    for x, group, ok in zip(xs, groups, complete, strict=True):
                        if ok:
                            continue
                        lower_bound = any(r["status"] == "array_lower_bound" for r in group)
                        ax.scatter([x + (0.12 if regular else -0.12)],
                                   [1.035 + 0.031 * mi], transform=ax.get_xaxis_transform(),
                                   clip_on=False, marker="^" if lower_bound else "x", s=19,
                                   linewidths=0.9, **({"edgecolors": color, "facecolors": "none"}
                                                     if lower_bound else {"color": color}))
        for row in range(2):
            ax = axes[row, col]
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.5)
            ax.tick_params(length=2.7, width=0.55)
            ax.spines[["bottom", "left"]].set_color("#AAAAAA")
            ax.spines[["bottom", "left"]].set_linewidth(0.6)
            ax.set_xticks(xs if col < 2 else [0, 4, 16, 36])
            if row == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.tick_params(labelbottom=False)
                ax.set_title(titles[col], loc="left", fontsize=10.5, fontweight="bold", pad=36)
                ax.text(0, 1.225, subtitles[col], transform=ax.transAxes, fontsize=9)
            else:
                ax.set_yscale("log", base=2)
                ax.set_ylim(memory_lower, memory_upper)
                ax.set_yticks([2**p for p in range(int(np.ceil(np.log2(memory_lower))),
                                                 int(np.log2(memory_upper)) + 1)])
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_xlabel(xlabels[col])
        if col == 0:
            axes[0, col].set_ylabel("Elapsed time (s)")
            axes[1, col].set_ylabel("Peak process memory (MiB)")
    handles = [Line2D([0], [0], color=color, lw=1.6, label=label)
               for _, label, color in selected_methods]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.545, 0.99),
               ncol=5, frameon=False, handlelength=1.4, columnspacing=1.2)
    budget = (f"{data['protocol']['rss_mib'] / 1024:g} GiB" if data["protocol"]["rss_mib"] >= 1024
              else f"{data['protocol']['rss_mib']} MiB")
    limit_note = f"Triangles and notes: required color arrays exceed the {budget} process-memory budget."
    if any(r["status"] in {"rss_limit", "time_limit"} for r in records):
        limit_note = "Above panels: crosses mark measured limits; triangles mark required-array exclusions."
    fig.text(0.105, 0.044,
             "Solid: uniform fixed-edge graphs (A-B), two degree classes (C). Dashed: regular graphs.\n"
             "Medians; shading: 10th-90th percentiles. Both vertical axes use logarithmic scales.\n"
             + limit_note,
             fontsize=8.2, color="#444444", linespacing=1.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "publication/evidence/synthetic_cost_v1.json")
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "publication/figures/synthetic_cost")
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output_prefix)


if __name__ == "__main__":
    main()
