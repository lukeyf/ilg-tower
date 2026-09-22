"""Plot complete measurements of runtime and process memory."""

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
    memory_upper = max(completed_peaks, default=0) * 1.08
    expected_records = len(data["protocol"]["settings"]) * expected * len(selected_methods)
    if len(records) != expected_records:
        raise ValueError("Finish the measurement grid before rendering its publication figure")
    if any(r["status"] != "completed" for r in records):
        raise ValueError("The publication figure requires completed measurements at every setting")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.75))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.19, top=0.79,
                        wspace=0.34, hspace=0.40)
    titles = ["A  Graph size", "B  Mean degree", "C  Degree variation"]
    xlabels = ["Vertices $n$", "Mean degree $2m/n$", r"Degree variance $\sigma_d^2$"]
    for col, sweep in enumerate(["size", "density", "variance"]):
        subset = [r for r in records if r["setting"]["sweep"] == sweep]
        setting = subset[0]["setting"]
        subtitle = (f"Mean degree {setting['d']}" if col == 0 else
                    f"$n={setting['n']}$" if col == 1 else
                    f"$n={setting['n']}$; mean degree {setting['d']}")
        xs = sorted({xvalue(r, sweep) for r in subset})
        families = ["uniform_gnm", "random_regular"] if col < 2 else ["two_degree"]
        for method, _, color in selected_methods:
            for family in families:
                groups = [
                    [r for r in subset if r["method"] == method
                     and r["setting"]["family"] == family and xvalue(r, sweep) == x]
                    for x in xs
                ]
                if any(len(group) != expected for group in groups):
                    raise ValueError(f"Missing measurements for {sweep}, {method}, {family}")
                regular = family == "random_regular"
                for row, (key, divisor) in enumerate([("total_seconds", 1), ("peak_rss_bytes", 2**20)]):
                    ax = axes[row, col]
                    quantiles = np.asarray([
                        np.quantile([r[key] / divisor for r in group], [0.1, 0.5, 0.9])
                        for group in groups
                    ], dtype=float)
                    ax.plot(xs, quantiles[:, 1], color=color, linewidth=1.3,
                            linestyle=(0, (3, 2)) if regular else "-",
                            marker="s" if regular else "o", markersize=2.5,
                            markerfacecolor="white" if regular else color)
                    if not regular:
                        ax.fill_between(xs, quantiles[:, 0], quantiles[:, 2],
                                        color=color, alpha=0.12, linewidth=0)
        for row in range(2):
            ax = axes[row, col]
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.5)
            ax.tick_params(length=2.7, width=0.55)
            ax.spines[["bottom", "left"]].set_color("#AAAAAA")
            ax.spines[["bottom", "left"]].set_linewidth(0.6)
            ax.set_xticks(xs)
            if row == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.tick_params(labelbottom=False)
                ax.set_title(titles[col], loc="left", fontsize=10.5, fontweight="bold", pad=25)
                ax.text(0, 1.10, subtitle, transform=ax.transAxes, fontsize=9)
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
    fig.text(0.105, 0.035,
             "Solid: uniform fixed-edge graphs (A-B), two degree classes (C). Dashed: regular graphs.\n"
             "Medians; shading: 10th-90th percentiles. Both vertical axes use logarithmic scales.",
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
