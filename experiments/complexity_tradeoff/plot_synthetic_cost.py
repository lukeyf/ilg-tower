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
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parents[2]
METHODS = [
    ("root3", "Root $3$-WL", "#666666", "o"),
    ("root4", "Root $4$-WL", "#AA3377", "D"),
    ("ilg1", "ILG-$3$-WL", "#0077BB", "^"),
    ("ilg2", "ILG$^2$-$3$-WL", "#EE7733", "s"),
]


def xvalue(record: dict, sweep: str) -> float:
    if sweep == "variance":
        return record["graph_stats"]["degree_variance"]
    return record["setting"]["n" if sweep == "size" else "d"]


def aggregate_repetitions(data: dict) -> list[dict]:
    """Validate the full grid and take technical medians within each graph.

    Graph seeds remain separate observations for the plotted medians and
    percentile bands. Older single-measurement data use repetition zero.
    """
    protocol = data["protocol"]
    repetitions = protocol.get("repetitions", 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Repetitions must be a positive integer")
    seeds, methods = protocol["seeds"], protocol["methods"]
    if len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods):
        raise ValueError("The protocol must contain unique seeds and methods")
    if not set(methods) <= {method for method, *_ in METHODS}:
        raise ValueError("The protocol contains an unknown plotting method")
    expected = {
        (index, seed, method, repetition)
        for index in range(len(protocol["settings"]))
        for seed in seeds
        for method in methods
        for repetition in range(repetitions)
    }
    indexed = {}
    for record in data["records"]:
        key = (
            record["setting_index"],
            record["seed"],
            record["method"],
            record.get("repetition", 0),
        )
        if key in indexed:
            raise ValueError(f"Duplicate measurement: {key}")
        if key not in expected:
            raise ValueError(f"Measurement outside the requested grid: {key}")
        if record["status"] != "completed":
            raise ValueError(
                "The publication figure requires completed measurements at every setting"
            )
        indexed[key] = record
    if set(indexed) != expected:
        raise ValueError("Finish the measurement grid before rendering its publication figure")
    rows = []
    for index in range(len(protocol["settings"])):
        for seed in seeds:
            for method in methods:
                group = [
                    indexed[index, seed, method, repetition] for repetition in range(repetitions)
                ]
                rows.append(
                    {
                        **{
                            key: group[0][key]
                            for key in ("setting_index", "seed", "method", "setting", "graph_stats")
                        },
                        **{
                            key: float(np.median([record[key] for record in group]))
                            for key in ("total_seconds", "peak_rss_bytes")
                        },
                    }
                )
    return rows


def draw(data: dict, output: Path) -> None:
    seeds = data["protocol"]["seeds"]
    expected = len(seeds)
    selected_methods = [m for m in METHODS if m[0] in data["protocol"]["methods"]]
    records = aggregate_repetitions(data)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.25))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.11, top=0.77, wspace=0.34, hspace=0.40)
    titles = ["A  Graph size", "B  Mean degree", "C  Degree variation"]
    xlabels = ["Vertices $n$", "Mean degree $2m/n$", r"Degree variance $\sigma_d^2$"]
    for col, sweep in enumerate(["size", "density", "variance"]):
        subset = [r for r in records if r["setting"]["sweep"] == sweep]
        # Axis limits include every raw repetition, not just the plotted medians.
        peaks = np.asarray(
            [r["peak_rss_bytes"] / 2**20 for r in data["records"] if r["setting"]["sweep"] == sweep]
        )
        memory_padding = max(1.5, 0.06 * float(np.ptp(peaks)))
        memory_lower = 2 * np.floor((peaks.min() - memory_padding) / 2)
        memory_upper = 2 * np.ceil((peaks.max() + memory_padding) / 2)
        setting = subset[0]["setting"]
        subtitle = (
            f"Mean degree {setting['d']}"
            if col == 0
            else f"$n={setting['n']}$"
            if col == 1
            else f"$n={setting['n']}$; mean degree {setting['d']}"
        )
        xs = sorted({xvalue(r, sweep) for r in subset})
        families = ["uniform_gnm", "random_regular"] if col < 2 else ["two_degree"]
        for method, _, color, marker in selected_methods:
            for family in families:
                groups = [
                    [
                        r
                        for r in subset
                        if r["method"] == method
                        and r["setting"]["family"] == family
                        and xvalue(r, sweep) == x
                    ]
                    for x in xs
                ]
                if any(len(group) != expected for group in groups):
                    raise ValueError(f"Missing measurements for {sweep}, {method}, {family}")
                regular = family == "random_regular"
                for row, (key, divisor) in enumerate(
                    [("total_seconds", 1), ("peak_rss_bytes", 2**20)]
                ):
                    ax = axes[row, col]
                    quantiles = np.asarray(
                        [
                            np.quantile([r[key] / divisor for r in group], [0.1, 0.5, 0.9])
                            for group in groups
                        ],
                        dtype=float,
                    )
                    ax.plot(
                        xs,
                        quantiles[:, 1],
                        color=color,
                        linewidth=1.3,
                        linestyle=(0, (3, 2)) if regular else "-",
                        marker=marker,
                        markersize=3.1,
                        markeredgewidth=0.8,
                        markerfacecolor="white" if regular else color,
                    )
                    if not regular:
                        ax.fill_between(
                            xs,
                            quantiles[:, 0],
                            quantiles[:, 2],
                            color=color,
                            alpha=0.12,
                            linewidth=0,
                        )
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
                ax.set_ylim(memory_lower, memory_upper)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_xlabel(xlabels[col])
        if col == 0:
            axes[0, col].set_ylabel("Elapsed time (s)")
            axes[1, col].set_ylabel("Peak process memory (MiB)")
    handles = [
        Line2D([0], [0], color=color, lw=1.6, marker=marker, markersize=4, label=label)
        for _, label, color, marker in selected_methods
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.99),
        ncol=4,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "publication/evidence/synthetic_cost_v1.json"
    )
    parser.add_argument(
        "--output-prefix", type=Path, default=ROOT / "publication/figures/synthetic_cost"
    )
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output_prefix)


if __name__ == "__main__":
    main()
