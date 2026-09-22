"""Plot exact storage and per-round enumeration counts on generated graphs."""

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
from matplotlib.ticker import LogLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLORS = ["#2B3A55", "#477C91", "#9A5548"]


def draw(data: dict, output: Path, *, order: int, mean_degree: int) -> None:
    rows = data["records"]
    panels = [
        [r for r in rows if r["sweep"] == "size"],
        [r for r in rows if r["sweep"] == "density" and r["n"] == order],
        [r for r in rows if r["sweep"] == "variance" and r["n"] == order
         and r["target_mean_degree"] == mean_degree],
    ]
    if any(not selected for selected in panels):
        raise ValueError("The requested order and degree must occur in the saved grid")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.95))
    fig.subplots_adjust(left=0.095, right=0.988, bottom=0.20, top=0.80,
                        wspace=0.34, hspace=0.26)
    titles = ["A  Graph size", "B  Mean degree", "C  Degree variation"]
    subtitles = [r"Mean degree $4$", rf"$n={order}$",
                 rf"$n={order}$; mean degree ${mean_degree}$"]
    xkeys = ["n", "target_mean_degree", "degree_variance"]
    xlabels = [r"Vertices $n$", r"Mean degree $2m/n$", r"Degree variance $\sigma_d^2$"]
    metrics = [("stored_colors", "Stored colors"),
               ("replacement_tuples", "Replacement tuples / round")]
    for col, selected in enumerate(panels):
        xs = sorted({r[xkeys[col]] for r in selected})
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for depth, color in enumerate(COLORS, start=1):
                families = ["uniform_gnm", "random_regular"] if col < 2 else ["two_degree"]
                for family in families:
                    values = [
                        [r["line"][metric][depth] for r in selected
                         if r["family"] == family and r[xkeys[col]] == x]
                        for x in xs
                    ]
                    if any(not group for group in values):
                        raise ValueError(f"Missing cells for {family}, {metric}")
                    quantiles = np.asarray([
                        np.quantile(np.asarray(v, dtype=float), [0.1, 0.5, 0.9])
                        for v in values
                    ])
                    regular = family == "random_regular"
                    ax.plot(xs, quantiles[:, 1], color=color, linewidth=1.4,
                            linestyle=(0, (3, 2)) if regular else "-",
                            marker=None if regular else "o", markersize=2.4,
                            zorder=4 if regular else 3)
                    if not regular:
                        ax.fill_between(xs, quantiles[:, 0], quantiles[:, 2],
                                        color=color, alpha=0.15, linewidth=0)
            ns = np.asarray(xs, dtype=float) if col == 0 else np.full(len(xs), order, dtype=float)
            for k, color, style in [(4, "#505050", (0, (5, 3))),
                                    (5, "#AAAAAA", (0, (1, 2)))]:
                exponent = k - 1 if row == 0 else k
                ax.plot(xs, ns**exponent, color=color, linestyle=style, linewidth=1.1,
                        zorder=1)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.5)
            ax.tick_params(length=2.7, width=0.55)
            ax.spines[["bottom", "left"]].set_color("#AAAAAA")
            ax.spines[["bottom", "left"]].set_linewidth(0.6)
            if col < 2:
                ax.set_xscale("log", base=2)
                ax.set_xticks(xs, [str(int(x)) for x in xs])
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.set_xticks([x for x in (0, 4, 16, 36) if x <= max(xs)])
            if row == 0:
                ax.tick_params(labelbottom=False)
                ax.set_title(titles[col], loc="left", fontsize=10.5, fontweight="bold", pad=24)
                ax.text(0, 1.055, subtitles[col], transform=ax.transAxes, fontsize=9)
            else:
                ax.set_xlabel(xlabels[col])
            if col == 0:
                ax.set_ylabel(ylabel)

    handles = [Line2D([0], [0], color=c, lw=1.6, label=rf"ILG, $r={r}$")
               for r, c in enumerate(COLORS, start=1)]
    handles += [Line2D([0], [0], color="#505050", linestyle=(0, (5, 3)), label=r"Root $4$-WL"),
                Line2D([0], [0], color="#AAAAAA", linestyle=(0, (1, 2)), label=r"Root $5$-WL")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.993),
               ncol=5, frameon=False, handlelength=1.5, columnspacing=1.3)
    fig.text(0.095, 0.038,
             "A–B: solid = uniform fixed-edge graphs; dashed colored = regular graphs.\n"
             "C: two degree classes. Solid curves show medians; bands show the 10th–90th percentiles.",
             fontsize=8.4, color="#444444", linespacing=1.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "publication/evidence/synthetic_growth_v1.json")
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "publication/figures/synthetic_growth")
    parser.add_argument("--reference-order", type=int, default=128)
    parser.add_argument("--mean-degree", type=int, default=8)
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output_prefix,
         order=args.reference_order, mean_degree=args.mean_degree)


if __name__ == "__main__":
    main()
