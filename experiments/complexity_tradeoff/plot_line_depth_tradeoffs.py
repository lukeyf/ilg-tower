#!/usr/bin/env python3
"""Plot line-depth tradeoffs from existing, publication-sanitized JSON evidence.

No refinement or graph experiments are run. Panels A and B are exact structural
counts, not measured time or memory. For panel A, q = n_2/n_1 and the line-step
multipliers q**2 and q**3 are divided by the root dimension-step multiplier n.
The degree variance is recovered exactly as a Fraction from n, m, and n_2.
Panel B compares representation sizes at equally numbered parameter increments;
those increments do not assert equal expressivity or necessary computation.
Panel C reads only the three fixed-endpoint measurements per method and case.
The paper's separate-coordinate k-WL convention is implemented by (k-1)-FWL.

Example:
    MPLCONFIGDIR=/private/tmp/ilg-mpl python plot_line_depth_tradeoffs.py
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from fractions import Fraction
from pathlib import Path
from statistics import median

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ilg-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


ROOT = Path(__file__).resolve().parents[2]
NAVY = "#2B3A55"
RED = "#8C4A4A"
GRAY = "#777777"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def degree_variance(orders: list[int]) -> Fraction:
    n, m, n2 = orders[:3]
    return Fraction((2 * n2 + 2 * m) * n - (2 * m) ** 2, n**2)


def selected_growth(growth: dict) -> tuple[list[dict], list[tuple[Fraction, Fraction]]]:
    pairs = [row for row in growth["results"] if row["left"]["orders"][:2] == [10, 20]]
    if len(pairs) != 28:
        raise ValueError(f"Expected 28 BREC pairs with n=10, m=20; found {len(pairs)}")
    observed = set()
    for pair in pairs:
        left, right = pair["left"]["orders"], pair["right"]["orders"]
        if left != right:
            raise ValueError(f"BREC pair {pair['index']} has different left/right orders")
        observed.add((degree_variance(left), Fraction(left[2], left[1])))
    return pairs, sorted(observed)


def measured_times(data: dict, method: str, *, witness: str | None = None) -> list[float]:
    def matches(row: dict) -> bool:
        return (
            row["method"] == method
            and (row.get("mode") == "fixed" if witness is None else row.get("witness") == witness)
        )

    runs = sorted((row for row in data["measurements"] if matches(row)), key=lambda row: row["seed"])
    if [row["seed"] for row in runs] != [100, 101, 102]:
        raise ValueError(f"Expected exactly seeds 100–102 for {method}, {witness}")
    if any(row["status"] != "separated" or row["isomorphic_control"] for row in runs):
        raise ValueError(f"Invalid separating measurement for {method}, {witness}")
    controls = [row for row in data["controls"] if matches(row)]
    if not controls or any(row["status"] != "stable_equal" or not row["isomorphic_control"] for row in controls):
        raise ValueError(f"Missing or invalid isomorphic control for {method}, {witness}")
    if method == "ilg" and any(row["line_depth"] != 1 for row in runs):
        raise ValueError("Complement ILG measurements must use line depth 1")
    return [row["wall_seconds"] for row in runs]


def style_axes(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.3, fontweight="bold", pad=34)
    ax.text(0, 1.065, subtitle, transform=ax.transAxes, fontsize=8, ha="left", va="bottom")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#AAAAAA")
    ax.spines[["bottom", "left"]].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=3, pad=3)
    ax.grid(axis="y", color="#E7E7E7", linewidth=0.6)
    ax.set_axisbelow(True)


def draw_figure(evidence_dir: Path, output_prefix: Path) -> dict:
    growth = read_json(evidence_dir / "brec_growth_v1.json")
    sts = read_json(evidence_dir / "sts_local_cost_v1.json")
    adverse = read_json(evidence_dir / "adverse_local_cost_v1.json")
    pairs, observed = selected_growth(growth)
    pair_by_index = {row["index"]: row for row in pairs}
    orders = {index: pair_by_index[index]["left"]["orders"] for index in (60, 49)}
    if orders != {60: [10, 20, 60, 300], 49: [10, 20, 78, 603]}:
        raise ValueError("Selected depth examples differ from the intended BREC evidence")

    times = [
        [measured_times(sts, "fwl3"), measured_times(sts, "ilg2")],
        [measured_times(adverse, "fwl3", witness="sts_complement"),
         measured_times(adverse, "ilg", witness="sts_complement")],
    ]

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.8, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "lines.linewidth": 1.55,
    })
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.5))
    fig.subplots_adjust(left=0.068, right=0.991, bottom=0.285, top=0.795, wspace=0.43)

    # A: unique observed variances summarize all 28 pairs without overplotting.
    ax = axes[0]
    style_axes(ax, "A  Degree variation", r"28 BREC pairs; $n=10$, $m=20$")
    variance = np.array([float(v) for v, _ in observed])
    stored = np.array([float(q**2 / 10) for _, q in observed])
    replacement = np.array([float(q**3 / 10) for _, q in observed])
    ax.plot(variance, stored, "o-", color=NAVY, markersize=3.6, label=r"Stored colors: $q^2/n$")
    ax.plot(variance, replacement, "s-", color=RED, markersize=3.4, label=r"Replacement tuples: $q^3/n$")
    ax.axhline(1, color=GRAY, linestyle=(0, (4, 3)), linewidth=1.1, label=r"Root dimension step: $1$")
    ax.set(xlim=(-0.13, 3.75), ylim=(0.45, 8.2), xlabel=r"Degree variance $\sigma_d^2$", ylabel="Relative growth factor")
    ax.set_xticks([0, 1.2, 2.4, 3.6])
    ax.set_yticks([1, 2, 4, 6, 8])
    ax.legend(loc="upper left", borderaxespad=0.15, handlelength=1.7, labelspacing=0.3)

    # B: paper k-WL stores n**(k-1) colors; the ILG endpoint stores n_r**2.
    ax = axes[1]
    style_axes(ax, "B  Effect of depth", r"BREC pairs 60 and 49; $n=10$, $m=20$")
    steps = np.arange(4)
    ax.plot(steps, 10.0 ** (steps + 2), "^--", color=GRAY, markersize=4, label=r"Root $k$-WL")
    ax.plot(steps, np.asarray(orders[60], dtype=float) ** 2, "o-", color=NAVY, markersize=4, label=r"ILG: variance $0$")
    ax.plot(steps, np.asarray(orders[49], dtype=float) ** 2, "s-", color=RED, markersize=3.7,
            markerfacecolor="white", label=r"ILG: variance $3.6$")
    ax.set_yscale("log")
    ax.set(xlim=(-0.15, 3.15), ylim=(70, 3e6), ylabel="Stored colors (exact count)")
    ax.set_xticks(steps, [f"{s} / {s + 3}" for s in steps])
    ax.set_xlabel(r"Line depth $r$ / root dimension $k$")
    ax.yaxis.set_major_locator(FixedLocator([1e2, 1e3, 1e4, 1e5, 1e6]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper left", borderaxespad=0.15, handlelength=1.7, labelspacing=0.3)

    # C: explicit ILG depths prevent interpreting the cases as fixed-r scaling.
    ax = axes[2]
    style_axes(ax, "C  Complement control", r"$n=39$; measured endpoint timings")
    for case, case_times in enumerate(times):
        for method, values in enumerate(case_times):
            color = (GRAY, NAVY)[method]
            x = case + (-0.18 if method == 0 else 0.18)
            value = median(values)
            label = (r"Root $4$-WL ($3$-FWL)", "ILG")[method] if case == 0 else None
            ax.bar(x, value - 0.1, width=0.27, bottom=0.1, color=color, alpha=0.22,
                   edgecolor=color, linewidth=0.9, label=label)
            ax.hlines(value, x - 0.135, x + 0.135, color=color, linewidth=1.35)
            ax.scatter(x + np.array([-0.061, 0, 0.061]), values, s=13,
                       facecolor=color, edgecolor="white", linewidth=0.35, zorder=4)
            ax.text(x, max(values) * 1.2, f"{value:.3f}", ha="center", va="bottom", fontsize=8, color=color)
    ax.set_yscale("log")
    ax.set(xlim=(-0.55, 1.55), ylim=(0.1, 40), ylabel="Measured wall time (s)")
    ax.set_xticks([0, 1], ["Steiner pair\n" + r"$m=78$; ILG $r=2$", "Complement\n" + r"$m=663$; ILG $r=1$"])
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper left", borderaxespad=0.15, handlelength=1.7, labelspacing=0.3)

    notes = [
        "Exact counts; line step " + r"$r=1\to2$" + ".\n" + r"$q=n_2/n_1$; normalized by root step $n$.",
        "Representation growth only. Equal steps\ndo not imply equal expressivity.",
        "Dots: three runs; bars: medians.\nBoth methods separate both pairs.",
    ]
    for ax, note in zip(axes, notes):
        box = ax.get_position()
        fig.text(box.x0, 0.066, note, ha="left", va="bottom", fontsize=7.7, color="#444444", linespacing=1.3)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    fig.savefig(output_prefix.with_suffix(".png"), dpi=240)
    plt.close(fig)
    return {
        "pairs": len(pairs), "unique_degree_variances": [float(v) for v, _ in observed],
        "orders": orders,
        "median_seconds": {"original": [median(v) for v in times[0]], "complement": [median(v) for v in times[1]]},
        "outputs": [str(output_prefix.with_suffix(suffix)) for suffix in (".pdf", ".png")],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "publication" / "evidence")
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "publication" / "figures" / "line_depth_tradeoffs")
    args = parser.parse_args()
    print(json.dumps(draw_figure(args.evidence_dir, args.output_prefix), indent=2))


if __name__ == "__main__":
    main()
