#!/usr/bin/env python3
"""Render resource counts and labeled bounds; no running-time curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext, LogLocator

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "publication/evidence/complexity_tradeoff_v1.json"
    )
    parser.add_argument(
        "--output-prefix", type=Path, default=Path(__file__).parent / "resource_tradeoff"
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    navy, gray = "#245570", "#969B9F"
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.6), gridspec_kw={"wspace": 0.55})
    ax = axes[0]
    x = np.arange(2)
    state = [w["top_over_root_4wl_state_ratio"] for w in data["witnesses"]]
    messages = [w["top_over_root_4wl_message_ratio"] for w in data["witnesses"]]
    a = ax.bar(x - 0.18, state, width=0.34, color=navy, label="Stored states")
    b = ax.bar(x + 0.18, messages, width=0.34, color=gray, label="Message visits")
    ax.bar_label(a, fmt="%.2f", padding=3, fontsize=7)
    ax.bar_label(b, fmt="%.2f", padding=3, fontsize=7)
    ax.axhline(1, color="#333333", linewidth=0.8, linestyle="--", zorder=0)
    ax.text(1.39, 1.06, "root 4-WL", ha="right", fontsize=6.5)
    ax.set_xticks(x, ["Rook / Shrikhande\nline depth 1", r"CFI($K_4$)" + "\nline depth 2"])
    ax.set_ylim(0, 3.55)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("Line pair / root 4-WL")
    ax.set_title("A  Exact separating witnesses", loc="left", fontweight="bold", pad=11)
    ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.2)

    ax = axes[1]
    summary = [row for row in data["brec_structural_census"]["summary"] if row["category"] == "all"]
    x = np.arange(len(summary))
    a = ax.bar(
        x - 0.18,
        [r["fewer_states"] / r["pairs_with_both_orders"] * 100 for r in summary],
        width=0.34,
        color=navy,
    )
    b = ax.bar(
        x + 0.18,
        [r["fewer_messages"] / r["pairs_with_both_orders"] * 100 for r in summary],
        width=0.34,
        color=gray,
    )
    for bars, key in [(a, "fewer_states"), (b, "fewer_messages")]:
        ax.bar_label(bars, labels=[str(r[key]) for r in summary], padding=3, fontsize=7)
    ax.set_xticks(x, ["1", "2", "3"])
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Line depth")
    ax.set_ylabel("Pairs below root 4-WL cost (%)")
    ax.set_title("B  BREC structural census", loc="left", fontweight="bold", pad=11)
    ax.text(
        0.02, 0.96, "400 pairs; labels give counts", transform=ax.transAxes, fontsize=6.7, va="top"
    )

    ax = axes[2]
    styles = [(navy, "-"), ("#5C7D90", "--"), (gray, ":")]
    for row, (color, linestyle) in zip(data["regular_growth"], styles, strict=True):
        levels = row["levels"][:7]
        ax.plot(
            [r["depth"] for r in levels],
            [r["persistent_states_per_color_array"] for r in levels],
            color=color,
            linestyle=linestyle,
            linewidth=1.5,
            label=rf"$\Delta={row['root_degree']}$",
        )
    ax.set_yscale("log")
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Line depth\n(analytic bound; n = 16)")
    ax.set_ylabel("Explicit pair-state upper bound")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_ylim(1e2, 1e23)
    ax.set_title("C  Maximum-degree bounds", loc="left", fontweight="bold", pad=11)
    ax.legend(frameon=False, loc="upper left", handlelength=2)
    for ax in axes:
        ax.grid(axis="y", linewidth=0.45, alpha=0.16)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.25)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
