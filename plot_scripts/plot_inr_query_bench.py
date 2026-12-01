#!/usr/bin/env python3
"""Bar chart: naive INR inference vs. GPU texture sampling (inr_query_bench raw CSV).

Usage: plot_inr_query_bench.py <raw.csv> [--out prefix] [--log]
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager

FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "RobotoCondensed.ttf")

BARS = [
    ("scalar_inr", "naive NN\ninference", "#df6826"),
    ("texture_fetch", "GPU texture\nsampling", "#bc4a72"),
]
INK = "#222222"
MUTED = "#6b6b6b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None, help="output prefix (default: next to CSV)")
    ap.add_argument("--log", action="store_true", help="log-scale y axis")
    args = ap.parse_args()

    if os.path.exists(FONT_PATH):
        fontManager.addfont(FONT_PATH)
        plt.rcParams["font.family"] = FontProperties(fname=FONT_PATH).get_name()

    df = pd.read_csv(args.csv)
    samples_per_trial = round((df["ms"] / df["ns_per_sample"]).median() * 1e6)
    stats = df.groupby("method")["ms"].agg(["mean", "std"])
    means = [stats.loc[m, "mean"] for m, _, _ in BARS]
    stds = [stats.loc[m, "std"] for m, _, _ in BARS]
    speedup = means[0] / means[1]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    x = np.arange(len(BARS))
    ax.bar(x, means, width=0.6, color=[c for _, _, c in BARS], zorder=2)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=1, capsize=4, zorder=3)

    for xi, m, s in zip(x, means, stds):
        label = f"{m:.0f} ms" if m >= 10 else f"{m:.2f} ms"
        y = m * 1.15 + s if args.log else m + s + max(means) * 0.015
        ax.text(xi, y, label, ha="center", va="bottom", fontsize=16, color=INK)

    ax.text(0.97, 0.62, f"≈{round(speedup, -2):.0f}× slower", transform=ax.transAxes,
            ha="right", va="center", fontsize=22, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in BARS], fontsize=15, color=INK)
    ax.set_ylabel(f"time per {samples_per_trial / 2**20:.0f}M random queries (ms)", fontsize=13, color=MUTED)
    if args.log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.12)
    ax.tick_params(axis="y", labelsize=12, colors=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)

    prefix = args.out or os.path.join(os.path.dirname(os.path.abspath(args.csv)),
                                      "inr_query_bar" + ("_log" if args.log else ""))
    fig.tight_layout()
    fig.savefig(prefix + ".pdf", bbox_inches="tight")
    fig.savefig(prefix + ".png", bbox_inches="tight", dpi=200)
    print(f"Saved {prefix}.pdf/png  (naive {means[0]:.2f} ms, texture {means[1]:.3f} ms, {speedup:.1f}x)")


if __name__ == "__main__":
    main()
