#!/usr/bin/env python3
"""Stacked bar chart of animation update times vs macrocell resolution.

Usage:
    python plot_timing.py memory_updates.csv
"""

import sys
import csv
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

SET1 = plt.cm.Set1.colors

# CSV metric name -> (legend label, color)  — bottom to top stacking order
METRICS = [
    ("OptiX BVH build (ms)",   "OptiX GAS build",     SET1[2]),
    ("Majorant update (ms)",    "Majorant update",     SET1[1]),
    ("Grid reset-to-time (ms)", "Working grid lerp.",  SET1[0]),
]


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    rows = load_csv(csv_path)

    # Group average values by (grid_res, metric)
    data = defaultdict(dict)
    for r in rows:
        grid_res = int(r["Grid res"].strip())
        metric = r["metric"].strip() if "metric" in r else r[" metric"].strip()
        avg_val = float(r["average"])
        data[grid_res][metric] = avg_val

    grid_sizes = sorted(data.keys())

    # Build arrays bottom to top
    ys = []
    for csv_metric, _, _ in METRICS:
        ys.append(np.array([data[g].get(csv_metric, 0.0) for g in grid_sizes]))

    # Use log2 positions for bar placement
    log_positions = np.log2(grid_sizes)
    # Bar width proportional to log spacing
    if len(log_positions) > 1:
        min_gap = np.min(np.diff(log_positions))
        bar_width = min_gap * 0.7
    else:
        bar_width = 0.5

    # Two-panel layout: main (log scale, ms) on left, percentage on right
    fig, (ax, ax_pct) = plt.subplots(1, 2, figsize=(13.68, 6.48),
                                      gridspec_kw={"width_ratios": [3, 2]})

    # --- Main plot (log scale, absolute ms) ---
    cumulative = np.zeros(len(grid_sizes))
    handles, labels = [], []
    for i, (_, label, color) in enumerate(METRICS):
        bars = ax.bar(log_positions, ys[i], width=bar_width, bottom=cumulative,
                      color=color, alpha=0.85, edgecolor="white", linewidth=0.5,
                      label=label)
        handles.append(bars)
        labels.append(label)
        cumulative = cumulative + ys[i]

    ax.plot(log_positions, cumulative, color="black", linewidth=2.0, marker="o",
            markersize=5, zorder=5, label="Total")

    ax.set_xticks(log_positions)
    ax.set_xticklabels([str(g) for g in grid_sizes])
    ax.set_xlabel("Macrocell Resolution", fontsize=24)
    ax.set_ylabel("Update Times (ms)", fontsize=24)
    ax.set_title("Animation Update Times", fontsize=30)
    ax.tick_params(axis="both", labelsize=21)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=18, loc="upper left")

    # --- Percentage panel (linear scale) ---
    # Compute percentages per grid size
    totals = cumulative.copy()
    totals[totals == 0] = 1.0  # avoid division by zero
    pct_ys = [y / totals * 100.0 for y in ys]

    x_lin = np.arange(len(grid_sizes))
    pct_bar_width = 0.6

    cum_pct = np.zeros(len(grid_sizes))
    for i, (_, label, color) in enumerate(METRICS):
        ax_pct.bar(x_lin, pct_ys[i], width=pct_bar_width, bottom=cum_pct,
                   color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        # Label segments that are large enough
        for j in range(len(grid_sizes)):
            if pct_ys[i][j] > 5:
                ax_pct.text(x_lin[j], cum_pct[j] + pct_ys[i][j] / 2,
                            f"{pct_ys[i][j]:.0f}%", ha="center", va="center",
                            fontsize=12, fontweight="bold")
        cum_pct = cum_pct + pct_ys[i]

    ax_pct.set_xticks(x_lin)
    ax_pct.set_xticklabels([str(g) for g in grid_sizes])
    ax_pct.set_xlabel("Macrocell Resolution", fontsize=24)
    ax_pct.set_ylabel("Relative times to total (%)", fontsize=24)
    ax_pct.set_title("Cost Breakdown", fontsize=30)
    ax_pct.tick_params(axis="both", labelsize=21)
    ax_pct.set_ylim(0, 105)
    ax_pct.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(pad=0.3, w_pad=2.0)

    pdf_path = csv_path.parent / "animation_update_time.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
