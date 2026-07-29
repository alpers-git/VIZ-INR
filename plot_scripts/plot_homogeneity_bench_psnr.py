#!/usr/bin/env python3
"""Plot dual-axis line chart of FPS and image quality vs threshold.

PSNR variant of plot_homogeneity_bench.py. Same dual-axis drawer; the right
Y-axis shows PSNR (dB) instead of (1 - mean_flip).

Filters to a single falloff value (delta=0.005757) and plots:
  - Left Y-axis:  FPS
  - Right Y-axis: PSNR (dB)

Usage:
    python plot_homogeneity_bench_psnr.py homogenity_bench/homogeneity_bench_s05.csv
"""

import sys
import csv
import math
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

FALLOFF_FILTER = 0.005757
SET1 = plt.cm.Set1.colors
LW = 3.0


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    rows = load_csv(csv_path)

    # Separate baseline and filtered sweep rows
    baseline = None
    sweep = []
    for r in rows:
        if "baseline" in r["label"]:
            baseline = r
        elif abs(float(r["falloff"]) - FALLOFF_FILTER) < 1e-8:
            sweep.append(r)

    # Sort by threshold
    sweep.sort(key=lambda r: float(r["threshold"]))

    thresholds = [float(r["threshold"]) for r in sweep]
    fps_vals   = [float(r["fps"])       for r in sweep]
    qual_vals  = [float(r["mean_psnr"]) for r in sweep]

    baseline_fps  = float(baseline["fps"]) if baseline else None
    baseline_qual = float(baseline["mean_psnr"]) if baseline else None

    # ── Plot ───────────────────────────────────────────────────────────────
    fig, ax_fps = plt.subplots(figsize=(8, 8))
    ax_qual = ax_fps.twinx()

    color_fps  = SET1[0]
    color_qual = SET1[1]

    # FPS line
    ax_fps.plot(thresholds, fps_vals, color=color_fps, linewidth=LW,
                marker="o", markersize=8, label="FPS")

    # Quality line
    ax_qual.plot(thresholds, qual_vals, color=color_qual, linewidth=LW,
                 marker="s", markersize=8, label="PSNR")

    # Baseline reference lines
    if baseline_fps is not None:
        ax_fps.axhline(y=baseline_fps, color=color_fps, linewidth=3.5,
                       linestyle="--", alpha=0.6, label=f"Base l. ({baseline_fps:.1f})")
    # Baseline PSNR is infinite (reference vs itself) — no meaningful line to draw.
    if baseline_qual is not None and math.isfinite(baseline_qual):
        ax_qual.axhline(y=baseline_qual, color=color_qual, linewidth=3.5,
                        linestyle="--", alpha=0.6,
                        label=f"Base l. ({baseline_qual:.1f})")

    # Axes labels and styling
    ax_fps.set_xlabel(r"Threshold ($\varepsilon$)", fontsize=20)
    ax_fps.set_ylabel("FPS", fontsize=20, color=color_fps)
    ax_qual.set_ylabel("PSNR (dB)", fontsize=20, color=color_qual)

    ax_fps.tick_params(axis="y", labelcolor=color_fps, labelsize=14)
    ax_fps.tick_params(axis="x", labelsize=14)
    ax_qual.tick_params(axis="y", labelcolor=color_qual, labelsize=14)

    ax_fps.set_title("Homog.-Based Query Pruning", fontsize=24)
    ax_fps.grid(True, alpha=0.3)

    # Combined legend
    lines_fps, labels_fps   = ax_fps.get_legend_handles_labels()
    lines_qual, labels_qual = ax_qual.get_legend_handles_labels()
    ax_fps.legend(lines_fps + lines_qual, labels_fps + labels_qual,
                  fontsize=21, loc="center left",
                  bbox_to_anchor=(-0.01, 0.40))

    fig.tight_layout()

    pdf_path = csv_path.parent / "homogeneity_dual_axis_psnr.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
