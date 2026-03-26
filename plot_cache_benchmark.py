#!/usr/bin/env python3
"""Plot cache benchmark: lazy cache vs no cache convergence over frames.

Usage:
    python plot_cache_benchmark.py renderer/cache_benchmark.csv
"""

import sys
import csv
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from pathlib import Path

SET1 = plt.cm.Set1.colors
LW = 5.4
MS = 9

METHOD_STYLE = {
    "cache_lazy_400": ("Lazy Cache",  SET1[0], "-"),
    "cache_none":     ("No Cache",    SET1[1], "-"),
}

PLOT_ORDER = ["cache_lazy_400", "cache_none"]


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    rows = load_csv(csv_path)

    # Group time series by cache_mode
    # Estimate elapsed seconds: (frame + 1) * avg_frame_time_ms / 1000
    series = {}
    for r in rows:
        mode = r["cache_mode"].strip()
        if mode not in series:
            series[mode] = ([], [])
        frame = int(r["frame"])
        avg_ft = float(r["avg_frame_time_ms"])
        elapsed_s = (frame + 1) * avg_ft / 1000.0
        series[mode][0].append(elapsed_s)
        series[mode][1].append(float(r["avg_fps"]))

    fig, ax = plt.subplots(figsize=(7, 7))

    for mode in PLOT_ORDER:
        if mode not in series:
            continue
        label, color, ls = METHOD_STYLE[mode]
        frames, fps = series[mode]
        ax.plot(frames, fps, color=color, linestyle=ls, linewidth=LW,
                marker="o", markersize=MS, label=label)

    # Clip x-axis to lazy cache's run time, starting at 0
    if "cache_lazy_400" in series:
        ax.set_xlim(0, series["cache_lazy_400"][0][-1])

    ax.set_xlabel("Time (s)", fontsize=24)
    ax.set_ylabel("Frames Per Second (FPS)", fontsize=24)
    ax.set_title("Cache Benchmark", fontsize=40)
    ax.tick_params(axis="both", labelsize=21)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=22, loc="center right")

    fig.tight_layout()

    pdf_path = csv_path.parent / "cache_benchmark.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
