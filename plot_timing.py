#!/usr/bin/env python3
"""Stacked area chart of animation update times vs macrocell resolution.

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
    ("Grid reset-to-time (ms)", "Working grid lerp.",  SET1[0]),
    ("Majorant update (ms)",    "Majorant update",     SET1[1]),
    ("OptiX BVH build (ms)",   "OptiX GAS build",     SET1[2]),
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
    x = np.array(grid_sizes)

    # Build stacked arrays (top to bottom: reverse order so largest is on bottom)
    ys = []
    for csv_metric, _, _ in reversed(METRICS):
        ys.append(np.array([data[g].get(csv_metric, 0.0) for g in grid_sizes]))

    # Cumulative sums for stacking
    reversed_metrics = list(reversed(METRICS))

    def draw_stacked(ax, x, ys, reversed_metrics, lw=2.0):
        cumulative = np.zeros(len(x))
        handles, labels = [], []
        for i, (_, label, color) in enumerate(reversed_metrics):
            y = ys[i]
            ax.fill_between(x, cumulative, cumulative + y, color=color, alpha=0.4)
            h, = ax.plot(x, cumulative + y, color=color, linestyle="-", linewidth=lw)
            handles.append(h)
            labels.append(label)
            cumulative = cumulative + y
        return handles, labels, cumulative

    # Zoom region in data coordinates
    zoom_x_min, zoom_x_max = 167, 182
    zoom_y_min, zoom_y_max = 26, 32

    # Compute visual aspect ratio of the zoom box on the main plot (log2 x-axis)
    import math
    log2_span_zoom = math.log2(zoom_x_max) - math.log2(zoom_x_min)
    log2_span_full = math.log2(x[-1]) - math.log2(x[0])
    y_span_full = 60.0  # approximate full y range
    # Fraction of main axes occupied by the rectangle
    fx = log2_span_zoom / log2_span_full
    fy = (zoom_y_max - zoom_y_min) / y_span_full
    # width_ratio for zoom so its axes aspect matches the rectangle
    # main_w / zoom_w = main_ratio / zoom_ratio, and we want zoom_w/zoom_h = fx*main_w / (fy*main_h)
    # With figsize (W, H) and ratios [R, r]: main_w ~ W*R/(R+r), zoom_w ~ W*r/(R+r), both height H
    # We want zoom_w / H = (fx * main_w) / (fy * H)  =>  r/(R+r) = fx/fy * R/(R+r)  =>  r = fx/fy * R
    main_ratio = 4.0
    zoom_ratio = (fx / fy) * main_ratio

    # --- Main plot + zoom inset side by side ---
    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6),
                                            gridspec_kw={"width_ratios": [main_ratio, zoom_ratio]})

    # Main plot
    handles, labels, _ = draw_stacked(ax_main, x, ys, reversed_metrics)

    ax_main.set_xlabel("Macrocell Resolution", fontsize=24)
    ax_main.set_ylabel("Update Times (ms)", fontsize=24)
    ax_main.set_title("Animation Update Times", fontsize=30)
    ax_main.tick_params(axis="both", labelsize=21)
    ax_main.set_xscale("log", base=2)
    ax_main.set_xticks(grid_sizes)
    ax_main.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_main.set_ylim(bottom=0)
    ax_main.set_xlim(x[0], x[-1])
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(handles, labels, fontsize=18, loc="upper left")

    # Draw highlight rectangle on main plot
    rect = plt.Rectangle((zoom_x_min, zoom_y_min),
                          zoom_x_max - zoom_x_min, zoom_y_max - zoom_y_min,
                          linewidth=2, edgecolor="gray", facecolor="yellow", alpha=0.15,
                          zorder=5)
    ax_main.add_patch(rect)
    rect_border = plt.Rectangle((zoom_x_min, zoom_y_min),
                                zoom_x_max - zoom_x_min, zoom_y_max - zoom_y_min,
                                linewidth=2, edgecolor="gray", facecolor="none",
                                linestyle="--", zorder=6)
    ax_main.add_patch(rect_border)

    # Zoom subplot
    draw_stacked(ax_zoom, x, ys, reversed_metrics, lw=2.0)

    ax_zoom.set_xscale("log", base=2)
    ax_zoom.set_xlim(zoom_x_min, zoom_x_max)
    ax_zoom.set_ylim(zoom_y_min, zoom_y_max)
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    ax_zoom.set_xlabel("")
    ax_zoom.set_ylabel("")
    ax_zoom.grid(True, alpha=0.3)
    for spine in ax_zoom.spines.values():
        spine.set_linestyle("--")
        spine.set_edgecolor("gray")
        spine.set_linewidth(2)

    fig.tight_layout()

    pdf_path = csv_path.parent / "animation_update_time.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
