#!/usr/bin/env python3
"""Plot macrocell resolution vs FPS from benchmark CSV files.

Usage:
    python plot_benchmark.py performance_bench/S03_001_benchmark.csv [more csvs...]
"""

import sys
import csv
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from pathlib import Path

# Set1 colormap colors (matching matplotlib Set1)
SET1 = plt.cm.Set1.colors

# method key -> (legend label, color index, linestyle)
METHOD_STYLE = {
    ("rt_wavefront", False): ("RT core wavefront d. tracker",              SET1[0], "-"),
    ("rt_wavefront", True):  ("RT core wavefront d. tracker w\\ shdw.",    SET1[0], (0, (5, 3))),
    ("wavefront",    False): ("Wavefront d. tracker",                      SET1[1], "-"),
    ("tracker",      False): (u"Na\u00efve d. tracker",                    SET1[2], "-"),
    ("marcher",      False): ("Ray marcher",                               SET1[3], "-"),
}

PLOT_ORDER = [
    ("rt_wavefront", False),
    ("rt_wavefront", True),
    ("wavefront",    False),
    ("tracker",      False),
    ("marcher",      False),
]


def load_csv(path):
    """Return list of dicts from a benchmark CSV."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_dataset(csv_path):
    rows = load_csv(csv_path)
    dataset = rows[0]["dataset"]

    # Group data by (method, shadows)
    series = {}
    for r in rows:
        method = r["method"]
        shadow = r["shadows"] == "True"
        fps = float(r["fps"]) if r["fps"] else None
        mc = r["mc_size"]

        if fps is None:
            continue

        key = (method, shadow)
        if key not in series:
            series[key] = ([], [])

        if mc == "N/A":
            # marcher: no mc_size, plot as horizontal line later
            series[key] = (None, fps)
        else:
            series[key][0].append(int(mc))
            series[key][1].append(fps)

    # Sort each series by mc_size
    for key in series:
        if series[key][0] is not None:
            mc_vals, fps_vals = series[key]
            paired = sorted(zip(mc_vals, fps_vals))
            series[key] = ([p[0] for p in paired], [p[1] for p in paired])

    # Plot
    fig, ax = plt.subplots(figsize=(7, 7))

    handles = []
    labels = []
    for key in PLOT_ORDER:
        if key not in series:
            continue
        label, color, ls = METHOD_STYLE[key]
        data = series[key]

        if data[0] is None:
            h = ax.axhline(y=data[1], color=color, linestyle=ls, linewidth=5.4)
        else:
            mc_vals, fps_vals = data
            h, = ax.plot(mc_vals, fps_vals, color=color, linestyle=ls, linewidth=5.4,
                         marker="o", markersize=9)
        handles.append(h)
        labels.append(label)

    ax.set_xlabel("Macrocell Resolution", fontsize=24)
    ax.set_ylabel("Frames Per Second (FPS)", fontsize=24)
    ax.set_title(dataset, fontsize=40)
    ax.tick_params(axis="both", labelsize=21)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64, 128, 256])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    pdf_path = csv_path.parent / f"{dataset}_fps_plot.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")

    return fig, handles, labels


def save_legend(handles, labels, out_dir):
    """Save a standalone horizontal legend bar as a separate PDF."""
    fig_leg, ax_leg = plt.subplots(figsize=(18, 0.8))
    ax_leg.axis("off")
    ax_leg.legend(handles, labels, fontsize=20, loc="center",
                  ncol=len(labels), columnspacing=1.5, handletextpad=0.5,
                  handlelength=3.0, frameon=False)
    fig_leg.tight_layout()
    pdf_path = out_dir / "legend.pdf"
    fig_leg.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")
    return fig_leg


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file> [csv_file ...]")
        sys.exit(1)

    last_handles, last_labels = None, None
    out_dir = None
    for arg in sys.argv[1:]:
        p = Path(arg)
        _, handles, labels = plot_dataset(p)
        last_handles, last_labels = handles, labels
        out_dir = p.parent

    if last_handles:
        save_legend(last_handles, last_labels, out_dir)

    plt.show()


if __name__ == "__main__":
    main()
