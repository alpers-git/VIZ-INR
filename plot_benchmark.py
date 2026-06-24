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
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

# Set1 colormap colors (matching matplotlib Set1)
SET1 = plt.cm.Set1.colors

# method key -> (legend label, color index, linestyle)
METHOD_STYLE = {
    ("rt_wavefront", False): ("RT core delta\ntracker (Ours)",              SET1[0], "-",  True),
    ("rt_wavefront", True):  ("RT core d. tracker\nw/ shdw. (Ours)",         SET1[0], (0, (5, 3)), True),
    ("wavefront",    False): ("Wavefront delta\ntracker (Ours)",            SET1[1], "-",  True),
    ("tracker",      False): (u"Na\u00efve delta tracker",                   SET1[2], "-",  False),
    ("marcher",      False): ("Ray marcher",                                SET1[3], "-",  False),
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

    # Collect global x-range from all non-flat series
    all_mc = []
    for key in series:
        if series[key][0] is not None:
            all_mc.extend(series[key][0])
    x_min = min(all_mc) if all_mc else 1
    x_max = max(all_mc) if all_mc else 256

    # Plot flat (horizontal) series first so other lines draw on top
    flat_handles = {}
    for key in PLOT_ORDER:
        if key not in series:
            continue
        data = series[key]
        label, color, ls, bold = METHOD_STYLE[key]
        is_hline = data[0] is None
        if not is_hline:
            fps_vals = data[1]
            fps_range = max(fps_vals) - min(fps_vals)
            fps_mean = sum(fps_vals) / len(fps_vals)
            is_flat = fps_range < fps_mean * 0.05 if fps_mean > 0 else True
        else:
            is_flat = False  # handled as hline
        if is_hline or is_flat:
            y = data[1] if is_hline else sum(data[1]) / len(data[1])
            mkr = None if is_hline else "o"
            ms = 0 if is_hline else 9
            h, = ax.plot([x_min, x_max], [y, y], color=color, linestyle=ls,
                         linewidth=5.4, marker=mkr, markersize=ms)
            flat_handles[key] = h

    # Plot non-flat series on top
    handles = []
    labels = []
    bold_flags = []
    for key in PLOT_ORDER:
        if key not in series:
            continue
        label, color, ls, bold = METHOD_STYLE[key]
        data = series[key]

        if key in flat_handles:
            h = flat_handles[key]
        else:
            mc_vals, fps_vals = data
            h, = ax.plot(mc_vals, fps_vals, color=color, linestyle=ls, linewidth=5.4,
                         marker="o", markersize=9)
        handles.append(h)
        labels.append(label)
        bold_flags.append(bold)

    ax.set_xlabel("Macrocell Resolution", fontsize=24)
    ax.set_ylabel("Frames Per Second (FPS)", fontsize=24)
    ax.set_title(dataset, fontsize=40)
    ax.tick_params(axis="both", labelsize=25.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64, 128, 256])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-4, 65)
    ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    pdf_path = csv_path.parent / f"{dataset}_fps_plot.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")

    return fig, handles, labels, bold_flags


def save_legend(handles, labels, bold_flags, out_dir):
    """Save a standalone horizontal legend (one long row) as a separate PDF."""
    n = len(labels)
    # Collapse multi-line labels to single lines so the strip reads lengthwise.
    flat_labels = [lbl.replace("\n", " ") for lbl in labels]
    fig_leg, ax_leg = plt.subplots(figsize=(4.5 * n, 1.0))
    ax_leg.axis("off")
    leg = ax_leg.legend(handles, flat_labels, fontsize=20, loc="center",
                        ncol=n, columnspacing=1.8, handletextpad=0.4,
                        handlelength=2.5, frameon=True, edgecolor="black",
                        fancybox=False, borderpad=0.4, labelspacing=0.4)
    leg.get_frame().set_linewidth(1.5)
    for text, bold in zip(leg.get_texts(), bold_flags):
        if bold:
            text.set_fontweight("bold")
    fig_leg.subplots_adjust(left=0, right=1)
    pdf_path = out_dir / "legend.pdf"
    fig_leg.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {pdf_path}")
    return fig_leg


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file> [csv_file ...]")
        sys.exit(1)

    last_handles, last_labels, last_bold = None, None, None
    out_dir = None
    for arg in sys.argv[1:]:
        p = Path(arg)
        _, handles, labels, bold_flags = plot_dataset(p)
        last_handles, last_labels, last_bold = handles, labels, bold_flags
        out_dir = p.parent

    if last_handles:
        save_legend(last_handles, last_labels, last_bold, out_dir)

    plt.show()


if __name__ == "__main__":
    main()
