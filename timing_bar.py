#!/usr/bin/env python3
"""Generate a vertical stacked bar showing proportional timing breakdown."""

import sys, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties, fontManager

COLORS = ["#b5c6d6", "#2e5797", "#a02921", "#f7d254"]
LABELS = ["init.", "traverse", "INR eval", "finalize"]

FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "RobotoCondensed.ttf")

def main():
    if len(sys.argv) != 5:
        print(f"Usage: {sys.argv[0]} <init_ms> <traverse_ms> <inr_ms> <finalize_ms>")
        sys.exit(1)

    fontManager.addfont(FONT_PATH)
    fp = FontProperties(fname=FONT_PATH)
    plt.rcParams["font.family"] = fp.get_name()

    times = [float(v) for v in sys.argv[1:]]
    total = sum(times)

    fig, ax = plt.subplots(figsize=(2.2, 5))
    fig.subplots_adjust(left=0.01, right=0.60, top=0.95, bottom=0.02)

    MIN_FRAC = 0.035  # minimum visible fraction for tiny segments
    fracs = [t / total for t in times]
    # inflate tiny segments, shrink others proportionally
    need = sum(max(0, MIN_FRAC - f) for f in fracs)
    donors = sum(f for f in fracs if f > MIN_FRAC)
    display = []
    for f in fracs:
        if f < MIN_FRAC:
            display.append(MIN_FRAC)
        else:
            display.append(f - f / donors * need)

    y = 0.0
    for t, h, c, l in zip(times, display, COLORS, LABELS):
        ax.bar(0, h, bottom=y, color=c, width=0.76,
               edgecolor="black", linewidth=0.25)
        if h > 0.03:
            ax.text(0, y + h / 2, f"{t:.2f} ms", ha="center", va="center",
                    fontsize=16, color="white" if c in ("#2e5797", "#a02921") else "black")
        y += h

    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(1, 0)
    ax.axis("off")
    # fig.suptitle("Per Stage Timings", fontsize=22, x=0.02, y=1.01, ha="left")

    # side line with embedded total label
    bar_left = -0.345
    line_x = bar_left - 0.22
    ax.plot([line_x, line_x], [0, 1], color="black", linewidth=1.5,
            clip_on=False, zorder=0)
    ax.text(line_x, 0.5, f" total: {total:.2f} ms ",
            ha="center", va="center", fontsize=21, rotation=90,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))

    # title text rotated -90 (top to bottom) in the top-right empty space
    ax.text(0.50, 0.02, "Cost per-stage", ha="left", va="top",
            fontsize=31, rotation=-90, clip_on=False)

    legend = [mpatches.Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)]
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.75, 0.0),
              fontsize=21, frameon=False,
              handlelength=1.0, handleheight=1.0, handletextpad=0.3)

    plt.savefig("stage_timings.pdf", bbox_inches="tight")
    plt.savefig("stage_timings.png", bbox_inches="tight", dpi=200)
    print(f"Saved stage_timings.pdf/png  (total={total:.2f} ms)")

if __name__ == "__main__":
    main()
