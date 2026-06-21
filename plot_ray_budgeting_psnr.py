#!/usr/bin/env python3
"""Plot time vs image convergence (PSNR) from ray budgeting benchmark CSV.

PSNR variant of plot_ray_budgeting.py. Same logic/style; reads the 'mean_psnr'
column instead of 'mean_flip'. PSNR is higher-is-better, so the legend sits in
the lower-right (where the converged, high-PSNR curves leave empty space)
instead of the upper-right.

Usage:
    python plot_ray_budgeting_psnr.py ray_budgeting_bench/ray_budgeting_bench_psnr.csv
"""

import sys
import csv
import math
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict, OrderedDict

SET1 = plt.cm.Set1.colors
LW = 3.0 * 1.25  # 1.25x line thickness

# Strategy display names and parameter labels
STRATEGY_INFO = OrderedDict([
    ("var-thre",   {"title": "Res. Histogram",     "p1": r"$\rho$", "p2": r"skip$_i$"}),
    ("stbn-thre",  {"title": "STBN Thresholding",  "p1": r"$\rho$", "p2": None}),
    ("var-stbn",   {"title": "Res. Weighted STBN",  "p1": r"$\rho$", "p2": r"$\alpha$"}),
    ("quant-stbn", {"title": "Quant.-STBN",         "p1": r"$\rho$", "p2": r"$\alpha$"}),
])


def parse_method(name):
    """Split 'strategy_p1_p2' into (strategy, [p1, p2])."""
    parts = name.split("_")
    for i, p in enumerate(parts):
        try:
            float(p)
            return "_".join(parts[:i]), parts[i:]
        except ValueError:
            continue
    return name, []


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <csv_file>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    rows = load_csv(csv_path)

    # Group time series by budget_method
    series = defaultdict(lambda: ([], []))
    for r in rows:
        method = r["budget_method"].strip()
        raw = (r.get("mean_psnr") or "").strip()
        if not raw:
            continue
        psnr = float(raw)            # parses "inf" -> math.inf
        if not math.isfinite(psnr):  # skip self-reference (frame == reference)
            continue
        t = float(r["estimated_elapsed_s"])
        series[method][0].append(t)
        series[method][1].append(psnr)

    for key in series:
        ts, ps = series[key]
        paired = sorted(zip(ts, ps))
        series[key] = ([p[0] for p in paired], [p[1] for p in paired])

    # Group methods by strategy
    strategy_methods = defaultdict(list)
    for method in series:
        if method == "off":
            continue
        strategy, params = parse_method(method)
        if strategy in STRATEGY_INFO:
            strategy_methods[strategy].append((method, params))

    # Sort methods within each strategy by params
    for s in strategy_methods:
        strategy_methods[s].sort(key=lambda x: x[1])

    # Shared axis limits
    all_times = [t for m in series.values() for t in m[0]]
    all_psnr = [p for m in series.values() for p in m[1]]
    t_max = max(all_times)
    step = 2.0
    xticks = np.arange(0, t_max + step, step)
    y_max = max(all_psnr) * 1.05

    # --- One separate PDF per strategy ---
    for strategy, info in STRATEGY_INFO.items():
        methods = strategy_methods.get(strategy, [])

        fig, ax = plt.subplots(figsize=(7, 7))

        # Discover unique p1 and p2 values
        p1_vals = sorted(set(p[0] for _, p in methods))
        p2_vals = sorted(set(p[1] for _, p in methods if len(p) > 1))

        # Assign colors to p1, linestyles to p2
        p1_colors = {v: SET1[i] for i, v in enumerate(p1_vals)}
        if p2_vals:
            p2_styles = {p2_vals[0]: "-", p2_vals[1]: "--"} if len(p2_vals) >= 2 else {p2_vals[0]: "-"}
        else:
            p2_styles = {}

        # Baseline
        if "off" in series:
            ts, ps = series["off"]
            ax.plot(ts, ps, color="black", linestyle="-", linewidth=LW,
                    label="No budgeting")

        # Plot each method
        for method, params in methods:
            if method not in series:
                continue
            ts, ps = series[method]
            p1 = params[0]
            p2 = params[1] if len(params) > 1 else None

            color = p1_colors[p1]
            ls = p2_styles.get(p2, "-") if p2 else "-"
            alpha = 0.75 if ls == "-" else 1.0

            # Build label
            label = f"{info['p1']}={p1}"
            if p2 is not None and info["p2"]:
                label += f", {info['p2']}={p2}"

            ax.plot(ts, ps, color=color, linestyle=ls, linewidth=LW,
                    alpha=alpha, label=label)

        ax.set_title(info["title"], fontsize=40)
        ax.set_xlabel("Time (s)", fontsize=24)
        ax.set_ylabel("Mean PSNR (dB)", fontsize=24)
        ax.tick_params(axis="both", labelsize=21)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(xticks)
        ax.set_xlim(0, xticks[-1])
        ax.set_ylim(0, y_max)
        ax.legend(fontsize=22, loc="lower right")

        fig.tight_layout()

        pdf_path = csv_path.parent / f"ray_budgeting_psnr_{strategy}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()
