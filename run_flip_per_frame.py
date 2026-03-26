#!/usr/bin/env python3
"""Compute per-frame FLIP difference vs 'off' and append to the benchmark CSV.

For each row in ray_budget_benchmark.csv, compares
  {method}_frame{N}.png  vs  off_frame{N}.png
and writes the mean FLIP error as a new 'mean_flip' column.
'off' rows get 0.0 (compared to themselves).

Usage:
    python3 run_flip_per_frame.py
"""

import csv
import numpy as np
from PIL import Image
from pathlib import Path
import flip_evaluator

BENCH_DIR = Path(__file__).resolve().parent / "ray_budget_bench"
CSV_IN = BENCH_DIR / "ray_budget_benchmark.csv"
CSV_OUT = BENCH_DIR / "ray_budget_benchmark.csv"  # overwrite in place


def load_image(path):
    """Load PNG as float32 HxWx3 in [0,1]."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def main():
    with open(CSV_IN, newline="") as f:
        reader = csv.DictReader(f)
        in_fields = reader.fieldnames
        rows = list(reader)

    # Add mean_flip column if not present
    out_fields = list(in_fields)
    if "mean_flip" not in out_fields:
        out_fields.append("mean_flip")

    # Load off_frame400 as the reference (converged enough, before timing noise)
    off_ref_path = BENCH_DIR / "off_frame400.png"
    if not off_ref_path.exists():
        print(f"Error: reference image not found: {off_ref_path}")
        return
    off_final = load_image(off_ref_path)

    for row in rows:
        method = row["budget_method"]
        frame = row["frame"]

        test_path = BENCH_DIR / f"{method}_frame{frame}.png"

        if not test_path.exists():
            print(f"  SKIP {method} frame {frame} — file not found")
            row["mean_flip"] = ""
            continue

        test = load_image(test_path)
        _, mean_flip, _ = flip_evaluator.evaluate(off_final, test, "LDR")
        row["mean_flip"] = f"{mean_flip:.6f}"
        print(f"  {method} frame {frame}: FLIP = {mean_flip:.6f}")

    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nUpdated: {CSV_OUT}")


if __name__ == "__main__":
    main()
