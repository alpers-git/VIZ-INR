#!/usr/bin/env python3
"""Compute FLIP difference of each cylinder homogeneity benchmark snapshot vs baseline.

Adds a 'mean_flip' column to homogeneity_bench/homogeneity_bench_cylinder.csv.

Usage:
    .venv/bin/python run_flip_homogeneity_cylinder.py
"""

import csv
import numpy as np
from PIL import Image
from pathlib import Path
import flip_evaluator

BENCH_DIR = Path(__file__).resolve().parent / "homogeneity_bench"
CSV_PATH = BENCH_DIR / "homogeneity_bench_cylinder.csv"


def load_image(path):
    """Load PNG as float32 HxWx3 in [0,1]."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def main():
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        in_fields = reader.fieldnames
        rows = list(reader)

    out_fields = list(in_fields)
    if "mean_flip" not in out_fields:
        out_fields.append("mean_flip")

    ref_path = BENCH_DIR / "cylinder_baseline.png"
    if not ref_path.exists():
        print(f"Error: baseline image not found: {ref_path}")
        return
    ref = load_image(ref_path)

    for row in rows:
        snap = row["snapshot"]

        if snap == "cylinder_baseline.png":
            row["mean_flip"] = "0.0"
            print(f"  cylinder_baseline: FLIP = 0.0")
            continue

        test_path = BENCH_DIR / snap
        if not test_path.exists():
            print(f"  SKIP {snap} — file not found")
            row["mean_flip"] = ""
            continue

        test = load_image(test_path)
        _, mean_flip, _ = flip_evaluator.evaluate(ref, test, "LDR")
        row["mean_flip"] = f"{mean_flip:.6f}"
        print(f"  {snap}: FLIP = {mean_flip:.6f}")

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nUpdated: {CSV_PATH}")


if __name__ == "__main__":
    main()
