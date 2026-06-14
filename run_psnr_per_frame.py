#!/usr/bin/env python3
"""Compute per-frame PSNR vs 'off' and write a PSNR benchmark CSV.

For each row in ray_budget_benchmark.csv, compares
  {method}_frame{N}.png  vs  off_frame{N}.png
and writes the PSNR as a new 'mean_psnr' column.

Usage:
    python3 run_psnr_per_frame.py
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent / "ray_budget_bench"
CSV_IN = BENCH_DIR / "ray_budget_benchmark.csv"
CSV_OUT = BENCH_DIR / "ray_budget_benchmark_psnr.csv"


def load_image(path):
    """Load PNG as float32 HxWx3 in [0,1]."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(ref, test):
    """Compute PSNR in dB for images normalized to [0,1]."""
    mse = np.mean((ref - test) ** 2)
    if mse == 0.0:
        return float("inf")
    return -10.0 * np.log10(mse)


def format_psnr(value):
    return "inf" if np.isinf(value) else f"{value:.6f}"


def main():
    with open(CSV_IN, newline="") as f:
        reader = csv.DictReader(f)
        in_fields = reader.fieldnames
        rows = list(reader)

    out_fields = list(in_fields)
    if "mean_psnr" not in out_fields:
        out_fields.append("mean_psnr")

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
            row["mean_psnr"] = ""
            continue

        test = load_image(test_path)
        mean_psnr = psnr(off_final, test)
        row["mean_psnr"] = format_psnr(mean_psnr)
        print(f"  {method} frame {frame}: PSNR = {format_psnr(mean_psnr)}")

    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nUpdated: {CSV_OUT}")


if __name__ == "__main__":
    main()