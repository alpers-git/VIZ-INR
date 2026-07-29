#!/usr/bin/env python3
"""Compute PSNR difference of each S05_700 homogeneity benchmark snapshot vs baseline.

Adds a 'mean_psnr' column to homogeneity_bench/homogeneity_bench_s05_psnr.csv.

Usage:
    .venv/bin/python run_psnr_homogeneity_s05.py
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent / "homogeneity_bench"
CSV_PATH = BENCH_DIR / "homogeneity_bench_s05.csv"
CSV_OUT = BENCH_DIR / "homogeneity_bench_s05_psnr.csv"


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
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        in_fields = reader.fieldnames
        rows = list(reader)

    out_fields = list(in_fields)
    if "mean_psnr" not in out_fields:
        out_fields.append("mean_psnr")

    ref_path = BENCH_DIR / "s05_baseline.png"
    if not ref_path.exists():
        print(f"Error: baseline image not found: {ref_path}")
        return
    ref = load_image(ref_path)

    for row in rows:
        snap = row["snapshot"]

        if snap == "s05_baseline.png":
            row["mean_psnr"] = "inf"
            print(f"  s05_baseline: PSNR = inf")
            continue

        test_path = BENCH_DIR / snap
        if not test_path.exists():
            print(f"  SKIP {snap} — file not found")
            row["mean_psnr"] = ""
            continue

        test = load_image(test_path)
        mean_psnr = psnr(ref, test)
        row["mean_psnr"] = format_psnr(mean_psnr)
        print(f"  {snap}: PSNR = {format_psnr(mean_psnr)}")

    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nUpdated: {CSV_OUT}")


if __name__ == "__main__":
    main()