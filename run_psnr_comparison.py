#!/usr/bin/env python3
"""Compare each ray-budgeting strategy's final snapshot against 'off' using PSNR.

Writes mean PSNR per method to ray_budget_bench/psnr_comparison.csv.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent / "ray_budget_bench"
REFERENCE = BENCH_DIR / "off.png"

METHODS = [
    "var-thre_0.75_5",
    "var-thre_0.40_5",
    "stbn-thre_0.75",
    "stbn-thre_0.40",
    "var-stbn_0.75_0.50",
    "var-stbn_0.40_0.50",
    "quant-stbn_0.75_0.50",
    "quant-stbn_0.40_0.50",
]


def load_image(path):
    """Load PNG as float32 HxWx3 array in [0,1]."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


def psnr(ref, test):
    """Compute PSNR in dB for images normalized to [0,1]."""
    mse = np.mean((ref - test) ** 2)
    if mse == 0.0:
        return float("inf")
    return -10.0 * np.log10(mse)


def format_psnr(value):
    return "inf" if np.isinf(value) else f"{value:.6f}"


def main():
    if not REFERENCE.exists():
        print(f"Reference image not found: {REFERENCE}")
        return

    ref = load_image(REFERENCE)
    csv_path = BENCH_DIR / "psnr_comparison.csv"
    fields = ["budget_method", "mean_psnr"]

    rows = []
    for method in METHODS:
        test_path = BENCH_DIR / f"{method}.png"
        if not test_path.exists():
            print(f"  SKIP {method} — file not found")
            continue

        test = load_image(test_path)
        mean_psnr = psnr(ref, test)
        print(f"  {method}: mean PSNR = {format_psnr(mean_psnr)}")
        rows.append({"budget_method": method, "mean_psnr": format_psnr(mean_psnr)})

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()