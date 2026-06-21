#!/usr/bin/env python3
"""Generate PSNR error heatmaps with the FLIP magma colormap.

Compares a reference against two test renders:
    1. groundTruth.png vs ghostPass.png
    2. groundTruth.png vs noGhostPass.png

For each pair this writes a per-pixel error heatmap coloured with the *same*
magma colormap the NVIDIA FLIP tool uses for its error maps (FLIP's
``applyMagma`` step maps the canonical magma LUT, which matplotlib also ships).

The heat value per pixel is the per-pixel mean-squared error across RGB — the
exact quantity whose spatial mean is the MSE inside PSNR, so the heatmaps are a
spatial decomposition of the reported PSNR. Both heatmaps share one colour
scale so ghostPass and noGhostPass are directly comparable. A vertical colorbar
legend is also written, and the per-pair PSNR plus the overall average PSNR are
printed and saved to a CSV.

Usage:
    python3 run_psnr_heatmap.py
    python3 run_psnr_heatmap.py --dir renderer/build --percentile 99.5
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Normalize

# The colormap FLIP applies to its error map (flip_evaluator's applyMagma).
MAGMA = colormaps["magma"]

DEFAULT_DIR = Path(__file__).resolve().parent / "renderer" / "build"

DEFAULT_REF = "groundTruth.png"
DEFAULT_TESTS = ["ghostPass.png", "noGhostPass.png"]


def load_image(path):
    """Load a PNG as a float32 HxWx3 array in [0, 1] (drops alpha)."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


def psnr_from_mse(mse):
    """PSNR in dB for images normalised to [0, 1] (MAX = 1)."""
    if mse <= 0.0:
        return float("inf")
    return -10.0 * np.log10(mse)


def per_pixel_error(ref, test):
    """Per-pixel mean-squared error across channels -> HxW float32."""
    return np.mean((ref - test) ** 2, axis=2)


def colorize(error, vmax):
    """Map an HxW error map through magma in [0, vmax] -> HxWx3 uint8."""
    norm = Normalize(vmin=0.0, vmax=vmax, clip=True)
    rgba = MAGMA(norm(error))
    return (rgba[..., :3] * 255.0 + 0.5).astype(np.uint8)


def save_legend(path, vmax, label="Per-pixel error (MSE)"):
    """Render a vertical magma colorbar legend from 0..vmax."""
    fig, ax = plt.subplots(figsize=(1.6, 5.0), dpi=150)
    fig.subplots_adjust(left=0.05, right=0.45, top=0.95, bottom=0.05)
    cb = matplotlib.colorbar.ColorbarBase(
        ax,
        cmap=MAGMA,
        norm=Normalize(vmin=0.0, vmax=vmax),
        orientation="vertical",
    )
    cb.set_label(label, fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", type=Path, default=DEFAULT_DIR,
        help="Directory holding the input PNGs and where outputs are written.",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output directory (defaults to --dir).",
    )
    parser.add_argument(
        "--percentile", type=float, default=99.5,
        help="Percentile of combined error used as the shared colour-scale max "
             "(clips hot outliers so maps stay readable; use 100 for true max).",
    )
    parser.add_argument(
        "--ref", default=DEFAULT_REF,
        help="Reference (ground truth) image; all tests compare against it.",
    )
    parser.add_argument(
        "--tests", nargs="+", default=DEFAULT_TESTS,
        help="Test images to compare against the reference.",
    )
    parser.add_argument(
        "--prefix", default="psnr_heatmap",
        help="Output filename prefix (so different runs don't overwrite).",
    )
    args = parser.parse_args()

    in_dir = args.dir
    out_dir = args.out or in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # (label, reference filename, test filename) built from CLI args.
    ref_name = args.ref
    comparisons = [(Path(t).stem, ref_name, t) for t in args.tests]

    # First pass: load images, compute error maps and PSNR for each pair.
    results = []  # (label, test_name, error_map, psnr)
    for label, ref_name, test_name in comparisons:
        ref_path = in_dir / ref_name
        test_path = in_dir / test_name
        if not ref_path.exists():
            print(f"  SKIP {label} — reference not found: {ref_path}")
            continue
        if not test_path.exists():
            print(f"  SKIP {label} — test not found: {test_path}")
            continue

        ref = load_image(ref_path)
        test = load_image(test_path)
        if ref.shape != test.shape:
            print(f"  SKIP {label} — shape mismatch {ref.shape} vs {test.shape}")
            continue

        err = per_pixel_error(ref, test)
        value = psnr_from_mse(float(err.mean()))
        results.append((label, test_name, err, value))
        shown = "inf" if np.isinf(value) else f"{value:.4f}"
        print(f"  {ref_name} vs {test_name}: PSNR = {shown} dB")

    if not results:
        print("No comparisons could be made.")
        return

    # Shared colour scale across both heatmaps so they are comparable.
    all_err = np.concatenate([r[2].ravel() for r in results])
    vmax = float(np.percentile(all_err, args.percentile))
    if vmax <= 0.0:
        vmax = float(all_err.max()) or 1e-12
    print(f"\nShared colour scale: [0, {vmax:.6e}] "
          f"(p{args.percentile:g} of combined per-pixel error)")

    # Second pass: write the magma heatmaps with the shared scale.
    for label, _test_name, err, _value in results:
        rgb = colorize(err, vmax)
        out_path = out_dir / f"{args.prefix}_{label}.png"
        Image.fromarray(rgb).save(out_path)
        print(f"  Saved {out_path}")

    legend_path = out_dir / f"{args.prefix}_legend.pdf"
    save_legend(legend_path, vmax)
    print(f"  Saved {legend_path}")

    # Overall average PSNR across both comparisons.
    finite = [v for *_, v in results if not np.isinf(v)]
    avg = sum(finite) / len(finite) if finite else float("inf")
    avg_shown = "inf" if np.isinf(avg) else f"{avg:.4f}"
    print(f"\nOverall average PSNR ({len(results)} comparisons): {avg_shown} dB")

    # CSV summary alongside the heatmaps.
    csv_path = out_dir / f"{args.prefix}_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["comparison", "reference", "test", "psnr_db"])
        for label, test_name, _err, value in results:
            v = "inf" if np.isinf(value) else f"{value:.6f}"
            writer.writerow([label, ref_name, test_name, v])
        writer.writerow(["average", "", "", avg_shown])
    print(f"  Saved {csv_path}")


if __name__ == "__main__":
    main()
