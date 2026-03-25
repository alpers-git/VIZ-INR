#!/usr/bin/env python3
"""Normalize ray-budget heatmaps to a common global scale using raw ray count data.

Reads raw .bin files (uint32 per pixel with 8-byte header: width, height),
normalizes all to the global max from the CSV, applies the renderer's
colormap polynomial, and saves normalized PNGs + a vertical colorbar legend.

Usage:
    python3 normalize_heatmaps.py
"""

import csv
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent / "ray_budget_bench"
CSV_PATH = BENCH_DIR / "ray_budget_benchmark.csv"

# ---------------------------------------------------------------------------
# Turbo colormap LUT (loaded from the same PNG the renderer uses)
# ---------------------------------------------------------------------------

TURBO_PNG = Path(__file__).resolve().parent / "renderer" / "assets" / "turbo_colormap.png"

def load_turbo_lut():
    """Load the 256x1 Turbo colormap PNG as a (256, 3) uint8 array."""
    img = Image.open(TURBO_PNG).convert("RGB")
    return np.array(img).reshape(256, 3)

_TURBO_LUT = None

def get_turbo_lut():
    global _TURBO_LUT
    if _TURBO_LUT is None:
        _TURBO_LUT = load_turbo_lut()
    return _TURBO_LUT

def renderer_colormap(t):
    """Map t values in [0,1] to RGB uint8 using the Turbo LUT."""
    lut = get_turbo_lut()
    indices = np.clip((t * 255).astype(np.int32), 0, 255)
    return lut[indices]


def load_raycounts(bin_path):
    """Load a raw ray count binary file. Returns (counts, width, height)."""
    with open(bin_path, "rb") as f:
        w = struct.unpack("I", f.read(4))[0]
        h = struct.unpack("I", f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.uint32)
    return data.reshape(h, w), w, h


# ---------------------------------------------------------------------------
# Legend generation
# ---------------------------------------------------------------------------

def make_vertical_legend(global_min, global_max, height=512, width=100, bar_width=30):
    """Create a vertical colorbar legend image."""
    t_vals = np.linspace(1, 0, height, dtype=np.float32)
    bar_uint8 = renderer_colormap(t_vals)

    img = Image.new("RGB", (width, height), (255, 255, 255))
    pixels = np.array(img)

    margin_left = 5
    for y in range(height):
        pixels[y, margin_left:margin_left + bar_width] = bar_uint8[y]

    img = Image.fromarray(pixels)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
    except (IOError, OSError):
        font = ImageFont.load_default()

    num_ticks = 5
    text_x = margin_left + bar_width + 4
    for i in range(num_ticks + 1):
        frac = i / num_ticks
        val = int(global_min + (global_max - global_min) * (1 - frac))
        y_pos = int(frac * (height - 1))
        draw.text((text_x, y_pos - 6), str(val), fill=(0, 0, 0), font=font)

    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Read CSV to get per-frame min/max ray counts
    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    # Collect frame info and global range
    frame_info = {}
    global_min = float("inf")
    global_max = 0

    for row in rows:
        method = row["budget_method"]
        frame = row["frame"]
        min_r = row.get("min_rays", "")
        max_r = row.get("max_rays", "")

        if min_r and max_r:
            min_val = int(min_r)
            max_val = int(max_r)
            frame_info[(method, frame)] = (min_val, max_val)
            global_min = min(global_min, min_val)
            global_max = max(global_max, max_val)

    if not frame_info:
        print("No heatmap stats found in CSV.")
        return

    if global_min == float("inf"):
        global_min = 0

    print(f"Global ray count range: [{global_min}, {global_max}]")
    print(f"Heatmap frames to normalize: {len(frame_info)}")

    out_dir = BENCH_DIR / "normalized"
    out_dir.mkdir(exist_ok=True)

    for (method, frame_str), (local_min, local_max) in sorted(frame_info.items()):
        bin_path = BENCH_DIR / f"{method}_frame{frame_str}_raycounts.bin"
        if not bin_path.exists():
            print(f"  SKIP {method} frame {frame_str} — .bin not found")
            continue

        counts, w, h = load_raycounts(bin_path)

        # Flip vertically to match PNG orientation (OpenGL convention)
        counts = counts[::-1]

        # Normalize to global range
        if global_max > 0:
            t_global = counts.astype(np.float32) / global_max
        else:
            t_global = np.zeros_like(counts, dtype=np.float32)

        # Apply colormap
        normalized_rgb = renderer_colormap(t_global)
        out_img = Image.fromarray(normalized_rgb)
        out_path = out_dir / f"{method}_frame{frame_str}_heatmap_normalized.png"
        out_img.save(out_path)
        print(f"  Saved {out_path.name} (local_max={local_max}, global_max={global_max})")

    # Generate legend
    legend = make_vertical_legend(global_min, global_max)
    legend_path = out_dir / "colorbar_legend.png"
    legend.save(legend_path)
    print(f"\nLegend saved: {legend_path}")
    print(f"All normalized heatmaps saved to: {out_dir}")


if __name__ == "__main__":
    main()
