#!/usr/bin/env python3
"""Benchmark homogeneity culling across threshold and falloff values.

Runs offline_viewer with a grid of (threshold, falloff) combinations,
plus a baseline run with culling disabled. Writes results to
homogeneity_bench/homogeneity_bench.csv and saves per-run snapshots.

Usage:
    python run_homogeneity_bench.py
"""

import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
VIEWER     = SCRIPT_DIR / "renderer" / "build" / "offline_viewer.exe"
WORK_DIR   = SCRIPT_DIR / "renderer" / "build"   # cwd for the viewer (relative paths)
OUT_DIR    = SCRIPT_DIR / "homogeneity_bench"

# ── Base command (without -hmthr and --snapshot) ───────────────────────────
BASE_ARGS = [
    str(VIEWER),
    "-i", "../../S03_008/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
    "-r", "1024", "1024",
    "-rs", "100.0",
    "--bounds", "-1.000000", "-1.000000", "-1.000000",
               "1.000000",  "1.000000",  "1.000000",
    "-dt", "0.080380",
    "-m", "rt_wavefront",
    "-c", "0.574780", "-0.260511", "-0.438593",
          "0.010112",  "0.013079",  "0.254294",
          "0.676770", "-0.302735",  "0.671070",
          "60.000000",
    "-mc", "64", "64", "64", "20",
    "-tr", "-1.000000", "1.000000",
    "-t", "-0.015700",
    "-bg", "0.3520", "0.3520", "0.3520",
    "-tf", "../assets/tfs/hom_cul.tf",
    "--cache", "none",
    "-gp", "16", "2",
    "-n", "400",
]

# ── Parameter sweep ────────────────────────────────────────────────────────
THRESHOLDS = [round(0.0001 + i * (0.1 - 0.0001) / 7, 6) for i in range(8)]
FALLOFFS   = [round(0.0001 + i * (0.01 - 0.0001) / 7, 6) for i in range(8)]

# ── Regex for parsing stdout ───────────────────────────────────────────────
FPS_RE        = re.compile(r"Average FPS:\s+([\d.]+)")
FRAME_TIME_RE = re.compile(r"Average frame time:\s+([\d.]+)")

CSV_FIELDS = [
    "label", "threshold", "falloff", "expected_value",
    "fps", "frame_time_ms", "snapshot",
]


def run_viewer(extra_args, label, snap_name):
    """Run offline_viewer, return (fps, frame_time_ms) or (None, None)."""
    snap_path = OUT_DIR / snap_name
    cmd = BASE_ARGS + extra_args + ["--snapshot", str(snap_path)]

    print(f"  Command: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORK_DIR))
    elapsed = time.time() - t0

    stdout = result.stdout + result.stderr
    fps_m = FPS_RE.search(stdout)
    ft_m  = FRAME_TIME_RE.search(stdout)

    fps        = float(fps_m.group(1)) if fps_m else None
    frame_time = float(ft_m.group(1))  if ft_m  else None

    if fps is not None:
        print(f"  -> FPS: {fps:.2f}  |  frame time: {frame_time:.3f} ms  "
              f"|  wall: {elapsed:.1f}s", flush=True)
    else:
        print(f"  -> FAILED (no FPS in output, wall: {elapsed:.1f}s)", flush=True)
        if stdout.strip():
            # Print last few lines for debugging
            for line in stdout.strip().splitlines()[-10:]:
                print(f"     {line}")

    return fps, frame_time


def main():
    if not VIEWER.exists():
        print(f"ERROR: offline_viewer not found at {VIEWER}")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "homogeneity_bench.csv"

    # Build list of runs: (label, extra_args, snap_name)
    runs = []

    # Baseline: no homogeneity culling
    runs.append(("baseline", [], "baseline.png", 0.0, 0.0, False))

    # Sweep: threshold x falloff, expected value ON
    for thr in THRESHOLDS:
        for foff in FALLOFFS:
            label = f"thr{thr}_foff{foff}_ev1"
            snap  = f"thr{thr:.4f}_foff{foff:.4f}_ev1.png"
            hmthr_args = ["-hmthr", str(thr), str(foff), "1"]
            runs.append((label, hmthr_args, snap, thr, foff, True))

    total = len(runs)
    rows = []

    print(f"=" * 60)
    print(f"Homogeneity Culling Benchmark")
    print(f"  Thresholds : {THRESHOLDS}")
    print(f"  Falloffs   : {FALLOFFS}")
    print(f"  Total runs : {total} (1 baseline + {total - 1} sweep)")
    print(f"  Frames/run : 400")
    print(f"  Output     : {OUT_DIR}")
    print(f"=" * 60)

    for i, (label, extra_args, snap, thr, foff, ev) in enumerate(runs):
        print(f"\n[{i+1}/{total}]  {label}", flush=True)

        fps, frame_time = run_viewer(extra_args, label, snap)

        rows.append({
            "label":          label,
            "threshold":      thr,
            "falloff":        foff,
            "expected_value": ev,
            "fps":            fps if fps is not None else "",
            "frame_time_ms":  frame_time if frame_time is not None else "",
            "snapshot":       snap,
        })

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'=' * 60}")
    print(f"Done. {len(rows)} results written to {csv_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
