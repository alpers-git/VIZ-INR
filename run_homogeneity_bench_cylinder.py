#!/usr/bin/env python3
"""Benchmark homogeneity culling across thresholds for the cylinder dataset.

Cylinder counterpart of the S05 homogeneity sweep. Runs offline_viewer over a
1-D threshold sweep at a fixed falloff, plus a baseline run with culling
disabled. Writes results to homogeneity_bench/homogeneity_bench_cylinder.csv
and saves per-run snapshots.

Base render parameters come from:
    viewer -i D:/Data/INR/cylinder/cylinder.bin -r 1024 1024 -rs 100.0
        --bounds -0.35 -0.30 -0.50 0.65 0.30 -0.30 -dt 0.012065 -m rt_wavefront
        -c -0.259265 -0.129137 -0.566595 -0.066683 0.149262 -0.301937
           -0.416345 0.760991 -0.497544 60.0
        -mc 64 64 64 40 -tr -1.0 1.0 -t 0.8362 -bg 0.3520 0.3520 0.3520
        -tf ../assets/tfs/cylinder_hom_cul.tf --cache none -gp 16 2

(offline_viewer is used instead of the interactive viewer so the sweep can run
headless with -n frames and --snapshot.)

Usage:
    python run_homogeneity_bench_cylinder.py
"""

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
VIEWER     = SCRIPT_DIR / "renderer" / "build" / "offline_viewer"
WORK_DIR   = SCRIPT_DIR / "renderer" / "build"   # cwd for the viewer (relative paths)
OUT_DIR    = SCRIPT_DIR / "homogeneity_bench"

# ── Base command (without -hmthr and --snapshot) ───────────────────────────
BASE_ARGS = [
    str(VIEWER),
    "-i", "D:/Data/INR/cylinder/cylinder.bin",
    "-r", "1024", "1024",
    "-rs", "100.0",
    "--bounds", "-0.350000", "-0.300000", "-0.500000",
               "0.650000",  "0.300000",  "-0.300000",
    "-dt", "0.012065",
    "-m", "rt_wavefront",
    "-c", "-0.259265", "-0.129137", "-0.566595",
          "-0.066683",  "0.149262", "-0.301937",
          "-0.416345",  "0.760991", "-0.497544",
          "60.000000",
    "-mc", "64", "64", "64", "40",
    "-tr", "-1.000000", "1.000000",
    "-t", "0.836200",
    "-bg", "0.3520", "0.3520", "0.3520",
    "-tf", "../assets/tfs/cylinder_hom_cul.tf",
    "--cache", "none",
    "-gp", "16", "2",
    "-n", "400",
]

# ── Parameter sweep (mirrors the S05 homogeneity experiment) ────────────────
THRESHOLDS = [round(0.0125 * k, 6) for k in range(1, 21)]  # 0.0125 .. 0.25
FALLOFF    = 0.005757                                       # fixed falloff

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
    csv_path = OUT_DIR / "homogeneity_bench_cylinder.csv"

    # Build list of runs: (label, extra_args, snap_name, threshold, falloff, ev)
    runs = []

    # Baseline: no homogeneity culling
    runs.append(("cylinder_baseline", [], "cylinder_baseline.png", 0.0, 0.0, False))

    # Sweep: threshold at fixed falloff, expected value ON
    for thr in THRESHOLDS:
        label = f"cylinder_thr{thr}_foff{FALLOFF}_ev1"
        snap  = f"cylinder_thr{thr:.6f}_foff{FALLOFF:.6f}_ev1.png"
        hmthr_args = ["-hmthr", str(thr), str(FALLOFF), "1"]
        runs.append((label, hmthr_args, snap, thr, FALLOFF, True))

    total = len(runs)
    rows = []

    print(f"=" * 60)
    print(f"Homogeneity Culling Benchmark (cylinder)")
    print(f"  Thresholds : {THRESHOLDS}")
    print(f"  Falloff    : {FALLOFF}")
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
