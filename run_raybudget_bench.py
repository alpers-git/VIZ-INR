#!/usr/bin/env python3
"""Ray-budget benchmark for VIZ-INR offline renderer.

Procedurally generates configs for each budgeting mode across parameter sweeps,
collects per-interval FPS, estimated elapsed time, and heatmap min/max ray counts.

Usage:
    python3 run_raybudget_bench.py          # run from the start
    python3 run_raybudget_bench.py 4        # resume from 4th run (1-based)
    python3 run_raybudget_bench.py --list   # list all runs without executing
"""

import subprocess
import csv
import re
import sys
from pathlib import Path
from itertools import product

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR / "renderer" / "build"
EXECUTABLE = BUILD_DIR / "offline_viewer"
OUTPUT_DIR = SCRIPT_DIR / "ray_budget_bench"

NUM_FRAMES = 600
SNAPSHOT_INTERVAL = 50

# ---------------------------------------------------------------------------
# Parameter sweeps
# ---------------------------------------------------------------------------
FRACTIONS = [0.75, 0.50, 0.25]
MAX_SKIPS = [5, 10]
ADAPTIVITIES = [0.75, 0.50]


def generate_configs():
    """Procedurally generate all (label, args) tuples."""
    configs = []

    # 1. Baseline: no budgeting
    configs.append(("off", []))

    # 2. var-thre: fraction x max_skip
    for frac, skip in product(FRACTIONS, MAX_SKIPS):
        label = f"var-thre_{frac:.2f}_{skip}"
        configs.append((label, ["-rbgt", "var-thre", f"{frac:.4f}", str(skip)]))

    # 3. stbn-thre: fraction only
    for frac in FRACTIONS:
        label = f"stbn-thre_{frac:.2f}"
        configs.append((label, ["-rbgt", "stbn-thre", f"{frac:.4f}"]))

    # 4. var-stbn: fraction x adaptivity
    for frac, adapt in product(FRACTIONS, ADAPTIVITIES):
        label = f"var-stbn_{frac:.2f}_{adapt:.2f}"
        configs.append((label, ["-rbgt", "var-stbn", f"{frac:.4f}", f"{adapt:.4f}"]))

    # 5. quant-stbn: fraction x adaptivity
    for frac, adapt in product(FRACTIONS, ADAPTIVITIES):
        label = f"quant-stbn_{frac:.2f}_{adapt:.2f}"
        configs.append((label, ["-rbgt", "quant-stbn", f"{frac:.4f}", f"{adapt:.4f}"]))

    return configs


# Base rendering parameters
BASE_ARGS = {
    "inr": "../../S03_001/launch_sigt0_1_sigs0_1/ckpt_latest.pth",
    "resolution": "1024 1024",
    "rs": "100.0",
    "bounds": "-1.000000 -1.000000 -1.000000 1.000000 1.000000 1.000000",
    "dt": "0.125000",
    "mode": "rt_wavefront",
    "camera": "0.976533 0.466257 -0.155837 0.037472 -0.076923 0.081740 0.215546 0.053810 0.975010 60.000000",
    "mc": "64 64 64 20",
    "tr": "-1.000000 1.000000",
    "t": "-0.073100",
    "bg": "0.3520 0.3520 0.3520",
    "tf": "../assets/tfs/main.tf",
    "cache": "none",
    "light": "0.901756 -2.025372 -0.487446 1.230000",
    "gp": "16 2",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_cmd(label, budget_args, snapshot_base):
    """Assemble the full command-line list."""
    b = BASE_ARGS
    cmd = [
        str(EXECUTABLE),
        "-i",  b["inr"],
        "-r",  *b["resolution"].split(),
        "-rs", b["rs"],
        "--bounds", *b["bounds"].split(),
        "-dt", b["dt"],
        "-m",  b["mode"],
        "-c",  *b["camera"].split(),
        "-mc", *b["mc"].split(),
        "-tr", *b["tr"].split(),
        "-t",  b["t"],
        "-bg", *b["bg"].split(),
        "-tf", b["tf"],
        "--cache", b["cache"],
        "-l",  *b["light"].split(),
        "-gp", *b["gp"].split(),
        "-n",  str(NUM_FRAMES),
        "-nt", str(SNAPSHOT_INTERVAL),
        "--snapshot", snapshot_base + ".png",
        "--heatmap",
    ]
    cmd += budget_args
    return cmd


def parse_interval_lines(text):
    """Parse [INTERVAL] lines from renderer output."""
    intervals = []
    for m in re.finditer(
        r"\[INTERVAL\]\s+frame=(\d+)\s+avg_fps=([\d.]+)\s+avg_frame_time=([\d.]+)",
        text,
    ):
        intervals.append({
            "frame": int(m.group(1)),
            "avg_fps": float(m.group(2)),
            "avg_frame_time_ms": float(m.group(3)),
        })
    return intervals


def parse_heatmap_stats(text):
    """Parse [HEATMAP_STATS] lines. Returns dict: frame -> (min_rays, max_rays)."""
    stats = {}
    for m in re.finditer(
        r"\[HEATMAP_STATS\]\s+frame=(\d+)\s+min_rays=(\d+)\s+max_rays=(\d+)",
        text,
    ):
        stats[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    return stats


def parse_final_stats(text):
    """Parse the final Average FPS / frame time from renderer output."""
    fps_m = re.search(r"Average FPS:\s+([\d.]+)", text)
    ft_m = re.search(r"Average frame time:\s+([\d.]+)", text)
    return (
        float(fps_m.group(1)) if fps_m else None,
        float(ft_m.group(1)) if ft_m else None,
    )


def run_one(cmd, label):
    """Execute a single benchmark run; return combined stdout+stderr."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  {' '.join(cmd)}")
    print(f"{'='*60}", flush=True)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(BUILD_DIR),
            capture_output=True,
            text=True,
        )
        combined = proc.stdout + "\n" + proc.stderr
        print(combined)
        return combined
    except Exception as e:
        print(f">>> ERROR: {e}")
        return ""


def append_rows(csv_path, fields, rows):
    """Append rows to a CSV file, creating it with headers if needed."""
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    configs = generate_configs()
    total = len(configs)

    # --list mode: print all runs and exit
    if "--list" in sys.argv:
        print(f"Total runs: {total}\n")
        for i, (label, args) in enumerate(configs):
            args_str = " ".join(args) if args else "(none)"
            print(f"  {i+1:3d}. {label:30s}  {args_str}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Resumption mode
    start_idx = 0
    if len(sys.argv) > 1:
        start_idx = int(sys.argv[1]) - 1
        if start_idx < 0 or start_idx >= total:
            print(f"Error: run index must be between 1 and {total}")
            sys.exit(1)
        print(f"Resuming from run {start_idx + 1}/{total}")

    print(f"VIZ-INR Ray-Budget Benchmark")
    print(f"  Executable        : {EXECUTABLE}")
    print(f"  Frames/run        : {NUM_FRAMES}")
    print(f"  Snapshot interval  : every {SNAPSHOT_INTERVAL} frames")
    print(f"  Budget configs     : {total}")
    print(f"  Output             : {OUTPUT_DIR}")
    print()

    CSV_FIELDS = [
        "budget_method", "frame", "avg_fps", "avg_frame_time_ms",
        "estimated_elapsed_s", "min_rays", "max_rays",
        "final_avg_fps", "final_avg_frame_time_ms",
    ]
    csv_path = OUTPUT_DIR / "ray_budget_benchmark.csv"

    for idx, (label, budget_args) in enumerate(configs):
        if idx < start_idx:
            continue

        run_label = f"[{idx+1}/{total}] {label}"
        snapshot_base = f"../../ray_budget_bench/{label}"
        cmd = build_cmd(label, budget_args, snapshot_base)
        output = run_one(cmd, run_label)

        # Parse interval and heatmap data
        intervals = parse_interval_lines(output)
        heatmap_stats = parse_heatmap_stats(output)
        final_fps, final_ft = parse_final_stats(output)

        if intervals:
            rows = []
            cumulative_s = 0.0
            for iv in intervals:
                cumulative_s += iv["avg_frame_time_ms"] * SNAPSHOT_INTERVAL / 1000.0
                min_rays, max_rays = heatmap_stats.get(iv["frame"], ("", ""))
                rows.append({
                    "budget_method": label,
                    "frame": iv["frame"],
                    "avg_fps": iv["avg_fps"],
                    "avg_frame_time_ms": iv["avg_frame_time_ms"],
                    "estimated_elapsed_s": f"{cumulative_s:.3f}",
                    "min_rays": min_rays,
                    "max_rays": max_rays,
                    "final_avg_fps": "",
                    "final_avg_frame_time_ms": "",
                })
            rows[-1]["final_avg_fps"] = final_fps or ""
            rows[-1]["final_avg_frame_time_ms"] = final_ft or ""
            append_rows(csv_path, CSV_FIELDS, rows)
            print(f"  >> Appended {len(rows)} interval rows for '{label}'")
        else:
            row = {
                "budget_method": label,
                "frame": "final",
                "avg_fps": final_fps or "",
                "avg_frame_time_ms": final_ft or "",
                "estimated_elapsed_s": "",
                "min_rays": "",
                "max_rays": "",
                "final_avg_fps": final_fps or "",
                "final_avg_frame_time_ms": final_ft or "",
            }
            append_rows(csv_path, CSV_FIELDS, [row])
            print(f"  >> WARNING: no interval data parsed, wrote summary row")

    print(f"\nBenchmark complete.")
    print(f"Results in: {csv_path}")


if __name__ == "__main__":
    main()
