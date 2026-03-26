#!/usr/bin/env python3
"""Cache benchmark: compare lazy caching vs no caching.

Runs the renderer with and without caching, records avg FPS every 25 frames,
and saves a single final snapshot per run.

Usage:
    python3 run_cache_bench.py
    python3 run_cache_bench.py 2   # resume from 2nd run
"""

import subprocess
import csv
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR / "renderer" / "build"
EXECUTABLE = BUILD_DIR / "offline_viewer"
OUTPUT_DIR = SCRIPT_DIR / "cache_bench"

NUM_FRAMES = 1000
SNAPSHOT_INTERVAL = 50

CONFIGS = [
    ("cache_lazy_400", ["--cache", "lazy", "400"]),
    ("cache_none",     ["--cache", "none"]),
]

BASE_ARGS = {
    "inr": "../../S04_018/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
    "resolution": "1024 1024",
    "rs": "100.0",
    "bounds": "-1.000000 -1.000000 -1.000000 1.000000 1.000000 1.000000",
    "dt": "0.072342",
    "mode": "rt_wavefront",
    "camera": "0.137879 -0.755296 -0.401428 -0.080132 -0.162312 0.019172 -0.957075 -0.257501 -0.133045 60.000000",
    "mc": "64 64 64 20",
    "tr": "-1.000000 1.000000",
    "t": "-1.000000",
    "bg": "0.3520 0.3520 0.3520",
    "tf": "../assets/tfs/main.tf",
    "light": "1.924620 -3.544701 2.852110 1.000000",
    "gp": "16 2",
}


def build_cmd(label, cache_args, snapshot_base):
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
        "-l",  *b["light"].split(),
        "-gp", *b["gp"].split(),
        "-n",  str(NUM_FRAMES),
        "-nt", str(SNAPSHOT_INTERVAL),
        "--snapshot", snapshot_base + ".png",
    ]
    cmd += cache_args
    return cmd


def parse_interval_lines(text):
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


def parse_final_stats(text):
    fps_m = re.search(r"Average FPS:\s+([\d.]+)", text)
    ft_m = re.search(r"Average frame time:\s+([\d.]+)", text)
    return (
        float(fps_m.group(1)) if fps_m else None,
        float(ft_m.group(1)) if ft_m else None,
    )


def run_one(cmd, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  {' '.join(cmd)}")
    print(f"{'='*60}", flush=True)

    try:
        proc = subprocess.run(
            cmd, cwd=str(BUILD_DIR), capture_output=True, text=True,
        )
        combined = proc.stdout + "\n" + proc.stderr
        print(combined)
        return combined
    except Exception as e:
        print(f">>> ERROR: {e}")
        return ""


def append_rows(csv_path, fields, rows):
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main():
    total = len(CONFIGS)

    start_idx = 0
    if len(sys.argv) > 1:
        start_idx = int(sys.argv[1]) - 1
        if start_idx < 0 or start_idx >= total:
            print(f"Error: run index must be between 1 and {total}")
            sys.exit(1)
        print(f"Resuming from run {start_idx + 1}/{total}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Cache Benchmark")
    print(f"  Executable : {EXECUTABLE}")
    print(f"  Frames/run : {NUM_FRAMES}")
    print(f"  FPS interval: every {SNAPSHOT_INTERVAL} frames")
    print(f"  Configs    : {total}")
    print(f"  Output     : {OUTPUT_DIR}")
    print()

    CSV_FIELDS = [
        "cache_mode", "frame", "avg_fps", "avg_frame_time_ms",
        "final_avg_fps", "final_avg_frame_time_ms",
    ]
    csv_path = OUTPUT_DIR / "cache_benchmark.csv"

    for idx, (label, cache_args) in enumerate(CONFIGS):
        if idx < start_idx:
            continue

        run_label = f"[{idx+1}/{total}] {label}"
        snapshot_base = f"../../cache_bench/{label}"
        cmd = build_cmd(label, cache_args, snapshot_base)
        output = run_one(cmd, run_label)

        intervals = parse_interval_lines(output)
        final_fps, final_ft = parse_final_stats(output)

        if intervals:
            rows = []
            for iv in intervals:
                rows.append({
                    "cache_mode": label,
                    "frame": iv["frame"],
                    "avg_fps": iv["avg_fps"],
                    "avg_frame_time_ms": iv["avg_frame_time_ms"],
                    "final_avg_fps": "",
                    "final_avg_frame_time_ms": "",
                })
            rows[-1]["final_avg_fps"] = final_fps or ""
            rows[-1]["final_avg_frame_time_ms"] = final_ft or ""
            append_rows(csv_path, CSV_FIELDS, rows)
            print(f"  >> Appended {len(rows)} interval rows for '{label}'")
        else:
            row = {
                "cache_mode": label,
                "frame": "final",
                "avg_fps": final_fps or "",
                "avg_frame_time_ms": final_ft or "",
                "final_avg_fps": final_fps or "",
                "final_avg_frame_time_ms": final_ft or "",
            }
            append_rows(csv_path, CSV_FIELDS, [row])
            print(f"  >> WARNING: no interval data parsed, wrote summary row")

    print(f"\nBenchmark complete.")
    print(f"Results in: {csv_path}")


if __name__ == "__main__":
    main()
