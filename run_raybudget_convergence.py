#!/usr/bin/env python3
"""Ray-budget convergence visualization.

Runs 4 budgeting configs + off baseline for 20 frames, saving a snapshot
every 5 frames (frames 0, 5, 10, 15). No heatmaps.

Usage:
    python3 run_raybudget_convergence.py
    python3 run_raybudget_convergence.py 3   # resume from 3rd run
"""

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR / "renderer" / "build"
EXECUTABLE = BUILD_DIR / "offline_viewer"
OUTPUT_DIR = SCRIPT_DIR / "ray_budget_convergence"

NUM_FRAMES = 20
SNAPSHOT_INTERVAL = 2

CONFIGS = [
    ("off",                  []),
    ("stbn-thre_0.75",       ["-rbgt", "stbn-thre", "0.75000"]),
    ("quant-stbn_0.75_0.25", ["-rbgt", "quant-stbn", "0.75000", "0.2500"]),
    ("var-thre_0.75_5",      ["-rbgt", "var-thre", "0.75000", "5"]),
    ("var-stbn_0.75_0.25",   ["-rbgt", "var-stbn", "0.75000", "0.25000"]),
]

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


def build_cmd(label, budget_args, snapshot_base):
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
    ]
    cmd += budget_args
    return cmd


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = len(CONFIGS)

    start_idx = 0
    if len(sys.argv) > 1:
        start_idx = int(sys.argv[1]) - 1
        if start_idx < 0 or start_idx >= total:
            print(f"Error: run index must be between 1 and {total}")
            sys.exit(1)
        print(f"Resuming from run {start_idx + 1}/{total}")

    print(f"Ray-Budget Convergence Visualization")
    print(f"  Frames     : {NUM_FRAMES}")
    print(f"  Interval   : every {SNAPSHOT_INTERVAL} frames")
    print(f"  Configs    : {total}")
    print(f"  Output     : {OUTPUT_DIR}")
    print()

    for idx, (label, budget_args) in enumerate(CONFIGS):
        if idx < start_idx:
            continue

        run_label = f"[{idx+1}/{total}] {label}"
        snapshot_base = f"../../ray_budget_convergence/{label}"
        cmd = build_cmd(label, budget_args, snapshot_base)

        print(f"\n{'='*60}")
        print(f"  {run_label}")
        print(f"  {' '.join(cmd)}")
        print(f"{'='*60}", flush=True)

        try:
            proc = subprocess.run(cmd, cwd=str(BUILD_DIR), capture_output=True, text=True)
            print(proc.stdout + "\n" + proc.stderr)
        except Exception as e:
            print(f">>> ERROR: {e}")

    print(f"\nDone. Snapshots in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()