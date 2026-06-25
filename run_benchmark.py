#!/usr/bin/env python3
"""Performance benchmark for VIZ-INR offline renderer.

Runs rendering strategies x macrocell sizes for each dataset,
captures FPS, and writes per-dataset CSV files to performance_bench/.
"""

import subprocess
import csv
import os
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR / "renderer" / "build"
EXECUTABLE = BUILD_DIR / "offline_viewer"
OUTPUT_DIR = SCRIPT_DIR / "performance_bench"
NUM_FRAMES = 400
NUM_FRAMES_REDUCED = 100  # for marcher and tracker

STRATEGIES = ["rt_wavefront", "wavefront", "tracker", "marcher"]
MC_SIZES = [1, 4, 16, 32, 64, 128]
TRACKER_MC_SIZES = [16, 32, 64, 128]  # no 1, 4 for tracker

# Per-dataset settings (paths are relative to BUILD_DIR)
DATASETS = {
    "S03_001": {
        "inr": "../../S03_001/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065795",
        "camera": "0.949239 -0.521214 -0.042793 -0.097582 0.047657 0.087029 0.081392 -0.076997 0.993704 60.000000",
        "t": "0.332200",
        "light": "3.452432 0.460652 -1.442711 1.320000",
    },
    "S03_008": {
        "inr": "../../S03_008/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065795",
        "camera": "0.786558 0.306197 -0.267880 -0.183060 -0.015779 0.167469 0.377860 0.105768 0.919802 60.000000",
        "t": "-1.000000",
        "light": "1.672480 -1.433487 -1.117510 1.520000",
    },
    "S04_018": {
        "inr": "../../S04_018/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065795",
        "camera": "0.234606 -0.738857 0.270651 0.006421 -0.136377 0.082667 -0.938453 -0.343159 0.039336 60.000000",
        "t": "-0.085200",
        "light": "2.111273 -0.861594 -2.202063 1.710000",
    },
    "S05_700": {
        "inr": "../../S05_700/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065795",
        "camera": "-0.292007 0.754080 -0.351438 0.160120 -0.132628 0.141191 -0.063280 0.459830 0.885749 60.000000",
        "t": "-1.000000",
        "light": "2.834178 3.537628 -0.253424 1.710000",
    },
    "S08_005": {
        "inr": "../../S08_005/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.081228",
        "camera": "0.607222 0.331711 -0.301408 -0.174575 -0.123860 0.342486 0.559927 0.181668 0.808381 60.000000",
        "t": "0.147900",
        "light": "2.574702 -1.553158 2.274096 1.710000",
    },
    "cylinder": {
        "inr": "D:/Data/INR/cylinder/cylinder.bin",
        "dt": "0.004165",
        "camera": "-0.340456 0.123090 -0.214422 -0.129045 -0.069576 -0.439038 -0.421759 -0.845273 0.328074 60.000000",
        "t": "0.4655",
        "light": "0.888759 1.036931 2.177104 1.790000",
        "bounds": "-0.350000 -0.300000 -0.500000 0.650000 0.300000 -0.300000",
        "tf": "../assets/tfs/cylinder.tf",
    },
    "tangaroa": {
        "inr": "D:/Data/INR/tangaroa/tangaroa.pt",
        "dt": "0.003372",
        "camera": "-0.199598 -0.128987 -0.369120 0.040872 0.157605 -0.621997 -0.380313 -0.411653 -0.828193 60.000000",
        "t": "0.961200",
        "light": "-0.934990 0.131406 0.297700 1.420000",
        "bounds": "-0.350000 -0.300000 -0.500000 0.650000 0.300000 -0.300000",
        "tf": "../assets/tfs/tangaroa.tf",
        "obj": "D:/Data/obj/taga.obj",
    },
    "vorts": {
        "inr": "D:/Data/INR/vorts/coordnet/coordnet_best.pth",
        "dt": "0.081000",
        "camera": "-1.161209 -1.317510 1.581413 0.000000 0.000000 0.000000 -0.368677 0.829205 0.420114 60.000000",
        "t": "-0.047400",
        "light": "1.924620 -3.544701 2.852110 1.000000",
        "tf": "../assets/tfs/vortex.tf",
    },
}

# Shared across all datasets
COMMON = {
    "resolution": "1024 1024",
    "rs": "100.0",
    "bounds": "-1.000000 -1.000000 -1.000000 1.000000 1.000000 1.000000",
    "bg": "0.3520 0.3520 0.3520",
    "tf": "../assets/tfs/mc_size/perf.tf",
    "cache": "none",
    "tr": "-1.000000 1.000000",
    "gp": "16 2",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def snapshot_name(dataset, strategy, mc_size=None, shadows=False):
    """Build a descriptive snapshot filename."""
    if strategy == "marcher":
        return f"{dataset}_{strategy}.png"
    tag = f"_shadow" if shadows else ""
    return f"{dataset}_{strategy}_mc{mc_size}{tag}.png"


def build_cmd(dataset_name, cfg, strategy, mc_size=None, shadows=False):
    """Assemble the full command-line list."""
    snap = snapshot_name(dataset_name, strategy, mc_size, shadows)
    snap_path = f"../../performance_bench/{snap}"
    bounds = cfg.get("bounds", COMMON["bounds"])
    tf = cfg.get("tf", COMMON["tf"])

    cmd = [
        str(EXECUTABLE),
        "-i",  cfg["inr"],
        "-r",  *COMMON["resolution"].split(),
        "-rs", COMMON["rs"],
        "--bounds", *bounds.split(),
        "-dt", cfg["dt"],
        "-m",  strategy,
        "-c",  *cfg["camera"].split(),
    ]

    if strategy != "marcher" and mc_size is not None:
        cmd += ["-mc", str(mc_size), str(mc_size), str(mc_size), "20"]

    cmd += ["-tr", *COMMON["tr"].split()]
    cmd += ["-t",  cfg["t"]]
    cmd += ["-bg", *COMMON["bg"].split()]
    cmd += ["-tf", tf]
    if "obj" in cfg:
        cmd += ["--obj", cfg["obj"]]
    cmd += ["--cache", COMMON["cache"]]

    if strategy == "rt_wavefront" and shadows:
        cmd += ["-l", *cfg["light"].split()]

    cmd += ["-gp", *COMMON["gp"].split()]
    n_frames = NUM_FRAMES_REDUCED if strategy in ("marcher", "tracker") else NUM_FRAMES
    cmd += ["-n",  str(n_frames)]
    cmd += ["--snapshot", snap_path]

    return cmd, snap


def parse_fps(text):
    m = re.search(r"Average FPS:\s+([\d.]+)", text)
    return float(m.group(1)) if m else None


def parse_frame_time(text):
    m = re.search(r"Average frame time:\s+([\d.]+)", text)
    return float(m.group(1)) if m else None


def run_one(cmd, label):
    """Execute a single benchmark run; return (fps, frame_time_ms)."""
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

        fps = parse_fps(combined)
        ft  = parse_frame_time(combined)
        if fps is not None:
            print(f">>> {fps:.2f} FPS  ({ft:.2f} ms/frame)")
        else:
            print(">>> WARNING: could not parse FPS from output")
        return fps, ft
    except Exception as e:
        print(f">>> ERROR: {e}")
        return None, None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_all_runs():
    """Build the complete ordered list of (dataset, strategy, mc_size, shadows) tuples."""
    runs = []
    for ds_name in DATASETS:
        for strategy in STRATEGIES:
            if strategy == "marcher":
                runs.append((ds_name, strategy, None, False))
            elif strategy == "rt_wavefront":
                for mc in MC_SIZES:
                    for shadows in (False, True):
                        runs.append((ds_name, strategy, mc, shadows))
            elif strategy == "tracker":
                for mc in TRACKER_MC_SIZES:
                    runs.append((ds_name, strategy, mc, False))
            else:
                for mc in MC_SIZES:
                    runs.append((ds_name, strategy, mc, False))
    return runs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = build_all_runs()
    total = len(all_runs)

    # Resumption mode: pass a 1-based run index to start from
    start_idx = 0
    if len(sys.argv) > 1:
        start_idx = int(sys.argv[1]) - 1
        if start_idx < 0 or start_idx >= total:
            print(f"Error: run index must be between 1 and {total}")
            sys.exit(1)
        print(f"Resuming from run {start_idx + 1}/{total}")

    print(f"VIZ-INR Performance Benchmark")
    print(f"  Executable : {EXECUTABLE}")
    print(f"  Frames/run : {NUM_FRAMES} (marcher/tracker: {NUM_FRAMES_REDUCED})")
    print(f"  Strategies : {STRATEGIES}")
    print(f"  MC sizes   : {MC_SIZES} (tracker: {TRACKER_MC_SIZES})")
    print(f"  Datasets   : {list(DATASETS.keys())}")
    print(f"  Total runs : {total}")
    print()

    CSV_FIELDS = ["dataset", "method", "mc_size", "shadows", "fps", "frame_time_ms", "snapshot"]

    # In resumption mode, load existing CSV data so we don't lose prior results
    dataset_rows = {}
    for ds_name in DATASETS:
        csv_path = OUTPUT_DIR / f"{ds_name}_benchmark.csv"
        if start_idx > 0 and csv_path.exists():
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                dataset_rows[ds_name] = list(reader)
        else:
            dataset_rows[ds_name] = []

    for idx, (ds_name, strategy, mc, shadows) in enumerate(all_runs):
        if idx < start_idx:
            continue

        ds_cfg = DATASETS[ds_name]

        if strategy == "marcher":
            label = f"[{idx+1}/{total}] {ds_name} | {strategy}"
        elif strategy == "rt_wavefront":
            stag = "shadow" if shadows else "no_shadow"
            label = f"[{idx+1}/{total}] {ds_name} | {strategy} | mc={mc} | {stag}"
        else:
            label = f"[{idx+1}/{total}] {ds_name} | {strategy} | mc={mc}"

        cmd, snap = build_cmd(ds_name, ds_cfg, strategy, mc, shadows)
        fps, ft = run_one(cmd, label)

        mc_val = mc if mc is not None else "N/A"
        shadows_val = shadows if strategy == "rt_wavefront" else "N/A"
        dataset_rows[ds_name].append({
            "dataset": ds_name, "method": strategy,
            "mc_size": mc_val, "shadows": shadows_val,
            "fps": fps or "", "frame_time_ms": ft or "",
            "snapshot": snap,
        })

        # Write CSV after each run so results are saved incrementally
        csv_path = OUTPUT_DIR / f"{ds_name}_benchmark.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(dataset_rows[ds_name])

    print(f"\nBenchmark complete.")
    print(f"Results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
