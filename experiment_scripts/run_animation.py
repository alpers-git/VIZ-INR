#!/usr/bin/env python3
"""Render time-sweep animation frames for each dataset with offline_viewer.

For every dataset the timestep is swept uniformly across its temporal range
(-tr). Each animation frame is a separate offline_viewer run at a fixed -t that
accumulates CONVERGE_FRAMES frames before saving the PNG, so every saved frame
is converged. Frames are written to renderer/build/anim/<dataset>/frame_XXXX.png.

Defaults (512x512, 150 frames) take ~30 s per frame, ~3x faster than
1024x1024 with 500 frames; 150 frames is ~40 dB PSNR vs a 500-frame render.

The background is rendered natively (-bg, RGB in 0-1), default #1a1819.

Already-rendered frames are skipped, so an interrupted run can simply be
restarted. Use --overwrite after changing --bg so old frames are redone.

Usage:
    python run_animation.py                      # all datasets, 181 steps
    python run_animation.py --steps 361          # finer time sampling
    python run_animation.py --only S03_001 S08_005
    python run_animation.py --only tangaroa      # extra scene, not in the default set
    python run_animation.py --converge 500 --res 1024 1024   # full quality
    python run_animation.py --bg 0.352 0.352 0.352 --overwrite   # old gray background
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = REPO_DIR / "renderer" / "build"
EXECUTABLE = BUILD_DIR / ("offline_viewer.exe" if sys.platform == "win32" else "offline_viewer")
ANIM_DIR = BUILD_DIR / "anim"

# The DINR models were trained on 181 time samples spanning -tr, so 181 steps
# gives one animation frame per measured timestep (dt = 2/180 ~= 0.0111).
DEFAULT_STEPS = 181
CONVERGE_FRAMES = 150
RESOLUTION = "512 512"
# #1a1819. The viewer truncates bg * 255 when writing 8-bit PNGs, so each
# channel is (v + 0.5) / 255 to land exactly on (26, 24, 25).
BACKGROUND = "0.103922 0.096078 0.100000"

COMMON = {
    "rs": "100.0",
    "bounds": "-1.000000 -1.000000 -1.000000 1.000000 1.000000 1.000000",
    "mode": "rt_wavefront",
    "mc": "64 64 64 20",
    "tr": "-1.000000 1.000000",
    "tf": "../assets/tfs/main.tf",
    "cache": "none",
    "gp": "16 2",
}

DATASETS = {
    "S03_001": {
        "inr": "../../S03_001/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.072342",
        "camera": "0.931812 0.274584 0.126289 -0.104398 -0.075574 -0.066030 0.154714 0.082871 -0.984478 60.000000",
        "light": "3.587091 -1.305593 3.135571 1.610000",
    },
    "S03_008": {
        "inr": "../../S03_008/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.080380",
        "camera": "0.826198 -0.210623 -0.464931 0.010112 0.013079 0.254294 0.621898 -0.180900 0.761917 60.000000",
        "light": "0.848873 0.358578 -0.829720 1.610000",
    },
    "S04_018": {
        "inr": "../../S04_018/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.072342",
        "camera": "0.156599 -0.844030 -0.169384 -0.084759 -0.150824 0.023684 -0.948090 -0.305869 -0.087007 60.000000",
        "light": "1.924620 -3.544701 2.852110 1.000000",
    },
    "S05_700": {
        "inr": "../../S05_700/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065108",
        "camera": "-0.148597 0.950317 -0.031818 -0.000849 -0.053988 0.092180 -0.016714 0.120096 0.992622 60.000000",
        "light": "0.334404 2.087741 0.441714 1.000000",
    },
    "S08_005": {
        "inr": "../../S08_005/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
        "dt": "0.065795",
        "camera": "0.868908 0.337577 -0.330434 -0.220114 -0.137229 0.268511 0.436371 0.123419 0.891262 60.000000",
        "light": "2.196335 -1.047597 -2.879507 1.710000",
        "tf": "../assets/tfs/mc_size/perf.tf",
    },
    # Not part of the default set (see DEFAULT_DATASETS); render with --only tangaroa.
    # Native 1024x732, rendered at half size keeping the aspect ratio. -mc is
    # reduced from 128 128 128 30 (~97 s startup) to 64 64 32 15 (~4 s); the
    # converged image is unchanged, only the grid build is shorter.
    "tangaroa": {
        "inr": "D:/Data/INR/tangaroa/tangaroa.pt",
        "obj": "D:/Data/obj/tangaroa.obj",
        "res": "512 366",
        "bounds": "-0.350000 -0.300000 -0.500000 0.650000 0.300000 -0.300000",
        "dt": "0.018388",
        "camera": "-0.187516 -0.140576 -0.452330 0.118284 0.210043 -0.510431 -0.074862 -0.099133 -0.992254 60.000000",
        "mc": "64 64 32 15",
        "light": "1.924620 -3.544701 2.852110 1.000000",
        "tf": "../assets/tfs/cylinder.tf",
    },
}
DEFAULT_DATASETS = ["S03_001", "S03_008", "S04_018", "S05_700", "S08_005"]


def build_cmd(cfg, t, converge, resolution, bg, snapshot):
    b = {**COMMON, **cfg}
    cmd = [
        str(EXECUTABLE),
        "-i",  b["inr"],
        "-r",  *resolution,
        "-rs", b["rs"],
        "--bounds", *b["bounds"].split(),
        "-dt", b["dt"],
        "-m",  b["mode"],
        "-c",  *b["camera"].split(),
        "-mc", *b["mc"].split(),
        "-tr", *b["tr"].split(),
        "-t",  f"{t:.6f}",
        "-bg", *bg,
        "-tf", b["tf"],
        "--cache", b["cache"],
        "-l",  *b["light"].split(),
        "-gp", *b["gp"].split(),
        "-n",  str(converge),
        "--snapshot", snapshot,
    ]
    if "obj" in b:
        cmd += ["--obj", b["obj"]]
    return cmd


def timesteps(cfg, steps):
    t0, t1 = (float(v) for v in {**COMMON, **cfg}["tr"].split())
    if steps == 1:
        return [t0]
    return [t0 + (t1 - t0) * i / (steps - 1) for i in range(steps)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"timesteps per dataset across -tr (default {DEFAULT_STEPS})")
    parser.add_argument("--converge", type=int, default=CONVERGE_FRAMES,
                        help=f"accumulated frames before each save (default {CONVERGE_FRAMES})")
    parser.add_argument("--res", nargs=2, metavar=("W", "H"),
                        help=f"output resolution for all datasets (default: per-dataset, else {RESOLUTION})")
    parser.add_argument("--bg", nargs=3, default=BACKGROUND.split(), metavar=("R", "G", "B"),
                        help=f"background color, RGB in 0-1 (default {BACKGROUND})")
    parser.add_argument("--only", nargs="+", choices=list(DATASETS),
                        help="render only these datasets")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-render frames that already exist")
    args = parser.parse_args()

    if not EXECUTABLE.exists():
        print(f"Error: offline_viewer not found at {EXECUTABLE}")
        print("Build it with: cmake --build . --target offline_viewer")
        sys.exit(1)

    names = args.only or DEFAULT_DATASETS
    print("Animation render")
    print(f"  Datasets : {', '.join(names)}")
    print(f"  Steps    : {args.steps} per dataset")
    print(f"  Bg       : {' '.join(args.bg)}")
    print(f"  Converge : {args.converge} frames per saved image")
    print(f"  Output   : {ANIM_DIR}")

    failures = []
    for name in names:
        cfg = DATASETS[name]
        out_dir = ANIM_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = timesteps(cfg, args.steps)
        res = args.res or cfg.get("res", RESOLUTION).split()

        print(f"\n{'='*60}\n  {name}  ({len(ts)} frames, {res[0]}x{res[1]}, dt_time = {ts[1] - ts[0] if len(ts) > 1 else 0:.6f})\n{'='*60}",
              flush=True)

        for i, t in enumerate(ts):
            out_png = out_dir / f"frame_{i:04d}.png"
            if out_png.exists() and not args.overwrite:
                continue

            # Snapshot path is relative to BUILD_DIR, the viewer's working dir.
            snapshot = out_png.relative_to(BUILD_DIR).as_posix()
            cmd = build_cmd(cfg, t, args.converge, res, args.bg, snapshot)

            start = time.time()
            proc = subprocess.run(cmd, cwd=str(BUILD_DIR), capture_output=True, text=True)
            elapsed = time.time() - start

            if proc.returncode != 0 or not out_png.exists():
                failures.append((name, i, t))
                print(f"  [{i+1}/{len(ts)}] t={t:+.6f}  FAILED (exit {proc.returncode})")
                print(proc.stdout[-2000:] + "\n" + proc.stderr[-2000:])
                continue

            print(f"  [{i+1}/{len(ts)}] t={t:+.6f}  {elapsed:.1f}s -> {out_png.name}", flush=True)

    print(f"\nDone. Frames in: {ANIM_DIR}")
    if failures:
        print(f"{len(failures)} frame(s) failed:")
        for name, i, t in failures:
            print(f"  {name} frame {i} (t={t:+.6f})")
        sys.exit(1)


if __name__ == "__main__":
    main()
