#!/usr/bin/env python3
"""Render a video of one frame converging over time with offline_viewer.

Runs a single offline_viewer at a fixed timestep for --frames accumulation
frames, saving a snapshot every --every frames, then encodes the snapshots
into an MP4. The background matches run_animation.py (#1a1819).

By default the video plays in real time: its frame rate is the renderer's
measured FPS (render time only, snapshot saving excluded), and the file is
written at 30 fps by repeating frames so it plays smoothly everywhere.

Writes renderer/build/anim/convergence_S03_008/conv_XXXX.png and
renderer/build/anim/convergence_S03_008.mp4.

Usage:
    python run_convergence_video.py
    python run_convergence_video.py --every 2 --fps 30   # fixed rate, not real time
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_animation import BACKGROUND, BUILD_DIR, EXECUTABLE  # noqa: E402

NAME = "convergence_S03_008"
OUT_DIR = BUILD_DIR / "anim" / NAME

ARGS = [
    "-i", "../../S03_008/launch_sigt0_1_sigs0_3/ckpt_latest.pth",
    "-r", "1024", "1024",
    "-rs", "100.0",
    "--bounds", "-1.000000", "-1.000000", "-1.000000", "1.000000", "1.000000", "1.000000",
    "-dt", "0.125000",
    "-m", "rt_wavefront",
    "-c", "0.976533", "0.466257", "-0.155837", "0.037472", "-0.076923", "0.081740",
          "0.215546", "0.053810", "0.975010", "60.000000",
    "-mc", "64", "64", "64", "20",
    "-tr", "-1.000000", "1.000000",
    "-t", "-1.000000",
    "-bg", *BACKGROUND.split(),
    "-tf", "../assets/tfs/main.tf",
    "--cache", "none",
    "-l", "0.901756", "-2.025372", "-0.487446", "1.230000",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=500,
                        help="accumulation frames to render (default 500)")
    parser.add_argument("--every", type=int, default=1,
                        help="save a snapshot every N frames (default 1)")
    parser.add_argument("--fps", type=float,
                        help="snapshots per second of video (default: real time)")
    args = parser.parse_args()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    raw_dir = OUT_DIR / "raw"
    raw_dir.mkdir(parents=True)

    # The viewer writes <base>_frame<N>.png at N = 0, every, 2*every, ...
    snapshot = (raw_dir / "s.png").relative_to(BUILD_DIR).as_posix()
    cmd = [str(EXECUTABLE), *ARGS, "-n", str(args.frames),
           "-nt", str(args.every), "--snapshot", snapshot]
    print(f"Rendering {args.frames} frames, snapshot every {args.every} ...", flush=True)
    proc = subprocess.run(cmd, cwd=str(BUILD_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:] + "\n" + proc.stderr[-2000:])
        sys.exit(1)

    # Renumber to a contiguous sequence for ffmpeg.
    snaps = sorted(raw_dir.glob("s_frame*.png"), key=lambda p: int(p.stem.split("frame")[1]))
    for i, p in enumerate(snaps):
        p.rename(OUT_DIR / f"conv_{i:04d}.png")
    shutil.rmtree(raw_dir)
    print(f"  {len(snaps)} snapshots -> {OUT_DIR.relative_to(BUILD_DIR)}")

    fps = args.fps
    if fps is None:
        render_fps = float(re.search(r"Average FPS: ([\d.]+)", proc.stdout).group(1))
        fps = render_fps / args.every
        print(f"  real time: renderer ran at {render_fps:.2f} FPS")

    video = OUT_DIR.parent / f"{NAME}.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-framerate", f"{fps:.4f}", "-i", str(OUT_DIR / "conv_%04d.png"),
                    "-r", "30", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(video)],
                   check=True)
    print(f"  video -> {video.relative_to(BUILD_DIR)} ({len(snaps) / fps:.1f}s)")


if __name__ == "__main__":
    main()
