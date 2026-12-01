#!/usr/bin/env python3
"""Encode the frames from run_animation.py into one MP4 per dataset.

Reads renderer/build/<src>/<dataset>/frame_XXXX.png and writes
renderer/build/<src>/<dataset>.mp4 (src defaults to anim). Uses the ffmpeg
binary bundled with the imageio-ffmpeg package (pip install imageio-ffmpeg),
so no system ffmpeg is needed.

Usage:
    python make_animation_videos.py              # all datasets, 30 fps
    python make_animation_videos.py --fps 24
    python make_animation_videos.py --only S03_001
    python make_animation_videos.py --src anim_bb4a72   # recolored frames
"""

import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

REPO_DIR = Path(__file__).resolve().parents[1]
ANIM_DIR = REPO_DIR / "renderer" / "build" / "anim"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fps", type=int, default=30, help="frame rate (default 30)")
    parser.add_argument("--crf", type=int, default=16,
                        help="x264 quality, lower is better (default 16)")
    parser.add_argument("--only", nargs="+", help="encode only these datasets")
    parser.add_argument("--src", default="anim",
                        help="frame folder under renderer/build (default anim)")
    args = parser.parse_args()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    src_dir = ANIM_DIR.parent / args.src
    dirs = sorted(d for d in src_dir.iterdir() if d.is_dir())
    if args.only:
        dirs = [d for d in dirs if d.name in args.only]

    failed = False
    for d in dirs:
        n = len(list(d.glob("frame_*.png")))
        if n == 0:
            print(f"  {d.name}: no frames, skipping")
            continue
        out = src_dir / f"{d.name}.mp4"
        cmd = [ffmpeg, "-y", "-loglevel", "error",
               "-framerate", str(args.fps),
               "-i", str(d / "frame_%04d.png"),
               "-c:v", "libx264", "-crf", str(args.crf),
               "-pix_fmt", "yuv420p", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            failed = True
            print(f"  {d.name}: FAILED\n{proc.stderr}")
            continue
        print(f"  {d.name}: {n} frames -> {out.name} ({n / args.fps:.1f}s)")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
