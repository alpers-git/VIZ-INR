#!/usr/bin/env python3
"""Swap the background color of rendered animation frames without re-rendering.

The renderer composites  pixel = volume + T * bg  (T = remaining transmittance)
and saves opaque PNGs, so T is not stored. It is estimated per pixel from the
pixel's distance to the old background color: pixels equal to the background
get T = 1, pixels at least --falloff away get T = 0, with a smooth ramp in
between. The distance is measured on a lightly blurred copy (--blur) so that
render noise does not speckle the estimate; the pixels themselves are not
blurred. The new frame is  pixel + T * (new_bg - old_bg).

Exact for pure background and opaque volume; approximate on soft,
semi-transparent edges.

Reads  renderer/build/anim/<dataset>/frame_XXXX.png
Writes renderer/build/anim_<hex>/<dataset>/frame_XXXX.png  (originals untouched)

Usage:
    python recolor_animation_bg.py                    # #bb4a72, all datasets
    python recolor_animation_bg.py --color 1e1e1e
    python recolor_animation_bg.py --only S03_001 --falloff 60
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = REPO_DIR / "renderer" / "build"
ANIM_DIR = BUILD_DIR / "anim"

# -bg 0.3520 0.3520 0.3520 -> 89 in the saved 8-bit frames.
OLD_BG = (89, 89, 89)


def parse_hex(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def recolor(img, old_bg, new_bg, falloff, blur=1.5):
    rgb = img[..., :3].astype(np.float32)
    old = np.array(old_bg, np.float32)
    new = np.array(new_bg, np.float32)

    smooth = Image.fromarray(img[..., :3])
    if blur > 0:
        smooth = smooth.filter(ImageFilter.GaussianBlur(blur))
    dist = np.linalg.norm(np.asarray(smooth, np.float32) - old, axis=-1)
    x = np.clip(1.0 - dist / falloff, 0.0, 1.0)
    T = x * x * (3.0 - 2.0 * x)  # smoothstep

    out = rgb + T[..., None] * (new - old)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--color", default="bb4a72", help="new background hex (default bb4a72)")
    parser.add_argument("--falloff", type=float, default=40.0,
                        help="color distance at which a pixel counts as fully volume (default 40)")
    parser.add_argument("--blur", type=float, default=1.5,
                        help="blur radius for the transparency estimate, 0 = off (default 1.5)")
    parser.add_argument("--only", nargs="+", help="recolor only these datasets")
    args = parser.parse_args()

    new_bg = parse_hex(args.color)
    out_root = BUILD_DIR / f"anim_{args.color.lstrip('#').lower()}"

    dirs = sorted(d for d in ANIM_DIR.iterdir() if d.is_dir())
    if args.only:
        dirs = [d for d in dirs if d.name in args.only]

    for d in dirs:
        frames = sorted(d.glob("frame_*.png"))
        if not frames:
            continue
        out_dir = out_root / d.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in frames:
            img = np.asarray(Image.open(f))
            Image.fromarray(recolor(img, OLD_BG, new_bg, args.falloff, args.blur)).save(out_dir / f.name)
        print(f"  {d.name}: {len(frames)} frames -> {out_dir.relative_to(BUILD_DIR)}")


if __name__ == "__main__":
    main()
