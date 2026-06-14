#!/usr/bin/env python3
"""Parse partial benchmark console output into per-dataset CSV files.

Usage:
    python parse_benchmark_output.py <output.txt>

Reads the raw stdout/stderr log from a (possibly interrupted) run_benchmark.py
run and writes one CSV per dataset into performance_bench/.
"""

import re
import csv
import sys
from pathlib import Path
from collections import defaultdict

OUTPUT_DIR = Path(__file__).resolve().parent / "performance_bench"
CSV_FIELDS = ["dataset", "method", "mc_size", "shadows", "fps", "frame_time_ms", "snapshot"]

# Matches the label line printed by run_benchmark.py
LABEL_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+"
    r"(\S+)\s+\|\s+"        # dataset
    r"(\S+)"                 # method
    r"(?:\s+\|\s+mc=(\d+))?" # optional mc_size
    r"(?:\s+\|\s+(shadow|no_shadow))?"  # optional shadow tag
)

FPS_RE = re.compile(r"Average FPS:\s+([\d.]+)")
FRAME_TIME_RE = re.compile(r"Average frame time:\s+([\d.]+)")
SNAPSHOT_RE = re.compile(r"--snapshot\s+\S+/([\S]+\.png)")


def parse(text):
    """Yield one dict per completed run found in *text*."""
    # Split on the separator lines
    blocks = re.split(r"={50,}", text)

    i = 0
    while i < len(blocks):
        block = blocks[i]
        label_m = LABEL_RE.search(block)
        if not label_m:
            i += 1
            continue

        dataset = label_m.group(3)
        method = label_m.group(4)
        mc_size = label_m.group(5) if label_m.group(5) else "N/A"
        shadow_tag = label_m.group(6) if label_m.group(6) else "N/A"

        if shadow_tag == "shadow":
            shadows = True
        elif shadow_tag == "no_shadow":
            shadows = False
        else:
            shadows = "N/A"

        # snapshot name from the command line in this block or the next
        snap_m = SNAPSHOT_RE.search(block)
        snapshot = snap_m.group(1) if snap_m else ""

        # Look ahead into subsequent blocks for the FPS output
        # (the === separators split the output, so FPS is in a later block)
        fps = None
        frame_time = None
        for j in range(i + 1, min(i + 4, len(blocks))):
            fps_m = FPS_RE.search(blocks[j])
            ft_m = FRAME_TIME_RE.search(blocks[j])
            if fps_m:
                fps = float(fps_m.group(1))
            if ft_m:
                frame_time = float(ft_m.group(1))
            if not snap_m:
                snap_m2 = SNAPSHOT_RE.search(blocks[j])
                if snap_m2:
                    snapshot = snap_m2.group(1)
            # Stop scanning once we hit the next label
            if j > i and LABEL_RE.search(blocks[j]):
                break

        if fps is not None:
            yield {
                "dataset": dataset,
                "method": method,
                "mc_size": mc_size,
                "shadows": shadows,
                "fps": fps,
                "frame_time_ms": frame_time or "",
                "snapshot": snapshot,
            }

        i += 1


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <output.txt>")
        sys.exit(1)

    text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    rows_by_dataset = defaultdict(list)

    for row in parse(text):
        rows_by_dataset[row["dataset"]].append(row)

    if not rows_by_dataset:
        print("No completed runs found in the input.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset, rows in sorted(rows_by_dataset.items()):
        csv_path = OUTPUT_DIR / f"{dataset}_benchmark.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {csv_path}")

    print(f"Done. {sum(len(r) for r in rows_by_dataset.values())} total results parsed.")


if __name__ == "__main__":
    main()
