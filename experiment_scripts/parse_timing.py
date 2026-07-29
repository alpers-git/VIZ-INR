#!/usr/bin/env python3
"""Parse renderer timing output and append stats to output.csv.

Usage:
    python parse_timing.py <grid_size> <output.txt>
"""

import csv
import re
import sys
from pathlib import Path

PATTERNS = {
    "Grid reset-to-time":  re.compile(r"Grid reset-to-time \(t=[\d.\-]+\):\s+([\d.]+) ms"),
    "Majorant update":     re.compile(r"Majorant update:\s+([\d.]+) ms"),
    "Sparse BVH cells":    re.compile(r"Sparse BVH:\s+(\d+)\s+/\s+(\d+) cells"),
    "BVH size (MB)":       re.compile(r"BVH:\s+([\d.]+) MB \(compacted from ([\d.]+) MB\)"),
    "OptiX BVH build":     re.compile(r"OptiX BVH build:\s+([\d.]+) ms"),
}


def parse(text):
    results = {k: [] for k in PATTERNS}
    for line in text.splitlines():
        for name, pat in PATTERNS.items():
            m = pat.search(line)
            if not m:
                continue
            if name == "Sparse BVH cells":
                results[name].append((int(m.group(1)), int(m.group(2))))
            elif name == "BVH size (MB)":
                results[name].append((float(m.group(1)), float(m.group(2))))
            else:
                results[name].append(float(m.group(1)))
    return results


def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0


CSV_PATH = Path(__file__).resolve().parent / "output.csv"
FIELDS = ["Grid res", "metric", "count", "average", "min", "max"]


def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <grid_size> <output.txt>")
        sys.exit(1)

    grid_size = sys.argv[1]
    input_path = Path(sys.argv[2])
    text = input_path.read_text(encoding="utf-8", errors="replace")
    results = parse(text)

    rows = []

    for name in ["Grid reset-to-time (ms)", "Majorant update (ms)", "OptiX BVH build (ms)"]:
        key = name.replace(" (ms)", "")
        vals = results[key]
        if vals:
            rows.append({"Grid res": grid_size, "metric": name, "count": len(vals),
                         "average": f"{avg(vals):.4f}", "min": f"{min(vals):.4f}", "max": f"{max(vals):.4f}"})

    bvh_cells = results["Sparse BVH cells"]
    if bvh_cells:
        sparse = [v[0] for v in bvh_cells]
        cull_pcts = [(1 - v[0] / v[1]) * 100 for v in bvh_cells]
        rows.append({"Grid res": grid_size, "metric": "Sparse BVH cells", "count": len(sparse),
                     "average": f"{avg(sparse):.1f}", "min": f"{min(sparse)}", "max": f"{max(sparse)}"})
        rows.append({"Grid res": grid_size, "metric": "Culling %", "count": len(cull_pcts),
                     "average": f"{avg(cull_pcts):.1f}", "min": f"{min(cull_pcts):.1f}", "max": f"{max(cull_pcts):.1f}"})

    bvh_size = results["BVH size (MB)"]
    if bvh_size:
        compacted = [v[0] for v in bvh_size]
        uncompacted = [v[1] for v in bvh_size]
        rows.append({"Grid res": grid_size, "metric": "BVH compacted (MB)", "count": len(compacted),
                     "average": f"{avg(compacted):.4f}", "min": f"{min(compacted):.4f}", "max": f"{max(compacted):.4f}"})
        rows.append({"Grid res": grid_size, "metric": "BVH uncompacted (MB)", "count": len(uncompacted),
                     "average": f"{avg(uncompacted):.4f}", "min": f"{min(uncompacted):.4f}", "max": f"{max(uncompacted):.4f}"})

    file_exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"Appended {len(rows)} rows to {CSV_PATH}")


if __name__ == "__main__":
    main()
