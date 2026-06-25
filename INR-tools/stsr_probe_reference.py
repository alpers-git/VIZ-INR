#!/usr/bin/env python3
"""Print STSR binary reference values for the C++ test_batching probe.

This parses the exported STSR *_weights.bin directly and evaluates the same
default probe coordinates used by renderer/testBatching.cpp.  It is meant for
debugging renderer-side coordinate/head ordering without involving PyTorch.

Example:
    python INR-tools/stsr_probe_reference.py --inr D:/Data/INR/ionization/STSR-..._weights.bin
"""

import argparse
import struct
from pathlib import Path

import numpy as np

STSR_MAGIC = 0x52535453


def resolve_weights_path(path: str) -> str:
    p = Path(path)
    if p.suffix == ".pth":
        return str(p.with_name(p.stem + "_weights.bin"))
    if p.suffix == ".pt":
        return str(p.with_name(p.stem + "_weights.bin"))
    return path


class Reader:
    def __init__(self, path: str):
        self.f = open(path, "rb")

    def close(self):
        self.f.close()

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def i32(self, n=1):
        out = struct.unpack(f"<{n}i", self.f.read(4 * n))
        return out[0] if n == 1 else out

    def f32(self, n=1):
        out = struct.unpack(f"<{n}f", self.f.read(4 * n))
        return out[0] if n == 1 else out

    def linear(self):
        out_f, in_f = self.i32(2)
        w = np.frombuffer(self.f.read(4 * out_f * in_f), dtype="<f4")
        b = np.frombuffer(self.f.read(4 * out_f), dtype="<f4")
        return w.reshape(out_f, in_f).astype(np.float64), b.astype(np.float64)

    def vec(self):
        d = self.i32()
        return np.frombuffer(self.f.read(4 * d), dtype="<f4").astype(np.float64)


def read_stsr(path: str):
    r = Reader(resolve_weights_path(path))
    try:
        magic = r.u32()
        if magic != STSR_MAGIC:
            raise ValueError(f"not an STSR binary: magic=0x{magic:08x}")
        version = r.i32()
        in_dim, hidden, init_f = r.i32(3)
        num_res, num_heads = r.i32(2)
        omega, umin, umax = r.f32(3)
        nx, ny, nz = r.i32(3)
        bx, by, bz = r.i32(3)
        nbx, nby, nbz = r.i32(3)
        split_axis_order = r.i32(3) if version >= 2 else (2, 1, 0)
        if sorted(split_axis_order) != [0, 1, 2]:
            raise ValueError(f"invalid split_axis_order: {split_axis_order}")
        total_t, var_idx = r.i32(2)

        body = [r.linear() for _ in range(3 + 2 * num_res)]
        heads = [[r.linear() for _ in range(5)] for _ in range(num_heads)]
        latents_l = [r.vec() for _ in range(num_res + 3)]
        latents_m = [[r.vec() for _ in range(3)] for _ in range(num_heads)]

        trailing = r.f.read(1)
        if trailing:
            raise ValueError("trailing bytes after STSR binary parse")
    finally:
        r.close()

    return {
        "version": version,
        "in_dim": in_dim,
        "hidden": hidden,
        "init_f": init_f,
        "num_res": num_res,
        "num_heads": num_heads,
        "omega": omega,
        "umin": umin,
        "umax": umax,
        "dims": (nx, ny, nz),
        "blocks": (bx, by, bz),
        "grid": (nbx, nby, nbz),
        "split_axis_order": tuple(split_axis_order),
        "total_t": total_t,
        "var_idx": var_idx,
        "body": body,
        "heads": heads,
        "L": latents_l,
        "M": latents_m,
    }


def default_probe_coords():
    return [
        (-0.75, -0.75, -0.75, -1.00),
        (-0.75, -0.75,  0.75, -0.50),
        (-0.75,  0.75, -0.75,  0.00),
        (-0.75,  0.75,  0.75,  0.50),
        ( 0.75, -0.75, -0.75, -0.50),
        ( 0.75, -0.75,  0.75,  0.00),
        ( 0.75,  0.75, -0.75,  0.50),
        ( 0.75,  0.75,  0.75,  1.00),
        ( 0.00,  0.00,  0.00,  0.00),
        ( 0.125, -0.375, 0.625, 0.25),
    ]


def compute_affine(mn, mx):
    mn = np.asarray(mn, dtype=np.float64)
    mx = np.asarray(mx, dtype=np.float64)
    width = mx - mn
    scale = np.where(width < 1e-12, 0.0, 2.0 / width)
    offset = np.where(width < 1e-12, 0.0, -1.0 - 2.0 * mn / width)
    return scale, offset


def axis_split(g, n, block, num_blocks):
    gv = (g + 1.0) * 0.5 * float(n - 1)
    k = int(np.floor(gv / float(block)))
    k = max(0, min(k, num_blocks - 1))
    local = min(max(gv - float(k * block), 0.0), float(block - 1))
    return local / float(block - 1) * 2.0 - 1.0, k


def resolve_probe(model, world, domain_min, domain_max):
    scale, offset = compute_affine(domain_min, domain_max)
    g = np.asarray(world, dtype=np.float64) * scale + offset

    nx, ny, nz = model["dims"]
    bx, by, bz = model["blocks"]
    nbx, nby, nbz = model["grid"]
    split_axis_order = model["split_axis_order"]

    c2, xh = axis_split(g[0], nx, bx, nbx)
    c1, yh = axis_split(g[1], ny, by, nby)
    c0, zh = axis_split(g[2], nz, bz, nbz)
    block = (xh, yh, zh)
    nblocks = (nbx, nby, nbz)
    head = 0
    for axis in split_axis_order:
        head = head * nblocks[axis] + block[axis]
    in4 = np.array([[g[3], c0, c1, c2]], dtype=np.float64)
    return g, head, in4


def sine(model, x):
    return np.sin(model["omega"] * x)


def lin(wb, x):
    w, b = wb
    return x @ w.T + b


def sl(model, wb, x):
    return sine(model, lin(wb, x))


def rb(model, w0, w1, x):
    return 0.5 * (sl(model, w1, sl(model, w0, x)) + x)


def forward(model, in4, head):
    body = model["body"]
    heads = model["heads"]
    lvec = model["L"]
    mvec = model["M"]
    num_res = model["num_res"]

    c = sl(model, body[0], in4)
    c = sl(model, body[1], c * lvec[0])
    c = sl(model, body[2], c * lvec[1])
    for i in range(num_res):
        c = rb(model, body[3 + 2 * i], body[3 + 2 * i + 1], c * lvec[2 + i])

    f0 = rb(model, heads[head][0], heads[head][1], c * lvec[num_res + 2])
    f1 = sl(model, heads[head][2], f0 * mvec[head][0])
    f2 = sl(model, heads[head][3], f1 * mvec[head][1])
    raw = np.tanh(lin(heads[head][4], f2 * mvec[head][2]))[:, 0]
    return (raw + 1.0) * 0.5 * (model["umax"] - model["umin"]) + model["umin"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inr", required=True, help="STSR *_weights.bin path, or .pth path with matching *_weights.bin")
    parser.add_argument("--coord", nargs=4, action="append", type=float, metavar=("X", "Y", "Z", "T"))
    parser.add_argument(
        "--inr-domain",
        nargs=8,
        type=float,
        metavar=("XMIN", "YMIN", "ZMIN", "TMIN", "XMAX", "YMAX", "ZMAX", "TMAX"),
        default=[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
    )
    args = parser.parse_args()

    model = read_stsr(args.inr)
    coords = args.coord if args.coord else default_probe_coords()
    domain_min = args.inr_domain[:4]
    domain_max = args.inr_domain[4:]

    print(
        "STSR reference header: "
        f"dim={model['dims']} block={model['blocks']} grid={model['grid']} "
        f"split_axis_order={model['split_axis_order']} "
        f"var={model['var_idx']} u=[{model['umin']},{model['umax']}]"
    )
    for i, world in enumerate(coords):
        g, head, in4 = resolve_probe(model, world, domain_min, domain_max)
        value = forward(model, in4, head)[0]
        print(
            f"probe[{i}] "
            f"world=({world[0]:.9f},{world[1]:.9f},{world[2]:.9f},{world[3]:.9f}) "
            f"inr=({g[0]:.9f},{g[1]:.9f},{g[2]:.9f},{g[3]:.9f}) "
            f"head={head} "
            f"local=(t={in4[0,0]:.9f}, c0/z={in4[0,1]:.9f}, c1/y={in4[0,2]:.9f}, c2/x={in4[0,3]:.9f}) "
            f"value={value:.9f}"
        )


if __name__ == "__main__":
    main()
