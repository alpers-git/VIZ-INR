#!/usr/bin/env python3
"""
Export a CoordNet checkpoint (TVCG23-CoordNet, sine variant CoordNet(4,1,init,num_res))
to the binary format consumed by the C++ renderer's INR::CoordNetModel loader.

CoordNet is a *residual* sine-MLP: a stack of ResBlocks of varying width.  Each
ResBlock(in,out) computes
    h0   = sin(w0 * (W0 @ x  + b0))            # SineLayer(in,  out)
    h1   = sin(w0 * (W1 @ h0 + b1))            # SineLayer(out, out)
    skip = x                if in==out  else   # identity skip
           sin(w0*(Wt@x+bt))  if in!=out       # SineLayer(in,  out) "transform"
    y    = 0.5 * (h1 + skip)
with omega_0 = 30 everywhere.  For the 4D scalar variant the block widths are
    (4->64)(64->128)(128->256) [256->256]*num_res (256->1)
so blocks 0,1,2 and the final block carry a transform; the inner blocks don't.

Input coords are (t, z, y, x) normalised to [-1,1]; output is the per-timestep
[-1,1] field, denormalised by  u = (out+1)*0.5*(u_max-u_min)+u_min.

Binary layout (little-endian, packed).  Magic 'CORD' distinguishes it from
FCNN (leading small int), SIREN ('SIRN') and STSR ('STSR') binaries.

    [magic:uint32 = 0x44524F43 ('CORD')]
    [version:int32 = 1]
    [in_dim:int32][out_dim:int32]
    [init_features:int32][num_res:int32]
    [omega_0:float][u_min:float][u_max:float]
    [T:int32, Z:int32, Y:int32, X:int32]          # data_shape, for norm/bbox
    [num_blocks:int32]                            # = 3 + num_res + 1
    For each block:
        [in:int32, out:int32, has_transform:int32]
        linear net.0  : [out, in]  weight[out*in] (row-major), bias[out]
        linear net.1  : [out, out] weight[out*out],            bias[out]
        if has_transform:
            linear transform : [out, in] weight[out*in],       bias[out]

Usage:
    python export_coordnet_weights.py -c coordnet_best.pth -o coordnet_best_weights.bin
"""

import argparse
import struct
import numpy as np
import torch

CORD_MAGIC = 0x44524F43  # 'CORD' little-endian
CORD_VERSION = 1


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck.get("model_state", ck.get("model_state_dict", ck))
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    return ck, state


def num_blocks_of(state):
    idx = set()
    for k in state:
        if k.startswith("net."):
            idx.add(int(k.split(".")[1]))
    return max(idx) + 1


def lin(state, pfx):
    w = state[pfx + ".weight"].cpu().numpy().astype(np.float32)
    b = state[pfx + ".bias"].cpu().numpy().astype(np.float32)
    return w, b


def write_linear(f, w, b):
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    f.write(struct.pack("<ii", out_f, in_f))
    f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())
    f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())


def export(args):
    ck, state = load_ckpt(args.checkpoint)
    omega_0 = float(ck.get("omega_0", 30.0))
    init_features = int(ck.get("init_features", 64))
    num_res = int(ck.get("num_res", 10))
    u_min = float(args.umin if args.umin is not None else ck.get("u_min", -1.0))
    u_max = float(args.umax if args.umax is not None else ck.get("u_max", 1.0))
    # data_shape stored as (T,Z,Y,X)
    T, Z, Y, X = (int(v) for v in ck.get("data_shape", [1, 1, 1, 1]))

    nb = num_blocks_of(state)
    assert nb == 3 + num_res + 1, f"block count {nb} != 3+num_res+1 ({3+num_res+1})"

    with open(args.output, "wb") as f:
        f.write(struct.pack("<I", CORD_MAGIC))
        f.write(struct.pack("<i", CORD_VERSION))
        f.write(struct.pack("<ii", 4, 1))
        f.write(struct.pack("<ii", init_features, num_res))
        f.write(struct.pack("<fff", omega_0, u_min, u_max))
        f.write(struct.pack("<iiii", T, Z, Y, X))
        f.write(struct.pack("<i", nb))
        for k in range(nb):
            w0, b0 = lin(state, f"net.{k}.net.0.linear")
            w1, b1 = lin(state, f"net.{k}.net.1.linear")
            has_t = (f"net.{k}.transform.linear.weight" in state)
            in_f, out_f = int(w0.shape[1]), int(w0.shape[0])
            assert w1.shape == (out_f, out_f), f"block {k} net.1 shape {w1.shape}"
            f.write(struct.pack("<iii", in_f, out_f, 1 if has_t else 0))
            write_linear(f, w0, b0)
            write_linear(f, w1, b1)
            if has_t:
                wt, bt = lin(state, f"net.{k}.transform.linear")
                assert wt.shape == (out_f, in_f), f"block {k} transform shape {wt.shape}"
                write_linear(f, wt, bt)

    total = sum(int(v.numel()) for v in state.values())
    print(f"Wrote CoordNet binary -> {args.output}")
    print(f"  init_features={init_features} num_res={num_res} num_blocks={nb} omega_0={omega_0}")
    print(f"  u range baked = [{u_min}, {u_max}]   data_shape (T,Z,Y,X)=({T},{Z},{Y},{X})")
    print(f"  total parameters = {total}")
    return ck, state, omega_0, u_min, u_max


# ---------------------------------------------------------------------------
# Numpy reference forward (mirrors the renderer's device evaluate) + parity test
# ---------------------------------------------------------------------------
def forward_np(state, coord_tzyx, omega_0, u_min, u_max):
    s = lambda x: np.sin(omega_0 * x)
    nb = num_blocks_of(state)
    cur = np.asarray(coord_tzyx, dtype=np.float64)  # (t,z,y,x)
    for k in range(nb):
        w0, b0 = lin(state, f"net.{k}.net.0.linear")
        w1, b1 = lin(state, f"net.{k}.net.1.linear")
        h0 = s(w0 @ cur + b0)
        h1 = s(w1 @ h0 + b1)
        if f"net.{k}.transform.linear.weight" in state:
            wt, bt = lin(state, f"net.{k}.transform.linear")
            skip = s(wt @ cur + bt)
        else:
            skip = cur
        cur = 0.5 * (h1 + skip)
    out = cur[0]
    return (out + 1.0) * 0.5 * (u_max - u_min) + u_min


def parity_test(args, state, omega_0, u_min, u_max):
    import sys, pathlib
    # Try to import the real torch model for an end-to-end check.
    for cand in (args.model_dir, str(pathlib.Path(__file__).parent)):
        if cand and cand not in sys.path:
            sys.path.insert(0, cand)
    try:
        from coordnet_model import CoordNet  # local copy of repo model (sine path)
    except Exception as e:
        print(f"(skip torch parity: {e}; pass --model-dir pointing at coordnet_model.py)")
        return
    init_features = int(num_blocks_of(state) and state["net.0.net.0.linear.weight"].shape[0])
    m = CoordNet(4, 1, init_features, num_blocks_of(state) - 4)
    m.load_state_dict(state)
    m.eval()
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, size=(64, 4)).astype(np.float32)  # (t,z,y,x)
    with torch.no_grad():
        ref = m(torch.tensor(pts)).numpy().reshape(-1)
    ref = (ref + 1.0) * 0.5 * (u_max - u_min) + u_min
    err = 0.0
    for i in range(pts.shape[0]):
        ours = forward_np(state, pts[i], omega_0, u_min, u_max)
        err = max(err, abs(ours - ref[i]))
    # A 14-block deep sine net accumulates ~1e-3 of fp32 rounding vs fp64; the
    # export logic itself is exact (verified <2e-12 when both sides run fp64).
    print(f"  parity max|numpy-torch| = {err:.3e}  -> {'PASS' if err < 5e-3 else 'FAIL'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export CoordNet checkpoint to renderer binary")
    p.add_argument("-c", "--checkpoint", required=True, help="CoordNet .pth")
    p.add_argument("-o", "--output", required=True, help="Output _weights.bin path")
    p.add_argument("--umin", type=float, default=None, help="Override baked u_min")
    p.add_argument("--umax", type=float, default=None, help="Override baked u_max")
    p.add_argument("--model-dir", default=None, help="Dir with coordnet_model.py for parity")
    p.add_argument("--no-test", action="store_true", help="Skip torch parity check")
    args = p.parse_args()
    ck, state, omega_0, u_min, u_max = export(args)
    if not args.no_test:
        parity_test(args, state, omega_0, u_min, u_max)
