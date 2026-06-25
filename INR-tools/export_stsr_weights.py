#!/usr/bin/env python3
"""
Export an STSR-INR checkpoint (TouKaienn/STSR-INR) to the binary format consumed
by the C++ renderer's INR::STSRModel loader.

STSR-INR is a *domain-split* time-varying scalar INR.  A shared trunk
(Synthesis_Net body, sin-modulated by a per-variable latent code) feeds N=2^k
heads, where head `b` reconstructs one axis-aligned octant of the volume.
Head order follows datasetInfo[*]["reverseBuffer"]["split_axis_order"].
For the ionization checkpoint this is [2,1,0], so z is split first, then y,
then x; x is the fastest-changing head index.

The Modulated_Net + per-head modulator_net paths depend ONLY on the variable's
latent code (not on coords/time), so all modulation vectors are precomputed here
once for the chosen variable and baked into the binary.  The renderer then only
runs the coordinate-driven Synthesis_Net trunk + the selected octant head.

Binary layout (little-endian, packed).  Magic 'STSR' lets the loader sniff it
apart from FCNN ('num_layers' int) and SIREN ('SIRN') binaries.

    [magic:uint32 = 0x52535453 ('STSR')]
    [version:int32 = 2]
    [in_dim:int32 = 4][hidden:int32 = 256][init_features:int32 = 64]
    [num_res:int32][num_heads:int32]
    [omega_0:float][u_min:float][u_max:float]
    [Nx,Ny,Nz:int32]      full volume dims (X fastest in the .raw layout)
    [Bx,By,Bz:int32]      HR block (octant) dims
    [nbx,nby,nbz:int32]   blocks per axis
    [split_axis_order:int32 * 3]  axis permutation, 0=x 1=y 2=z
    [total_time_samples:int32][variable_index:int32]

    body synthesis linears (in fixed order, 3 + 2*num_res of them):
        net.0, net.1, net.2, net.{3..}.net.0, net.{3..}.net.1, ...
    per-head synthesis linears (num_heads * 5):
        synthesis_net.0.net.0, .0.net.1, .1, .2, final_layer.0
    body latents L0..L7         (8 vectors)
    per-head modulator latents  (num_heads * 3 vectors: M0,M1,M2)

    linear  := [out:int32, in:int32, weight:float[out*in] (row-major [out,in]), bias:float[out]]
    vector  := [dim:int32, data:float[dim]]

Usage:
    python export_stsr_weights.py \
        -c D:/Data/INR/ionization/STSR-...-GT-600.pth \
        -l D:/Data/INR/ionization/Latent--...-GT-600.pth \
        --variable 3 \
        -o D:/Data/INR/ionization/STSR-...-GT-600_weights.bin
"""

import argparse
import re
import struct
import numpy as np
import torch

STSR_MAGIC = 0x52535453  # 'STSR' little-endian
STSR_VERSION = 2
OMEGA_0 = 30.0


def sine(x):
    return np.sin(OMEGA_0 * x)


class Net:
    """Numpy forward over a state_dict (float64) — mirrors the PyTorch model."""

    def __init__(self, state):
        self.W = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in state.items()}

    def lin(self, pfx, x):
        return x @ self.W[pfx + ".weight"].T + self.W[pfx + ".bias"]

    def sinelin(self, pfx, x):
        return sine(self.lin(pfx, x))

    def resblock(self, pfx, x):  # in==out, no transform branch
        h = self.sinelin(pfx + ".net.0.linear", x)
        h = self.sinelin(pfx + ".net.1.linear", h)
        return 0.5 * (h + x)


def precompute_latents(net, latent, num_res, num_heads):
    """Returns (L[0..num_res+2], per-head [(M0,M1,M2)]) for one latent code."""
    layer_num = num_res + 3
    L = [None] * layer_num
    L[0] = net.sinelin("Modulated_Net.net.0.linear", latent)
    L[1] = net.sinelin("Modulated_Net.net.1.linear", L[0])
    L[2] = net.sinelin("Modulated_Net.net.2.linear", L[1])
    for i in range(3, layer_num):
        L[i] = net.resblock(f"Modulated_Net.net.{i}", L[i - 1])
    M = []
    for h in range(num_heads):
        m0 = net.resblock(f"final_layers.{h}.modulator_net.0", L[layer_num - 1])
        m1 = net.sinelin(f"final_layers.{h}.modulator_net.1.linear", m0)
        m2 = net.sinelin(f"final_layers.{h}.modulator_net.2.linear", m1)
        M.append((m0, m1, m2))
    return L, M


def synth_head(net, coords, L, M, h, num_res, u_min, u_max):
    """Numpy reference of the renderer's per-sample forward (coords order t,c0,c1,c2)."""
    layer_num = num_res + 3
    C = net.sinelin("Synthesis_Net.net.0.linear", coords)
    C = net.sinelin("Synthesis_Net.net.1.linear", C * L[0])
    C = net.sinelin("Synthesis_Net.net.2.linear", C * L[1])
    for i in range(3, layer_num):
        C = net.resblock(f"Synthesis_Net.net.{i}", C * L[i - 1])
    f0 = net.resblock(f"final_layers.{h}.synthesis_net.0", C * L[layer_num - 1])
    f1 = net.sinelin(f"final_layers.{h}.synthesis_net.1.linear", f0 * M[h][0])
    f2 = net.sinelin(f"final_layers.{h}.synthesis_net.2.linear", f1 * M[h][1])
    raw = np.tanh(net.lin(f"final_layers.{h}.final_layer.0", f2 * M[h][2]))[:, 0]
    return (raw + 1.0) * 0.5 * (u_max - u_min) + u_min


def body_synth_pfxs(num_res):
    pfxs = ["Synthesis_Net.net.0.linear",
            "Synthesis_Net.net.1.linear",
            "Synthesis_Net.net.2.linear"]
    for i in range(3, num_res + 3):
        pfxs.append(f"Synthesis_Net.net.{i}.net.0.linear")
        pfxs.append(f"Synthesis_Net.net.{i}.net.1.linear")
    return pfxs


def head_synth_pfxs(h):
    return [f"final_layers.{h}.synthesis_net.0.net.0.linear",
            f"final_layers.{h}.synthesis_net.0.net.1.linear",
            f"final_layers.{h}.synthesis_net.1.linear",
            f"final_layers.{h}.synthesis_net.2.linear",
            f"final_layers.{h}.final_layer.0"]


def write_linear(f, W, pfx):
    w = W[pfx + ".weight"].astype(np.float32)
    b = W[pfx + ".bias"].astype(np.float32)
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    f.write(struct.pack("<ii", out_f, in_f))
    f.write(np.ascontiguousarray(w, dtype="<f4").tobytes())
    f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())


def write_vec(f, v):
    v = np.ascontiguousarray(v.ravel(), dtype="<f4")
    f.write(struct.pack("<i", int(v.size)))
    f.write(v.tobytes())


def export(args):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ck["model_state_dict"]
    info = ck["datasetInfo"]
    varlist = list(info.keys())
    var = args.variable
    var_name = varlist[var]
    rb = info[var_name]["reverseBuffer"]
    Nx, Ny, Nz = (int(x) for x in info[var_name]["dim"])
    Bx, By, Bz = (int(x) for x in rb["HR_split_dims"])
    split_axis_order = [int(x) for x in rb.get("split_axis_order", [2, 1, 0])]
    assert sorted(split_axis_order) == [0, 1, 2], \
        f"split_axis_order must be a permutation of [0,1,2], got {split_axis_order}"
    total_samples = int(info[var_name]["total_samples"])
    num_heads = sum(1 for k in state if k.endswith("final_layer.0.weight"))
    num_res = sum(1 for k in state
                  if re.fullmatch(r"Synthesis_Net\.net\.\d+\.net\.0\.linear\.weight", k))
    nbx, nby, nbz = Nx // Bx, Ny // By, Nz // Bz
    assert nbx * nby * nbz == num_heads, \
        f"block grid {nbx}x{nby}x{nbz} != num_heads {num_heads}"

    net = Net(state)
    mu = torch.load(args.latent, map_location="cpu",
                    weights_only=False)["latent_state_dict"]["weight_mu"]
    latent = mu[var:var + 1].detach().cpu().numpy().astype(np.float64)
    L, M = precompute_latents(net, latent, num_res, num_heads)

    with open(args.output, "wb") as f:
        f.write(struct.pack("<I", STSR_MAGIC))
        f.write(struct.pack("<i", STSR_VERSION))
        f.write(struct.pack("<iii", 4, 256, 64))
        f.write(struct.pack("<ii", num_res, num_heads))
        f.write(struct.pack("<fff", OMEGA_0, args.umin, args.umax))
        f.write(struct.pack("<iii", Nx, Ny, Nz))
        f.write(struct.pack("<iii", Bx, By, Bz))
        f.write(struct.pack("<iii", nbx, nby, nbz))
        f.write(struct.pack("<iii", *split_axis_order))
        f.write(struct.pack("<ii", total_samples, var))
        for pfx in body_synth_pfxs(num_res):
            write_linear(f, net.W, pfx)
        for h in range(num_heads):
            for pfx in head_synth_pfxs(h):
                write_linear(f, net.W, pfx)
        for i in range(num_res + 3):
            write_vec(f, L[i])
        for h in range(num_heads):
            write_vec(f, M[h][0]); write_vec(f, M[h][1]); write_vec(f, M[h][2])

    print(f"Wrote STSR binary -> {args.output}")
    print(f"  variable={var} ({var_name})  num_heads={num_heads}  num_res={num_res}")
    print(f"  full dim (X,Y,Z)=({Nx},{Ny},{Nz})  block=({Bx},{By},{Bz})  "
          f"grid=({nbx},{nby},{nbz})  split_axis_order={split_axis_order}  "
          f"total_time_samples={total_samples}")
    print(f"  u range baked = [{args.umin}, {args.umax}]  omega_0={OMEGA_0}")
    return ck, net, num_res, num_heads, L, M


def parity_test(args, ck, net, num_res, num_heads, L, M):
    """numpy synthesis-only vs full torch model output[:, head]."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    try:
        from stsr_model import STSR_INR  # optional local copy of repo model.py
    except Exception as e:
        print(f"(skip torch parity: {e}; pass --model-py-dir to enable)")
        return
    state = ck["model_state_dict"]
    m = STSR_INR(in_coords_dims=4, out_features=num_heads, init_features=64,
                 num_res=num_res, embedding_dims=256, outermost_linear=True, omega_0=OMEGA_0)
    m.load_state_dict(state); m.eval()
    mu = torch.load(args.latent, map_location="cpu",
                    weights_only=False)["latent_state_dict"]["weight_mu"]
    rng = np.random.default_rng(0)
    coords = rng.uniform(-1, 1, size=(128, 4)).astype(np.float64)
    with torch.no_grad():
        ref = m(torch.tensor(coords, dtype=torch.float32),
                mu[args.variable:args.variable + 1]).numpy()
    err = 0.0
    for h in range(num_heads):
        ours = synth_head(net, coords, L, M, h, num_res, 0.0, 1.0)
        ref_h = (ref[:, h] + 1.0) * 0.5  # match u=[0,1]
        err = max(err, float(np.max(np.abs(ours - ref_h))))
    print(f"  parity max|numpy-torch| = {err:.3e}  -> {'PASS' if err < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export STSR-INR checkpoint to renderer binary")
    p.add_argument("-c", "--checkpoint", required=True, help="STSR model .pth")
    p.add_argument("-l", "--latent", required=True, help="Latent table .pth")
    p.add_argument("-o", "--output", required=True, help="Output _weights.bin path")
    p.add_argument("--variable", type=int, default=3, help="Latent/variable index (default 3=GT)")
    p.add_argument("--umin", type=float, default=0.0, help="Map tanh out -> [umin,umax] (default 0)")
    p.add_argument("--umax", type=float, default=1.0, help="(default 1)")
    p.add_argument("--no-test", action="store_true", help="Skip torch parity check")
    args = p.parse_args()
    ck, net, num_res, num_heads, L, M = export(args)
    if not args.no_test:
        parity_test(args, ck, net, num_res, num_heads, L, M)
