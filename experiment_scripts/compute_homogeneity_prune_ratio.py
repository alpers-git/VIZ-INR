#!/usr/bin/env python3
"""Compute homogeneity-pruning macrocell ratios for the S05 and cylinder INRs.

Goal
----
For both datasets, build a 64x64x64x20 macrocell grid (the same lattice the C++
renderer builds), apply the homogeneity-culling test, and report the fraction of
macrocells that would be pruned at the critical-point thresholds:

    S05      : threshold = 0.12
    cylinder : threshold = 0.16
    falloff  : 0.005757   (the second -hmthr parameter, from run_homogeneity_bench*.py)

Transfer-function awareness
---------------------------
The homogeneity test itself is TF-independent, but the TF decides which cells are
actually *visible* (carry opacity).  We parse the per-dataset .tf (S05 -> main.tf,
cylinder -> cylinder.tf), reproduce the renderer's majorant opacity for each cell
(max TF opacity over the cell's [min,max], exactly as UpdateMajorants in
accel/macrocell_grid.cu), and report pruning both over ALL cells and restricted to
the VISIBLE (opacity-bearing) cells — the latter is the meaningful "are we pruning
signal?" number.

Why this is faithful to the renderer
------------------------------------
1. Macrocell construction (renderer/accel/macrocell_grid.cu, MODE 1 == LATTICE,
   which is what the build uses: MACROCELL_CONSTRUCTION_MODE=1 / LATTICE_REDUCTION_MC).
   A 4x4x4 block of cells is sampled on a 9x9x9 half-step lattice; each cell's
   (min,max) is reduced from the 3x3x3 lattice neighbourhood spanning the cell at
   relative offsets {0, 0.5, 1.0}.  Globally this is a half-cell lattice of
   2*64+1 = 129 points per axis, and cell (cx,cy,cz) reduces lattice block
   [2*cx : 2*cx+3] in each axis.  That is exactly a 3x3x3 max/min-pool with
   stride 2 over the 129^3 lattice -> 64^3 cells.

2. Coordinate domain.  The renderer's INR input domain defaults to (--bounds + -tr)
   (viewer.cpp), and compute_affine() maps that domain exactly onto [-1,1]^4
   (inr.cu).  Both benchmarks use --bounds = the rendered AABB and -tr -1 1, so the
   world bounds cancel: sampling the macrocell grid over the world AABB is identical
   to evaluating the network on a [-1,1]^3 spatial lattice.  The 20 temporal slices
   are sampled at world-time linspace(tr.x, tr.y, 20) = linspace(-1,1,20), which the
   affine maps to network time linspace(-1,1,20).

3. Output units.  The macrocell stores the raw INR scalar that evaluate() returns:
     - SIREN (cylinder): denormalised physical u = (out+1)*0.5*(u_max-u_min)+u_min
     - FCNN  (S05)     : raw_fcnn_output * scale_lac
   The homogeneity test compares (max-min) of those stored values against the
   threshold (wavefront_kernels.cu / standard_kernels.cu), so we reproduce the
   same units.

Homogeneity culling test (renderer/pipelines/.../*_kernels.cu)
-------------------------------------------------------------
   range = max - min
   - range <  threshold                      -> always pruned (hard skip)
   - threshold <= range < threshold+falloff  -> stochastically pruned with
                                                probability 1 - (range-threshold)/falloff
   - range >= threshold+falloff              -> never pruned

Assumptions / caveats
---------------------
* FP32 throughout.  The renderer's tensor-core macrocell path runs SIREN/FCNN
  hidden layers in FP16 (WMMA); that can nudge individual values slightly, but the
  pruned-fraction distribution is essentially unaffected.
* torch.sin is used; the renderer's scalar SIREN uses __sinf (fast intrinsic).
  Negligible for the (max-min) distribution.
* Uses 20 temporal grids for BOTH datasets per the request (the cylinder bench
  script actually used 40; the per-slice pruned fraction is stable in the slice
  count, so 20 is representative).

Run:
    .venv/Scripts/python.exe compute_homogeneity_prune_ratio.py
"""

import csv
import sys
from pathlib import Path

# Make box-drawing / arrow glyphs printable on Windows consoles (cp1252).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Grid / culling parameters ───────────────────────────────────────────────
GRID      = 64                       # spatial macrocells per axis
LAT       = 2 * GRID + 1             # 129 half-step lattice points per axis
N_TIME    = 20                       # temporal macrocell slices (4th -mc dim)
FALLOFF   = 0.005757                 # 2nd -hmthr parameter (fixed in the benches)
CHUNK     = 1 << 19                  # network eval batch size (points)

# Critical-point thresholds identified from the PSNR/FLIP sweeps.
CRITICAL = {"s05": 0.12, "cylinder": 0.16}

# Threshold sweep mirrors the bench scripts (0.0125 .. 0.25).
SWEEP = [round(0.0125 * k, 6) for k in range(1, 21)]

VIS_EPS = 1e-6                       # a cell is "visible" if its TF majorant opacity > this

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR    = SCRIPT_DIR / "homogenity_bench"
S05_CKPT   = SCRIPT_DIR / "S05_700" / "launch_sigt0_1_sigs0_3" / "ckpt_latest.pth"
CYL_CKPT   = Path("D:/Data/INR/cylinder/cylinder.pt")
_TFDIR     = SCRIPT_DIR / "renderer" / "assets" / "tfs"
# Per dataset, evaluate against multiple TFs (reusing the same macrocell grid):
#   - the production TF the user asked about (main.tf / cylinder.tf)
#   - the *_hom_cul.tf the homogeneity benchmarks (and the paper's PSNR/FPS plots)
#     actually rendered with — this is the authoritative one for the critical points.
TF_SETS    = {"s05":      [_TFDIR / "main.tf",     _TFDIR / "hom_cul.tf"],
              "cylinder": [_TFDIR / "cylinder.tf", _TFDIR / "cylinder_hom_cul.tf"]}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ═══════════════════════════════════════════════════════════════════════════
# Model definitions (exact replicas of the training / renderer-reference code)
# ═══════════════════════════════════════════════════════════════════════════
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class FCNN(nn.Module):
    """meinr_lite/model.py FCNN: num_layers x [Linear+Swish] then Linear(.,1)."""
    def __init__(self, Nin, num_layers=5):
        super().__init__()
        self.nn = nn.ModuleList()
        for _ in range(num_layers):
            self.nn.append(nn.Linear(Nin, Nin, bias=True))
            self.nn.append(Swish())
        self.nn.append(nn.Linear(Nin, 1, bias=True))

    def forward(self, x):
        for layer in self.nn:
            x = layer(x)
        return x


class NNModel(nn.Module):
    """meinr_lite/model.py NNModel: Gaussian Fourier features -> FCNN -> *scale_lac.

    gauss is a stored (non-trainable) parameter loaded from the checkpoint.
    """
    def __init__(self, N_dim=4, N_feat=128, N_layers=5, scale_lac=0.1):
        super().__init__()
        self.fcnn = FCNN(2 * N_feat, N_layers)
        self.scale_lac = scale_lac
        self.gauss = nn.Parameter(torch.zeros(N_dim, N_feat), requires_grad=False)

    def forward(self, x):                       # x: [N,4] order (t,z,y,x), in [-1,1]
        ff = torch.matmul(x, self.gauss) * 2.0 * np.pi
        ff = torch.cat((torch.cos(ff), torch.sin(ff)), dim=-1)
        return (self.fcnn(ff) * self.scale_lac).squeeze(-1)


class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_f, out_f)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """query.py SIREN: in_dim -> [SineLayer]*n_hidden -> Linear(.,out_dim)."""
    def __init__(self, in_dim=4, hidden_dim=256, n_hidden=5, out_dim=1, omega_0=30.0):
        super().__init__()
        layers = [SineLayer(in_dim, hidden_dim, omega_0)]
        for _ in range(n_hidden - 1):
            layers.append(SineLayer(hidden_dim, hidden_dim, omega_0))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords):
        return self.net(coords)


# ═══════════════════════════════════════════════════════════════════════════
# Loaders -> return an eval_fn(coords[N,4]) -> values[N] in renderer output units
# ═══════════════════════════════════════════════════════════════════════════
def load_s05():
    ckpt = torch.load(S05_CKPT, map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in ckpt["nn_model"].items()}
    model = NNModel(N_dim=4, N_feat=128, N_layers=5, scale_lac=0.1)
    model.load_state_dict(state)
    model.eval().to(DEVICE)

    @torch.no_grad()
    def eval_fn(coords):
        return model(coords)                    # already * scale_lac
    return eval_fn, {"u_min": None, "u_max": None}


def load_cylinder():
    ckpt = torch.load(CYL_CKPT, map_location="cpu", weights_only=False)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state"].items()}
    model = SIREN(in_dim=4, hidden_dim=ckpt["hidden_dim"], n_hidden=ckpt["hidden_layers"],
                  out_dim=1, omega_0=ckpt["omega_0"])
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    u_min, u_max = float(ckpt["u_min"]), float(ckpt["u_max"])

    @torch.no_grad()
    def eval_fn(coords):
        out = model(coords).squeeze(-1)
        return (out + 1.0) * 0.5 * (u_max - u_min) + u_min   # denormalise to physical u
    return eval_fn, {"u_min": u_min, "u_max": u_max}


# ═══════════════════════════════════════════════════════════════════════════
# Transfer function (.tf) — parse + per-cell majorant opacity
# ═══════════════════════════════════════════════════════════════════════════
def parse_tf(path):
    """Parse an ImTFN .tf file -> (value_range, opacity_scale, pos[], op[]).

    Layout: line0 = opacity_scale, line1 = value range (min max), line2 = colormap
    width, then a binary RGB colormap blob, a name line, an int count, and `count`
    trailing 'position opacity' alpha control points (position & opacity in [0,1]).
    We read value_range/opacity_scale from the head and the alpha points from the
    tail (robust to the binary blob in the middle).
    """
    import re
    raw = open(path, "rb").read().decode("latin-1")
    lines = raw.split("\n")
    opacity_scale = float(lines[0].strip())
    vr = tuple(float(x) for x in lines[1].split()[:2])
    two_floats = re.compile(r"^\s*-?\d+(?:\.\d+)?(?:e-?\d+)?\s+-?\d+(?:\.\d+)?(?:e-?\d+)?\s*$")
    pairs, i = [], len(lines) - 1
    while i >= 0:
        if lines[i].strip() == "":
            i -= 1
            continue
        if two_floats.match(lines[i]):
            pairs.append([float(v) for v in lines[i].split()])
            i -= 1
        else:
            break
    pairs.reverse()
    count = int(lines[i].strip())
    assert count == len(pairs), f"{path}: declared {count} alpha points, parsed {len(pairs)}"
    pos = np.array([p[0] for p in pairs], dtype=np.float64)
    op  = np.clip(np.array([p[1] for p in pairs], dtype=np.float64), 0.0, None)  # -0 -> 0
    order = np.argsort(pos)
    return vr, opacity_scale, pos[order], op[order]


def tf_cell_majorant(cmin, cmax, vr, opacity_scale, pos, op):
    """Max TF opacity over each cell's [min,max] — mirrors UpdateMajorants.

    cmin/cmax: 1-D numpy arrays of cell min/max scalars.  Returns majorant opacity.
    The max of the piecewise-linear opacity over [norm_min,norm_max] is attained at
    an endpoint or at a control-point vertex inside the interval.
    """
    a, b = vr
    inv = 1.0 / (b - a)
    nlo = np.clip((np.minimum(cmin, cmax) - a) * inv, 0.0, 1.0)
    nhi = np.clip((np.maximum(cmin, cmax) - a) * inv, 0.0, 1.0)
    maj = np.maximum(np.interp(nlo, pos, op), np.interp(nhi, pos, op))   # endpoints
    for pi, oi in zip(pos, op):                                          # interior vertices
        maj = np.maximum(maj, np.where((pi >= nlo) & (pi <= nhi), oi, 0.0))
    return maj * opacity_scale


# ═══════════════════════════════════════════════════════════════════════════
# Macrocell construction (MODE 1 lattice) -> per-slice cell (min,max)
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def eval_lattice_volume(eval_fn, zf, yf, xf, t_val):
    """Evaluate the network on the 129^3 lattice at one time -> [129,129,129]."""
    n = xf.numel()
    out = torch.empty(n, device=DEVICE, dtype=torch.float32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        tf = torch.full((e - s,), float(t_val), device=DEVICE, dtype=torch.float32)
        coords = torch.stack([tf, zf[s:e], yf[s:e], xf[s:e]], dim=-1)  # (t,z,y,x)
        out[s:e] = eval_fn(coords).float()
    return out.reshape(LAT, LAT, LAT)


@torch.no_grad()
def macrocell_minmax_per_slice(eval_fn):
    """Return (mins, maxs): lists of N_TIME tensors, each [GRID^3] cell min / max."""
    ax = torch.linspace(-1.0, 1.0, LAT, device=DEVICE)
    Z, Y, X = torch.meshgrid(ax, ax, ax, indexing="ij")
    zf, yf, xf = Z.reshape(-1), Y.reshape(-1), X.reshape(-1)
    times = torch.linspace(-1.0, 1.0, N_TIME)

    mins, maxs = [], []
    for ti, t_val in enumerate(times):
        vol = eval_lattice_volume(eval_fn, zf, yf, xf, t_val)[None, None]  # [1,1,129,129,129]
        cmax = F.max_pool3d(vol, kernel_size=3, stride=2).reshape(-1).cpu()   # [64^3]
        cmin = (-F.max_pool3d(-vol, kernel_size=3, stride=2)).reshape(-1).cpu()
        mins.append(cmin)
        maxs.append(cmax)
        rng = cmax - cmin
        print(f"    slice {ti + 1:2d}/{N_TIME}  t={float(t_val):+.4f}  "
              f"cells={rng.numel()}  range[min/med/max]="
              f"{rng.min():.4f}/{rng.median():.4f}/{rng.max():.4f}", flush=True)
    return mins, maxs


# ═══════════════════════════════════════════════════════════════════════════
# Pruning statistics
# ═══════════════════════════════════════════════════════════════════════════
def prune_fractions(ranges, threshold, falloff):
    """(hard_pruned_fraction, expected_pruned_fraction_incl_stochastic_falloff)."""
    hard = (ranges < threshold).float().mean().item()
    skip = torch.zeros_like(ranges)
    skip[ranges < threshold] = 1.0
    zone = (ranges >= threshold) & (ranges < threshold + falloff)
    skip[zone] = 1.0 - (ranges[zone] - threshold) / falloff
    return hard, skip.mean().item()


def analyse(name, eval_fn, meta):
    """Build the macrocell grid once, then report pruning under each TF in TF_SETS."""
    print(f"\n{'=' * 80}\n{name.upper()}  —  building {GRID}x{GRID}x{GRID}x{N_TIME} macrocell grid")
    if meta.get("u_min") is not None:
        print(f"  output units: physical u in [{meta['u_min']:.4f}, {meta['u_max']:.4f}] "
              f"(range {meta['u_max'] - meta['u_min']:.4f})")
    print(f"{'=' * 80}")

    mins, maxs = macrocell_minmax_per_slice(eval_fn)
    cmin = torch.cat(mins)
    cmax = torch.cat(maxs)
    allr = cmax - cmin
    n_cells = allr.numel()
    thr = CRITICAL[name]
    cmin_np = cmin.numpy().astype(np.float64)
    cmax_np = cmax.numpy().astype(np.float64)

    hard_all, exp_all = prune_fractions(allr, thr, FALLOFF)
    print(f"\n  Total macrocells: {n_cells:,}  ({GRID}^3 x {N_TIME})")
    print(f"  range=max-min over all cells: min={allr.min():.5f}  median={allr.median():.5f}  "
          f"mean={allr.mean():.5f}  max={allr.max():.5f}")
    print(f"  ALL cells pruned at critical thr {thr}: {hard_all * 100:.2f}% (hard) / "
          f"{exp_all * 100:.2f}% (incl. falloff)")

    rows = []
    per_tf = []
    for tf_path in TF_SETS[name]:
        vr, oscale, pos, op = parse_tf(tf_path)
        maj = tf_cell_majorant(cmin_np, cmax_np, vr, oscale, pos, op)
        visible = torch.from_numpy(maj > VIS_EPS)
        n_vis = int(visible.sum())
        occ = n_vis / n_cells
        rvis = allr[visible]

        print(f"\n  ── TF: {tf_path.name}  (value range {vr}, {len(pos)} alpha pts) ──")
        print(f"     VISIBLE cells (majorant opacity > {VIS_EPS:g}): {n_vis:,} = {occ * 100:.2f}% "
              f"of all cells")
        print(f"     {'threshold':>10} {'pruned ALL':>11} {'pruned VISIBLE':>15}   "
              f"(jump in VISIBLE)")
        prev_vis = None
        for t in SWEEP:
            ha, ea = prune_fractions(allr, t, FALLOFF)
            hv, ev = prune_fractions(rvis, t, FALLOFF)
            marker = "  <== CRITICAL" if abs(t - thr) < 1e-9 else ""
            jump = f"  (+{(hv - prev_vis) * 100:5.2f} pts)" if prev_vis is not None else ""
            print(f"     {t:>10.4f} {ha * 100:>10.2f}% {hv * 100:>14.2f}%{jump}{marker}")
            rows.append({"dataset": name, "tf": tf_path.name, "threshold": t, "falloff": FALLOFF,
                         "n_cells": n_cells, "n_visible": n_vis, "occupancy": occ,
                         "frac_pruned_all_hard": ha, "frac_pruned_all_expected": ea,
                         "frac_pruned_visible_hard": hv, "frac_pruned_visible_expected": ev})
            prev_vis = hv

        hv, ev = prune_fractions(rvis, thr, FALLOFF)
        print(f"     >>> at critical thr {thr}: VISIBLE pruned {hv * 100:.2f}% (hard) / "
              f"{ev * 100:.2f}% (falloff)  -> surviving {100 - hv * 100:.2f}%")
        per_tf.append({"tf": tf_path.name, "occ": occ, "vis_hard": hv, "vis_exp": ev})

    return rows, {"thr": thr, "all_hard": hard_all, "all_exp": exp_all, "tfs": per_tf}


def main():
    if not S05_CKPT.exists():
        raise SystemExit(f"S05 checkpoint not found: {S05_CKPT}")
    if not CYL_CKPT.exists():
        raise SystemExit(f"cylinder checkpoint not found: {CYL_CKPT}")
    for k, paths in TF_SETS.items():
        for p in paths:
            if not p.exists():
                raise SystemExit(f"transfer function not found for {k}: {p}")

    print(f"Device: {DEVICE}   |   grid {GRID}^3 x {N_TIME} temporal slices   "
          f"|   lattice {LAT}^3/slice   |   falloff {FALLOFF}")

    all_rows = []
    summary = {}

    s05_fn, s05_meta = load_s05()
    rows, summary["s05"] = analyse("s05", s05_fn, s05_meta)
    all_rows += rows

    cyl_fn, cyl_meta = load_cylinder()
    rows, summary["cylinder"] = analyse("cylinder", cyl_fn, cyl_meta)
    all_rows += rows

    # Write CSV.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "homogeneity_prune_ratio.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "dataset", "tf", "threshold", "falloff", "n_cells", "n_visible", "occupancy",
            "frac_pruned_all_hard", "frac_pruned_all_expected",
            "frac_pruned_visible_hard", "frac_pruned_visible_expected"])
        w.writeheader()
        w.writerows(all_rows)

    print(f"\n{'#' * 80}")
    print("SUMMARY — macrocell pruning ratio at the selected critical thresholds")
    print(f"  ({GRID}x{GRID}x{GRID}x{N_TIME} grid, falloff={FALLOFF}; VISIBLE = TF majorant opacity > 0)")
    print(f"{'#' * 80}")
    print(f"  {'dataset':<9} {'thr':>5} {'TF':>20} {'occupied%':>10} "
          f"{'pruned ALL%':>12} {'pruned VISIBLE%':>16}")
    for name in ("s05", "cylinder"):
        s = summary[name]
        for tf in s["tfs"]:
            print(f"  {name:<9} {s['thr']:>5} {tf['tf']:>20} {tf['occ'] * 100:>9.2f}% "
                  f"{s['all_hard'] * 100:>11.2f}% {tf['vis_hard'] * 100:>15.2f}%")
    print(f"\nPer-threshold table (ALL + VISIBLE, per TF) written to: {csv_path}")


if __name__ == "__main__":
    main()
