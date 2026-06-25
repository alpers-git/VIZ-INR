"""Train CoordNet on the time-varying Vortex (vorts) dataset as ONE 4D INR
that maps (t, z, y, x) in [-1,1]^4 -> scalar (the per-timestep [-1,1] field).

This is the CoordNet "temporal" application with interval=0, i.e. fit ALL 90
timesteps so a single network encodes the entire time-varying volume. Faithful
to TVCG23-CoordNet: same architecture, Adam, MSE, omega_0=30, coords order
(t,z,y,x), input normalised to [-1,1].

Checkpoint format adds the metadata the renderer exporter needs.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from torch import nn

from coordnet_model import CoordNet


def load_volumes(data_dir, dims):
    X, Y, Z = dims
    N = X * Y * Z
    files = sorted(glob.glob(os.path.join(data_dir, '*.raw')))
    assert files, f'no .raw files in {data_dir}'
    vols = np.empty((len(files), N), dtype=np.float32)
    umin, umax = np.inf, -np.inf
    for i, f in enumerate(files):
        d = np.fromfile(f, dtype='<f4')
        assert d.size == N, f'{f}: size {d.size} != {N}'
        # vorts_norm is already in [-1,1]; replicate CoordNet's per-timestep
        # min-max -> [-1,1] (identity here, robust if a raw file isn't pre-norm).
        lo, hi = float(d.min()), float(d.max())
        umin, umax = min(umin, lo), max(umax, hi)
        if hi > lo:
            d = 2.0 * (d - lo) / (hi - lo) - 1.0
        vols[i] = d
    return torch.from_numpy(vols), (umin, umax), files


def make_coords(g, T, X, Y, Z, device):
    """g: int64 global flat indices in [0, T*X*Y*Z). Returns (t,z,y,x) in [-1,1]."""
    N = X * Y * Z
    ti = (g // N)
    idx = (g % N)
    x = idx % X
    y = (idx // X) % Y
    z = idx // (X * Y)
    def nrm(v, n):
        return v.float() * (2.0 / max(n - 1, 1)) - 1.0
    t = nrm(ti, T)
    return torch.stack([nrm(ti, T), nrm(z, Z), nrm(y, Y), nrm(x, X)], dim=1).to(device)


def psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2).item()
    if mse <= 0:
        return 99.0
    # data range is 2.0 ([-1,1])
    return 20.0 * np.log10(2.0) - 10.0 * np.log10(mse)


@torch.no_grad()
def eval_timestep(model, vols, ti, dims, device, batch=200000):
    X, Y, Z = dims
    T = vols.shape[0]
    N = X * Y * Z
    gt = vols[ti].to(device)
    base = ti * N
    out = torch.empty(N, device=device)
    for s in range(0, N, batch):
        e = min(s + batch, N)
        g = torch.arange(base + s, base + e, device=device)
        c = make_coords(g, T, X, Y, Z, device)
        out[s:e] = model(c).view(-1)
    return psnr(out, gt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--dims', type=int, nargs=3, default=[128, 128, 128])  # X Y Z
    p.add_argument('--init', type=int, default=64)
    p.add_argument('--num_res', type=int, default=10)
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--batch', type=int, default=64000)
    p.add_argument('--steps_per_epoch', type=int, default=400)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--ckpt_every', type=int, default=10)
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_amp = (device == 'cuda' and not args.no_amp)

    X, Y, Z = args.dims
    vols, (umin, umax), files = load_volumes(args.data_dir, args.dims)
    T = vols.shape[0]
    N = X * Y * Z
    total = T * N
    print(f'[data] {T} timesteps, dims(X,Y,Z)=({X},{Y},{Z}), '
          f'{total/1e6:.1f}M voxels, global u-range=[{umin:.4f},{umax:.4f}]', flush=True)

    vols_gpu = vols.to(device)  # 90*2M*4 = 755MB, fits on 8GB

    model = CoordNet(4, 1, args.init, args.num_res).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f'[model] CoordNet init={args.init} num_res={args.num_res} '
          f'params={nparam/1e6:.3f}M', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           betas=(0.9, 0.999), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                       eta_min=args.lr * 0.05)
    crit = nn.MSELoss()

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for _ in range(args.steps_per_epoch):
            g = torch.randint(0, total, (args.batch,), device=device, dtype=torch.long)
            coords = make_coords(g, T, X, Y, Z, device)
            target = vols_gpu.view(-1)[g]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                pred = model(coords).view(-1)
                loss = crit(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
        sched.step()
        dt = time.time() - t0
        avg = running / args.steps_per_epoch
        print(f'[ep {ep:4d}/{args.epochs}] mse={avg:.6e} lr={sched.get_last_lr()[0]:.2e} '
              f'({dt:.1f}s, {args.steps_per_epoch*args.batch/dt/1e6:.1f}M pts/s)', flush=True)

        if ep % args.ckpt_every == 0 or ep == 1 or ep == args.epochs:
            model.eval()
            ps = [eval_timestep(model, vols_gpu, ti, args.dims, device)
                  for ti in (0, T // 2, T - 1)]
            mean_ps = float(np.mean(ps))
            print(f'        PSNR t0={ps[0]:.2f} tmid={ps[1]:.2f} '
                  f'tlast={ps[2]:.2f} | mean={mean_ps:.2f} dB', flush=True)
            ckpt = {
                'model_state': model.state_dict(),
                'arch': 'CoordNet',
                'in_features': 4, 'out_features': 1,
                'init_features': args.init, 'num_res': args.num_res,
                'omega_0': 30.0,
                'coords_order': 'tzyx',
                'u_min': float(umin), 'u_max': float(umax),
                'data_shape': [T, Z, Y, X],   # (T,Z,Y,X) like the SIREN exporter
                'dims_xyz': [X, Y, Z],
                'epoch': ep, 'psnr_mean': mean_ps,
            }
            torch.save(ckpt, os.path.join(args.out_dir, f'coordnet_ep{ep:04d}.pth'))
            torch.save(ckpt, os.path.join(args.out_dir, 'coordnet_latest.pth'))
            if mean_ps > best:
                best = mean_ps
                torch.save(ckpt, os.path.join(args.out_dir, 'coordnet_best.pth'))
                print(f'        -> new best ({best:.2f} dB) saved', flush=True)

    print(f'[done] best mean PSNR = {best:.2f} dB', flush=True)


if __name__ == '__main__':
    main()
