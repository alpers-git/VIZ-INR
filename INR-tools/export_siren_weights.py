#!/usr/bin/env python3
"""
Export a SIREN PyTorch checkpoint (e.g. D:/Data/INR/tangaroa/tangaroa.pt) to the
binary format consumed by the C++ renderer's INR::SIRENModel loader.

Binary layout (little-endian, packed):

    [magic:uint32 = 'SIRN' = 0x4E524953]
    [version:int32 = 1]
    [num_hidden:int32]        ( = number of sine layers; tangaroa = 5)
    [in_dim:int32]            ( = 4)
    [hidden_dim:int32]        ( = 256)
    [out_dim:int32]           ( = 1)
    [omega_0:float32]         ( = 30.0)
    [u_min:float32]
    [u_max:float32]
    [T:int32, Z:int32, Y:int32, X:int32]

    For each layer i in [0 .. num_hidden]   (total = num_hidden + 1 layers):
        [out_features:int32, in_features:int32]
        [weight:float32 * out_features * in_features]   (row-major  [out, in])
        [bias  :float32 * out_features]

The renderer detects this file via the 'SIRN' magic; the FCNN loader's binary
starts with a small positive `num_layers` int which can never collide with that
magic value.

Run:
    python export_siren_weights.py -c D:/Data/INR/tangaroa/tangaroa.pt \\
                                   -o D:/Data/INR/tangaroa/tangaroa_weights.bin
"""

import argparse
import struct
import sys

import numpy as np
import torch


SIREN_MAGIC = 0x4E524953  # 'SIRN' little-endian


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    required = ["model_state", "u_min", "u_max", "data_shape",
                "hidden_dim", "hidden_layers", "omega_0"]
    for k in required:
        if k not in ckpt:
            raise KeyError(f"checkpoint missing required key: {k}")

    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state"].items()}
    return ckpt, state


def collect_layers(state, num_hidden):
    """Returns a list of (weight, bias) numpy arrays, length = num_hidden + 1.

    PyTorch SIREN ordering (from `D:/Data/INR/tangaroa/query.py`):
        net.0.linear.{weight,bias}        Linear(4   -> H)   [sine]
        net.{1..num_hidden-1}.linear.{...} Linear(H   -> H)   [sine]
        net.{num_hidden}.{weight,bias}     Linear(H   -> 1)   [linear]
    """
    layers = []
    for i in range(num_hidden):
        w = state[f"net.{i}.linear.weight"].cpu().numpy().astype(np.float32)
        b = state[f"net.{i}.linear.bias"].cpu().numpy().astype(np.float32)
        layers.append((w, b))
    w = state[f"net.{num_hidden}.weight"].cpu().numpy().astype(np.float32)
    b = state[f"net.{num_hidden}.bias"].cpu().numpy().astype(np.float32)
    layers.append((w, b))
    return layers


def export(ckpt_path, out_path):
    ckpt, state = load_checkpoint(ckpt_path)

    num_hidden = int(ckpt["hidden_layers"])
    hidden_dim = int(ckpt["hidden_dim"])
    omega_0    = float(ckpt["omega_0"])
    u_min      = float(ckpt["u_min"])
    u_max      = float(ckpt["u_max"])
    shape      = tuple(int(x) for x in ckpt["data_shape"])
    if len(shape) != 4:
        raise ValueError(f"expected data_shape of length 4 (T,Z,Y,X); got {shape}")
    T, Z, Y, X = shape

    layers = collect_layers(state, num_hidden)

    # Sanity check shapes against the C++ side's expectations.
    assert layers[0][0].shape == (hidden_dim, 4), \
        f"layer 0 weight should be ({hidden_dim}, 4), got {layers[0][0].shape}"
    for i in range(1, num_hidden):
        assert layers[i][0].shape == (hidden_dim, hidden_dim), \
            f"layer {i} weight should be ({hidden_dim}, {hidden_dim}), got {layers[i][0].shape}"
    assert layers[num_hidden][0].shape == (1, hidden_dim), \
        f"output layer weight should be (1, {hidden_dim}), got {layers[num_hidden][0].shape}"

    with open(out_path, "wb") as f:
        # Header
        f.write(struct.pack("<I", SIREN_MAGIC))                   # magic
        f.write(struct.pack("<i", 1))                              # version
        f.write(struct.pack("<i", num_hidden))                     # num sine layers
        f.write(struct.pack("<i", 4))                              # in_dim
        f.write(struct.pack("<i", hidden_dim))                     # hidden_dim
        f.write(struct.pack("<i", 1))                              # out_dim
        f.write(struct.pack("<f", omega_0))                        # omega_0
        f.write(struct.pack("<f", u_min))                          # u_min
        f.write(struct.pack("<f", u_max))                          # u_max
        f.write(struct.pack("<iiii", T, Z, Y, X))                  # data_shape

        # Per-layer payload (PyTorch native row-major [out, in])
        for (w, b) in layers:
            out_features, in_features = int(w.shape[0]), int(w.shape[1])
            f.write(struct.pack("<ii", out_features, in_features))
            f.write(np.ascontiguousarray(w, dtype=np.float32).tobytes(order="C"))
            f.write(np.ascontiguousarray(b, dtype=np.float32).tobytes(order="C"))

    print(f"Wrote SIREN binary  -> {out_path}")
    print(f"  num_hidden = {num_hidden}, hidden_dim = {hidden_dim}, omega_0 = {omega_0}")
    print(f"  u in [{u_min:.6f}, {u_max:.6f}]")
    print(f"  data_shape (T, Z, Y, X) = {shape}")
    total_params = sum(int(w.size) + int(b.size) for (w, b) in layers)
    print(f"  total parameters = {total_params}")


def parity_test(ckpt_path, bin_path):
    """Quick parity check: evaluate the PyTorch model and the binary's reconstructed
    forward pass at a handful of voxel coordinates; the two should match closely.
    """
    ckpt, state = load_checkpoint(ckpt_path)
    num_hidden = int(ckpt["hidden_layers"])
    hidden_dim = int(ckpt["hidden_dim"])
    omega_0    = float(ckpt["omega_0"])
    u_min      = float(ckpt["u_min"])
    u_max      = float(ckpt["u_max"])
    T, Z, Y, X = (int(x) for x in ckpt["data_shape"])
    layers = collect_layers(state, num_hidden)

    # Read back the binary we wrote and ensure the parameters round-trip.
    with open(bin_path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != SIREN_MAGIC:
            raise ValueError(f"binary magic mismatch: 0x{magic:08X}")
        version    = struct.unpack("<i", f.read(4))[0]
        num_hid_b  = struct.unpack("<i", f.read(4))[0]
        in_dim_b   = struct.unpack("<i", f.read(4))[0]
        hid_dim_b  = struct.unpack("<i", f.read(4))[0]
        out_dim_b  = struct.unpack("<i", f.read(4))[0]
        omega_0_b  = struct.unpack("<f", f.read(4))[0]
        u_min_b    = struct.unpack("<f", f.read(4))[0]
        u_max_b    = struct.unpack("<f", f.read(4))[0]
        Tb, Zb, Yb, Xb = struct.unpack("<iiii", f.read(16))
        layers_b = []
        for _ in range(num_hid_b + 1):
            out_f, in_f = struct.unpack("<ii", f.read(8))
            w = np.frombuffer(f.read(out_f * in_f * 4), dtype=np.float32).reshape(out_f, in_f).copy()
            b = np.frombuffer(f.read(out_f * 4), dtype=np.float32).copy()
            layers_b.append((w, b))

    assert version == 1
    assert (num_hid_b, in_dim_b, hid_dim_b, out_dim_b) == (num_hidden, 4, hidden_dim, 1)
    assert (Tb, Zb, Yb, Xb) == (T, Z, Y, X)
    assert abs(omega_0_b - omega_0) < 1e-6
    assert abs(u_min_b - u_min) < 1e-6 and abs(u_max_b - u_max) < 1e-6
    for (wa, ba), (wb, bb) in zip(layers, layers_b):
        assert np.allclose(wa, wb) and np.allclose(ba, bb), \
            "binary round-trip mismatch -- export is broken"

    # Forward pass in numpy.
    def forward_np(t, z, y, x):
        def n(i, dim):
            return 0.0 if dim <= 1 else (float(i) * 2.0 / (dim - 1)) - 1.0
        h = np.array([n(t, T), n(z, Z), n(y, Y), n(x, X)], dtype=np.float32)
        for i in range(num_hid_b):
            w, b = layers_b[i]
            h = np.sin(omega_0_b * (w @ h + b))
        w, b = layers_b[num_hid_b]
        out = (w @ h + b)[0]
        return (out + 1.0) * 0.5 * (u_max_b - u_min_b) + u_min_b

    # Forward pass via PyTorch reference model.
    sys.path.insert(0, str(__import__("pathlib").Path(ckpt_path).parent))
    try:
        from query import load_siren, query as torch_query  # noqa: E402
        torch_model, ckpt2 = load_siren(ckpt_path)
        test_points = [(0, Z // 2, Y // 2, X // 2),
                       (T // 2, Z // 4, Y // 4, X // 4),
                       (T - 1, Z - 1, Y - 1, X - 1)]
        print("\nparity check (numpy forward  vs  torch forward):")
        for (t, z, y, x) in test_points:
            ours = forward_np(t, z, y, x)
            ref  = torch_query(torch_model, ckpt2, t=t, z=z, y=y, x=x)
            print(f"  (t={t:4d}, z={z:4d}, y={y:4d}, x={x:4d})  "
                  f"numpy={ours:+.6f}  torch={ref:+.6f}  diff={abs(ours - ref):.2e}")
    except Exception as e:
        print(f"(skipping torch parity check: {e})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export a SIREN .pt checkpoint to "
                                             "the C++ renderer binary format")
    p.add_argument("-c", "--checkpoint", required=True,
                   help="Path to SIREN PyTorch checkpoint (.pt)")
    p.add_argument("-o", "--output", required=True,
                   help="Output binary path (use *_weights.bin if you intend to "
                        "pass the .pt path to the renderer; the renderer "
                        "rewrites .pth -> _weights.bin but treats .pt by name).")
    p.add_argument("--no-test", action="store_true",
                   help="Skip the numpy/torch parity round-trip check")
    args = p.parse_args()

    export(args.checkpoint, args.output)
    if not args.no_test:
        parity_test(args.checkpoint, args.output)
