DINR (Distributed Implicit Neural Representation) — model & training code
=========================================================================

The contents of this folder (the DINR model definition and distributed
training/reconstruction code, formerly "meinr_lite": model.py, distenv.py,
recon_lite*, env_*.yaml, notebooks, etc.) have been REMOVED from this
repository and from its entire git history.

We do not hold redistribution rights to DINR. Only our own C++ renderer
implementation (which reads exported weights) ships in this repo.

How to obtain it
----------------
DINR v1.0 is distributed by Lawrence Livermore National Laboratory:

    https://softwarelicensing.llnl.gov/product/dinr-v10-distributed-implicit-neural-representation

Follow LLNL's licensing terms to download the DINR source. Once obtained,
place it back in this directory (or wherever you configure your training
environment) to train / reconstruct checkpoints.

Preparing a trained checkpoint for the C++ viewer
-------------------------------------------------
A DINR checkpoint (ckpt_latest.pth, containing an 'nn_model' state dict with
a Gaussian feature layer + FCNN linears) is converted to the binary format the
viewer consumes with the exporter in this repo:

    python INR-tools/export_weights.py -c <path>/ckpt_latest.pth                                        -o <path>/ckpt_latest_weights.bin

Give the exported .bin the SAME base name and directory as the source .pth.
The viewer loads the *_weights.bin file.
