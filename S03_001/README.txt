DINR checkpoints for dataset S03_001 — REMOVED (no redistribution rights)
======================================================================

This folder previously held DINR (Distributed Implicit Neural
Representation) training artifacts for the 'S03_001' volume:

    config_parallel_S03_001.yaml       (training config)
    launch_sigt0_1_sigs0_1/ckpt_latest.pth            (trained checkpoint)
    launch_sigt0_1_sigs0_1/ckpt_latest_weights.bin   (exported weights for the viewer)
    launch_sigt0_1_sigs0_3/ckpt_latest.pth            (trained checkpoint)
    launch_sigt0_1_sigs0_3/ckpt_latest_weights.bin   (exported weights for the viewer)
    launch_sigt0_1_sigs0_5/ckpt_latest.pth            (trained checkpoint)
    launch_sigt0_1_sigs0_5/ckpt_latest_weights.bin   (exported weights for the viewer)

These files have been removed from the repository AND from its entire
git history. We do not hold redistribution rights to DINR weights.

How to regenerate them
----------------------
1. Obtain DINR v1.0 (code + the ability to train/produce checkpoints)
   from Lawrence Livermore National Laboratory, per their license:

       https://softwarelicensing.llnl.gov/product/dinr-v10-distributed-implicit-neural-representation

2. Train / download the checkpoint 'ckpt_latest.pth' for each launch
   configuration listed above and place it in the matching subfolder.

3. Export each checkpoint to the binary format the C++ viewer loads:

       python INR-tools/export_weights.py \
           -c S03_001/<launch_dir>/ckpt_latest.pth \
           -o S03_001/<launch_dir>/ckpt_latest_weights.bin

   Keep the exported .bin at the SAME name and directory as the .pth.
   The viewer reads the *_weights.bin file.
