## Code for the paper:
**"A Query-Efficient Stochastic Volume Rendering Framework for Time-Varying Implicit Neural Volumes"**
(from IEEE VIS 2026 full papers)
*Authors: Alper Sahistan, Haichao Miao, Zhimin Li, Peer-Timo Bremer, Joshua Levine, and Valerio Pascucci*



<p align="center">
  <img src="teasers/t1.png" width="32%" alt="Teaser 1" />
  <img src="teasers/t2.png" width="32%" alt="Teaser 2" />
  <img src="teasers/t3.png" width="32%" alt="Teaser 3" />
</p>
<p align="center">
  <img src="teasers/flow.gif" width="98%" alt="Time-varying INR rendering" />
</p>

****
### Abstract
Time-varying implicit neural representations (INRs) provide a compact representation of scientific volumes and, for modalities such as dynamic X-ray computed tomography (CT), are often the only practical way to represent the data.
However, interactive volume rendering of INRs is challenging, as cheap memory lookups are replaced by expensive neural inferences, hindering the performance. Therefore, conventional volume rendering methods such as ray marching with dense sampling are often impractical. While resampling, caching, and retraining can mitigate this cost, they compromise convenience and accuracy and become impractical for time-varying data. We tackle these challenges using a query-efficient stochastic volume rendering framework based on delta tracking. Our system employs a four-stage pipeline that exploits heterogeneous parallelism, using ray tracing cores for traversal and tensor cores for batched neural evaluation. Furthermore, we present strategies to reduce INR queries via ray budgeting and query pruning, thereby increasing per-frame performance. Using our renderer, dynamic X-ray CT volumes can be rendered directly from the original INRs as is. The system achieves ~30-40 FPS at 1024x1024 resolution on an RTX 4090 GPU and converges to high-fidelity images. Moreover, the system enables interactive temporal exploration of the continuous domain, with timestep updates taking approximately ~1-2ms.

****
### Repository Structure
The code is organized into the following directories:
- **INR-tools**: Contains certain scripts for data conversions and convenience.
- **meinr_lite and S0\*_\*\*\*\*: Contained one of the primary datasets we used in the paper. Please refer to the README file in the dataset folder for more details on obtaining them.
- **experiment_scripts**: Contains the scripts for running the experiments in the paper.
- **plot_scripts**: Contains the scripts for generating the plots in the paper.
- **renderer**: Contains the main code for the proposed framework.

****
### Building the renderer

The renderer is a CUDA/OptiX application built with CMake. The `renderer/CMakeLists.txt`
produces two executables: `viewer` (interactive, ImGui UI) and `offline_viewer`
(headless frame dumping).

#### Requirements

| Dependency | Version / Notes |
|------------|-----------------|
| **CMake** | ≥ 3.25 |
| **CUDA Toolkit** | 12.x or 13.0 (provides `nvcc`, `CUDA::cudart`, `CUDA::cuda_driver`). An NVIDIA GPU is required. |
| **C++ compiler** | C++17 — MSVC 2019/2022 on Windows, GCC or Clang on Linux |
| **OpenGL** | Any driver-provided GL (`opengl32` on Windows, `libGL` on Linux) |
| **OptiX SDK** | *Optional*, 7.5 – 8.1. Enables the hardware RT wavefront tracker. Header-only, loaded at runtime — if it is not found the build still succeeds with RT disabled. |
| **X11 dev libs** | *Linux only* — e.g. `sudo apt install libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev` (needed by the bundled GLFW/ImGui) |
| **Git submodules** | `argparse`, `glfw`, `imgui`, `ImTFN`, `tinycudaNN` under `renderer/submodules/` |


#### Step-by-step

All commands are run from the repository root. The build is configured
out-of-source into `renderer/build/`.

```bash
# 1. Fetch the third-party submodules (argparse, glfw, imgui, ImTFN, tinycudaNN)
git submodule update --init --recursive

# 2. Configure — source tree is renderer/, build tree is renderer/build/
cmake -S renderer -B renderer/build -DCMAKE_BUILD_TYPE=Release

# 3. Build both targets
cmake --build renderer/build -j
```

The resulting binaries are:
- `renderer/build/viewer`  (`renderer/build/Release/viewer.exe` on Windows)
- `renderer/build/offline_viewer`

To build a single target, add `--target viewer` or `--target offline_viewer` to
step 3.

> **Linux:** the three commands above work as-is. The default generator
> (Unix Makefiles, or Ninja with `-G Ninja`) is single-config, so `CMAKE_BUILD_TYPE`
> is honored at configure time and the binaries are written directly to
> `renderer/build/`. Install the X11 dev packages listed above first, and if
> `nvcc` is not on your `PATH`, point CMake at the toolkit with
> `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`. Run with `./renderer/build/viewer`.

> **Windows (Visual Studio generator):** the generator is multi-config, so pass
> the config on the build line — `cmake --build renderer/build --config Release`
> — and the executables land in `renderer/build/Release/`.

> **OptiX not auto-detected?** Point CMake at your SDK's include directory:
> `cmake -S renderer -B renderer/build -DOptiX_INCLUDE_DIR="/path/to/OptiX SDK/include"`.

> **Submodule clone fails over SSH?** `glfw`, `imgui`, and `ImTFN` use `git@`
> URLs. Without SSH keys, rewrite them to HTTPS first:
> `git config --global url."https://github.com/".insteadOf "git@github.com:"`.

#### Optional build flags

Pass any of these at configure time with `-D<NAME>=<VALUE>`:

| Option | Default | Effect |
|--------|---------|--------|
| `CMAKE_CUDA_ARCHITECTURES` | `89-real` | Target GPU compute capability |
| `MACROCELL_CONSTRUCTION_MODE` | `1` | Macrocell min/max strategy: 0 UNIFORM, 1 LATTICE, 2 ADAPTIVE, 3 CONSERVATIVE |
| `USE_HILBERT_SORT` | `OFF` | Hilbert-curve spatial sort instead of Morton (Z-order) |
| `HERMITE_TEMPORAL_INTERPOLATION` | `OFF` | Cubic Hermite temporal macrocell interpolation instead of linear |
| `ENABLE_RAY_BUDGET_DIAGNOSTICS` | `OFF` | Per-pixel ray-budget heatmap diagnostics |
| `VIZINR_PROFILE` | `OFF` | Profiling printouts (GAS rebuild time, avg iterations) |
