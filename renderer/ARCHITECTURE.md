# Renderer Architecture

## Modules
- `core/`: renderer host orchestration, launch parameter upload, and pipeline factory.
- `launch/`: canonical cross-TU launcher declarations (single source of truth).
- `pipelines/standard/`: standard (non-wavefront) rendering kernels.
- `pipelines/wavefront/`: wavefront kernels, multiwave kernels, tensor-core INR evaluation, and sort kernels.
- `wavefront/`: host-side wavefront buffer lifecycle and driver loops.
- `accel/`: macrocell grid data structure and host launcher implementations.
- `inr/`: INR model interfaces and device model loading.

## Launcher Namespaces
- `renderer::launch::core`
- `renderer::launch::standard`
- `renderer::launch::wavefront`
- `renderer::launch::macrocell`
- `renderer::launch::cache`

## Rules
- Launcher declarations live in `launch/*.h`.
- Launcher definitions stay in owning `.cu` implementation files.
- `pipelines/wavefront/wavefront_inr_eval_tc.cu` is the only TU that includes WMMA-heavy batched INR headers.
- Cross-TU device symbols require `CMAKE_CUDA_SEPARABLE_COMPILATION ON`.
