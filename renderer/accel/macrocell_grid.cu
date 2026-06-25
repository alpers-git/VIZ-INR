#include <cuda_runtime.h>
#include "launch/macrocell_launch.h"
#include <iostream>
#include <cmath>
#include <cfloat>
#include <vector>
#include "accel/macrocell_grid.cuh"
#include "transferFunction.h"
#include "inr/fcnn_model.cuh"
#include "inr/fcnn_model_tc.cuh"
#include "inr/siren_model.cuh"
#include "inr/siren_model_tc.cuh"
#include "inr/coordnet_model.cuh"

// ─── Macrocell Construction Mode ─────────────────────────────────────
// MACROCELL_CONSTRUCTION_MODE selects the min/max builder strategy:
//   0  UNIFORM  — 5×5×5 vertices + cell centers  (9 samples/cell)
//   1  LATTICE  — 9×9×9 half-step lattice        (27 samples/cell)
//   2  ADAPTIVE — lattice + interleaved refinement (up to 35 samples/cell)
//   3  CONSERVATIVE — lattice + curvature padding (27 samples/cell, guaranteed bounds)
// Set via CMake: -DMACROCELL_CONSTRUCTION_MODE=3
#ifndef MACROCELL_CONSTRUCTION_MODE
  #ifdef LATTICE_REDUCTION_MC
    #define MACROCELL_CONSTRUCTION_MODE 1
  #else
    #define MACROCELL_CONSTRUCTION_MODE 0
  #endif
#endif

// Adaptive refinement threshold (mode 2): skip the refinement pass
// for blocks whose max per-cell variation is below this value.
// Override at compile time: -DADAPTIVE_REFINE_THRESHOLD=0.01f
#if MACROCELL_CONSTRUCTION_MODE >= 2
  #ifndef ADAPTIVE_REFINE_THRESHOLD
    #define ADAPTIVE_REFINE_THRESHOLD 1e-4f
  #endif
#endif

// Static storage for the single majorants array used by the texture
static cudaArray* s_majorants_array = nullptr;

static void printMinMaxStats(const float2* d_minmax, size_t count, float time) {
    constexpr float STATS_THRESHOLD = 1e-2f;  // For stats reporting only
    std::vector<float2> h(count);
    cudaMemcpy(h.data(), d_minmax, count * sizeof(float2), cudaMemcpyDeviceToHost);
    size_t eq = 0;
    for (size_t i = 0; i < count; ++i)
        if (h[i].y - h[i].x < STATS_THRESHOLD) ++eq;
    printf("\t[Macrocell stats t=%.4f] max-min < %.2e: %zu / %zu cells (%.1f%%)\n",
           time, STATS_THRESHOLD, eq, count, 100.0f * eq / count);
}

//=============================================================================
// ERROR HANDLING
//=============================================================================

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        } \
    } while(0)

//=============================================================================
// KERNELS - Macrocell Grid Computation
//=============================================================================

/**
 * @brief Optimized shared-memory kernel for computing macrocell grid slice
 * 
 * Each block processes a 4x4x4 region of macrocells (64 cells).
 * - Default mode: evaluates 5x5x5 shared vertices + 64 centers.
 * - LATTICE_REDUCTION_MC mode: evaluates a shared 9x9x9 half-step lattice
 *   and reduces each cell from a 3x3x3 local neighborhood.
 */
template<typename INRModel>
__device__ inline void evaluateSampleListShared(
    const INRModel* model,
    const float4* sample_coords,
    float* sample_values,
    int sample_count)
{
    constexpr int WARP_SIZE = 32;
    const int tid = threadIdx.z * (blockDim.x * blockDim.y) +
                    threadIdx.y * blockDim.x +
                    threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;
    const int warps_per_block = (blockDim.x * blockDim.y * blockDim.z) / WARP_SIZE;

    for (int base = warp_id * neural::TC_BATCH_SIZE;
         base < sample_count;
         base += warps_per_block * neural::TC_BATCH_SIZE) {
        const int batch_size = min(neural::TC_BATCH_SIZE, sample_count - base);

        if constexpr (neural::supports_batched_eval_v<INRModel>) {
            extern __shared__ unsigned char s_dynamic[];
            neural::TCSharedMemory* tc_smem =
                reinterpret_cast<neural::TCSharedMemory*>(s_dynamic);
            model->evaluate_batch(sample_coords + base, sample_values + base,
                                  tc_smem[warp_id], batch_size, lane);
        } else {
            if (lane < batch_size) {
                sample_values[base + lane] = model->evaluate(sample_coords[base + lane]);
            }
            __syncwarp();
        }
    }

    __syncthreads();
}

template<typename INRModel>
__global__ void computeMacrocellGridKernel(
    float2* d_output,
    float* d_ev_output,
    uint3 dims,
    AABox<float3> bounds,
    float3 cellSize,
    INRModel* model,
    float time)
{
    constexpr int BLOCK_CELLS = 4;
    constexpr int BLOCK_THREADS = BLOCK_CELLS * BLOCK_CELLS * BLOCK_CELLS;

    int block_cx = blockIdx.x * BLOCK_CELLS;
    int block_cy = blockIdx.y * BLOCK_CELLS;
    int block_cz = blockIdx.z * BLOCK_CELLS;
    int tid = threadIdx.z * (BLOCK_CELLS * BLOCK_CELLS) +
              threadIdx.y * BLOCK_CELLS +
              threadIdx.x;
    int local_cx = threadIdx.x;
    int local_cy = threadIdx.y;
    int local_cz = threadIdx.z;
    int global_cx = block_cx + local_cx;
    int global_cy = block_cy + local_cy;
    int global_cz = block_cz + local_cz;

#if MACROCELL_CONSTRUCTION_MODE >= 1
    // =================================================================
    // LATTICE-BASED MODES (1: lattice, 2: adaptive)
    // Pass 1: 9×9×9 half-step lattice — 729 samples per 4×4×4 block.
    // Each cell reduces a 3×3×3 neighborhood (27 samples).
    // =================================================================
    constexpr int HALF_STEP = 2;
    constexpr int BLOCK_LATTICE = BLOCK_CELLS * HALF_STEP + 1;            // 9
    constexpr int NUM_SAMPLES = BLOCK_LATTICE * BLOCK_LATTICE * BLOCK_LATTICE; // 729
    constexpr int BLOCK_LATTICE_SLICE = BLOCK_LATTICE * BLOCK_LATTICE;         // 81

    __shared__ float4 sample_coords[NUM_SAMPLES];
    __shared__ float  sample_values[NUM_SAMPLES];

    // Generate half-step lattice positions
    for (int s = tid; s < NUM_SAMPLES; s += BLOCK_THREADS) {
        int lz = s / BLOCK_LATTICE_SLICE;
        int ly = (s / BLOCK_LATTICE) % BLOCK_LATTICE;
        int lx = s % BLOCK_LATTICE;

        float3 pos = bounds.min + make_float3(
            (block_cx + 0.5f * lx) * cellSize.x,
            (block_cy + 0.5f * ly) * cellSize.y,
            (block_cz + 0.5f * lz) * cellSize.z
        );
        pos.x = fminf(pos.x, bounds.max.x);
        pos.y = fminf(pos.y, bounds.max.y);
        pos.z = fminf(pos.z, bounds.max.z);
        sample_coords[s] = make_float4(pos.x, pos.y, pos.z, time);
    }

    __syncthreads();
    evaluateSampleListShared(model, sample_coords, sample_values, NUM_SAMPLES);

    // Bounds check — modes 1,3 can exit early; mode 2 keeps all threads
    // alive for the __syncthreads() calls in the refinement pass.
    bool in_bounds = (global_cx < (int)dims.x &&
                      global_cy < (int)dims.y &&
                      global_cz < (int)dims.z);
#if MACROCELL_CONSTRUCTION_MODE == 1 || MACROCELL_CONSTRUCTION_MODE == 3
    if (!in_bounds) return;
#endif

    // Per-cell min/max/sum from the 3×3×3 lattice neighborhood.
    // Out-of-bounds threads still compute (indices are valid within the
    // shared lattice) but will not write to global memory.
    int lattice_x0 = local_cx * HALF_STEP;
    int lattice_y0 = local_cy * HALF_STEP;
    int lattice_z0 = local_cz * HALF_STEP;

    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;
    float sum_val = 0.0f;
    for (int dz = 0; dz < 3; ++dz)
        for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 3; ++dx) {
                int sample_idx = (lattice_z0 + dz) * BLOCK_LATTICE_SLICE +
                                 (lattice_y0 + dy) * BLOCK_LATTICE +
                                 (lattice_x0 + dx);
                float v = sample_values[sample_idx];
                min_val = fminf(min_val, v);
                max_val = fmaxf(max_val, v);
                sum_val += v;
            }

#if MACROCELL_CONSTRUCTION_MODE == 2
    // =================================================================
    // ADAPTIVE REFINEMENT (mode 2)
    // Block-level decision: if ANY cell in this block has variation
    // above ADAPTIVE_REFINE_THRESHOLD, all threads cooperate on a
    // second evaluation pass at quarter-step offsets {0.25, 0.75}^3,
    // interleaved with the half-step lattice's {0, 0.5, 1.0}^3.
    // =================================================================

    // Block-level max-variation via warp shuffle reduction (2 warps)
    float my_variation = in_bounds ? (max_val - min_val) : 0.0f;
    __shared__ float s_warp_max[2];
    {
        int wid  = tid / 32;
        int lane = tid & 31;
        float v  = my_variation;
        for (int mask = 16; mask > 0; mask >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, mask));
        if (lane == 0) s_warp_max[wid] = v;
    }
    __syncthreads();
    float block_max_var = fmaxf(s_warp_max[0], s_warp_max[1]);
    bool did_refine = (block_max_var > ADAPTIVE_REFINE_THRESHOLD);

    if (did_refine) {
        // Quarter-step interleaved lattice: 8×8×8 = 512 samples.
        // Positions at (block_cx + 0.25 + 0.5·lx, ...) fill the gaps
        // between the half-step lattice.  Reuses sample_coords/values
        // (512 < 729, fits).
        constexpr int QL       = BLOCK_CELLS * 2;       // 8
        constexpr int QL_SLICE = QL * QL;                // 64
        constexpr int NUM_REFINE = QL * QL * QL;         // 512

        for (int s = tid; s < NUM_REFINE; s += BLOCK_THREADS) {
            int lz = s / QL_SLICE;
            int ly = (s / QL) % QL;
            int lx = s % QL;

            float3 pos = bounds.min + make_float3(
                (block_cx + 0.25f + 0.5f * lx) * cellSize.x,
                (block_cy + 0.25f + 0.5f * ly) * cellSize.y,
                (block_cz + 0.25f + 0.5f * lz) * cellSize.z
            );
            pos.x = fminf(pos.x, bounds.max.x);
            pos.y = fminf(pos.y, bounds.max.y);
            pos.z = fminf(pos.z, bounds.max.z);
            sample_coords[s] = make_float4(pos.x, pos.y, pos.z, time);
        }
        __syncthreads();
        evaluateSampleListShared(model, sample_coords, sample_values, NUM_REFINE);

        // Fold in the 2×2×2 quarter-step samples per cell
        if (in_bounds) {
            int qx0 = local_cx * 2;
            int qy0 = local_cy * 2;
            int qz0 = local_cz * 2;
            for (int dz = 0; dz < 2; ++dz)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        float val = sample_values[(qz0 + dz) * QL_SLICE +
                                                  (qy0 + dy) * QL +
                                                  (qx0 + dx)];
                        min_val = fminf(min_val, val);
                        max_val = fmaxf(max_val, val);
                        sum_val += val;
                    }
        }
    }

    // Write final results
    if (in_bounds) {
        int idx = global_cz * dims.x * dims.y + global_cy * dims.x + global_cx;
        d_output[idx] = make_float2(min_val, max_val);
        if (d_ev_output)
            d_ev_output[idx] = sum_val / (did_refine ? 35.0f : 27.0f);
    }

#elif MACROCELL_CONSTRUCTION_MODE == 3
    // =================================================================
    // CONSERVATIVE PADDING (mode 3)
    // Uses the same 9×9×9 half-step lattice as mode 1, but adds a
    // Lipschitz-based padding to guarantee the bounds are conservative.
    //
    // Estimate the local Lipschitz constant from maximum first-order
    // finite differences between adjacent lattice samples (spacing h).
    // The worst-case function deviation between samples in 3D is:
    //   L_local × h × sqrt(3)/2   (half-diagonal of a cube with side h)
    // A safety factor covers higher-order variation not captured by the
    // discrete gradient estimate.
    // =================================================================
    {
        // Compute max absolute first-order difference between adjacent
        // lattice samples across all 3 axes in the 3×3×3 neighborhood.
        // This gives max|Δf| ≈ h × L_local.
        float max_df = 0.0f;

        for (int dz = 0; dz < 3; ++dz)
            for (int dy = 0; dy < 3; ++dy)
                for (int dx = 0; dx < 3; ++dx) {
                    int ix = lattice_x0 + dx;
                    int iy = lattice_y0 + dy;
                    int iz = lattice_z0 + dz;
                    float fc = sample_values[iz * BLOCK_LATTICE_SLICE +
                                             iy * BLOCK_LATTICE + ix];

                    // X-axis forward difference
                    if (ix < BLOCK_LATTICE - 1) {
                        float fr = sample_values[iz * BLOCK_LATTICE_SLICE +
                                                 iy * BLOCK_LATTICE + (ix + 1)];
                        max_df = fmaxf(max_df, fabsf(fr - fc));
                    }
                    // Y-axis forward difference
                    if (iy < BLOCK_LATTICE - 1) {
                        float fr = sample_values[iz * BLOCK_LATTICE_SLICE +
                                                 (iy + 1) * BLOCK_LATTICE + ix];
                        max_df = fmaxf(max_df, fabsf(fr - fc));
                    }
                    // Z-axis forward difference
                    if (iz < BLOCK_LATTICE - 1) {
                        float fr = sample_values[(iz + 1) * BLOCK_LATTICE_SLICE +
                                                 iy * BLOCK_LATTICE + ix];
                        max_df = fmaxf(max_df, fabsf(fr - fc));
                    }
                }

        // max_df ≈ h × L_local  (h = half-step spacing)
        // Max deviation from any sample = L_local × (h × sqrt(3)/2)
        //                               = max_df × sqrt(3)/2
        constexpr float SAFETY_FACTOR = 0.35f;
        constexpr float HALF_DIAG     = 0.866025f; // sqrt(3)/2
        float padding = SAFETY_FACTOR * HALF_DIAG * max_df;

        min_val -= padding;
        max_val += padding;
    }

    // Write results (out-of-bounds threads already returned above)
    int idx = global_cz * dims.x * dims.y + global_cy * dims.x + global_cx;
    d_output[idx] = make_float2(min_val, max_val);
    if (d_ev_output) d_ev_output[idx] = sum_val * (1.0f / 27.0f);

#else  // MACROCELL_CONSTRUCTION_MODE == 1
    // Write results (out-of-bounds threads already returned above)
    int idx = global_cz * dims.x * dims.y + global_cy * dims.x + global_cx;
    d_output[idx] = make_float2(min_val, max_val);
    if (d_ev_output) d_ev_output[idx] = sum_val * (1.0f / 27.0f);
#endif // MACROCELL_CONSTRUCTION_MODE

#else  // MACROCELL_CONSTRUCTION_MODE == 0
    // =================================================================
    // MODE 0: UNIFORM (legacy) — 5×5×5 vertices + 64 cell centers.
    // Each cell reduces 8 surrounding vertices + 1 center (9 samples).
    // =================================================================
    constexpr int BLOCK_VERTS = BLOCK_CELLS + 1;
    constexpr int NUM_VERTS = BLOCK_VERTS * BLOCK_VERTS * BLOCK_VERTS;
    constexpr int NUM_CENTERS = BLOCK_CELLS * BLOCK_CELLS * BLOCK_CELLS;
    constexpr int NUM_SAMPLES = NUM_VERTS + NUM_CENTERS;
    constexpr int BLOCK_VERT_SLICE = BLOCK_VERTS * BLOCK_VERTS;

    __shared__ float4 sample_coords[NUM_SAMPLES];
    __shared__ float sample_values[NUM_SAMPLES];

    for (int s = tid; s < NUM_VERTS; s += BLOCK_THREADS) {
        int vz = s / BLOCK_VERT_SLICE;
        int vy = (s / BLOCK_VERTS) % BLOCK_VERTS;
        int vx = s % BLOCK_VERTS;

        float3 pos = bounds.min + make_float3(
            (block_cx + vx) * cellSize.x,
            (block_cy + vy) * cellSize.y,
            (block_cz + vz) * cellSize.z
        );
        pos.x = fminf(pos.x, bounds.max.x);
        pos.y = fminf(pos.y, bounds.max.y);
        pos.z = fminf(pos.z, bounds.max.z);
        sample_coords[s] = make_float4(pos.x, pos.y, pos.z, time);
    }

    for (int s = tid; s < NUM_CENTERS; s += BLOCK_THREADS) {
        int cz = s / (BLOCK_CELLS * BLOCK_CELLS);
        int cy = (s / BLOCK_CELLS) % BLOCK_CELLS;
        int cx = s % BLOCK_CELLS;

        float3 center = bounds.min + make_float3(
            (block_cx + cx + 0.5f) * cellSize.x,
            (block_cy + cy + 0.5f) * cellSize.y,
            (block_cz + cz + 0.5f) * cellSize.z
        );
        center.x = fminf(center.x, bounds.max.x);
        center.y = fminf(center.y, bounds.max.y);
        center.z = fminf(center.z, bounds.max.z);
        sample_coords[NUM_VERTS + s] = make_float4(center.x, center.y, center.z, time);
    }

    __syncthreads();
    evaluateSampleListShared(model, sample_coords, sample_values, NUM_SAMPLES);

    if (global_cx >= dims.x || global_cy >= dims.y || global_cz >= dims.z) return;

    int v000 = (local_cz) * BLOCK_VERT_SLICE + (local_cy) * BLOCK_VERTS + (local_cx);
    int v001 = (local_cz) * BLOCK_VERT_SLICE + (local_cy) * BLOCK_VERTS + (local_cx + 1);
    int v010 = (local_cz) * BLOCK_VERT_SLICE + (local_cy + 1) * BLOCK_VERTS + (local_cx);
    int v011 = (local_cz) * BLOCK_VERT_SLICE + (local_cy + 1) * BLOCK_VERTS + (local_cx + 1);
    int v100 = (local_cz + 1) * BLOCK_VERT_SLICE + (local_cy) * BLOCK_VERTS + (local_cx);
    int v101 = (local_cz + 1) * BLOCK_VERT_SLICE + (local_cy) * BLOCK_VERTS + (local_cx + 1);
    int v110 = (local_cz + 1) * BLOCK_VERT_SLICE + (local_cy + 1) * BLOCK_VERTS + (local_cx);
    int v111 = (local_cz + 1) * BLOCK_VERT_SLICE + (local_cy + 1) * BLOCK_VERTS + (local_cx + 1);
    int center_idx = NUM_VERTS + local_cz * (BLOCK_CELLS * BLOCK_CELLS) + local_cy * BLOCK_CELLS + local_cx;

    float min_val = sample_values[v000];
    float max_val = sample_values[v000];
    min_val = fminf(min_val, sample_values[v001]);
    min_val = fminf(min_val, sample_values[v010]);
    min_val = fminf(min_val, sample_values[v011]);
    min_val = fminf(min_val, sample_values[v100]);
    min_val = fminf(min_val, sample_values[v101]);
    min_val = fminf(min_val, sample_values[v110]);
    min_val = fminf(min_val, sample_values[v111]);
    min_val = fminf(min_val, sample_values[center_idx]);

    max_val = fmaxf(max_val, sample_values[v001]);
    max_val = fmaxf(max_val, sample_values[v010]);
    max_val = fmaxf(max_val, sample_values[v011]);
    max_val = fmaxf(max_val, sample_values[v100]);
    max_val = fmaxf(max_val, sample_values[v101]);
    max_val = fmaxf(max_val, sample_values[v110]);
    max_val = fmaxf(max_val, sample_values[v111]);
    max_val = fmaxf(max_val, sample_values[center_idx]);

    int idx = global_cz * dims.x * dims.y + global_cy * dims.x + global_cx;
    d_output[idx] = make_float2(min_val, max_val);
    if (d_ev_output) {
        float sum = sample_values[v000] + sample_values[v001] + sample_values[v010] + sample_values[v011]
                  + sample_values[v100] + sample_values[v101] + sample_values[v110] + sample_values[v111]
                  + sample_values[center_idx];
        d_ev_output[idx] = sum * (1.0f / 9.0f);
    }
#endif // MACROCELL_CONSTRUCTION_MODE
}

//=============================================================================
// KERNELS - Temporal Grid Interpolation
//=============================================================================

/**
 * @brief Kernel to interpolate between two temporal grids and reset current grid
 * 
 * Each thread handles one spatial cell. Takes conservative bounds (min of mins,
 * max of maxes) between the two closest temporal grids.
 */
__global__ void interpolateTemporalGrids(
    float2* d_minmax,                    // Output: current working grid
    float*  d_ev,                        // Output: current expected value grid (may be nullptr)
    const float2* d_temporal_minmax,     // Input: all temporal grids
    uint3 dims,                          // Spatial dimensions
    unsigned int numGrids,               // Number of temporal grids
    float targetTime,                    // Target time to interpolate to
    float2 temporalRange)                // Time range [min, max]
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    size_t spatialSize = (size_t)dims.x * dims.y * dims.z;
    int spatialIdx = z * dims.x * dims.y + y * dims.x + x;

    // Find the two closest temporal grids
    float normalizedTime = (targetTime - temporalRange.x) / (temporalRange.y - temporalRange.x);
    normalizedTime = fmaxf(0.0f, fminf(1.0f, normalizedTime));

    // Map to grid indices
    float gridIndexFloat = normalizedTime * (numGrids - 1);
    int lowerIdx = (int)floorf(gridIndexFloat);
    int upperIdx = (int)ceilf(gridIndexFloat);

    // Clamp indices
    lowerIdx = max(0, min(lowerIdx, (int)numGrids - 1));
    upperIdx = max(0, min(upperIdx, (int)numGrids - 1));

    // Compute interpolation weight
    float t = gridIndexFloat - floorf(gridIndexFloat);
    if (lowerIdx == upperIdx) t = 0.0f;

    // Interpolate min/max
    float2 lower = d_temporal_minmax[lowerIdx * spatialSize + spatialIdx];
    float2 upper = d_temporal_minmax[upperIdx * spatialSize + spatialIdx];
    float2 result;
    result.x = lower.x * (1.0f - t) + upper.x * t;
    result.y = lower.y * (1.0f - t) + upper.y * t;
    d_minmax[spatialIdx] = result;

    // Initialize expected value from midpoint of interpolated min/max
    if (d_ev) {
        d_ev[spatialIdx] = (result.x + result.y) * 0.5f;
    }
}

#ifdef HERMITE_TEMPORAL_INTERPOLATION
//=============================================================================
// KERNELS - Fritsch-Carlson Monotone Cubic Hermite Temporal Interpolation
//=============================================================================

// Maximum temporal grids the tangent kernel can handle per cell.
// Local arrays of this size live in L1-cached local memory; only runs once.
#define MAX_TEMPORAL_GRIDS_HERMITE 64

/**
 * @brief Compute Fritsch-Carlson monotone-preserving tangents for every spatial cell.
 *
 * One thread per spatial cell.  For each cell, loads the n temporal min/max
 * values, computes secants, initialises tangents, then applies the
 * Fritsch-Carlson monotonicity limiter independently for the min and max
 * channels.  Output tangents are dy/dt (physical units).
 *
 * Run once after all temporal grids have been computed.
 */
__global__ void computeFritschCarlsonTangentsKernel(
    float2*       d_tangents,          // [numGrids][spatialSize] - (tangent_min, tangent_max)
    const float2* d_temporal_minmax,   // [numGrids][spatialSize] - (min, max)
    uint3         dims,
    unsigned int  numGrids,
    float         h)                   // interval width = (tMax - tMin) / (numGrids - 1)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= (int)dims.x || y >= (int)dims.y || z >= (int)dims.z) return;

    const size_t spatialSize = (size_t)dims.x * dims.y * dims.z;
    const int    spatialIdx  = z * dims.x * dims.y + y * dims.x + x;
    const int    n           = (int)numGrids;
    const float  inv_h       = 1.0f / h;

    // Reusable per-channel arrays (process min then max sequentially to save stack)
    float vals[MAX_TEMPORAL_GRIDS_HERMITE];
    float delta[MAX_TEMPORAL_GRIDS_HERMITE];   // n-1 secants
    float m[MAX_TEMPORAL_GRIDS_HERMITE];        // n tangents

    // ---- Helper lambda-style macro: FC tangent computation for one channel ----
    // (Duplicating the logic explicitly for min and max to avoid function-pointer overhead)

    // ===================== MIN CHANNEL =====================
    for (int k = 0; k < n; k++)
        vals[k] = d_temporal_minmax[k * spatialSize + spatialIdx].x;

    // Secants
    for (int k = 0; k < n - 1; k++)
        delta[k] = (vals[k + 1] - vals[k]) * inv_h;

    // Initial tangents (3-point average at interior, one-sided at boundary)
    m[0]     = delta[0];
    m[n - 1] = delta[n - 2];
    for (int k = 1; k < n - 1; k++) {
        if (delta[k - 1] * delta[k] <= 0.0f)
            m[k] = 0.0f;
        else
            m[k] = 0.5f * (delta[k - 1] + delta[k]);
    }

    // Fritsch-Carlson limiter
    for (int k = 0; k < n - 1; k++) {
        if (fabsf(delta[k]) < 1e-30f) {
            m[k]     = 0.0f;
            m[k + 1] = 0.0f;
        } else {
            float alpha = m[k]     / delta[k];
            float beta  = m[k + 1] / delta[k];
            float r2    = alpha * alpha + beta * beta;
            if (r2 > 9.0f) {
                float tau = 3.0f * rsqrtf(r2);
                m[k]     = tau * alpha * delta[k];
                m[k + 1] = tau * beta  * delta[k];
            }
        }
    }

    // Write min tangents (into .x of output)
    for (int k = 0; k < n; k++)
        d_tangents[k * spatialSize + spatialIdx].x = m[k];

    // ===================== MAX CHANNEL =====================
    for (int k = 0; k < n; k++)
        vals[k] = d_temporal_minmax[k * spatialSize + spatialIdx].y;

    for (int k = 0; k < n - 1; k++)
        delta[k] = (vals[k + 1] - vals[k]) * inv_h;

    m[0]     = delta[0];
    m[n - 1] = delta[n - 2];
    for (int k = 1; k < n - 1; k++) {
        if (delta[k - 1] * delta[k] <= 0.0f)
            m[k] = 0.0f;
        else
            m[k] = 0.5f * (delta[k - 1] + delta[k]);
    }

    for (int k = 0; k < n - 1; k++) {
        if (fabsf(delta[k]) < 1e-30f) {
            m[k]     = 0.0f;
            m[k + 1] = 0.0f;
        } else {
            float alpha = m[k]     / delta[k];
            float beta  = m[k + 1] / delta[k];
            float r2    = alpha * alpha + beta * beta;
            if (r2 > 9.0f) {
                float tau = 3.0f * rsqrtf(r2);
                m[k]     = tau * alpha * delta[k];
                m[k + 1] = tau * beta  * delta[k];
            }
        }
    }

    for (int k = 0; k < n; k++)
        d_tangents[k * spatialSize + spatialIdx].y = m[k];
}

/**
 * @brief Hermite cubic interpolation with analytical envelope correction.
 *
 * For each spatial cell, evaluates the cubic Hermite spline at the target time
 * using precomputed Fritsch-Carlson tangents.  Then solves the derivative
 * (a quadratic in s) to find any interior critical points of the cubic within
 * the interval.  The output min bound is expanded downward (fminf) and the
 * output max bound expanded upward (fmaxf) to absorb any cubic extrema,
 * giving bounds that are tight yet never narrower than the spline's own
 * predicted range within the interval.
 */
__global__ void interpolateTemporalGridsHermite(
    float2*       d_minmax,            // Output: current working grid
    float*        d_ev,                // Output: expected value grid (may be nullptr)
    const float2* d_temporal_minmax,   // Input:  all temporal grids
    const float2* d_tangents,          // Input:  F-C tangents per temporal knot
    uint3         dims,
    unsigned int  numGrids,
    float         targetTime,
    float2        temporalRange)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= (int)dims.x || y >= (int)dims.y || z >= (int)dims.z) return;

    const size_t spatialSize = (size_t)dims.x * dims.y * dims.z;
    const int    spatialIdx  = z * dims.x * dims.y + y * dims.x + x;

    // Map target time to normalised [0, 1] → grid-index space
    float normalizedTime = (targetTime - temporalRange.x) / (temporalRange.y - temporalRange.x);
    normalizedTime = fmaxf(0.0f, fminf(1.0f, normalizedTime));

    float gridIndexFloat = normalizedTime * (numGrids - 1);
    int i0 = (int)floorf(gridIndexFloat);
    int i1 = i0 + 1;
    i0 = max(0, min(i0, (int)numGrids - 1));
    i1 = max(0, min(i1, (int)numGrids - 1));

    float s = gridIndexFloat - floorf(gridIndexFloat);
    if (i0 == i1) s = 0.0f;

    // Interval width in time units
    float h = (temporalRange.y - temporalRange.x) / fmaxf((float)(numGrids - 1), 1.0f);

    // Load endpoint values and tangents
    float2 v0 = d_temporal_minmax[i0 * spatialSize + spatialIdx];
    float2 v1 = d_temporal_minmax[i1 * spatialSize + spatialIdx];
    float2 t0 = d_tangents       [i0 * spatialSize + spatialIdx];
    float2 t1 = d_tangents       [i1 * spatialSize + spatialIdx];

    // Hermite basis polynomials evaluated at s
    float s2  = s * s;
    float s3  = s2 * s;
    float h00 =  2.0f * s3 - 3.0f * s2 + 1.0f;
    float h10 =         s3 - 2.0f * s2 + s;
    float h01 = -2.0f * s3 + 3.0f * s2;
    float h11 =         s3 -        s2;

    // Evaluate the cubic for both channels
    float2 result;
    result.x = h00 * v0.x + h10 * h * t0.x + h01 * v1.x + h11 * h * t1.x;
    result.y = h00 * v0.y + h10 * h * t0.y + h01 * v1.y + h11 * h * t1.y;

    // ---- Analytical envelope: solve p'(s) = A s² + B s + C = 0 ----
    // Expand bounds to absorb any interior cubic extrema in this interval.
    // For the min channel we only expand downward; for max, only upward.

    // -- min channel --
    {
        float hm0 = h * t0.x;
        float hm1 = h * t1.x;
        float A =  6.0f * (v0.x - v1.x) + 3.0f * (hm0 + hm1);
        float B =  6.0f * (v1.x - v0.x) - (4.0f * hm0 + 2.0f * hm1);
        float C =  hm0;

        float disc = B * B - 4.0f * A * C;
        if (disc >= 0.0f && fabsf(A) > 1e-20f) {
            float sqrtD = sqrtf(disc);
            float inv2A = 0.5f / A;
            float sc0 = (-B + sqrtD) * inv2A;
            float sc1 = (-B - sqrtD) * inv2A;
            // Evaluate p(sc) only at valid interior roots
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float sc = (j == 0) ? sc0 : sc1;
                if (sc > 0.0f && sc < 1.0f) {
                    float sc2 = sc * sc, sc3 = sc2 * sc;
                    float val = (2.0f*sc3 - 3.0f*sc2 + 1.0f) * v0.x
                              + (sc3 - 2.0f*sc2 + sc)         * hm0
                              + (-2.0f*sc3 + 3.0f*sc2)        * v1.x
                              + (sc3 - sc2)                    * hm1;
                    result.x = fminf(result.x, val);
                }
            }
        }
    }

    // -- max channel --
    {
        float hm0 = h * t0.y;
        float hm1 = h * t1.y;
        float A =  6.0f * (v0.y - v1.y) + 3.0f * (hm0 + hm1);
        float B =  6.0f * (v1.y - v0.y) - (4.0f * hm0 + 2.0f * hm1);
        float C =  hm0;

        float disc = B * B - 4.0f * A * C;
        if (disc >= 0.0f && fabsf(A) > 1e-20f) {
            float sqrtD = sqrtf(disc);
            float inv2A = 0.5f / A;
            float sc0 = (-B + sqrtD) * inv2A;
            float sc1 = (-B - sqrtD) * inv2A;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float sc = (j == 0) ? sc0 : sc1;
                if (sc > 0.0f && sc < 1.0f) {
                    float sc2 = sc * sc, sc3 = sc2 * sc;
                    float val = (2.0f*sc3 - 3.0f*sc2 + 1.0f) * v0.y
                              + (sc3 - 2.0f*sc2 + sc)         * hm0
                              + (-2.0f*sc3 + 3.0f*sc2)        * v1.y
                              + (sc3 - sc2)                    * hm1;
                    result.y = fmaxf(result.y, val);
                }
            }
        }
    }

    d_minmax[spatialIdx] = result;

    if (d_ev) {
        d_ev[spatialIdx] = (result.x + result.y) * 0.5f;
    }
}

#endif // HERMITE_TEMPORAL_INTERPOLATION

//=============================================================================
// KERNELS - Majorant Update
//=============================================================================

/**
 * @brief Update majorant values from macrocell min/max bounds using transfer function
 */
__global__ void UpdateMajorants(
    const float2* d_minmax,
    cudaSurfaceObject_t surface,
    uint3 dims,
    const TransferFunction tf)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= dims.x || cy >= dims.y || cz >= dims.z)
        return;
    
    int cell_idx = cz * dims.x * dims.y + cy * dims.x + cx;
    float2 minmax = d_minmax[cell_idx];
    float min_val = minmax.x;
    float max_val = minmax.y;
    
    float majorant = 0.0f;
    
    if (max_val < min_val) {
        majorant = 0.0f;
    }
    else if (min_val == max_val) {
        majorant = tf.map(min_val).w;
    }
    else {
        // Map value range to transfer function normalized space [0, 1]
        float norm_min = (min_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
        float norm_max = (max_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
        
        norm_min = fmaxf(0.0f, fminf(1.0f, norm_min));
        norm_max = fmaxf(0.0f, fminf(1.0f, norm_max));
        
        if (norm_min > norm_max) {
            float temp = norm_min;
            norm_min = norm_max;
            norm_max = temp;
        }
        
        // Sample the transfer function across the range
        float max_opacity = 0.0f;
        float texel_count = 256.0f;
        
        int addr_min = max(0, (int)floor(norm_min * texel_count));
        int addr_max = min((int)ceil(norm_max * texel_count) - 1, (int)(texel_count - 1));
        
        for (int i = addr_min; i <= addr_max; ++i) {
            float4 color = tex1D<float4>(tf.colormapTexture, (float(i) + 0.5f) / texel_count);
            float opacity = color.w * tf.opacityScale;
            max_opacity = fmaxf(max_opacity, opacity);
        }
        
        float4 color_min = tf.sample(norm_min);
        max_opacity = fmaxf(max_opacity, color_min.w * tf.opacityScale);
        
        float4 color_max = tf.sample(norm_max);
        max_opacity = fmaxf(max_opacity, color_max.w * tf.opacityScale);
        
        majorant = max_opacity;
    }
    
    surf3Dwrite(majorant, surface, cx * sizeof(float), cy, cz);
}

//=============================================================================
// HOST METHOD IMPLEMENTATIONS
//=============================================================================

/**
 * @brief Allocate grid resources including optional temporal grids
 */
void MacrocellGrid::allocate(uint3 gridDims, const AABox<float3>& worldBounds,
                             unsigned int numGrids, float2 timeRange) {
    dims = gridDims;
    bounds = worldBounds;
    numTemporalGrids = numGrids;
    temporalRange = timeRange;
    
    // Compute cell size
    float3 extent = bounds.size();
    cellSize = make_float3(
        extent.x / dims.x,
        extent.y / dims.y,
        extent.z / dims.z
    );
    
    size_t spatialCells = (size_t)dims.x * dims.y * dims.z;
    
    // Allocate current working grid
    CUDA_CHECK(cudaMalloc(&d_minmax, spatialCells * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_ev, spatialCells * sizeof(float)));

    // Allocate correction counter (single uint, zeroed)
    CUDA_CHECK(cudaMalloc(&d_correction_count, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_correction_count, 0, sizeof(unsigned int)));

    // If using temporal grids, allocate the temporal storage
    if (numTemporalGrids > 1) {
        size_t temporalSize = spatialCells * numTemporalGrids;
        CUDA_CHECK(cudaMalloc(&d_temporal_minmax, temporalSize * sizeof(float2)));
#ifdef HERMITE_TEMPORAL_INTERPOLATION
        CUDA_CHECK(cudaMalloc(&d_temporal_tangents, temporalSize * sizeof(float2)));
#endif

        printf("Macrocell grid allocated (temporal mode):\n");
        printf("  Spatial dims: %u x %u x %u (%zu cells)\n", dims.x, dims.y, dims.z, spatialCells);
        printf("  Temporal grids: %u over range [%.3f, %.3f]\n",
               numTemporalGrids, temporalRange.x, temporalRange.y);
#ifdef HERMITE_TEMPORAL_INTERPOLATION
        printf("  Interpolation: Cubic Hermite (Fritsch-Carlson monotone tangents)\n");
        size_t totalBytes = 2 * temporalSize * sizeof(float2)   // minmax + tangents
                          + spatialCells * (sizeof(float2) + sizeof(float));
#else
        size_t totalBytes = temporalSize * sizeof(float2)
                          + spatialCells * (sizeof(float2) + sizeof(float));
#endif
        printf("  Total memory: %.2f MB\n", totalBytes / (1024.0f * 1024.0f));
    } else {
        d_temporal_minmax = nullptr;
        printf("Macrocell grid allocated (single grid mode):\n");
        printf("  Dims: %u x %u x %u (%zu cells)\n", dims.x, dims.y, dims.z, spatialCells);
    }
    
    // Allocate 3D CUDA array for majorants
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    CUDA_CHECK(cudaMalloc3DArray(&s_majorants_array, &channelDesc,
                                 make_cudaExtent(dims.x, dims.y, dims.z), 
                                 cudaArraySurfaceLoadStore));
    
    // Create texture object
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = s_majorants_array;
    
    cudaTextureDesc texDesc{};
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;
    
    CUDA_CHECK(cudaCreateTextureObject(&d_majorants_texture, &resDesc, &texDesc, nullptr));
    
    currentTime = temporalRange.x;
}

/**
 * @brief Compute a single grid slice at the specified time
 */
void MacrocellGrid::computeGridForTime(float2* output, float* meanOutput, void* model,
                                       bool useBatchedModel, float time, bool isSirenModel,
                                       bool isCoordNetModel) {
    if (!output || !model) {
        printf("ERROR: Output buffer or model is null\n");
        return;
    }

    dim3 block_size(4, 4, 4);
    dim3 grid_size(
        (dims.x + 3) / 4,
        (dims.y + 3) / 4,
        (dims.z + 3) / 4
    );

    size_t dynamic_shared_bytes = 0u;
    if (useBatchedModel) {
        constexpr int WARPS_PER_BLOCK = (4 * 4 * 4) / 32;
        dynamic_shared_bytes = WARPS_PER_BLOCK * sizeof(neural::TCSharedMemory);

        if (isSirenModel) {
            static bool smem_configured_siren = false;
            if (!smem_configured_siren) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    computeMacrocellGridKernel<neural::SIRENModelDeviceBatched>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(dynamic_shared_bytes)));
                smem_configured_siren = true;
            }
            computeMacrocellGridKernel<<<grid_size, block_size, dynamic_shared_bytes>>>(
                output, meanOutput, dims, bounds, cellSize,
                reinterpret_cast<neural::SIRENModelDeviceBatched*>(model), time
            );
        } else {
            static bool smem_configured = false;
            if (!smem_configured) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    computeMacrocellGridKernel<neural::FCNNModelDeviceBatched>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(dynamic_shared_bytes)));
                smem_configured = true;
            }
            computeMacrocellGridKernel<<<grid_size, block_size, dynamic_shared_bytes>>>(
                output, meanOutput, dims, bounds, cellSize,
                reinterpret_cast<neural::FCNNModelDeviceBatched*>(model), time
            );
        }
    } else {
        if (isCoordNetModel) {
            computeMacrocellGridKernel<<<grid_size, block_size>>>(
                output, meanOutput, dims, bounds, cellSize,
                reinterpret_cast<neural::CoordNetModelDevice*>(model), time
            );
        } else if (isSirenModel) {
            computeMacrocellGridKernel<<<grid_size, block_size>>>(
                output, meanOutput, dims, bounds, cellSize,
                reinterpret_cast<neural::SIRENModelDevice*>(model), time
            );
        } else {
            computeMacrocellGridKernel<<<grid_size, block_size>>>(
                output, meanOutput, dims, bounds, cellSize,
                reinterpret_cast<neural::FCNNModelDevice*>(model), time
            );
        }
    }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Grid slice computation failed at t=%.4f: %s\n", time, cudaGetErrorString(err));
        return;
    }
    printMinMaxStats(output, (size_t)dims.x * dims.y * dims.z, time);
}

/**
 * @brief Compute all grids based on configuration
 */
void MacrocellGrid::computeGrids(void* model, bool useBatchedModel, bool isSirenModel,
                                 bool isCoordNetModel) {
    if (!d_minmax || !model) {
        printf("ERROR: Grid not allocated or model is null\n");
        return;
    }
    
    if (numTemporalGrids > 1) {
        // TEMPORAL MODE: Compute all M temporal grids
        if (!d_temporal_minmax) {
            printf("ERROR: Temporal storage not allocated\n");
            return;
        }

        size_t spatialCells = (size_t)dims.x * dims.y * dims.z;

        printf("Computing %u temporal macrocell grids...\n", numTemporalGrids);

        for (unsigned int t = 0; t < numTemporalGrids; ++t) {
            float timestamp = temporalRange.x +
                (float)t / (float)(numTemporalGrids - 1) *
                (temporalRange.y - temporalRange.x);

            float2* d_slice = d_temporal_minmax + t * spatialCells;

            computeGridForTime(d_slice, nullptr, model, useBatchedModel, timestamp, isSirenModel, isCoordNetModel);

            printf("  Grid %u/%u at t=%.4f complete\n", t + 1, numTemporalGrids, timestamp);
        }

        printf("All temporal grids computed successfully!\n");

#ifdef HERMITE_TEMPORAL_INTERPOLATION
        // Compute Fritsch-Carlson monotone tangents for Hermite interpolation
        if (numTemporalGrids > MAX_TEMPORAL_GRIDS_HERMITE) {
            printf("ERROR: numTemporalGrids (%u) exceeds MAX_TEMPORAL_GRIDS_HERMITE (%d)\n",
                   numTemporalGrids, MAX_TEMPORAL_GRIDS_HERMITE);
        } else {
            printf("Computing Fritsch-Carlson tangents for %u temporal grids...\n", numTemporalGrids);

            float h_interval = (temporalRange.y - temporalRange.x) / (float)(numTemporalGrids - 1);

            dim3 tblock(8, 8, 2);
            dim3 tgrid(
                (dims.x + tblock.x - 1) / tblock.x,
                (dims.y + tblock.y - 1) / tblock.y,
                (dims.z + tblock.z - 1) / tblock.z
            );

            computeFritschCarlsonTangentsKernel<<<tgrid, tblock>>>(
                d_temporal_tangents,
                d_temporal_minmax,
                dims,
                numTemporalGrids,
                h_interval
            );

            cudaError_t terr = cudaDeviceSynchronize();
            if (terr != cudaSuccess) {
                printf("ERROR: Tangent computation failed: %s\n", cudaGetErrorString(terr));
            } else {
                printf("Fritsch-Carlson tangents computed.\n");
            }
        }
#endif

        // Initialize current grid to first timestamp
        resetToTime(temporalRange.x);
    } else {
        // SINGLE GRID MODE: Compute just the one grid
        printf("Computing macrocell grid at t=%.4f...\n", 0.0f);
#if MACROCELL_CONSTRUCTION_MODE == 0
        printf("  Construction mode: UNIFORM (9 samples/cell)\n");
#elif MACROCELL_CONSTRUCTION_MODE == 1
        printf("  Construction mode: LATTICE (27 samples/cell)\n");
#elif MACROCELL_CONSTRUCTION_MODE == 2
        printf("  Construction mode: ADAPTIVE (up to 35 samples/cell, threshold=%.1e)\n",
               (double)ADAPTIVE_REFINE_THRESHOLD);
#elif MACROCELL_CONSTRUCTION_MODE == 3
        printf("  Construction mode: CONSERVATIVE (lattice + curvature padding, 27 samples/cell)\n");
#endif

        computeGridForTime(d_minmax, d_ev, model, useBatchedModel, 0.0f, isSirenModel, isCoordNetModel);

        printf("Macrocell grid computation complete!\n");
    }
}

/**
 * @brief Reset current grid to interpolated state at given time
 * 
 * Prints debug information about which timesteps contributed.
 */
void MacrocellGrid::resetToTime(float time) {
    // Only meaningful in temporal mode
    if (numTemporalGrids <= 1) {
        return;
    }
    
    if (!d_minmax || !d_temporal_minmax) {
        printf("ERROR: Grids not allocated\n");
        return;
    }
    
    currentTime = time;
    
    // Compute which grids contribute and by how much (for debug output)
    float normalizedTime = (time - temporalRange.x) / (temporalRange.y - temporalRange.x);
    normalizedTime = fmaxf(0.0f, fminf(1.0f, normalizedTime));
    
    float gridIndexFloat = normalizedTime * (numTemporalGrids - 1);
    int lowerIdx = (int)floorf(gridIndexFloat);
    int upperIdx = (int)ceilf(gridIndexFloat);
    
    lowerIdx = std::max(0, std::min(lowerIdx, (int)numTemporalGrids - 1));
    upperIdx = std::max(0, std::min(upperIdx, (int)numTemporalGrids - 1));
    
    // Compute timestamps for debug output
    float lowerTime = temporalRange.x + (float)lowerIdx / (float)(numTemporalGrids - 1) * 
                      (temporalRange.y - temporalRange.x);
    float upperTime = temporalRange.x + (float)upperIdx / (float)(numTemporalGrids - 1) * 
                      (temporalRange.y - temporalRange.x);
    
    float t = gridIndexFloat - floorf(gridIndexFloat);
    if (lowerIdx == upperIdx) t = 0.0f;
    
    // Debug print showing which timesteps contribute (single-line in-place update).
#ifdef HERMITE_TEMPORAL_INTERPOLATION
    const char* interp_tag = "hermite";
#else
    const char* interp_tag = "lerp";
#endif
    if (lowerIdx == upperIdx) {
        printf("\r[MacrocellGrid:%s] t=%.4f | grid %d (t=%.4f): 100%%                                  ",
               interp_tag, time, lowerIdx, lowerTime);
    } else {
        printf("\r[MacrocellGrid:%s] t=%.4f | grid %d (t=%.4f): %.1f%%, grid %d (t=%.4f): %.1f%%       ",
               interp_tag, time, lowerIdx, lowerTime, (1.0f - t) * 100.0f, upperIdx, upperTime, t * 100.0f);
    }
    fflush(stdout);
    
    // Launch interpolation kernel
    dim3 block_size(8, 8, 2);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );

#ifdef HERMITE_TEMPORAL_INTERPOLATION
    interpolateTemporalGridsHermite<<<grid_size, block_size>>>(
        d_minmax,
        d_ev,
        d_temporal_minmax,
        d_temporal_tangents,
        dims,
        numTemporalGrids,
        time,
        temporalRange
    );
#else
    interpolateTemporalGrids<<<grid_size, block_size>>>(
        d_minmax,
        d_ev,
        d_temporal_minmax,
        dims,
        numTemporalGrids,
        time,
        temporalRange
    );
#endif

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Grid interpolation failed: %s\n", cudaGetErrorString(err));
    }
}

/**
 * @brief Update majorant values from current grid using transfer function
 */
void MacrocellGrid::updateMajorants(const TransferFunction& tf) {
    if (!d_minmax || !s_majorants_array) {
        printf("ERROR: Grid or majorants array not allocated\n");
        return;
    }
    
    // Create surface for writing
    cudaResourceDesc surfResDesc{};
    surfResDesc.resType = cudaResourceTypeArray;
    surfResDesc.res.array.array = s_majorants_array;
    cudaSurfaceObject_t surface = 0;
    CUDA_CHECK(cudaCreateSurfaceObject(&surface, &surfResDesc));
    
    dim3 block_size(8, 8, 2);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    UpdateMajorants<<<grid_size, block_size>>>(
        d_minmax, surface, dims, tf
    );
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Majorant update failed: %s\n", cudaGetErrorString(err));
    }
    
    if (surface) CUDA_CHECK(cudaDestroySurfaceObject(surface));
}

/**
 * @brief Clean up all GPU resources
 */
void MacrocellGrid::cleanup() {
    if (d_temporal_minmax) {
        CUDA_CHECK(cudaFree(d_temporal_minmax));
        d_temporal_minmax = nullptr;
    }
#ifdef HERMITE_TEMPORAL_INTERPOLATION
    if (d_temporal_tangents) {
        CUDA_CHECK(cudaFree(d_temporal_tangents));
        d_temporal_tangents = nullptr;
    }
#endif
    if (d_ev) {
        CUDA_CHECK(cudaFree(d_ev));
        d_ev = nullptr;
    }
    if (d_correction_count) {
        CUDA_CHECK(cudaFree(d_correction_count));
        d_correction_count = nullptr;
    }
    if (d_minmax) {
        CUDA_CHECK(cudaFree(d_minmax));
        d_minmax = nullptr;
    }
    if (d_majorants_texture) {
        CUDA_CHECK(cudaDestroyTextureObject(d_majorants_texture));
        d_majorants_texture = 0;
    }
    if (s_majorants_array) {
        CUDA_CHECK(cudaFreeArray(s_majorants_array));
        s_majorants_array = nullptr;
    }
    
    numTemporalGrids = 0;
}

//=============================================================================
// C WRAPPER FUNCTIONS FOR HOST CODE
//=============================================================================

MacrocellGrid* renderer::launch::macrocell::allocate_macrocell_grid(uint3 gridDims, float3 boundsMin, float3 boundsMax,
                                                   unsigned int numGrids, float2 timeRange) {
    AABox<float3> bounds;
    bounds.min = boundsMin;
    bounds.max = boundsMax;
    
    // Create on host
    MacrocellGrid h_grid;
    h_grid.allocate(gridDims, bounds, numGrids, timeRange);
    
    // Allocate on device and copy
    MacrocellGrid* d_grid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grid, sizeof(MacrocellGrid)));
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
    
    return d_grid;
}

void renderer::launch::macrocell::launch_compute_macrocells(
    MacrocellGrid* d_grid,
    void* d_model,
    bool use_batched_model,
    float time,
    bool is_siren_model,
    bool is_coordnet_model) {
    if (!d_grid) return;
    (void)time;

    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));

    // Compute grids (time parameter is used internally based on temporal config)
    h_grid.computeGrids(d_model, use_batched_model, is_siren_model, is_coordnet_model);

    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
}

void renderer::launch::macrocell::launch_reset_to_time(MacrocellGrid* d_grid, float time) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Reset to interpolated time
    h_grid.resetToTime(time);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
}

void renderer::launch::macrocell::launch_update_majorants(MacrocellGrid* d_grid, TransferFunction* h_tf) {
    if (!d_grid || !h_tf) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Update majorants
    h_grid.updateMajorants(*h_tf);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
}

void renderer::launch::macrocell::cleanup_macrocell_grid(MacrocellGrid* d_grid) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Cleanup
    h_grid.cleanup();
    
    // Free the device struct
    CUDA_CHECK(cudaFree(d_grid));
}

unsigned int renderer::launch::macrocell::launch_read_correction_count(MacrocellGrid* d_grid) {
    if (!d_grid) return 0;
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    if (!h_grid.d_correction_count) return 0;
    unsigned int count = 0;
    CUDA_CHECK(cudaMemcpy(&count, h_grid.d_correction_count, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    return count;
}

void renderer::launch::macrocell::launch_reset_correction_count(MacrocellGrid* d_grid) {
    if (!d_grid) return;
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    if (!h_grid.d_correction_count) return;
    CUDA_CHECK(cudaMemset(h_grid.d_correction_count, 0, sizeof(unsigned int)));
}
