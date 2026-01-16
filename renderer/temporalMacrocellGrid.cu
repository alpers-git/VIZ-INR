/**
 * @file temporalMacrocellGrid.cu
 * @brief Implementation of temporal macrocell grid for time-varying volume rendering
 * 
 * This file contains the CUDA kernels and host functions for managing
 * multiple pre-computed macrocell grids across different timesteps.
 */

#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <vector>
#include "temporalMacrocellGrid.cuh"
#include "INR/fcnn_model.cuh"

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
// STATIC STORAGE
//=============================================================================

// Static storage for the majorants array used by the texture
static cudaArray* s_temporal_majorants_array = nullptr;

//=============================================================================
// KERNELS
//=============================================================================

/**
 * @brief Kernel to compute a single temporal grid slice
 * 
 * Uses shared memory optimization similar to the original macrocell computation.
 * Each block processes a 4x4x4 region of macrocells.
 */
template<typename INRModel>
__global__ void computeTemporalGridSlice(
    float2* d_output,           // Output: minmax for this temporal slice
    uint3 dims,                 // Spatial dimensions
    AABox<float3> bounds,       // World bounds
    float3 cellSize,            // Cell size
    INRModel* model,            // INR model
    float time)                 // Time coordinate for this slice
{
    constexpr int BLOCK_CELLS = 4;
    constexpr int BLOCK_VERTS = BLOCK_CELLS + 1;
    
    __shared__ float vertex_values[5][5][5];
    
    int block_cx = blockIdx.x * BLOCK_CELLS;
    int block_cy = blockIdx.y * BLOCK_CELLS;
    int block_cz = blockIdx.z * BLOCK_CELLS;
    
    int tid = threadIdx.z * (BLOCK_CELLS * BLOCK_CELLS) + 
              threadIdx.y * BLOCK_CELLS + 
              threadIdx.x;
    int num_threads = BLOCK_CELLS * BLOCK_CELLS * BLOCK_CELLS;
    int num_verts = BLOCK_VERTS * BLOCK_VERTS * BLOCK_VERTS;
    
    // Distribute vertex evaluations across threads
    for (int v = tid; v < num_verts; v += num_threads) {
        int vz = v / (BLOCK_VERTS * BLOCK_VERTS);
        int vy = (v / BLOCK_VERTS) % BLOCK_VERTS;
        int vx = v % BLOCK_VERTS;
        
        float3 pos = bounds.min + make_float3(
            (block_cx + vx) * cellSize.x,
            (block_cy + vy) * cellSize.y,
            (block_cz + vz) * cellSize.z
        );
        
        pos.x = fminf(pos.x, bounds.max.x);
        pos.y = fminf(pos.y, bounds.max.y);
        pos.z = fminf(pos.z, bounds.max.z);
        
        vertex_values[vz][vy][vx] = model->evaluate(pos.x, pos.y, pos.z, time);
    }
    
    __syncthreads();
    
    int local_cx = threadIdx.x;
    int local_cy = threadIdx.y;
    int local_cz = threadIdx.z;
    
    int global_cx = block_cx + local_cx;
    int global_cy = block_cy + local_cy;
    int global_cz = block_cz + local_cz;
    
    if (global_cx >= dims.x || global_cy >= dims.y || global_cz >= dims.z)
        return;
    
    // Get 8 corner values from shared memory
    float corners[8];
    corners[0] = vertex_values[local_cz    ][local_cy    ][local_cx    ];
    corners[1] = vertex_values[local_cz    ][local_cy    ][local_cx + 1];
    corners[2] = vertex_values[local_cz    ][local_cy + 1][local_cx    ];
    corners[3] = vertex_values[local_cz    ][local_cy + 1][local_cx + 1];
    corners[4] = vertex_values[local_cz + 1][local_cy    ][local_cx    ];
    corners[5] = vertex_values[local_cz + 1][local_cy    ][local_cx + 1];
    corners[6] = vertex_values[local_cz + 1][local_cy + 1][local_cx    ];
    corners[7] = vertex_values[local_cz + 1][local_cy + 1][local_cx + 1];
    
    // Evaluate center point
    float3 cell_min = bounds.min + make_float3(
        global_cx * cellSize.x,
        global_cy * cellSize.y,
        global_cz * cellSize.z
    );
    float3 center = cell_min + cellSize * 0.5f;
    float center_val = model->evaluate(center.x, center.y, center.z, time);
    
    // Compute min/max
    float min_val = corners[0];
    float max_val = corners[0];
    
#pragma unroll 8
    for (int i = 1; i < 8; ++i) {
        min_val = fminf(min_val, corners[i]);
        max_val = fmaxf(max_val, corners[i]);
    }
    
    min_val = fminf(min_val, center_val);
    max_val = fmaxf(max_val, center_val);
    
    // Store result
    int idx = global_cz * dims.x * dims.y + global_cy * dims.x + global_cx;
    d_output[idx] = make_float2(min_val, max_val);
}

/**
 * @brief Kernel to interpolate between two temporal grids and reset current grid
 * 
 * Each thread handles one spatial cell. Linearly interpolates min/max values
 * between the two closest temporal grids based on the target time.
 */
__global__ void interpolateTemporalGrids(
    float2* d_minmax,       // Output: current working grid
    const float2* d_temporal_minmax, // Input: all temporal grids
    const float* d_timestamps,       // Input: timestamps for each grid
    uint3 dims,                      // Spatial dimensions
    unsigned int numGrids,           // Number of temporal grids
    float targetTime,                // Target time to interpolate to
    float2 temporalRange)            // Time range [min, max]
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;
    
    size_t spatialSize = (size_t)dims.x * dims.y * dims.z;
    int spatialIdx = z * dims.x * dims.y + y * dims.x + x;
    
    // Find the two closest temporal grids
    // Timestamps are evenly distributed from temporalRange.x to temporalRange.y
    float normalizedTime = (targetTime - temporalRange.x) / (temporalRange.y - temporalRange.x);
    normalizedTime = fmaxf(0.0f, fminf(1.0f, normalizedTime));
    
    // Map to grid indices
    float gridIndexFloat = normalizedTime * (numGrids - 1);
    int lowerIdx = (int)floorf(gridIndexFloat);
    int upperIdx = (int)ceilf(gridIndexFloat);
    
    // Clamp indices
    lowerIdx = max(0, min(lowerIdx, (int)numGrids - 1));
    upperIdx = max(0, min(upperIdx, (int)numGrids - 1));
    
    // Get min/max from both grids
    float2 lower = d_temporal_minmax[lowerIdx * spatialSize + spatialIdx];
    float2 upper = d_temporal_minmax[upperIdx * spatialSize + spatialIdx];
    
    // Interpolation weight
    float t = gridIndexFloat - floorf(gridIndexFloat);
    if (lowerIdx == upperIdx) t = 0.0f;  // Same grid, no interpolation needed
    
    // Interpolate - for min/max bounds, we take the union (min of mins, max of maxes)
    // This ensures the interpolated bounds are conservative
    float2 result;
    result.x = fminf(lower.x, upper.x);  // Conservative min
    result.y = fmaxf(lower.y, upper.y);  // Conservative max
    
    // Alternative: linear interpolation (less conservative but smoother)
    // result.x = lower.x * (1.0f - t) + upper.x * t;
    // result.y = lower.y * (1.0f - t) + upper.y * t;
    
    d_minmax[spatialIdx] = result;
}

/**
 * @brief Kernel to update majorant values from current grid
 */
__global__ void updateTemporalMajorants(
    const float2* d_minmax,
    cudaSurfaceObject_t surface,
    uint3 dims,
    TransferFunction tf)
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
    
    if (max_val >= min_val && max_val > min_val) {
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
// HOST METHODS IMPLEMENTATION
//=============================================================================

void TemporalMacrocellGrid::allocate(uint3 gridDims, const AABox<float3>& worldBounds,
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
    
    // Allocate temporal grids (all M grids in one contiguous buffer)
    size_t temporalSize = spatialCells * numTemporalGrids;
    CUDA_CHECK(cudaMalloc(&d_temporal_minmax, temporalSize * sizeof(float2)));
    
    // Allocate timestamps array
    CUDA_CHECK(cudaMalloc(&d_temporal_timestamps, numTemporalGrids * sizeof(float)));
    
    // Compute and upload timestamps (evenly distributed)
    std::vector<float> h_timestamps(numTemporalGrids);
    for (unsigned int i = 0; i < numTemporalGrids; ++i) {
        float t = (numTemporalGrids > 1) 
            ? (float)i / (float)(numTemporalGrids - 1) 
            : 0.0f;
        h_timestamps[i] = temporalRange.x + t * (temporalRange.y - temporalRange.x);
    }
    CUDA_CHECK(cudaMemcpy(d_temporal_timestamps, h_timestamps.data(), 
                          numTemporalGrids * sizeof(float), cudaMemcpyHostToDevice));
    
    // Allocate current working grid
    CUDA_CHECK(cudaMalloc(&d_minmax, spatialCells * sizeof(float2)));
    
    // Allocate 3D CUDA array for majorants
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    CUDA_CHECK(cudaMalloc3DArray(&s_temporal_majorants_array, &channelDesc,
                                 make_cudaExtent(dims.x, dims.y, dims.z), 
                                 cudaArraySurfaceLoadStore));
    
    // Create texture object
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = s_temporal_majorants_array;
    
    cudaTextureDesc texDesc{};
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;
    
    CUDA_CHECK(cudaCreateTextureObject(&d_majorants_texture, &resDesc, &texDesc, nullptr));
    
    currentTime = temporalRange.x;
    majorantsNeedUpdate = true;
    
    printf("Temporal macrocell grid allocated:\n");
    printf("  Spatial dims: %u x %u x %u (%zu cells)\n", dims.x, dims.y, dims.z, spatialCells);
    printf("  Temporal grids: %u over range [%.3f, %.3f]\n", 
           numTemporalGrids, temporalRange.x, temporalRange.y);
    printf("  Total memory: %.2f MB\n", 
           (temporalSize * sizeof(float2) + spatialCells * sizeof(float2)) / (1024.0f * 1024.0f));
}

void TemporalMacrocellGrid::computeAllTemporalGrids(neural::FCNNModelDevice* model) {
    if (!d_temporal_minmax || !model) {
        printf("ERROR: Temporal grid not allocated or model is null\n");
        return;
    }
    
    size_t spatialCells = (size_t)dims.x * dims.y * dims.z;
    
    dim3 block_size(4, 4, 4);
    dim3 grid_size(
        (dims.x + 3) / 4,
        (dims.y + 3) / 4,
        (dims.z + 3) / 4
    );
    
    printf("Computing %u temporal macrocell grids...\n", numTemporalGrids);
    
    for (unsigned int t = 0; t < numTemporalGrids; ++t) {
        float timestamp = temporalRange.x + 
            (numTemporalGrids > 1 ? (float)t / (float)(numTemporalGrids - 1) : 0.0f) * 
            (temporalRange.y - temporalRange.x);
        
        float2* d_slice = d_temporal_minmax + t * spatialCells;
        
        computeTemporalGridSlice<<<grid_size, block_size>>>(
            d_slice, dims, bounds, cellSize, model, timestamp
        );
        
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("ERROR: Temporal grid %u computation failed: %s\n", t, cudaGetErrorString(err));
            return;
        }
        
        printf("  Grid %u/%u at t=%.4f complete\n", t + 1, numTemporalGrids, timestamp);
    }
    
    printf("All temporal grids computed successfully!\n");
    
    // Initialize current grid to first timestamp
    resetCurrentToTime(temporalRange.x);
}

void TemporalMacrocellGrid::resetCurrentToTime(float time) {
    if (!d_minmax || !d_temporal_minmax) {
        printf("ERROR: Grids not allocated\n");
        return;
    }
    
    currentTime = time;
    
    dim3 block_size(8, 8, 2);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    interpolateTemporalGrids<<<grid_size, block_size>>>(
        d_minmax,
        d_temporal_minmax,
        d_temporal_timestamps,
        dims,
        numTemporalGrids,
        time,
        temporalRange
    );
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Grid interpolation failed: %s\n", cudaGetErrorString(err));
    }
    
    majorantsNeedUpdate = true;
}

void TemporalMacrocellGrid::updateMajorants(const TransferFunction& tf) {
    if (!d_minmax || !s_temporal_majorants_array) {
        printf("ERROR: Grid or majorants array not allocated\n");
        return;
    }
    
    // Create surface for writing
    cudaResourceDesc surfResDesc{};
    surfResDesc.resType = cudaResourceTypeArray;
    surfResDesc.res.array.array = s_temporal_majorants_array;
    cudaSurfaceObject_t surface = 0;
    CUDA_CHECK(cudaCreateSurfaceObject(&surface, &surfResDesc));
    
    dim3 block_size(8, 8, 2);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    updateTemporalMajorants<<<grid_size, block_size>>>(
        d_minmax, surface, dims, tf
    );
    
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Majorant update failed: %s\n", cudaGetErrorString(err));
    }
    
    if (surface) CUDA_CHECK(cudaDestroySurfaceObject(surface));
    
    majorantsNeedUpdate = false;
}

void TemporalMacrocellGrid::cleanup() {
    if (d_temporal_minmax) {
        CUDA_CHECK(cudaFree(d_temporal_minmax));
        d_temporal_minmax = nullptr;
    }
    if (d_temporal_timestamps) {
        CUDA_CHECK(cudaFree(d_temporal_timestamps));
        d_temporal_timestamps = nullptr;
    }
    if (d_minmax) {
        CUDA_CHECK(cudaFree(d_minmax));
        d_minmax = nullptr;
    }
    if (d_majorants_texture) {
        CUDA_CHECK(cudaDestroyTextureObject(d_majorants_texture));
        d_majorants_texture = 0;
    }
    if (s_temporal_majorants_array) {
        CUDA_CHECK(cudaFreeArray(s_temporal_majorants_array));
        s_temporal_majorants_array = nullptr;
    }
    
    numTemporalGrids = 0;
}

//=============================================================================
// C WRAPPER FUNCTIONS
//=============================================================================

extern "C" TemporalMacrocellGrid* allocate_temporal_macrocell_grid(
    uint3 gridDims, float3 boundsMin, float3 boundsMax,
    unsigned int numGrids, float2 timeRange)
{
    AABox<float3> bounds;
    bounds.min = boundsMin;
    bounds.max = boundsMax;
    
    // Create on host
    TemporalMacrocellGrid h_grid;
    h_grid.allocate(gridDims, bounds, numGrids, timeRange);
    
    // Allocate on device and copy
    TemporalMacrocellGrid* d_grid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grid, sizeof(TemporalMacrocellGrid)));
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyHostToDevice));
    
    return d_grid;
}

extern "C" void launch_compute_temporal_grids(TemporalMacrocellGrid* d_grid, void* d_model) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    TemporalMacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Compute all temporal grids
    h_grid.computeAllTemporalGrids(reinterpret_cast<neural::FCNNModelDevice*>(d_model));
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyHostToDevice));
}

extern "C" void launch_reset_current_to_time(TemporalMacrocellGrid* d_grid, float time) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    TemporalMacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Reset to interpolated time
    h_grid.resetCurrentToTime(time);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyHostToDevice));
}

extern "C" void launch_update_temporal_majorants(TemporalMacrocellGrid* d_grid, TransferFunction* h_tf) {
    if (!d_grid || !h_tf) return;
    
    // Copy grid from device to host
    TemporalMacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Update majorants
    h_grid.updateMajorants(*h_tf);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyHostToDevice));
}

extern "C" void cleanup_temporal_macrocell_grid(TemporalMacrocellGrid* d_grid) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    TemporalMacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(TemporalMacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Cleanup
    h_grid.cleanup();
    
    // Free the device struct
    CUDA_CHECK(cudaFree(d_grid));
}

