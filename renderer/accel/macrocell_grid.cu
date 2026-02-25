#include <cuda_runtime.h>
#include "launch/macrocell_launch.h"
#include <iostream>
#include <cmath>
#include <vector>
#include "accel/macrocell_grid.cuh"
#include "transferFunction.h"
#include "inr/fcnn_model.cuh"

// Static storage for the single majorants array used by the texture
static cudaArray* s_majorants_array = nullptr;

static void printMinMaxStats(const float2* d_minmax, size_t count, float time) {
    constexpr float STATS_THRESHOLD = 1e-2f;  // For stats reporting only
    std::vector<float2> h(count);
    cudaMemcpy(h.data(), d_minmax, count * sizeof(float2), cudaMemcpyDeviceToHost);
    size_t eq = 0;
    for (size_t i = 0; i < count; ++i)
        if (h[i].y - h[i].x < STATS_THRESHOLD) ++eq;
    printf("  [Macrocell stats t=%.4f] min-max < %.2e: %zu / %zu cells (%.1f%%)\n",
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
 * Each block processes a 4x4x4 region of macrocells (64 cells) and evaluates
 * a 5x5x5 grid of vertices (125 points total).
 */
template<typename INRModel>
__global__ void computeMacrocellGridKernel(
    float2* d_output,
    uint3 dims,
    AABox<float3> bounds,
    float3 cellSize,
    INRModel* model,
    float time)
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
        
        vertex_values[vz][vy][vx] = model->evaluate(make_float4(pos.x, pos.y, pos.z, time));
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
    float center_val = model->evaluate(make_float4(center.x, center.y, center.z, time));
    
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
    
    // Get min/max from both grids
    float2 lower = d_temporal_minmax[lowerIdx * spatialSize + spatialIdx];
    float2 upper = d_temporal_minmax[upperIdx * spatialSize + spatialIdx];
    
    // Compute interpolation weight
    float t = gridIndexFloat - floorf(gridIndexFloat);
    if (lowerIdx == upperIdx) t = 0.0f;
    
    // Linear interpolation between the two grids
    float2 result;
    result.x = lower.x * (1.0f - t) + upper.x * t;  // Lerp min
    result.y = lower.y * (1.0f - t) + upper.y * t;  // Lerp max
    
    d_minmax[spatialIdx] = result;
}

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
        majorant = min_val;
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
    
    // If using temporal grids, allocate the temporal storage
    if (numTemporalGrids > 1) {
        size_t temporalSize = spatialCells * numTemporalGrids;
        CUDA_CHECK(cudaMalloc(&d_temporal_minmax, temporalSize * sizeof(float2)));
        
        printf("Macrocell grid allocated (temporal mode):\n");
        printf("  Spatial dims: %u x %u x %u (%zu cells)\n", dims.x, dims.y, dims.z, spatialCells);
        printf("  Temporal grids: %u over range [%.3f, %.3f]\n", 
               numTemporalGrids, temporalRange.x, temporalRange.y);
        printf("  Total memory: %.2f MB\n", 
               (temporalSize * sizeof(float2) + spatialCells * sizeof(float2)) / (1024.0f * 1024.0f));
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
void MacrocellGrid::computeGridForTime(float2* output, void* model, float time) {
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
    
    // Template instantiation for FCNNModelDevice
    // When adding new model types, add dispatch here based on model type
    computeMacrocellGridKernel<<<grid_size, block_size>>>(
        output, dims, bounds, cellSize, 
        reinterpret_cast<neural::FCNNModelDevice*>(model), time
    );
    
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
void MacrocellGrid::computeGrids(void* model) {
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
            
            computeGridForTime(d_slice, model, timestamp);
            
            printf("  Grid %u/%u at t=%.4f complete\n", t + 1, numTemporalGrids, timestamp);
        }
        
        printf("All temporal grids computed successfully!\n");
        
        // Initialize current grid to first timestamp
        resetToTime(temporalRange.x);
    } else {
        // SINGLE GRID MODE: Compute just the one grid
        printf("Computing macrocell grid at t=%.4f...\n", 0.0f);
        
        computeGridForTime(d_minmax, model, 0.0f);
        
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
    
    // Debug print showing which timesteps contribute
    printf("[MacrocellGrid] Time slider changed to t=%.4f\n", time);
    if (lowerIdx == upperIdx) {
        printf("  -> Using grid %d (t=%.4f) with 100%% contribution\n", lowerIdx, lowerTime);
    } else {
        printf("  -> Grid %d (t=%.4f): %.1f%% contribution\n", lowerIdx, lowerTime, (1.0f - t) * 100.0f);
        printf("  -> Grid %d (t=%.4f): %.1f%% contribution\n", upperIdx, upperTime, t * 100.0f);
    }
    
    // Launch interpolation kernel
    dim3 block_size(8, 8, 2);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    interpolateTemporalGrids<<<grid_size, block_size>>>(
        d_minmax,
        d_temporal_minmax,
        dims,
        numTemporalGrids,
        time,
        temporalRange
    );
    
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

void renderer::launch::macrocell::launch_compute_macrocells(MacrocellGrid* d_grid, void* d_model, float time) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Compute grids (time parameter is used internally based on temporal config)
    h_grid.computeGrids(reinterpret_cast<neural::FCNNModelDevice*>(d_model));
    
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
