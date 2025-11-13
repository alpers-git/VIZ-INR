#include <cuda_runtime.h>
#include <iostream>
#include "macrocellGrid.cuh"
#include "transferFunction.h"
#include "INR/fcnn_model.cuh"

// Forward declaration of UpdateMajorants kernel (defined later in this file)
__global__ void UpdateMajorants(MacrocellGrid grid, const TransferFunction tf);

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
// MACROCELL GRID LAUNCH IMPLEMENTATION
//=============================================================================

/**
 * @brief Host function implementation for launchComputeMacrocells
 * 
 * This is defined in the .cu file so it can use kernel launch syntax.
 */
void MacrocellGrid::launchComputeMacrocells(neural::FCNNModelDevice* model, float time) {
    if (d_minmax == nullptr) {
        printf("ERROR: Macrocell grid not allocated. Call allocate() first.\n");
        return;
    }
    
    // Launch configuration: 4x4x4 block size (64 threads per block processing 4x4x4 macrocells)
    dim3 block_size(4, 4, 4);
    dim3 grid_size(
        (dims.x + 3) / 4,  // Round up division for 4x4x4 blocks
        (dims.y + 3) / 4,
        (dims.z + 3) / 4
    );
    
    printf("Computing macrocell grid: %u x %u x %u cells\n", dims.x, dims.y, dims.z);
    printf("  Kernel launch: grid(%u, %u, %u) block(%u, %u, %u)\n", 
           grid_size.x, grid_size.y, grid_size.z,
           block_size.x, block_size.y, block_size.z);
    
    // Launch the kernel - pass this by value to allow proper kernel parameter marshalling
    computeMacrocellGrid<<<grid_size, block_size>>>(*this, model, time);
    
    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Macrocell computation kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("  Macrocell grid computation complete!\n");
    }
}

/**
 * @brief Host function implementation for launchUpdateMajorants
 * 
 * This is defined in the .cu file so it can use kernel launch syntax.
 */
void MacrocellGrid::launchUpdateMajorants(const TransferFunction& tf) {
    if (d_minmax == nullptr) {
        printf("ERROR: Macrocell grid not allocated. Call allocate() first.\n");
        return;
    }
    
    if (d_majorants == nullptr) {
        printf("ERROR: Majorant grid not allocated. Call allocate() first.\n");
        return;
    }
    
    printf("Updating majorant values from macrocell min/max bounds...\n");
    
    // Launch configuration: one thread per macrocell
    dim3 block_size(8, 8, 2);  // 128 threads per block
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    printf("  Grid: %u x %u x %u, Block: %u x %u x %u\n", 
           grid_size.x, grid_size.y, grid_size.z,
           block_size.x, block_size.y, block_size.z);
    
    // Launch the update kernel - pass this by value
    UpdateMajorants<<<grid_size, block_size>>>(*this, tf);
    
    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Majorant update kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("  Majorant update complete!\n");
    }
}

//=============================================================================
// MACROCELL GRID COMPUTATION KERNEL
//=============================================================================

/**
 * @brief Optimized shared-memory kernel for computing macrocell grid
 * 
 * This version uses shared memory to cache vertex values and share
 * computations between adjacent cells for better efficiency.
 * 
 * Each block processes a 4x4x4 region of macrocells (64 cells) and evaluates
 * a 5x5x5 grid of vertices (125 points total).
 * 
 * @param grid Output grid structure
 * @param model INR model pointer
 * @param time Time coordinate
 */
template<typename INRModel>
__global__ void computeMacrocellGrid(
    MacrocellGrid grid,
    INRModel* model,
    float time)
{
    // Block processes 4x4x4 macrocells
    constexpr int BLOCK_CELLS = 4;
    constexpr int BLOCK_VERTS = BLOCK_CELLS + 1;  // 5x5x5 vertices
    
    // Shared memory for vertex values
    __shared__ float vertex_values[5][5][5];
    
    // Global macrocell indices for this block
    int block_cx = blockIdx.x * BLOCK_CELLS;
    int block_cy = blockIdx.y * BLOCK_CELLS;
    int block_cz = blockIdx.z * BLOCK_CELLS;
    
    // Each thread evaluates multiple vertices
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
        
        // World position of this vertex
        float3 pos = grid.bounds.min + make_float3(
            (block_cx + vx) * grid.cellSize.x,
            (block_cy + vy) * grid.cellSize.y,
            (block_cz + vz) * grid.cellSize.z
        );
        
        // Clamp to bounds
        pos.x = fminf(pos.x, grid.bounds.max.x);
        pos.y = fminf(pos.y, grid.bounds.max.y);
        pos.z = fminf(pos.z, grid.bounds.max.z);
        
        // Evaluate INR at this vertex
        vertex_values[vz][vy][vx] = model->evaluate(pos.x, pos.y, pos.z, time);
    }
    
    // Synchronize all threads to ensure shared memory is filled
    __syncthreads();
    
    // Now compute min/max for this thread's macrocell
    int local_cx = threadIdx.x;
    int local_cy = threadIdx.y;
    int local_cz = threadIdx.z;
    
    int global_cx = block_cx + local_cx;
    int global_cy = block_cy + local_cy;
    int global_cz = block_cz + local_cz;
    
    if (global_cx >= grid.dims.x || global_cy >= grid.dims.y || global_cz >= grid.dims.z)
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
    
    // Evaluate center point (not in shared memory to avoid bank conflicts)
    float3 cell_min = grid.bounds.min + make_float3(
        global_cx * grid.cellSize.x,
        global_cy * grid.cellSize.y,
        global_cz * grid.cellSize.z
    );
    float3 center = cell_min + grid.cellSize * 0.5f;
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
    int idx = grid.getIndex(global_cx, global_cy, global_cz);
    grid.d_minmax[idx] = make_float2(min_val, max_val);
}

//=============================================================================
// MAJORANT UPDATE KERNEL
//=============================================================================

/**
 * @brief Update majorant values from macrocell min/max bounds using transfer function
 * 
 * For each macrocell, iterates over the transfer function texels between the min and max
 * values stored in d_minmax, finding the maximum opacity (alpha) value.
 * 
 * Each thread processes one macrocell:
 * 1. Get the [min, max] range from d_minmax[cellID]
 * 2. Map the range to transfer function texture coordinates
 * 3. Iterate over texels in the mapped range
 * 4. Find the maximum opacity value
 * 5. Store in d_majorants[cellID]
 */
__global__ void UpdateMajorants(
    MacrocellGrid grid,
    const TransferFunction tf)
{
    // One thread per macrocell in the grid
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    // Bounds check
    if (cx >= grid.dims.x || cy >= grid.dims.y || cz >= grid.dims.z)
        return;
    
    // Get linear index for this cell
    int cell_idx = grid.getIndex(cx, cy, cz);
    
    // Skip if majorants not allocated
    if (grid.d_majorants == nullptr)
        return;
    
    // Get min/max values for this macrocell
    float2 minmax = grid.d_minmax[cell_idx];
    float min_val = minmax.x;
    float max_val = minmax.y;
    
    // Handle empty/degenerate cases
    if (max_val < min_val) {
        grid.d_majorants[cell_idx] = 0.0f;
        return;
    }
    
    if (min_val == max_val) {
        grid.d_majorants[cell_idx] = min_val;
        return;
    }
    
    // Map value range to transfer function normalized space [0, 1]
    // First, normalize values to tf's value range
    float norm_min = (min_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
    float norm_max = (max_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
    
    // Clamp to [0, 1]
    norm_min = fmaxf(0.0f, fminf(1.0f, norm_min));
    norm_max = fmaxf(0.0f, fminf(1.0f, norm_max));
    
    // Ensure min <= max after normalization
    if (norm_min > norm_max) {
        float temp = norm_min;
        norm_min = norm_max;
        norm_max = temp;
    }
    
    // Sample the transfer function across the range
    // We iterate through texture coordinates in the normalized range
    float max_opacity = 0.0f;
    float texel_count = 256.0f;  // Assume 256 texels in the transfer function (typical resolution)
    
    // Calculate starting and ending texel indices
    int addr_min = max(0, (int)floor(norm_min * texel_count));
    int addr_max = min((int)ceil(norm_max * texel_count) - 1, (int)(texel_count - 1));
    
    // Iterate through all texels in the range
    for (int i = addr_min; i <= addr_max; ++i) {
        // Sample at texel center: (i + 0.5) / texel_count
        float4 color = tex1D<float4>(tf.colormapTexture, (float(i) + 0.5f) / texel_count);
        float opacity = color.w * tf.opacityScale;
        max_opacity = fmaxf(max_opacity, opacity);
    }
    
    // Also sample at the boundary points for accuracy
    float4 color_min = tf.sample(norm_min);
    max_opacity = fmaxf(max_opacity, color_min.w * tf.opacityScale);
    
    float4 color_max = tf.sample(norm_max);
    max_opacity = fmaxf(max_opacity, color_max.w * tf.opacityScale);
    
    // Store the maximum opacity as the majorant
    grid.d_majorants[cell_idx] = max_opacity;
}
