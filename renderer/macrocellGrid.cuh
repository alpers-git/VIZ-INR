#pragma once

#include <cuda_runtime.h>
#include "mathHelpers.h"

/**
 * @brief Macrocell grid structure for delta tracking
 * 
 * Stores min/max extinction coefficients for each macrocell in a 3D grid,
 * as well as majorant values computed from the transfer function.
 * This enables fast bounds checking during volume rendering.
 */
struct MacrocellGrid {
    float2* d_minmax;      // Device pointer to min/max values [gridSize.x * gridSize.y * gridSize.z]
    float* d_majorants;    // Device pointer to majorant values (shared dims with d_minmax)
    uint3 dims;            // Grid dimensions (number of macrocells in each direction)
    AABox<float3> bounds;  // World-space bounding box
    float3 cellSize;       // Size of each macrocell in world space
    
    __host__ __device__ MacrocellGrid() 
        : d_minmax(nullptr), 
          d_majorants(nullptr),
          dims({0, 0, 0}), 
          bounds({make_float3(0,0,0), make_float3(0,0,0)}),
          cellSize(make_float3(0,0,0)) {}
    
    /**
     * @brief Get linear index for a 3D grid cell
     */
    __host__ __device__ inline int getIndex(int x, int y, int z) const {
        return z * dims.x * dims.y + y * dims.x + x;
    }
    
    /**
     * @brief Get min/max values for a macrocell (with bounds checking)
     */
    __device__ inline float2 getMinMax(int x, int y, int z) const {
        if (d_minmax == nullptr) return make_float2(0.0f, 0.0f);
        
        // Safe bounds checking
        if (x < 0 || x >= (int)dims.x || 
            y < 0 || y >= (int)dims.y || 
            z < 0 || z >= (int)dims.z) {
            return make_float2(0.0f, 0.0f);
        }
        
        return d_minmax[getIndex(x, y, z)];
    }
    
    /**
     * @brief Get cell containing a world-space point
     */
    __device__ inline int3 worldToCell(float3 pos) const {
        // Normalize position to [0, 1] range
        float3 extent = bounds.max - bounds.min;
        float3 normalized = make_float3(
            (pos.x - bounds.min.x) / extent.x,
            (pos.y - bounds.min.y) / extent.y,
            (pos.z - bounds.min.z) / extent.z
        );
        
        // Clamp and scale to grid coordinates
        return make_int3(
            fminf(fmaxf(normalized.x * dims.x, 0.0f), (float)dims.x - 1.0f),
            fminf(fmaxf(normalized.y * dims.y, 0.0f), (float)dims.y - 1.0f),
            fminf(fmaxf(normalized.z * dims.z, 0.0f), (float)dims.z - 1.0f)
        );
    }
};

//=============================================================================
// MACROCELL GRID KERNELS
//=============================================================================

/**
 * @brief Compute min/max values for macrocell grid
 * 
 * Each thread processes one macrocell by evaluating the INR at 9 sample points:
 * - 8 corner vertices of the cell
 * - 1 center point
 * 
 * The min and max values across these samples are stored for fast bounds checking.
 * 
 * @param grid Output grid structure with allocated d_minmax
 * @param model INR model pointer for evaluation (type-erased as void*)
 * @param time Time coordinate for 4D evaluation
 */
template<typename INRModel>
__global__ void compute_macrocell_grid_kernel(
    MacrocellGrid grid,
    INRModel* model,
    float time)
{
    // One thread per macrocell
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    // Bounds check
    if (cx >= grid.dims.x || cy >= grid.dims.y || cz >= grid.dims.z)
        return;
    
    // Compute world-space corner of this macrocell
    float3 cell_min = grid.bounds.min + make_float3(
        cx * grid.cellSize.x,
        cy * grid.cellSize.y,
        cz * grid.cellSize.z
    );
    
    float3 cell_max = cell_min + grid.cellSize;
    
    // Sample 9 points: 8 corners + 1 center
    float samples[9];
    
    // 8 corners of the cell
    samples[0] = model->evaluate(cell_min.x, cell_min.y, cell_min.z, time);
    samples[1] = model->evaluate(cell_max.x, cell_min.y, cell_min.z, time);
    samples[2] = model->evaluate(cell_min.x, cell_max.y, cell_min.z, time);
    samples[3] = model->evaluate(cell_max.x, cell_max.y, cell_min.z, time);
    samples[4] = model->evaluate(cell_min.x, cell_min.y, cell_max.z, time);
    samples[5] = model->evaluate(cell_max.x, cell_min.y, cell_max.z, time);
    samples[6] = model->evaluate(cell_min.x, cell_max.y, cell_max.z, time);
    samples[7] = model->evaluate(cell_max.x, cell_max.y, cell_max.z, time);
    
    // Center point
    float3 center = cell_min + grid.cellSize * 0.5f;
    samples[8] = model->evaluate(center.x, center.y, center.z, time);
    
    // Compute min and max across all samples
    float min_val = samples[0];
    float max_val = samples[0];
    
#pragma unroll 8
    for (int i = 1; i < 9; ++i) {
        min_val = fminf(min_val, samples[i]);
        max_val = fmaxf(max_val, samples[i]);
    }
    
    // Store result
    int idx = grid.getIndex(cx, cy, cz);
    grid.d_minmax[idx] = make_float2(min_val, max_val);
}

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
__global__ void compute_macrocell_grid_shared_kernel(
    MacrocellGrid grid,
    INRModel* model,
    float time)
{
    // Block processes 4x4x4 macrocells
    constexpr int BLOCK_CELLS = 4;
    constexpr int BLOCK_VERTS = BLOCK_CELLS + 1;  // 5x5x5 vertices
    
    // Shared memory for vertex values
    __shared__ float vertex_values[BLOCK_VERTS][BLOCK_VERTS][BLOCK_VERTS];
    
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
