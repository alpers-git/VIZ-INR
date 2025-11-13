#include <cuda_runtime.h>
#include <iostream>
#include "macrocellGrid.cuh"
#include "transferFunction.h"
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
// HOST-SIDE MACROCELL GRID FUNCTIONS
//=============================================================================

/**
 * @brief Allocate and initialize macrocell grid on device
 */
extern "C" void allocate_macrocellGrid(
    MacrocellGrid* h_grid,
    uint3 dims,
    AABox<float3> bounds) noexcept
{
    // Initialize host structure
    h_grid->dims = dims;
    h_grid->bounds = bounds;
    
    // Compute cell size
    float3 extent = bounds.max - bounds.min;
    h_grid->cellSize = make_float3(
        extent.x / dims.x,
        extent.y / dims.y,
        extent.z / dims.z
    );
    
    // Allocate device memory for min/max values
    size_t num_cells = static_cast<size_t>(dims.x) * dims.y * dims.z;
    size_t minmax_bytes = num_cells * sizeof(float2);
    
    printf("Allocating %.2f MB for macrocell min/max data...\n", minmax_bytes / 1024.0 / 1024.0);
    CUDA_CHECK(cudaMalloc(&h_grid->d_minmax, minmax_bytes));
    
    // Allocate device memory for majorant values and zero-initialize
    size_t majorant_bytes = num_cells * sizeof(float);
    // printf("Allocating %.2f MB for majorant data...\n", majorant_bytes / 1024.0 / 1024.0);
    CUDA_CHECK(cudaMalloc(&h_grid->d_majorants, majorant_bytes));
    CUDA_CHECK(cudaMemset(h_grid->d_majorants, 0, majorant_bytes));
    
    printf("Macrocell grid allocated: %d x %d x %d cells (%zu total)\n", 
           dims.x, dims.y, dims.z, num_cells);
}

/**
 * @brief Compute macrocell grid using shared-memory optimized kernel
 * 
 * Better for larger grids. Uses shared memory to cache vertex values.
 * Processes 4x4x4 cell blocks (64 cells per block).
 */
extern "C" void compute_macrocellGrid_optimized(
    MacrocellGrid* h_grid,
    neural::FCNNModelDevice* d_model,
    float time) noexcept
{
    printf("Computing macrocell grid (optimized shared-memory kernel)...\n");
    
    // Launch configuration: 4x4x4 thread block processes 4x4x4 macrocells
    dim3 block_size(4, 4, 4);
    dim3 grid_size(
        (h_grid->dims.x + 3) / 4,
        (h_grid->dims.y + 3) / 4,
        (h_grid->dims.z + 3) / 4
    );
    
    printf("  Grid: %d x %d x %d\n", grid_size.x, grid_size.y, grid_size.z);
    printf("  Block: %d x %d x %d\n", block_size.x, block_size.y, block_size.z);
    
    // Shared memory size: 5x5x5 floats = 125 * 4 bytes = 500 bytes (well within limit)
    size_t shared_mem_bytes = 5 * 5 * 5 * sizeof(float);
    
    // Launch kernel
    compute_macrocell_grid_shared_kernel<neural::FCNNModelDevice>
        <<<grid_size, block_size, shared_mem_bytes>>>(*h_grid, d_model, time);
    
    // Synchronize and check for errors
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel execution failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("Macrocell grid computed successfully!\n");
    }
}

/**
 * @brief Free macrocell grid device memory
 */
extern "C" void free_macrocellGrid(MacrocellGrid* h_grid) noexcept
{
    if (h_grid && h_grid->d_minmax) {
        CUDA_CHECK(cudaFree(h_grid->d_minmax));
        h_grid->d_minmax = nullptr;
    }
}

extern "C" void free_majorants(MacrocellGrid* h_grid) noexcept
{
    if (h_grid && h_grid->d_majorants) {
        CUDA_CHECK(cudaFree(h_grid->d_majorants));
        h_grid->d_majorants = nullptr;
    }
}

/**
 * @brief Download macrocell grid min/max values to host for inspection
 */
extern "C" void download_macrocellGrid(
    MacrocellGrid* h_grid,
    float2* h_minmax) noexcept
{
    size_t num_cells = static_cast<size_t>(h_grid->dims.x) * h_grid->dims.y * h_grid->dims.z;
    size_t bytes = num_cells * sizeof(float2);
    
    CUDA_CHECK(cudaMemcpy(h_minmax, h_grid->d_minmax, bytes, cudaMemcpyDeviceToHost));
}

/**
 * @brief Print statistics about computed macrocell grid
 */
extern "C" void print_macrocellGrid_stats(MacrocellGrid* h_grid) noexcept
{
    size_t num_cells = static_cast<size_t>(h_grid->dims.x) * h_grid->dims.y * h_grid->dims.z;
    float2* h_minmax = new float2[num_cells];
    
    download_macrocellGrid(h_grid, h_minmax);
    
    float global_min = h_minmax[0].x;
    float global_max = h_minmax[0].y;
    float avg_min = 0.0f, avg_max = 0.0f;
    
    for (size_t i = 0; i < num_cells; ++i) {
        global_min = fminf(global_min, h_minmax[i].x);
        global_max = fmaxf(global_max, h_minmax[i].y);
        avg_min += h_minmax[i].x;
        avg_max += h_minmax[i].y;
    }
    
    avg_min /= num_cells;
    avg_max /= num_cells;
    
    printf("\nMacrocell Grid Statistics:\n");
    printf("  Global min value: %f\n", global_min);
    printf("  Global max value: %f\n", global_max);
    printf("  Average min per cell: %f\n", avg_min);
    printf("  Average max per cell: %f\n", avg_max);
    
    delete[] h_minmax;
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
__global__ void update_majorants_kernel(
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

/**
 * @brief Host function to update majorant grid from macrocell min/max bounds
 * 
 * Launches the update kernel to compute majorant values. Device memory must be
 * pre-allocated via allocate_macrocellGrid().
 * The majorant value for each cell is the maximum opacity found in the transfer function
 * across the [min, max] range stored in that cell.
 */
extern "C" void update_macrocellGridMajorants(
    MacrocellGrid* h_grid,
    const TransferFunction& tf) noexcept
{
    printf("Updating majorant values from macrocell min/max bounds...\n");
    
    // Verify majorants are allocated
    if (h_grid->d_majorants == nullptr) {
        printf("ERROR: Majorant grid not allocated. Call allocate_macrocellGrid() first.\n");
        return;
    }
    
    // Launch configuration: one thread per macrocell
    dim3 block_size(8, 8, 2);  // 128 threads per block
    dim3 grid_size(
        (h_grid->dims.x + block_size.x - 1) / block_size.x,
        (h_grid->dims.y + block_size.y - 1) / block_size.y,
        (h_grid->dims.z + block_size.z - 1) / block_size.z
    );
    
    printf("  Grid: %d x %d x %d, Block: %d x %d x %d\n", 
           grid_size.x, grid_size.y, grid_size.z,
           block_size.x, block_size.y, block_size.z);
    
    // Launch the update kernel
    // Pass by value to allow proper kernel parameter marshalling
    update_majorants_kernel<<<grid_size, block_size>>>(*h_grid, tf);
    
    // Synchronize and check for errors
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("ERROR: Majorant update kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("  Majorant update complete!\n");
    }
}