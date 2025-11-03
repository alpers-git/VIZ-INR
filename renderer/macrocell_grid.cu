#include <cuda_runtime.h>
#include <iostream>
#include "macrocell_grid.cuh"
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
extern "C" void allocate_macrocell_grid(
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
    
    printf("Macrocell grid allocated: %d x %d x %d cells (%zu total)\n", 
           dims.x, dims.y, dims.z, num_cells);
}

/**
 * @brief Compute macrocell grid using shared-memory optimized kernel
 * 
 * Better for larger grids. Uses shared memory to cache vertex values.
 * Processes 4x4x4 cell blocks (64 cells per block).
 */
extern "C" void compute_macrocell_grid_optimized(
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
extern "C" void free_macrocell_grid(MacrocellGrid* h_grid) noexcept
{
    if (h_grid && h_grid->d_minmax) {
        CUDA_CHECK(cudaFree(h_grid->d_minmax));
        h_grid->d_minmax = nullptr;
    }
}

/**
 * @brief Download macrocell grid min/max values to host for inspection
 */
extern "C" void download_macrocell_grid(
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
extern "C" void print_macrocell_grid_stats(MacrocellGrid* h_grid) noexcept
{
    size_t num_cells = static_cast<size_t>(h_grid->dims.x) * h_grid->dims.y * h_grid->dims.z;
    float2* h_minmax = new float2[num_cells];
    
    download_macrocell_grid(h_grid, h_minmax);
    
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
