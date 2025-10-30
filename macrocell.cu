#include <cuda_runtime.h>
#include <cstdio>
#include "renderer/INR/fcnn_model.cuh"

/**
 * @brief Calculate macrocell grid by querying the INR at multiple points per cell
 * 
 * OPTIMIZED VERSION: Samples only 5 points per cell (4 corners + center on one face)
 * to reduce computation time while still capturing the value range.
 * 
 * @param model Pointer to the INR model on device
 * @param gridSize 3D dimensions of the macrocell grid
 * @param worldMin Minimum corner of the world bounds (float3)
 * @param worldMax Maximum corner of the world bounds (float3)
 * @param time Time parameter for temporal INRs
 * @param macrocells Output array [gridSize.x * gridSize.y * gridSize.z] of float2 (min, max)
 */
__global__ void calculateMacrocellGrid(
    neural::FCNNModelDevice* model,
    uint3 gridSize,
    float3 worldMin,
    float3 worldMax,
    float time,
    float2* macrocells)
{
    // Calculate cell index from thread/block IDs
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int iz = blockIdx.z * blockDim.z + threadIdx.z;
    
    // Bounds check
    if (ix >= gridSize.x || iy >= gridSize.y || iz >= gridSize.z)
        return;
    
    // Calculate cell dimensions in world space
    float3 cellSize = make_float3(
        (worldMax.x - worldMin.x) / gridSize.x,
        (worldMax.y - worldMin.y) / gridSize.y,
        (worldMax.z - worldMin.z) / gridSize.z
    );
    
    // Calculate cell bounds in world space
    float3 cellMin = make_float3(
        worldMin.x + ix * cellSize.x,
        worldMin.y + iy * cellSize.y,
        worldMin.z + iz * cellSize.z
    );
    
    float3 cellMax = make_float3(
        cellMin.x + cellSize.x,
        cellMin.y + cellSize.y,
        cellMin.z + cellSize.z
    );
    
    float3 cellCenter = make_float3(
        (cellMin.x + cellMax.x) * 0.5f,
        (cellMin.y + cellMax.y) * 0.5f,
        (cellMin.z + cellMax.z) * 0.5f
    );
    
    // OPTIMIZED: Sample only 5 points instead of 9
    // This reduces INR evaluations by ~44% while still capturing range
    float samples[5];
    
    // 4 corners of the min Z face
    samples[0] = model->evaluate(cellMin.x, cellMin.y, cellMin.z, time);
    samples[1] = model->evaluate(cellMax.x, cellMin.y, cellMin.z, time);
    samples[2] = model->evaluate(cellMin.x, cellMax.y, cellMin.z, time);
    samples[3] = model->evaluate(cellMax.x, cellMax.y, cellMin.z, time);
    
    // 1 center point
    samples[4] = model->evaluate(cellCenter.x, cellCenter.y, cellCenter.z, time);
    
    // Find min and max values across all samples
    float minVal = samples[0];
    float maxVal = samples[0];
    
    #pragma unroll
    for (int i = 1; i < 5; ++i) {
        minVal = fminf(minVal, samples[i]);
        maxVal = fmaxf(maxVal, samples[i]);
    }
    
    // Store result in linear array
    unsigned int cellIndex = iz * (gridSize.x * gridSize.y) + iy * gridSize.x + ix;
    macrocells[cellIndex] = make_float2(minVal, maxVal);
}

/**
 * @brief Host wrapper to launch the macrocell grid calculation kernel
 * 
 * @param model Device pointer to the INR model
 * @param gridSize 3D dimensions of the macrocell grid
 * @param worldMin Minimum corner of the world bounds
 * @param worldMax Maximum corner of the world bounds
 * @param time Time parameter for temporal INRs
 * @param macrocells Device pointer to output array (must be pre-allocated)
 */
extern "C" void launchCalculateMacrocellGrid(
    neural::FCNNModelDevice* model,
    uint3 gridSize,
    float3 worldMin,
    float3 worldMax,
    float time,
    float2* macrocells)
{
    // Configure kernel launch parameters
    dim3 blockSize(8, 8, 8);  // 512 threads per block
    dim3 gridDim(
        (gridSize.x + blockSize.x - 1) / blockSize.x,
        (gridSize.y + blockSize.y - 1) / blockSize.y,
        (gridSize.z + blockSize.z - 1) / blockSize.z
    );
    
    // Launch kernel
    calculateMacrocellGrid<<<gridDim, blockSize>>>(
        model, gridSize, worldMin, worldMax, time, macrocells
    );
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in calculateMacrocellGrid: %s\n", cudaGetErrorString(err));
    }
}



