#pragma once

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "transferFunction.h"

// Forward declarations for neural model
namespace neural {
    struct FCNNModelDevice;
}

// Forward declare MacrocellGrid (definition follows)
struct MacrocellGrid;

// Forward declaration of kernel (defined in macrocellGrid.cu)
template<typename INRModel>
__global__ void computeMacrocellGrid(MacrocellGrid grid, INRModel* model, float time);

/**
 * @brief Macrocell grid structure for delta tracking
 * 
 * Stores min/max extinction coefficients for each macrocell in a 3D grid,
 * as well as majorant values computed from the transfer function.
 * This enables fast bounds checking during volume rendering.
 */
struct MacrocellGrid {
    float2* d_minmax;      // Device pointer to min/max values [gridSize.x * gridSize.y * gridSize.z]
    float* d_majorants_temp;  // Temporary buffer for majorant computation (linear array)
    cudaArray* d_majorants_array;  // CUDA array for 3D texture majorant values
    cudaTextureObject_t d_majorants_texture;  // 3D texture object for majorant lookups
    uint3 dims;            // Grid dimensions (number of macrocells in each direction)
    AABox<float3> bounds;  // World-space bounding box
    float3 cellSize;       // Size of each macrocell in world space
    
    MacrocellGrid() 
        : d_minmax(nullptr), 
          d_majorants_temp(nullptr),
          d_majorants_array(nullptr),
          d_majorants_texture(0),
          dims({0, 0, 0}), 
          bounds({make_float3(0,0,0), make_float3(0,0,0)}),
          cellSize(make_float3(0,0,0)) {}

    /**
     * @brief Get majorant value from 3D texture for a grid cell
     * 
     * DEVICE ONLY - Accesses the majorant texture at the given grid indices.
     * The texture uses normalized coordinates with texel centers at integer offsets.
     * Only callable from GPU kernels.
     */
    __device__ inline float getMajorant(int x, int y, int z) const {
        // Normalize grid indices to texture coordinates [0, 1)
        // Adding 0.5 to sample from texel center
        float nx = (x + 0.5f) / dims.x;
        float ny = (y + 0.5f) / dims.y;
        float nz = (z + 0.5f) / dims.z;
        // tex3D is a built-in CUDA texture function only available in device code
        return tex3D<float>(d_majorants_texture, nx, ny, nz);
    }

    __host__ void allocate(uint3 gridDims, const AABox<float3>& worldBounds) {
        dims = gridDims;
        bounds = worldBounds;
        
        // Compute cell size
        float3 extent = bounds.size();
        cellSize = make_float3(
            extent.x / dims.x,
            extent.y / dims.y,
            extent.z / dims.z
        );
        
        // Allocate device memory for min/max
        size_t numCells = dims.x * dims.y * dims.z;
        cudaMalloc(&d_minmax, numCells * sizeof(float2));
        
        // Allocate temporary linear buffer for majorant computation
        cudaMalloc(&d_majorants_temp, numCells * sizeof(float));
        
        // Allocate 3D CUDA array for majorant texture
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(&d_majorants_array, &channelDesc, 
                         make_cudaExtent(dims.x, dims.y, dims.z), 0);
        
        // Create texture object for the array
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_majorants_array;
        
        cudaTextureDesc texDesc;
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.filterMode = cudaFilterModePoint;
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeClamp;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 1;  // Use normalized coordinates [0, 1)
        
        cudaCreateTextureObject(&d_majorants_texture, &resDesc, &texDesc, nullptr);
    }
    
    /**
     * @brief Get linear index for a 3D grid cell
     */
    __device__ 
    inline int getIndex(int x, int y, int z) const {
        return z * dims.x * dims.y + y * dims.x + x;
    }
    
    /**
     * @brief Get min/max values for a macrocell (with bounds checking)
     */
    __device__ 
    inline float2 getMinMax(int x, int y, int z) const {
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
    __device__ 
    inline int3 worldToCell(float3 pos) const {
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
    
    /**
     * @brief Host-side function to compute macrocell min/max bounds
     * 
     * Launches the computeMacrocellGrid kernel with shared memory optimization.
     * Each block processes 4x4x4 macrocells using a 5x5x5 vertex grid cached in shared memory.
     * 
     * @param model Device pointer to INR model
     * @param time Time coordinate for model evaluation
     */
    __host__ void launchComputeMacrocells(neural::FCNNModelDevice* model, float time);
    
    /**
     * @brief Host-side function to clean up majorant texture and array
     * 
     * Must be called before destroying the MacrocellGrid to properly free GPU resources.
     */
    __host__ void cleanupMajorants();
    
    /**
     * @brief Host-side function to clean up all grid resources
     */
    __host__ void cleanup();
    
    /**
     * @brief Host-side function to update majorant values
     * 
     * Launches the UpdateMajorants kernel to compute majorant opacity values from min/max bounds.
     * 
     * @param tf Transfer function to use for majorant computation
     */
    __host__ void launchUpdateMajorants(const TransferFunction& tf);


    
    
};
