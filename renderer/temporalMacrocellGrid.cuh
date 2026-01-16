#pragma once

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "transferFunction.h"
#include "macrocellGrid.cuh"

// Forward declarations for neural model
namespace neural {
    struct FCNNModelDevice;
}

/**
 * @brief Temporal macrocell grid structure for time-varying delta tracking
 * 
 * Manages M pre-computed macrocell grids distributed across a temporal range,
 * plus a "current" working grid used during rendering. The current grid is
 * initialized via linear interpolation from the two closest temporal grids
 * and can be refined during rendering when better min/max values are found.
 * 
 * Memory Layout (optimized for temporal interpolation):
 * - d_temporal_minmax: 4D array [T][Z][Y][X] where T is the temporal dimension
 *   Stored as contiguous 3D grids for efficient interpolation between timesteps
 * - d_current_minmax: Working 3D grid [Z][Y][X] used during rendering
 * - d_majorants_texture: 3D texture for fast majorant lookups (current grid only)
 */
struct TemporalMacrocellGrid {
    //=========================================================================
    // BINARY COMPATIBLE SECTION WITH MacrocellGrid
    // These fields MUST match MacrocellGrid layout exactly so the renderer
    // kernels can cast TemporalMacrocellGrid* to MacrocellGrid*
    //=========================================================================
    float2* d_minmax;                    // Current working grid (alias: d_current_minmax)
    cudaTextureObject_t d_majorants_texture; // 3D texture for majorant lookups
    uint3 dims;                          // Spatial grid dimensions (X, Y, Z)
    AABox<float3> bounds;                // World-space bounding box
    float3 cellSize;                     // Size of each macrocell in world space
    //=========================================================================
    // END BINARY COMPATIBLE SECTION
    //=========================================================================
    
    // Pre-computed temporal grids (M timesteps)
    float2* d_temporal_minmax;           // [numTemporalGrids][dims.z][dims.y][dims.x] - all temporal grids
    float* d_temporal_timestamps;        // [numTemporalGrids] - timestamp for each grid
    unsigned int numTemporalGrids;       // Number of pre-computed temporal grids (M)
    float2 temporalRange;                // Time range [min, max] for temporal grids
    
    // State tracking
    float currentTime;                   // Current time the working grid is set to
    bool majorantsNeedUpdate;            // Flag indicating majorants need recomputation
    
    TemporalMacrocellGrid()
        : d_minmax(nullptr),
          d_majorants_texture(0),
          dims({0, 0, 0}),
          bounds({make_float3(0,0,0), make_float3(0,0,0)}),
          cellSize(make_float3(0,0,0)),
          d_temporal_minmax(nullptr),
          d_temporal_timestamps(nullptr),
          numTemporalGrids(0),
          temporalRange({0.0f, 1.0f}),
          currentTime(0.0f),
          majorantsNeedUpdate(false) {}
    
    //=========================================================================
    // Device-side accessor methods (for use in kernels)
    //=========================================================================
    
    /**
     * @brief Get majorant value from 3D texture for a grid cell
     */
    __device__ inline float getMajorant(int x, int y, int z) const {
        float nx = (x + 0.5f) / dims.x;
        float ny = (y + 0.5f) / dims.y;
        float nz = (z + 0.5f) / dims.z;
        return tex3D<float>(d_majorants_texture, nx, ny, nz);
    }
    
    /**
     * @brief Get linear index for a 3D grid cell
     */
    __device__ inline int getIndex(int x, int y, int z) const {
        return z * dims.x * dims.y + y * dims.x + x;
    }
    
    /**
     * @brief Get linear index for a 4D cell (temporal + spatial)
     */
    __device__ inline size_t getTemporalIndex(int t, int x, int y, int z) const {
        size_t spatialSize = (size_t)dims.x * dims.y * dims.z;
        return (size_t)t * spatialSize + getIndex(x, y, z);
    }
    
    /**
     * @brief Get current min/max values for a macrocell (with bounds checking)
     */
    __device__ inline float2 getMinMax(int x, int y, int z) const {
        if (d_minmax == nullptr) return make_float2(0.0f, 0.0f);
        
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
        float3 extent = bounds.max - bounds.min;
        float3 normalized = make_float3(
            (pos.x - bounds.min.x) / extent.x,
            (pos.y - bounds.min.y) / extent.y,
            (pos.z - bounds.min.z) / extent.z
        );
        
        return make_int3(
            fminf(fmaxf(normalized.x * dims.x, 0.0f), (float)dims.x - 1.0f),
            fminf(fmaxf(normalized.y * dims.y, 0.0f), (float)dims.y - 1.0f),
            fminf(fmaxf(normalized.z * dims.z, 0.0f), (float)dims.z - 1.0f)
        );
    }
    
    /**
     * @brief Atomically update current grid cell if new value expands the range
     * 
     * This is called during rendering when we sample a value that falls outside
     * the current min/max bounds. Uses atomic operations for thread safety.
     * 
     * @param x, y, z Cell indices
     * @param newValue The newly sampled value to potentially include
     */
    __device__ inline void updateIfBetter(int x, int y, int z, float newValue) {
        if (d_minmax == nullptr) return;
        if (x < 0 || x >= (int)dims.x || 
            y < 0 || y >= (int)dims.y || 
            z < 0 || z >= (int)dims.z) return;
        
        int idx = getIndex(x, y, z);
        float2* cell = &d_minmax[idx];
        
        // Atomically update min (atomicMin for floats via int casting)
        // Use atomic compare-and-swap pattern for float min/max
        float old_min = cell->x;
        while (newValue < old_min) {
            float assumed = old_min;
            old_min = __int_as_float(atomicCAS((int*)&cell->x, 
                                                __float_as_int(assumed),
                                                __float_as_int(newValue)));
            if (old_min == assumed) break;
        }
        
        float old_max = cell->y;
        while (newValue > old_max) {
            float assumed = old_max;
            old_max = __int_as_float(atomicCAS((int*)&cell->y,
                                                __float_as_int(assumed),
                                                __float_as_int(newValue)));
            if (old_max == assumed) break;
        }
    }
    
    //=========================================================================
    // Host-side methods (defined in temporalMacrocellGrid.cu)
    //=========================================================================
    
    /**
     * @brief Allocate all grid resources
     * 
     * @param gridDims Spatial dimensions (X, Y, Z)
     * @param worldBounds World-space bounding box
     * @param numGrids Number of temporal grids (M)
     * @param timeRange Temporal range [min, max]
     */
    __host__ void allocate(uint3 gridDims, const AABox<float3>& worldBounds,
                           unsigned int numGrids, float2 timeRange);
    
    /**
     * @brief Compute all temporal grids by evaluating the INR at each timestep
     * 
     * @param model Device pointer to INR model
     */
    __host__ void computeAllTemporalGrids(neural::FCNNModelDevice* model);
    
    /**
     * @brief Reset current grid to interpolated state at given time
     * 
     * Linearly interpolates between the two closest temporal grids.
     * Should be called when the time slider changes.
     * 
     * @param time Target time value
     */
    __host__ void resetCurrentToTime(float time);
    
    /**
     * @brief Update majorant values from current grid using transfer function
     * 
     * @param tf Transfer function to use for majorant computation
     */
    __host__ void updateMajorants(const TransferFunction& tf);
    
    /**
     * @brief Clean up all GPU resources
     */
    __host__ void cleanup();
};

//=============================================================================
// C WRAPPER FUNCTION DECLARATIONS
//=============================================================================

extern "C" {
    /**
     * @brief Allocate a temporal macrocell grid on device
     */
    TemporalMacrocellGrid* allocate_temporal_macrocell_grid(
        uint3 gridDims, float3 boundsMin, float3 boundsMax,
        unsigned int numGrids, float2 timeRange);
    
    /**
     * @brief Compute all temporal grids
     */
    void launch_compute_temporal_grids(TemporalMacrocellGrid* d_grid, void* d_model);
    
    /**
     * @brief Reset current grid to interpolated state
     */
    void launch_reset_current_to_time(TemporalMacrocellGrid* d_grid, float time);
    
    /**
     * @brief Update majorants for current grid
     */
    void launch_update_temporal_majorants(TemporalMacrocellGrid* d_grid, TransferFunction* h_tf);
    
    /**
     * @brief Clean up temporal macrocell grid
     */
    void cleanup_temporal_macrocell_grid(TemporalMacrocellGrid* d_grid);
}

