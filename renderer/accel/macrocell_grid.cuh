#pragma once

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "transferFunction.h"

// Forward declarations for neural model
namespace neural {
    struct FCNNModelDevice;
    struct FCNNModelDeviceBatched;
    struct SIRENModelDevice;
    struct SIRENModelDeviceBatched;
}

// Forward declare MacrocellGrid (definition follows)
struct MacrocellGrid;

// Forward declaration of kernel (defined in accel/macrocell_grid.cu)
template<typename INRModel>
__global__ void computeMacrocellGridKernel(float2* d_output, float* d_ev_output,
                                            uint3 dims, AABox<float3> bounds,
                                            float3 cellSize, INRModel* model, float time);

/**
 * @brief Unified macrocell grid structure for delta tracking with optional temporal support
 * 
 * Stores min/max extinction coefficients for each macrocell in a 3D grid,
 * as well as majorant values computed from the transfer function.
 * 
 * When numTemporalGrids > 1, the grid stores M pre-computed temporal slices
 * and maintains a current working grid that interpolates between them.
 * When numTemporalGrids <= 1, it operates as a simple single-timestep grid.
 */
struct MacrocellGrid {
    //=========================================================================
    // CORE GRID DATA (always used)
    //=========================================================================
    float2* d_minmax;                    // Current working grid [dims.x * dims.y * dims.z]
    float*  d_ev;                        // Per-cell expected value [dims.x * dims.y * dims.z], refined at runtime
    cudaTextureObject_t d_majorants_texture; // 3D texture for majorant lookups
    uint3 dims;                          // Spatial grid dimensions (X, Y, Z)
    AABox<float3> bounds;                // World-space bounding box
    float3 cellSize;                     // Size of each macrocell in world space

    //=========================================================================
    // RUNTIME CORRECTION TRACKING
    //=========================================================================
    unsigned int* d_correction_count;    // Atomic counter: # of d_minmax expansions since last reset

    //=========================================================================
    // TEMPORAL GRID DATA (only used when numTemporalGrids > 1)
    //=========================================================================
    float2* d_temporal_minmax;           // [numTemporalGrids][Z][Y][X] - all temporal grids
#ifdef HERMITE_TEMPORAL_INTERPOLATION
    float2* d_temporal_tangents;         // [numTemporalGrids][Z][Y][X] - Fritsch-Carlson tangents for min & max
#endif
    unsigned int numTemporalGrids;       // Number of temporal grids (1 = single grid, no temporal)
    float2 temporalRange;                // Time range [min, max] for temporal grids
    float currentTime;                   // Current time the working grid is set to
    
    MacrocellGrid()
        : d_minmax(nullptr),
          d_ev(nullptr),
          d_majorants_texture(0),
          dims({0, 0, 0}),
          bounds({make_float3(0,0,0), make_float3(0,0,0)}),
          cellSize(make_float3(0,0,0)),
          d_correction_count(nullptr),
          d_temporal_minmax(nullptr),
#ifdef HERMITE_TEMPORAL_INTERPOLATION
          d_temporal_tangents(nullptr),
#endif
          numTemporalGrids(1),
          temporalRange({0.0f, 1.0f}),
          currentTime(0.0f) {}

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
     * @brief Get min/max values for a macrocell (with bounds checking)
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
     * @brief Get expected value for a macrocell (precomputed, refined at runtime via EMA).
     *
     * Falls back to (min+max)/2 if d_ev is not available.
     */
    __device__ inline float getExpectedValue(int x, int y, int z) const {
        if (d_ev == nullptr) {
            float2 mm = getMinMax(x, y, z);
            return (mm.x + mm.y) * 0.5f;
        }
        if (x < 0 || x >= (int)dims.x ||
            y < 0 || y >= (int)dims.y ||
            z < 0 || z >= (int)dims.z) {
            return 0.0f;
        }
        return d_ev[getIndex(x, y, z)];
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
     */
    __device__ inline void updateIfBetter(int x, int y, int z, float newValue) {
        if (d_minmax == nullptr) return;
        if (x < 0 || x >= (int)dims.x || 
            y < 0 || y >= (int)dims.y || 
            z < 0 || z >= (int)dims.z) return;
        
        int idx = getIndex(x, y, z);
        float2* cell = &d_minmax[idx];
        
        // Atomic compare-and-swap for float min
        float old_min = cell->x;
        while (newValue < old_min) {
            float assumed = old_min;
            old_min = __int_as_float(atomicCAS((int*)&cell->x, 
                                                __float_as_int(assumed),
                                                __float_as_int(newValue)));
            if (old_min == assumed) break;
        }
        
        // Atomic compare-and-swap for float max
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
    // Host-side methods (defined in accel/macrocell_grid.cu)
    //=========================================================================
    
    /**
     * @brief Allocate grid resources
     * 
     * @param gridDims Spatial dimensions (X, Y, Z)
     * @param worldBounds World-space bounding box
     * @param numGrids Number of temporal grids (1 = single grid mode)
     * @param timeRange Temporal range [min, max] (only used if numGrids > 1)
     */
    __host__ void allocate(uint3 gridDims, const AABox<float3>& worldBounds,
                           unsigned int numGrids = 1, float2 timeRange = {0.0f, 1.0f});
    
    /**
     * @brief Compute a single grid slice at the specified time
     * 
     * @param output Device pointer to output buffer for this slice
     * @param model Device pointer to INR model (void* for type erasure, cast internally)
     * @param useBatchedModel True when model points to FCNNModelDeviceBatched
     * @param time Time value for model evaluation
     */
    __host__ void computeGridForTime(float2* output, float* evOutput, void* model,
                                      bool useBatchedModel, float time = 0.0f,
                                      bool isSirenModel = false,
                                      bool isCoordNetModel = false);

    /**
     * @brief Compute all grids based on configuration
     *
     * If numTemporalGrids > 1: computes M temporal grids across temporalRange
     * If numTemporalGrids <= 1: computes single grid at specified time
     *
     * @param model Device pointer to INR model (void* for type erasure, cast internally)
     * @param useBatchedModel True when model points to FCNNModelDeviceBatched
     * @param isSirenModel    True when model is a SIREN model (FCNN otherwise)
     */
    __host__ void computeGrids(void* model, bool useBatchedModel, bool isSirenModel = false,
                               bool isCoordNetModel = false);
    
    /**
     * @brief Reset current grid to interpolated state at given time
     * 
     * Only has effect when numTemporalGrids > 1. Prints debug info about
     * which timesteps contributed to the interpolation.
     * 
     * @param time Target time value
     */
    __host__ void resetToTime(float time);
    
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

// Host-side launch declarations are centralized in launch/macrocell_launch.h.
