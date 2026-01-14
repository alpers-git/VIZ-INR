#ifndef BATCHED_DELTA_TRACKER_CUH
#define BATCHED_DELTA_TRACKER_CUH

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "ray.cuh"

// Forward declaration
struct MacrocellGrid;

/**
 * @file batchedDeltaTracker.cuh
 * @brief CUDA-specific definitions for batched delta tracking
 * 
 * This header provides:
 * - RayState struct for per-ray persistent state
 * - Ray status constants
 * - Maximum iteration constant
 * 
 * The BatchBuffers struct is defined in batchedDeltaTracker.h
 */

//=============================================================================
// CONSTANTS
//=============================================================================

// Maximum iterations per frame to prevent infinite loops
constexpr int BATCHED_MAX_ITERATIONS = 256;

//=============================================================================
// TRAVERSAL STATE
//=============================================================================

/**
 * @brief Per-ray persistent state for batched delta tracking
 * 
 * Stores all information needed to pause and resume delta tracking.
 * This struct is stored per-pixel and persists across kernel launches.
 */
struct TraversalState {
    // Ray geometry and intersection range
    Ray ray;
    
    // Current traversal state
    float t_grid;           // Current position in grid space
    float cell_t0_grid;     // Current cell start in grid space
    float cell_t1_grid;     // Current cell end in grid space
    
    
    // Precomputed coordinate conversion factors
    float3 world_to_grid_scale;
    float3 grid_direction;
    float grid_dir_length;
    
    // DDA state for macrocell traversal
    int3 cell_idx;          // Current cell indices
    float3 t_next;          // Distance to next cell boundary in each dimension
    float3 t_step;          // Step size in each dimension
    int3 cell_delta;        // Direction of traversal (+1 or -1)
    float next_cell_begin;  // Start of next cell in grid space
    float ray_t0;           // Ray entry point in grid space
    float ray_t1;           // Ray exit point in grid space
    
    // RNG state
    unsigned int seed;
    
    // Status flag
    bool active;         // true = traversing, false = finished (hit or miss)
    
    // Sample/hit scalar (NaN = no pending sample or miss, valid = pending sample or hit)
    float sample;
    float collision_threshold;   // Random value for collision test
};

#endif // BATCHED_DELTA_TRACKER_CUH
