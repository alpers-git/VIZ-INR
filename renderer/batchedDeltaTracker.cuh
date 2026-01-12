#ifndef BATCHED_DELTA_TRACKER_CUH
#define BATCHED_DELTA_TRACKER_CUH

#include <cuda_runtime.h>
#include "mathHelpers.h"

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

// Ray status enum
enum class RayStatus : unsigned int {
    ACTIVE = 0,        // Ray is actively traversing
    NEEDS_SAMPLE = 1,  // Ray needs INR sample
    HIT = 2,           // Ray hit (collision accepted)
    TERMINATED = 3     // Ray exited volume (miss)
};

//=============================================================================
// RAY STATE STRUCTURE
//=============================================================================

/**
 * @brief Per-ray persistent state for batched delta tracking
 * 
 * Stores all information needed to pause and resume delta tracking.
 * This struct is stored per-pixel and persists across kernel launches.
 */
struct RayState {
    // Ray geometry (constant during traversal)
    float3 ray_origin;
    float3 ray_direction;
    
    // Volume intersection range
    float range_min;
    float range_max;
    
    // Current traversal state
    float t_grid;           // Current position in grid space
    float cell_t0_grid;     // Current cell start in grid space
    float cell_t1_grid;     // Current cell end in grid space
    
    // Current macrocell
    int3 cell_idx;
    int cell_linear_idx;
    float majorant;
    float inv_majorant;
    
    // Precomputed coordinate conversion factors
    float3 world_to_grid_scale;
    float3 grid_direction;
    float grid_dir_length;
    float world_per_grid;
    float3 bounds_min;
    float3 bounds_max;
    
    // DDA state for macrocell traversal
    float3 t_next;          // Distance to next cell boundary in each dimension
    float3 t_step;          // Step size in each dimension
    int3 cell_delta;        // Direction of traversal (+1 or -1)
    int3 stop;              // Stopping cell index
    float next_cell_begin;  // Start of next cell in grid space
    float ray_t0;           // Ray entry point in grid space
    float ray_t1;           // Ray exit point in grid space
    
    // RNG state
    unsigned int seed;
    
    // Status flags
    RayStatus status;       // Current ray status
    
    // Result color (for hits)
    float4 result_color;
    
    // Pending sample info (when status == NEEDS_SAMPLE)
    float3 sample_world_pos;
    float collision_test;   // Random value for collision test (generated before sample)
};

#endif // BATCHED_DELTA_TRACKER_CUH
