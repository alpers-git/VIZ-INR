#ifndef BATCHED_DELTA_TRACKER_CUH
#define BATCHED_DELTA_TRACKER_CUH

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "ray.cuh"
#include "dda.h"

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
    
    // Current t position within cell (in grid-space units, relative to volume entry)
    float t_grid;
    
    // DDA state for macrocell traversal (cell, t_next, cell bounds, etc.)
    dda::DDAState dda;
    
    // RNG state
    unsigned int seed;
    
    // Status flag
    bool active;         // true = traversing, false = finished (hit or miss)
    
    // Sampled scalar (NaN = no pending sample or miss, valid = pending sample or hit)
    float sample;
    float collision_threshold;   // Random value for collision test
};

#endif // BATCHED_DELTA_TRACKER_CUH
