 #ifndef WAVEFRONT_TRACKER_CUH
 #define WAVEFRONT_TRACKER_CUH

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "ray.cuh"
#include "dda.h"

// Forward declaration
struct MacrocellGrid;

/**
 * @file wavefrontTracker.cuh
 * @brief CUDA-specific definitions for wavefront tracking
 * 
 * This header provides:
 * - TraversalState struct for per-ray persistent state (unified for both modes)
 * - Ray status constants
 * - Maximum iteration constant
 * 
 * The WavefrontBuffers struct is defined in wavefrontTracker.h
 */

//=============================================================================
// CONSTANTS
//=============================================================================

// Maximum iterations per frame to prevent infinite loops
constexpr int WAVEFRONT_MAX_ITERATIONS = 256;

// Maximum number of look-ahead waves for multi-wavefront tracking
constexpr int MAX_WAVES = 32;

//=============================================================================
// UNIFIED TRAVERSAL STATE
//=============================================================================

/**
 * @brief Unified per-ray persistent state for wavefront and multi-wavefront tracking
 * 
 * This struct is designed to work for both single-sample wavefront tracking
 * and multi-wave look-ahead tracking. The additional fields for multi-wave
 * mode have minimal memory overhead.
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
    
    // Single-sample mode fields (wavefront tracker)
    float sample;                // Sampled scalar (NaN = no pending sample)
    float collision_threshold;   // Random value for collision test
    float sample_majorant;       // Majorant used for the pending sample
    
    // Multi-wave mode fields (multi-wavefront tracker)
    int num_pending_samples;     // Number of samples awaiting evaluation
    float best_hit_t;            // Best hit distance (smallest t_world with collision)
    float best_hit_value;        // Scalar value at best hit
    float best_hit_weight;       // MIS weight for the best hit
    
    // Accumulated optical depth tracking for MIS
    float accumulated_tau;       // τ = ∫σ̂(s)ds accumulated along ray
    float resolved_tau;          // Maximum τ that has been fully resolved (for front clamping)
    
    // MIS accumulator for weighted color contribution (in RGB space, not scalar space)
    float mis_weight_sum;        // Σ w_i for normalization
    float3 mis_weighted_color;   // Σ w_i * c_i (weighted RGB colors after transfer function)
    
    // Shadow ray support - preserved across primary→shadow phase transition
    bool had_primary_hit;        // Whether primary ray found a hit
    float4 primary_color;        // Color from primary ray (before shadow)
    float primary_hitT;          // Hit distance from primary ray (shadow ray origin)

    // Light marker support (for compositing light behind volume)
    bool light_hit;              // Whether the ray hit the light marker sphere

    // Ray budgeting support (skip unchanged pixels across frames)
    bool budget_skipped;         // true = pixel was budget-skipped, reuse cached color
    
    // Default constructor - inactive state
    __device__ __host__ TraversalState() :
        ray(),
        t_grid(0.0f),
        dda(),
        seed(0),
        active(false),
        sample(nanf("")),
        collision_threshold(0.0f),
        sample_majorant(0.0f),
        num_pending_samples(0),
        best_hit_t(1e20f),
        best_hit_value(nanf("")),
        best_hit_weight(0.0f),
        accumulated_tau(0.0f),
        resolved_tau(0.0f),
        mis_weight_sum(0.0f),
        mis_weighted_color(make_float3(0.0f, 0.0f, 0.0f)),
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false) {}

    // Constructor for inactive ray (miss or invalid)
    __device__ __host__ TraversalState(const Ray& r, unsigned int s) :
        ray(r),
        t_grid(0.0f),
        dda(),
        seed(s),
        active(false),
        sample(nanf("")),
        collision_threshold(0.0f),
        sample_majorant(0.0f),
        num_pending_samples(0),
        best_hit_t(1e20f),
        best_hit_value(nanf("")),
        best_hit_weight(0.0f),
        accumulated_tau(0.0f),
        resolved_tau(0.0f),
        mis_weight_sum(0.0f),
        mis_weighted_color(make_float3(0.0f, 0.0f, 0.0f)),
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false) {}

    // Constructor for active ray with initialized DDA
    __device__ __host__ TraversalState(const Ray& r, unsigned int s, const dda::DDAState& d) :
        ray(r),
        t_grid(0.0f),
        dda(d),
        seed(s),
        active(true),
        sample(nanf("")),
        collision_threshold(0.0f),
        sample_majorant(0.0f),
        num_pending_samples(0),
        best_hit_t(1e20f),
        best_hit_value(nanf("")),
        best_hit_weight(0.0f),
        accumulated_tau(0.0f),
        resolved_tau(0.0f),
        mis_weight_sum(0.0f),
        mis_weighted_color(make_float3(0.0f, 0.0f, 0.0f)),
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false) {}

    // Reset multi-wave fields for new iteration
    __device__ __host__ void resetMultiWave() {
        num_pending_samples = 0;
        best_hit_t = 1e20f;
        best_hit_value = nanf("");
        best_hit_weight = 0.0f;
        // Note: accumulated_tau is NOT reset - it persists across iterations
        // MIS accumulators are also NOT reset - they accumulate across iterations
    }
};

// Alias for backward compatibility (MultiWaveTraversalState is now just TraversalState)
using MultiWaveTraversalState = TraversalState;

#endif // WAVEFRONT_TRACKER_CUH
