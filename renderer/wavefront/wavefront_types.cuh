#ifndef WAVEFRONT_TRACKER_CUH
#define WAVEFRONT_TRACKER_CUH

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "ray.cuh"
#include "dda.h"

// Forward declaration
struct MacrocellGrid;

/**
 * @file wavefront_types.cuh
 * @brief CUDA-specific definitions for wavefront tracking
 *
 * This header provides:
 * - TraversalState: lean per-ray state for both modes (core + wavefront + shadow fields)
 * - MultiWaveExtras: additional per-ray accumulators for multi-wavefront mode only,
 *   stored in a separate GPU buffer (d_mw_extras) so wavefront rays pay no cost.
 * - Maximum iteration constant
 */

//=============================================================================
// CONSTANTS
//=============================================================================

// Maximum iterations per frame to prevent infinite loops
constexpr int WAVEFRONT_MAX_ITERATIONS = 512;

// Maximum number of look-ahead waves for multi-wavefront tracking
constexpr int MAX_WAVES = 32;

//=============================================================================
// LEAN TRAVERSAL STATE (both modes)
//=============================================================================

/**
 * @brief Per-ray persistent state shared by wavefront and multi-wavefront tracking.
 *
 * Contains only fields used by ALL code paths:
 *   - Core traversal: ray, t_grid, dda, seed, active, light_hit, budget_skipped
 *   - Single-sample wavefront: sample, collision_threshold, sample_majorant
 *     (these are also reset/reused by shadow rays in multi-wave mode)
 *   - Shadow phase: had_primary_hit, primary_color, primary_hitT
 *
 * Multi-wavefront accumulator fields live in MultiWaveExtras (separate buffer).
 */
struct TraversalState {
    // Ray geometry and intersection range
    Ray ray;

    // Current t position within cell (grid-space units, relative to volume entry)
    float t_grid;

    // DDA state for macrocell traversal
    dda::DDAState dda;

    // RNG state
    unsigned int seed;

    // Status flag: true = traversing, false = finished (hit or miss)
    bool active;

    // Single-sample wavefront fields (also reused by shadow rays in multi-wave mode)
    float sample;                // Sampled scalar (NaN = no pending sample)
    float collision_threshold;   // Pre-generated random for collision test
    float sample_majorant;       // Majorant used for the pending sample

    // Shadow phase - written by shadow_init, read by shadow_finalize (both modes)
    bool had_primary_hit;
    float4 primary_color;
    float primary_hitT;

    // Light marker support (for compositing light behind volume)
    bool light_hit;

    // Ray budgeting support (skip unchanged pixels across frames)
    bool budget_skipped;

    // Center-weight for EV update (trilinear falloff: 1 at cell center, 0 at edges)
    float sample_center_weight;

    // Default constructor
    __device__ __host__ TraversalState() :
        ray(),
        t_grid(0.0f),
        dda(),
        seed(0),
        active(false),
        sample(nanf("")),
        collision_threshold(0.0f),
        sample_majorant(0.0f),
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false),
        sample_center_weight(0.0f) {}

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
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false),
        sample_center_weight(0.0f) {}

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
        had_primary_hit(false),
        primary_color(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
        primary_hitT(0.0f),
        light_hit(false),
        budget_skipped(false),
        sample_center_weight(0.0f) {}
};

//=============================================================================
// MULTI-WAVE EXTRAS (multi-wavefront mode only, separate buffer)
//=============================================================================

/**
 * @brief Additional per-ray accumulators for multi-wavefront tracking.
 *
 * Stored in a separate GPU buffer (d_mw_extras in WavefrontBuffers), indexed
 * identically to TraversalState (ray_idx = y * width + x).
 *
 * Persistent across iterations (never reset mid-ray):
 *   accumulated_tau, resolved_tau, mis_weight_sum, mis_weighted_color
 *
 * Per-iteration bookkeeping (reset via reset() at start of each traverse):
 *   num_pending_samples, best_hit_t, best_hit_value
 */
struct MultiWaveExtras {
    int   num_pending_samples;   // Samples awaiting INR evaluation this iteration
    float best_hit_t;            // Closest collision t (fallback when MIS degenerates)
    float best_hit_value;        // Scalar at closest collision

    float accumulated_tau;       // -- = -------(s)ds along ray (persists across iterations)
    float resolved_tau;          // Max -- fully resolved; clamps MIS weights (persists)

    float mis_weight_sum;        // -- w_i for normalization (persists)
    float3 mis_weighted_color;   // -- w_i * c_i in RGB space (persists)

    __device__ __host__ MultiWaveExtras() :
        num_pending_samples(0),
        best_hit_t(1e20f),
        best_hit_value(nanf("")),
        accumulated_tau(0.0f),
        resolved_tau(0.0f),
        mis_weight_sum(0.0f),
        mis_weighted_color(make_float3(0.0f, 0.0f, 0.0f)) {}

    // Reset per-iteration bookkeeping. Persistent accumulators are intentionally kept.
    // Note: best_hit_t and best_hit_value persist - they track the closest hit
    // across ALL iterations for shadow ray construction.
    __device__ __host__ void reset() {
        num_pending_samples = 0;
    }
};

#endif // WAVEFRONT_TRACKER_CUH
