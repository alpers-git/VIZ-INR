#ifndef WAVEFRONT_TRACKER_CUH
#define WAVEFRONT_TRACKER_CUH

#include <cstdint>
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
 *   - Core traversal: ray, t_grid, dda, seed, flags
 *   - Single-sample wavefront: sample, collision_product
 *     (these are also reset/reused by shadow rays in multi-wave mode)
 *
 * Multi-wavefront accumulator fields live in MultiWaveExtras (separate buffer).
 *
 * Optimizations applied:
 *   - collision_threshold * sample_majorant merged into collision_product
 *     (test becomes collision_product < TF_alpha, eliminates 1/majorant division)
 *   - 4 bools packed into uint8_t flags (saves ~12 bytes padding)
 *   - sample_center_weight removed, recomputed on demand from ray + dda.cell
 *   - primary_color/primary_hitT removed; reprojection moved to shadow_init,
 *     primary scalar stashed in ray.t during shadow phase
 */
struct TraversalState {
    // Flag bits for packed boolean state
    static constexpr uint8_t FLAG_ACTIVE          = 0x01;
    static constexpr uint8_t FLAG_HAD_PRIMARY_HIT = 0x02;
    static constexpr uint8_t FLAG_LIGHT_HIT       = 0x04;
    static constexpr uint8_t FLAG_BUDGET_SKIPPED  = 0x08;

    // Ray geometry and intersection range
    Ray ray;

    // Current t position within cell (grid-space units, relative to volume entry)
    float t_grid;

    // DDA state for macrocell traversal
    dda::DDAState dda;

    // RNG state
    unsigned int seed;

    // Packed boolean flags (active, had_primary_hit, light_hit, budget_skipped)
    uint8_t flags;

    // Single-sample wavefront fields (also reused by shadow rays in multi-wave mode)
    float sample;                // Sampled scalar (NaN = no pending sample)
    float collision_product;     // Pre-generated random * majorant for collision test

    // Flag accessors
    __device__ __host__ bool is_active()          const { return flags & FLAG_ACTIVE; }
    __device__ __host__ bool is_had_primary_hit() const { return flags & FLAG_HAD_PRIMARY_HIT; }
    __device__ __host__ bool is_light_hit()       const { return flags & FLAG_LIGHT_HIT; }
    __device__ __host__ bool is_budget_skipped()  const { return flags & FLAG_BUDGET_SKIPPED; }

    __device__ __host__ void set_active(bool v)          { if (v) flags |= FLAG_ACTIVE;          else flags &= ~FLAG_ACTIVE; }
    __device__ __host__ void set_had_primary_hit(bool v) { if (v) flags |= FLAG_HAD_PRIMARY_HIT; else flags &= ~FLAG_HAD_PRIMARY_HIT; }
    __device__ __host__ void set_light_hit(bool v)       { if (v) flags |= FLAG_LIGHT_HIT;       else flags &= ~FLAG_LIGHT_HIT; }
    __device__ __host__ void set_budget_skipped(bool v)  { if (v) flags |= FLAG_BUDGET_SKIPPED;  else flags &= ~FLAG_BUDGET_SKIPPED; }

    // Default constructor
    __device__ __host__ TraversalState() :
        ray(),
        t_grid(0.0f),
        dda(),
        seed(0),
        flags(0),
        sample(nanf("")),
        collision_product(0.0f) {}

    // Constructor for inactive ray (miss or invalid)
    __device__ __host__ TraversalState(const Ray& r, unsigned int s) :
        ray(r),
        t_grid(0.0f),
        dda(),
        seed(s),
        flags(0),
        sample(nanf("")),
        collision_product(0.0f) {}

    // Constructor for active ray with initialized DDA
    __device__ __host__ TraversalState(const Ray& r, unsigned int s, const dda::DDAState& d) :
        ray(r),
        t_grid(0.0f),
        dda(d),
        seed(s),
        flags(FLAG_ACTIVE),
        sample(nanf("")),
        collision_product(0.0f) {}
};

//=============================================================================
// LEAN RT-ONLY TRAVERSAL STATE (no DDA fields)
//=============================================================================

/**
 * @brief Per-ray state for RT-core wavefront tracking (OptiX BVH traversal).
 *
 * Identical to TraversalState but omits t_grid and DDAState, which are only
 * used by the software DDA traversal path.  Saves ~28 bytes per ray.
 * Shadow rays also traverse via OptiX, so DDA is never needed.
 */
struct TraversalStateRT {
    // Flag bits (same layout as TraversalState)
    static constexpr uint8_t FLAG_ACTIVE          = 0x01;
    static constexpr uint8_t FLAG_HAD_PRIMARY_HIT = 0x02;
    static constexpr uint8_t FLAG_LIGHT_HIT       = 0x04;
    static constexpr uint8_t FLAG_BUDGET_SKIPPED  = 0x08;

    Ray ray;
    unsigned int seed;
    uint8_t flags;
    float sample;                // Sampled scalar (NaN = no pending sample)
    float collision_product;     // Pre-generated random * majorant for collision test

    // Flag accessors
    __device__ __host__ bool is_active()          const { return flags & FLAG_ACTIVE; }
    __device__ __host__ bool is_had_primary_hit() const { return flags & FLAG_HAD_PRIMARY_HIT; }
    __device__ __host__ bool is_light_hit()       const { return flags & FLAG_LIGHT_HIT; }
    __device__ __host__ bool is_budget_skipped()  const { return flags & FLAG_BUDGET_SKIPPED; }

    __device__ __host__ void set_active(bool v)          { if (v) flags |= FLAG_ACTIVE;          else flags &= ~FLAG_ACTIVE; }
    __device__ __host__ void set_had_primary_hit(bool v) { if (v) flags |= FLAG_HAD_PRIMARY_HIT; else flags &= ~FLAG_HAD_PRIMARY_HIT; }
    __device__ __host__ void set_light_hit(bool v)       { if (v) flags |= FLAG_LIGHT_HIT;       else flags &= ~FLAG_LIGHT_HIT; }
    __device__ __host__ void set_budget_skipped(bool v)  { if (v) flags |= FLAG_BUDGET_SKIPPED;  else flags &= ~FLAG_BUDGET_SKIPPED; }

    __device__ __host__ TraversalStateRT() :
        ray(), seed(0), flags(0),
        sample(nanf("")), collision_product(0.0f) {}

    // Inactive ray (miss or invalid)
    __device__ __host__ TraversalStateRT(const Ray& r, unsigned int s) :
        ray(r), seed(s), flags(0),
        sample(nanf("")), collision_product(0.0f) {}

    // Active ray
    __device__ __host__ TraversalStateRT(const Ray& r, unsigned int s, bool active) :
        ray(r), seed(s), flags(active ? FLAG_ACTIVE : 0),
        sample(nanf("")), collision_product(0.0f) {}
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
