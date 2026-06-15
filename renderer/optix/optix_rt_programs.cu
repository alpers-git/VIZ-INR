/**
 * @file optix_rt_programs.cu
 * @brief OptiX device programs for RT-core accelerated wavefront delta tracking.
 *
 * Compiled to PTX at build time and loaded by OptiXRTTracker at runtime.
 *
 * Optimizations applied:
 *  1. Collision test merged into raygen — eliminates a kernel launch + global
 *     memory round-trip per iteration.
 *  2. Majorant read from 3D texture directly — eliminates per-primitive
 *     majorant buffer and per-frame update kernel.
 *  3. OPTIX_RAY_FLAG_DISABLE_ANYHIT — removes any-hit scheduling overhead.
 *  4. center_weight + scalar passed via attributes (2 regs).
 *  5. Sparse BVH (host-side) means intersection only fires for non-empty cells.
 *  6. Macrocell stats updated inline in closest-hit (homog) and raygen (post-INR).
 */

#include <optix.h>
#include <optix_device.h>
#include <cuda_runtime.h>
#include "optix_rt_types.h"

#include "ray.cuh"
#include "wavefront/wavefront_types.cuh"
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "rt_utils.cuh"

// ─────────────────────────────────────────────────────────────────────────────
// Device helpers (local to this PTX — cannot use the shared __constant__)
// ─────────────────────────────────────────────────────────────────────────────

static __forceinline__ __device__ float randf_local(unsigned int& seed)
{
    constexpr unsigned int M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    unsigned int s0 = seed, s1 = seed >> 16;
    unsigned int hi = __umulhi(s0, M0);
    unsigned int lo = s0 * M1;
    s0 = hi ^ s1;  s1 = lo;
    seed = (s0 << 16) ^ s1;
    seed = seed * 1664525u + 1013904223u;
    return float(s0) * (1.0f / 4294967296.0f);
}

static __forceinline__ __device__ bool intersect_aabb(
    float3 origin, float3 inv_dir,
    float3 bmin, float3 bmax,
    float& t_enter, float& t_exit)
{
    float3 t0 = make_float3((bmin.x - origin.x) * inv_dir.x,
                             (bmin.y - origin.y) * inv_dir.y,
                             (bmin.z - origin.z) * inv_dir.z);
    float3 t1 = make_float3((bmax.x - origin.x) * inv_dir.x,
                             (bmax.y - origin.y) * inv_dir.y,
                             (bmax.z - origin.z) * inv_dir.z);
    float3 mn = make_float3(fminf(t0.x,t1.x), fminf(t0.y,t1.y), fminf(t0.z,t1.z));
    float3 mx = make_float3(fmaxf(t0.x,t1.x), fmaxf(t0.y,t1.y), fmaxf(t0.z,t1.z));
    t_enter = fmaxf(fmaxf(mn.x, mn.y), mn.z);
    t_exit  = fminf(fminf(mx.x, mx.y), mx.z);
    return t_enter <= t_exit && t_exit > 0.0f;
}

// ─────────────────────────────────────────────────────────────────────────────
extern "C" { __constant__ RTLaunchParams params; }
// ─────────────────────────────────────────────────────────────────────────────

// World position → cell index
static __forceinline__ __device__ int3 worldToCell(float3 pos)
{
    float3 e = params.grid_bounds_max - params.grid_bounds_min;
    int cx = __float2int_rd((pos.x - params.grid_bounds_min.x) / e.x * params.grid_dims.x);
    int cy = __float2int_rd((pos.y - params.grid_bounds_min.y) / e.y * params.grid_dims.y);
    int cz = __float2int_rd((pos.z - params.grid_bounds_min.z) / e.z * params.grid_dims.z);
    return make_int3(max(0, min(cx, (int)params.grid_dims.x-1)),
                     max(0, min(cy, (int)params.grid_dims.y-1)),
                     max(0, min(cz, (int)params.grid_dims.z-1)));
}

static __forceinline__ __device__ int cellLinear(int3 c)
{
    return c.z * params.grid_dims.x * params.grid_dims.y
         + c.y * params.grid_dims.x + c.x;
}

// TF-modulated majorant from 3D texture (same as MacrocellGrid::getMajorant)
static __forceinline__ __device__ float getMajorant(int3 cell)
{
    return tex3D<float>(params.majorants_texture,
        (cell.x + 0.5f) / params.grid_dims.x,
        (cell.y + 0.5f) / params.grid_dims.y,
        (cell.z + 0.5f) / params.grid_dims.z);
}

// Center weight (trilinear: 1 at cell center, 0 at edges)
static __forceinline__ __device__ float centerWeight(float3 pos, int3 cell)
{
    float3 e = params.grid_bounds_max - params.grid_bounds_min;
    float fx = (pos.x - params.grid_bounds_min.x) / e.x * params.grid_dims.x - cell.x;
    float fy = (pos.y - params.grid_bounds_min.y) / e.y * params.grid_dims.y - cell.y;
    float fz = (pos.z - params.grid_bounds_min.z) / e.z * params.grid_dims.z - cell.z;
    return (1.0f - 2.0f*fabsf(fx-0.5f))
         * (1.0f - 2.0f*fabsf(fy-0.5f))
         * (1.0f - 2.0f*fabsf(fz-0.5f));
}

// ─────────────────────────────────────────────────────────────────────────────
// Payload layout (4 uint registers):
//   0: seed
//   1: flags  — bit0 = found_sample, bit1 = homog_hit
//   2: collision_product (float as uint) = rand * majorant
// Attributes (2 registers, intersection → closest-hit):
//   0: center_weight (float as uint)
//   1: scalar (float as uint, used only for homog hits)
// ─────────────────────────────────────────────────────────────────────────────

// ═══════════════════════════════════════════════════════════════════════════════
// RAYGEN: multi-iteration loop — chains homog cells without host round-trips
//
// Loop: collision test (pending sample) → trace → if homog hit, loop back
//       for another collision test.  Only returns to host when a non-homog
//       sample needs INR evaluation, or the ray resolves (hit/miss).
// ═══════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __raygen__rt_traverse()
{
    const uint3 idx = optixGetLaunchIndex();
    if (idx.x >= (unsigned)params.width || idx.y >= (unsigned)params.height) return;
    const int ray_idx = idx.y * params.width + idx.x;

    TraversalStateRT* ray_states = reinterpret_cast<TraversalStateRT*>(params.ray_states);
    TraversalStateRT& state = ray_states[ray_idx];

    if (!state.is_active()) return;

    constexpr int MAX_INNER = 1000;

    for (int inner = 0; inner < MAX_INNER; ++inner) {

        // ── Collision test on pending sample (homog scalar or INR-evaluated) ──
        if (!isnan(state.sample)) {
            const float scalar = state.sample;

            // Macrocell statistics update
            float3 sp = state.ray.origin + state.ray.range.x * state.ray.direction;
            int3 cell = worldToCell(sp);
            int ci = cellLinear(cell);

            if (params.d_minmax) {
                float2 mm = params.d_minmax[ci];
                if (scalar < mm.x || scalar > mm.y) {
                    params.d_minmax[ci] = make_float2(
                        fminf(mm.x, scalar), fmaxf(mm.y, scalar));
                    if (params.d_correction_count)
                        atomicAdd(params.d_correction_count, 1u);
                }
            }
            if (params.d_ev) {
                // Recompute center weight from sample position
                float cw = centerWeight(sp, cell);
                float a = 0.1f * fmaxf(cw, 0.01f);
                float old = params.d_ev[ci];
                params.d_ev[ci] = old + a * (scalar - old);
            }

            // Transfer function lookup + collision test
            float4 sc = params.transferFunction->map(scalar);

            // collision_product = rand * majorant, test product < alpha
            if (state.collision_product < sc.w) {
                // Real hit — done
                state.set_active(false);
                return;
            }
            // Null collision — clear and advance
            state.sample = nanf("");
            state.ray.range.x += 1e-5f;
        }

        // ── Trace BVH to find next sample ──
        unsigned int p_seed    = state.seed;
        unsigned int p_flags   = 0;
        unsigned int p_product = 0;

        optixTrace(
            (OptixTraversableHandle)params.traversable,
            state.ray.origin,
            state.ray.direction,
            state.ray.range.x,          // tmin
            state.ray.range.y,          // tmax
            0.0f, 255,                  // rayTime, visibilityMask
            OPTIX_RAY_FLAG_DISABLE_ANYHIT,
            0, 1, 0,                    // SBT offset, stride, miss index
            p_seed, p_flags, p_product
        );

        state.seed = p_seed;

        if (!(p_flags & 1u)) {
            // Miss — ray exited volume
            state.set_active(false);
            return;
        }

        state.collision_product = __uint_as_float(p_product);

        if (p_flags & 2u) {
            // Homog hit — scalar already stored by closest-hit.
            // Loop back to collision test at top (no host round-trip).
            continue;
        }

        // Non-homog sample — need host INR eval, return to driver
        return;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// INTERSECTION: delta tracking within a macrocell AABB
// Majorant read from 3D texture — no per-primitive buffer.
// ═══════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __intersection__delta_track()
{
    const int primIdx = optixGetPrimitiveIndex();
    const int* p = reinterpret_cast<const int*>(&params.d_prim_cell_idx[primIdx]);
    const int3 cell = make_int3(__ldg(p), __ldg(p+1), __ldg(p+2));

    // TF-modulated majorant (same as grid.getMajorant())
    const float majorant = getMajorant(cell);
    if (majorant < 1e-6f) return;

    const float3 origin    = optixGetWorldRayOrigin();
    const float3 direction = optixGetWorldRayDirection();
    const float  ray_tmin  = optixGetRayTmin();
    const float  ray_tmax  = optixGetRayTmax();

    // Cell AABB from grid geometry
    const float3 extent = params.grid_bounds_max - params.grid_bounds_min;
    const float3 cs = make_float3(
        extent.x / params.grid_dims.x,
        extent.y / params.grid_dims.y,
        extent.z / params.grid_dims.z);
    const float3 bmin = make_float3(
        params.grid_bounds_min.x + cell.x * cs.x,
        params.grid_bounds_min.y + cell.y * cs.y,
        params.grid_bounds_min.z + cell.z * cs.z);
    const float3 bmax = make_float3(
        bmin.x + cs.x, bmin.y + cs.y, bmin.z + cs.z);

    const float3 inv_dir = make_float3(
        1.0f/direction.x, 1.0f/direction.y, 1.0f/direction.z);
    float t_enter, t_exit;
    if (!intersect_aabb(origin, inv_dir, bmin, bmax, t_enter, t_exit)) return;

    t_enter = fmaxf(t_enter, ray_tmin);
    t_exit  = fminf(t_exit,  ray_tmax);
    if (t_enter >= t_exit) return;

    unsigned int seed = optixGetPayload_0();
    const float dt = params.dt;
    const float inv_majorant = 1.0f / majorant;
    const int cell_linear = cellLinear(cell);

    float t = t_enter;
    constexpr int MAX_STEPS = 1024;

    for (int step = 0; step < MAX_STEPS && t < t_exit; ++step) {
        // Precompute distance factor for confidence-weighted culling
        float distance_factor = 0.0f;
        if (params.distanceCullStart > 0.0f) {
            float effective_start = params.distanceCullStart * (1.0f - params.distanceCullBias);
            if (t > effective_start)
                distance_factor = fminf((t - effective_start) / params.distanceCullStart, 1.0f);
        }

        float u = randf_local(seed);
        t += -__logf(1.0f - u) * inv_majorant * dt;
        if (t >= t_exit || t >= ray_tmax) break;

        // ── Homogeneity culling ──
        if (params.macrocellHomogeneityThreshold > 0.0f && params.d_minmax) {
            float2 mm = params.d_minmax[cell_linear];
            float range = mm.y - mm.x;
            float hThresh = params.macrocellHomogeneityThreshold;
            float falloff = params.homogeneityStochasticFalloff;
            bool skip = (range < hThresh);
            if (!skip && falloff > 0.0f && range < hThresh + falloff) {
                float prob = (range - hThresh) / falloff;
                skip = (randf_local(seed) > prob);
            }
            if (skip) {
                float scalar = params.useExpectedValue && params.d_ev
                    ? params.d_ev[cell_linear]
                    : (mm.x + mm.y) * 0.5f;
                // Report homog sample — raygen loop handles collision test.
                float coll_product = randf_local(seed) * majorant;
                optixSetPayload_0(seed);
                optixSetPayload_1(1u | 2u);   // found + homog
                optixSetPayload_2(__float_as_uint(coll_product));
                optixReportIntersection(t, 0, __float_as_uint(scalar));
                return;
            }
        }

        // ── Distance culling: confidence-weighted skip ──
        if (distance_factor > 0.0f && params.d_minmax) {
            float2 mm = params.d_minmax[cell_linear];
            float confidence = 1.0f / (1.0f + (mm.y - mm.x) * 20.0f);
            float p_skip = distance_factor * confidence;
            if (randf_local(seed) < p_skip) {
                float scalar = (params.d_ev)
                    ? params.d_ev[cell_linear]
                    : (mm.x + mm.y) * 0.5f;
                float coll_product = randf_local(seed) * majorant;
                optixSetPayload_0(seed);
                optixSetPayload_1(1u | 2u);   // found + homog (reuse homog path)
                optixSetPayload_2(__float_as_uint(coll_product));
                optixReportIntersection(t, 0, __float_as_uint(scalar));
                return;
            }
        }

        // ── Full INR sample path ──
        float coll_product = randf_local(seed) * majorant;
        optixSetPayload_0(seed);
        optixSetPayload_1(1u);                     // found, not homog
        optixSetPayload_2(__float_as_uint(coll_product));

        optixReportIntersection(t, 0);
        return;
    }

    // No sample in this cell — seed updated, BVH continues to next AABB
    optixSetPayload_0(seed);
}

// ═══════════════════════════════════════════════════════════════════════════════
// CLOSEST-HIT: store sample into wavefront buffers
// ═══════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __closesthit__store_sample()
{
    const uint3 idx = optixGetLaunchIndex();
    const int ray_idx = idx.y * params.width + idx.x;
    const float hit_t = optixGetRayTmax();

    TraversalStateRT* ray_states = reinterpret_cast<TraversalStateRT*>(params.ray_states);
    TraversalStateRT& state = ray_states[ray_idx];

    const unsigned int flags = optixGetPayload_1();
    const bool is_homog = (flags & 2u) != 0;

    if (is_homog) {
        // Homog sample — store scalar, let raygen loop handle collision test.
        // Do NOT deactivate ray — raygen may null-reject and re-trace.
        float scalar = __uint_as_float(optixGetAttribute_0());
        state.sample              = scalar;
        state.collision_product   = __uint_as_float(optixGetPayload_2());
        state.ray.range.x         = hit_t;
        return;
    }

    // Full INR sample — append to wavefront buffers
    int si = atomicAdd(params.sample_count, 1);
    if (si < params.batch_capacity) {
        float3 o = optixGetWorldRayOrigin();
        float3 d = optixGetWorldRayDirection();
        float3 sp = o + hit_t * d;
        params.sample_coords[si]      = make_float4(sp.x, sp.y, sp.z, params.timeStep);
        params.sample_ray_indices[si]  = ray_idx;

        state.collision_product   = __uint_as_float(optixGetPayload_2());
        state.ray.range.x         = hit_t;   // advance tmin for next iteration
    } else {
        atomicSub(params.sample_count, 1);
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// MISS: ray exited volume
// ═══════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void __miss__exit_volume()
{
    // Payload flags remain 0 → raygen sets state.set_active(false).
}
