/**
 * @file wavefront_kernels.cu
 * @brief Wavefront traversal, finalize, shadow, and cache-clear kernels.
 *
 * Split from renderer.cu to enable parallel compilation.  These kernels do NOT
 * require the heavy WMMA / tensor-core headers, significantly reducing compile
 * time for this translation unit.
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "launch/wavefront_launch.h"
#include "launch/cache_launch.h"
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "core/launch_parameters.h"
#include "inr/fcnn_model.cuh"
#include "accel/macrocell_grid.cuh"
#include "dda.h"
#include "wavefront/wavefront_types.cuh"
#include "surface/surface_bvh.cuh"

// launchParams is DEFINED in renderer.cu -------------------------------------- declare extern here.
extern __constant__ LaunchParameters launchParams;

// Include headers that require launchParams to be declared/defined first.
#include "renderer_device_helpers.cuh"
#include "ray_coherence.cuh"  // uses morton_utils.cuh (lightweight, no CUB kernels)

constexpr float kSurfaceShadowEps = 1e-4f;

static __device__ __forceinline__
const surface::SurfaceScene* getSurfaceScene()
{
    return reinterpret_cast<const surface::SurfaceScene*>(launchParams.surfaceScene);
}

static __device__ __forceinline__
bool surfaceOccludesLight(const Ray& shadow_ray)
{
    if (!launchParams.surfaceScene) return false;
    const auto* scene = getSurfaceScene();
    float light_dist = length_f3(launchParams.pointLightPosition - shadow_ray.origin);
    if (light_dist <= kSurfaceShadowEps * 2.0f) return false;
    return surface::surface_any_hit(scene,
                                    shadow_ray.origin,
                                    shadow_ray.direction,
                                    kSurfaceShadowEps,
                                    light_dist - kSurfaceShadowEps);
}

static __device__ __forceinline__
void writeSurfaceHitForPixel(int ray_idx, bool hit, float t, float3 n)
{
    if (!launchParams.surfHitBuffer) return;
    launchParams.surfHitBuffer[ray_idx] = hit
        ? make_float4(t, n.x, n.y, n.z)
        : make_float4(FLT_MAX, 0.0f, 0.0f, 0.0f);
}

static __device__ __forceinline__
bool getSurfaceHitForPixel(int ray_idx, float& t, float3& n)
{
    t = FLT_MAX;
    n = make_float3(0.0f, 0.0f, 0.0f);
    if (!launchParams.surfaceScene || !launchParams.surfHitBuffer) return false;

    float4 hit = launchParams.surfHitBuffer[ray_idx];
    t = hit.x;
    if (isnan(t) || t >= FLT_MAX) return false;

    n = make_float3(hit.y, hit.z, hit.w);
    return true;
}

static __device__ __forceinline__
float4 surfaceFlatColor(const surface::SurfaceScene* scene)
{
    float3 color = scene ? scene->diffuse_color : make_float3(0.70f, 0.70f, 0.70f);
    return make_float4(color.x, color.y, color.z, 1.0f);
}

// Lambertian + self-shadow surface shading.  This is what paints visible mesh
// surfaces; without it the pixels coming from the surface are a flat
// `scene->diffuse_color` which makes them indistinguishable from any
// similar-luminance background color the user might pick (the symptom the
// user reported).  Replaces every `surfaceFlatColor(...)` site previously
// used for primary-surface pixels.
//
// Behaviour:
//   - No point light: surface keeps its diffuse color (no shading source).
//   - Point light on: c = base * (ambient + (1-ambient)*intensity*NdotL*(1-shadow))
//   - Self-shadow:  any-hit ray from hit_point+eps*L toward the light hits
//                   another triangle of the same mesh -> surface in shadow.
static __device__ __forceinline__
float4 shadeSurfaceAt(const surface::SurfaceScene* scene,
                       float3 hit_point, float3 normal)
{
    if (!scene) return make_float4(0.70f, 0.70f, 0.70f, 1.0f);
    float3 base = scene->diffuse_color;

    if (!launchParams.enablePointLight) {
        return make_float4(base.x, base.y, base.z, 1.0f);
    }

    float3 to_light = launchParams.pointLightPosition - hit_point;
    float light_dist = length_f3(to_light);
    if (light_dist <= kSurfaceShadowEps * 2.0f) {
        return make_float4(base.x, base.y, base.z, 1.0f);
    }
    float3 light_dir = to_light * (1.0f / light_dist);
    float NdotL = fmaxf(dot(normal, light_dir), 0.0f);

    bool occluded = surface::surface_any_hit(
        scene,
        hit_point + light_dir * kSurfaceShadowEps,
        light_dir,
        0.0f,
        light_dist - kSurfaceShadowEps);

    float intensity = launchParams.pointLightIntensity;
    float ambient   = launchParams.ambientTerm;
    float diffuse_term = (occluded ? 0.0f : 1.0f) * NdotL * intensity * (1.0f - ambient);

    float3 c = make_float3(
        base.x * (ambient + diffuse_term),
        base.y * (ambient + diffuse_term),
        base.z * (ambient + diffuse_term));
    return make_float4(c.x, c.y, c.z, 1.0f);
}

// Convenience: shade the surface for a given pixel using the stored surf hit.
// Returns false if the pixel had no surface hit (caller should use bg).
static __device__ __forceinline__
bool shadeSurfaceForPixel(int ray_idx, const Ray& primary_ray, float4& out_color)
{
    float surfT;
    float3 surfN;
    if (!getSurfaceHitForPixel(ray_idx, surfT, surfN)) return false;
    float3 hp = primary_ray.origin + surfT * primary_ray.direction;
    out_color = shadeSurfaceAt(getSurfaceScene(), hp, surfN);
    return true;
}

//=============================================================================
// Wavefront DELTA TRACKING KERNELS
//=============================================================================

/**
 * @brief Stage 0: Initialize ray states for all pixels
 */
__global__ void wf_init_rays_kernel(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int ray_idx = y * width + x;

    // Ray budgeting: check whether this pixel should be skipped this frame
    // forceFullFrame bypasses all skip logic (scene parameter change)
    if (launchParams.enableRayBudgeting && !launchParams.forceFullFrame)
    {
        if (launchParams.rayBudgetMode == 1) {
            // STBN Thresholding: active from frame 0 (no baseline needed)
            if (!stbnShouldRender(x, y, launchParams.frameID)) {
                TraversalState state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if (launchParams.rayBudgetMode == 2) {
            // Variance-weighted STBN + anti-starvation
            if (!stbnAntiStarvation(
                    stbnShouldRenderWeighted(x, y, launchParams.frameID, ray_idx), ray_idx)) {
                TraversalState state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if (launchParams.rayBudgetMode == 3) {
            // Variance-Quantile STBN + anti-starvation
            if (!stbnAntiStarvation(
                    stbnShouldRenderQuantile(x, y, launchParams.frameID, ray_idx), ray_idx)) {
                TraversalState state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if ((launchParams.accumID > 0 || launchParams.budgetDivergenceReprojected) &&
                   launchParams.rayBudgetBuffer && launchParams.accumBuffer) {
            // Variance Thresholding mode: needs baseline or reprojected data
            unsigned char skip = launchParams.rayBudgetBuffer[ray_idx];
            if (skip > 0) {
                launchParams.rayBudgetBuffer[ray_idx] = skip - 1;
                TraversalState state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        }
    }

    rayBudgetRecordPrimaryLaunch(ray_idx);

    // Initialize RNG seed via TEA hash for proper frame-to-frame decorrelation
    unsigned int seed = seed_tea(y * width + x, launchParams.frameID);

    // Generate camera ray with jitter
    float2 jitter = make_float2(randf(seed), randf(seed));
    Ray ray = generate_camera_ray(*launchParams.camera, make_uint2(x, y), make_uint2(width, height), jitter);

    // Surface mesh intersection (optional, --obj). The surface clamps volume
    // traversal, and the primary hit is kept separately for final surface color.
    float surf_t = FLT_MAX;
    float3 surf_n = make_float3(0.0f, 0.0f, 0.0f);
    bool surface_hit = false;
    if (launchParams.surfaceScene) {
        const auto* scene = getSurfaceScene();
        float st;
        float3 sn;
        if (surface::surface_closest_hit(scene, ray.origin, ray.direction,
                                          0.0f, FLT_MAX, st, sn)) {
            surf_t = st;
            surf_n = sn;
            surface_hit = true;
        }
    }
    writeSurfaceHitForPixel(ray_idx, surface_hit, surf_t, surf_n);

    float t_light = 0.0f;
    bool light_hit = launchParams.enablePointLight &&
                     intersect_sphere(ray, launchParams.pointLightPosition, kLightMarkerRadius, t_light);
    if (light_hit && surf_t < t_light) {
        light_hit = false;
    }
    if (light_hit) {
        ray.range.y = t_light;
    }

    // Intersect with volume bounds
    float t_near, t_far;
    bool hit = intersect_box(ray, launchParams.inrBounds->min, launchParams.inrBounds->max, t_near, t_far);

    if (!hit || !grid_ptr || !grid_ptr->d_majorants_texture) {
        TraversalState state(ray, seed);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
        return;
    }

    t_near = fmaxf(t_near, 0.0f);
    if (light_hit) {
        t_far = fminf(t_far, t_light);
    }
    // Surface clamps the far edge of the volume range. If the surface sits
    // entirely in front of the volume, finalize still sees the stored mesh hit.
    t_far = fminf(t_far, surf_t);
    if (t_far <= t_near) {
        TraversalState state(ray, seed);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
        return;
    }
    ray.range = make_float2(t_near, t_far);
    // printf("Ray [%d, %d]: t_near = %f, t_far = %f, light_hit = %d\n", x, y, t_near, t_far, light_hit);

    // Cache grid information
    const MacrocellGrid& grid = *grid_ptr;
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );

    // Compute grid direction
    float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);

    if (grid_dir_length <= 1e-8f) {
        TraversalState state(ray, seed);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
        return;
    }

    float3 grid_direction = grid_dir_unnormalized * (1.0f / grid_dir_length);

    // Setup DDA traversal
    float3 world_start = ray.origin + t_near * ray.direction;
    float3 grid_start = (world_start - grid.bounds.min) * world_to_grid_scale;
    float t_max_grid = (t_far - t_near) * grid_dir_length;

    // Initialize DDA state
    dda::DDAState dda_state;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    if (!dda::dda_init(dda_state, grid_start, grid_direction, t_max_grid, gridSize)) {
        TraversalState state(ray, seed);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
        return;
    }

    // Ray is valid and active - use full constructor
    {
        TraversalState state(ray, seed, dda_state);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
    }
}

// __launch_bounds__(128): launched with 128 threads/block.
// Lets ptxas optimize register allocation for this thread count.
__global__ __launch_bounds__(128)
void wf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid_ptr,
    const int* sorted_ray_indices,  // non-null -> 1D sorted mode
    int active_ray_count)           // used in sorted mode
{
    int ray_idx;
    if (sorted_ray_indices) {
        // 1D sorted mode: each thread processes one active ray in Morton order
        int flat = blockIdx.x * blockDim.x + threadIdx.x;
        if (flat >= active_ray_count) return;
        ray_idx = sorted_ray_indices[flat];
    } else {
        // Original 2D pixel-grid mode
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height) return;
        ray_idx = y * width + x;
    }
    TraversalState& state = ray_states[ray_idx];

    // Only process active rays
    if (!state.is_active())
        return;

    if (!grid_ptr)
        return;

    const MacrocellGrid& grid = *grid_ptr;
    const float dt = launchParams.dt;
    const float timeStep = launchParams.timeStep;

    // Compute coordinate conversion factors from grid
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );

    // Compute grid direction and length for this ray
    float3 grid_dir_unnormalized = state.ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    float inv_grid_dir_length = 1.0f / grid_dir_length;
    float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};

    // Check if we have a pending sample to process (collision test)
    if (!isnan(state.sample)) {
        float scalar = state.sample;

        // Update macrocell min/max statistics and expected value
        if (grid_ptr->d_minmax) {
            int cell_linear_idx = grid_ptr->getIndex(state.dda.cell.x, state.dda.cell.y, state.dda.cell.z);
            float2 current_minmax = grid_ptr->d_minmax[cell_linear_idx];
            if (scalar < current_minmax.x || scalar > current_minmax.y) {
                grid_ptr->d_minmax[cell_linear_idx] = make_float2(
                    fminf(current_minmax.x, scalar),
                    fmaxf(current_minmax.y, scalar)
                );
                if (grid_ptr->d_correction_count)
                    atomicAdd(grid_ptr->d_correction_count, 1u);
            }
            if (grid_ptr->d_ev) {
                // Recompute center weight from ray position (trilinear: 1 at center, 0 at edges)
                constexpr float EV_ALPHA = 0.1f;
                float t_world = state.ray.range.x + state.t_grid * inv_grid_dir_length;
                float3 sp = state.ray.origin + t_world * state.ray.direction;
                float3 wbs = grid.bounds.max - grid.bounds.min;
                float fx = (sp.x - grid.bounds.min.x) / wbs.x * grid.dims.x - state.dda.cell.x;
                float fy = (sp.y - grid.bounds.min.y) / wbs.y * grid.dims.y - state.dda.cell.y;
                float fz = (sp.z - grid.bounds.min.z) / wbs.z * grid.dims.z - state.dda.cell.z;
                float center_w = (1.0f - 2.0f * fabsf(fx - 0.5f))
                               * (1.0f - 2.0f * fabsf(fy - 0.5f))
                               * (1.0f - 2.0f * fabsf(fz - 0.5f));
                float alpha = EV_ALPHA * fmaxf(center_w, 0.01f);
                float old_ev = grid_ptr->d_ev[cell_linear_idx];
                grid_ptr->d_ev[cell_linear_idx] = old_ev + alpha * (scalar - old_ev);
            }
        }

        // Apply transfer function for collision test
        float4 sample_color = applyTransferFunction(scalar);

        // Collision test: collision_product = rand * majorant, so test is product < alpha
        if (state.collision_product < sample_color.w) {
            // Hit! sample holds the value for TF lookup in finalize
            state.set_active(false);
            return;
        }
        // No hit - clear sample and continue traversal
        state.sample = nanf("");
    }

    // Capture variables for lambda
    const float range_x = state.ray.range.x;
    const float range_y = state.ray.range.y;
    const float3 ray_origin = state.ray.origin;
    const float3 ray_direction = state.ray.direction;
    unsigned int& seed = state.seed;
    int steps = 0;
    constexpr int MAX_STEPS_PER_LAUNCH = 64;
    bool need_sample = false;
    float3 sample_world_pos;

    // Lambda for delta tracking within each macrocell - explicit captures for compiler optimization
    auto process_cell = [&seed, &state, &steps, &need_sample, &sample_world_pos, &grid,
                         sample_coords, sample_ray_indices, sample_count,
                         dt, grid_dir_length, inv_grid_dir_length,
                         range_x, range_y, ray_origin, ray_direction,
                         timeStep, ray_idx, batch_capacity]
                        (int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        constexpr int MAX_STEPS_PER_LAUNCH = 64;
        // Get majorant for current cell
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);

        // Skip empty cells
        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }

        const float inv_majorant = 1.0f / majorant;

        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                return dda::TraverseAction::PAUSE;  // Yield to prevent timeout
            }

            // Precompute distance factor for confidence-weighted culling
            float distance_factor = 0.0f;
            {
                float cullStart = launchParams.distanceCullStart;
                if (cullStart > 0.0f) {
                    float t_world_pre = range_x + t_grid * inv_grid_dir_length;
                    float effective_start = cullStart * (1.0f - launchParams.distanceCullBias);
                    if (t_world_pre > effective_start)
                        distance_factor = fminf((t_world_pre - effective_start) / cullStart, 1.0f);
                }
            }

            // Sample exponential distance
            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
            t_grid += step_grid;

            // Check if we crossed cell boundary
            if (t_grid >= cell_t1)
                break;

            // Compute world t and check overall volume range
            float t_world = range_x + t_grid * inv_grid_dir_length;
            if (t_world >= range_y) {
                return dda::TraverseAction::STOP;  // Exited volume
            }

            // Compute world position for INR sample
            sample_world_pos = ray_origin + t_world * ray_direction;

            // Homogeneity culling: inline collision test without INR
            {
                float hThresh = launchParams.macrocellHomogeneityThreshold;
                if (hThresh > 0.0f) {
                    float2 mm = grid.getMinMax(cellIdx.x, cellIdx.y, cellIdx.z);
                    float range = mm.y - mm.x;
                    float falloff = launchParams.homogeneityStochasticFalloff;
                    bool skip = (range < hThresh);
                    if (!skip && falloff > 0.0f && range < hThresh + falloff) {
                        float p = (range - hThresh) / falloff;  // 0..1, higher = wider range
                        skip = (randf(seed) > p);               // skip with decreasing probability
                    }
                    if (skip) {
                        float scalar = launchParams.useExpectedValue
                            ? grid.getExpectedValue(cellIdx.x, cellIdx.y, cellIdx.z)
                            : (mm.x + mm.y) * 0.5f;
                        float4 color = applyTransferFunction(scalar);
                        if (randf(seed) * majorant < color.w) {
                            state.sample = scalar;
                            state.set_active(false);
                            return dda::TraverseAction::STOP;
                        }
                        continue;
                    }
                }
            }

            // Distance culling: confidence-weighted skip for distant cells
            if (distance_factor > 0.0f) {
                float2 mm = grid.getMinMax(cellIdx.x, cellIdx.y, cellIdx.z);
                float confidence = 1.0f / (1.0f + (mm.y - mm.x) * 20.0f);
                float p_skip = distance_factor * confidence;
                if (randf(seed) < p_skip) {
                    float scalar = grid.getExpectedValue(cellIdx.x, cellIdx.y, cellIdx.z);
                    float4 color = applyTransferFunction(scalar);
                    if (randf(seed) * majorant < color.w) {
                        state.sample = scalar;
                        state.set_active(false);
                        return dda::TraverseAction::STOP;
                    }
                    continue;
                }
            }

            // Pre-generate collision product = random * majorant
            state.collision_product = randf(seed) * majorant;

            // Full INR sample path
            int sample_idx = atomicAdd(sample_count, 1);
            if (sample_idx < batch_capacity) {
                sample_coords[sample_idx] = make_float4(sample_world_pos.x, sample_world_pos.y, sample_world_pos.z, timeStep);
                sample_ray_indices[sample_idx] = ray_idx;

                need_sample = true;
                return dda::TraverseAction::PAUSE;
            }
 
            else {
                // Buffer overflow - revert and retry next iteration
                t_grid -= step_grid;
                atomicSub(sample_count, 1);
                return dda::TraverseAction::PAUSE;
            }
        }

        return dda::TraverseAction::CONTINUE;  // Move to next cell
    };

    // Run resumable DDA traversal
    dda::TraverseAction result = dda::dda3(
        state.dda, state.t_grid, grid_direction, gridSize, process_cell
    );

    // Handle traversal result
    if (result == dda::TraverseAction::STOP && !need_sample) {
        state.set_active(false);  // Ray exited grid without hit
    }
    // PAUSE means we're waiting for INR eval or yielded for timeout prevention
}

//=============================================================================
// UNIFIED FINALIZE KERNEL
//=============================================================================

/**
 * @brief Finalize mode for pixel output
 *
 * SINGLE_HIT: Use state.sample if set, else background (wavefront tracker)
 * MIS_WEIGHTED: Use MIS-weighted accumulation, fallback to best_hit (multi-wavefront)
 */
enum class FinalizeMode {
    SINGLE_HIT,     // Single sample hit detection
    MIS_WEIGHTED    // MIS-weighted multi-sample accumulation
};

/**
 * @brief Unified finalize kernel (compile-time mode dispatch)
 *
 * This kernel writes the final pixel color to the framebuffer.
 * For SINGLE_HIT mode: uses state.sample (hit) or background (miss)
 * For MIS_WEIGHTED mode: uses MIS-weighted average of all hits
 */
template<FinalizeMode Mode>
__global__ void unified_finalize_kernel(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int ray_idx = y * width + x;
    const TraversalState& state = ray_states[ray_idx];

    // Ray budgeting: handle skipped pixels
    if (state.is_budget_skipped()) {
        if (launchParams.accumBuffer) {
            // accumBuffer is pre-warped when reprojection is active, so a
            // direct read gives correctly view-aligned colors.  Without
            // reprojection, STBN modes use their own display-color path.
            if (launchParams.enableReprojection || launchParams.rayBudgetMode == 0) {
                set_pixel(framebuffer, x, y, width, launchParams.accumBuffer[ray_idx]);
            } else {
                set_pixel(framebuffer, x, y, width, stbnGetDisplayColor(ray_idx));
            }
        }
        return;
    }

    // Composite volume color over the configured background, preserving the
    // renderer's original background-color semantics.  When a surface mesh is
    // loaded and the ray hit it, the surface (Lambertian-shaded with self-
    // shadow) replaces the background BEHIND the volume — so the user's bg
    // color still shows wherever the surface was NOT hit.
    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float surfaceT = FLT_MAX;
    float3 surfaceN;
    bool surface_hit = getSurfaceHitForPixel(ray_idx, surfaceT, surfaceN);
    float4 surface_color = bg;
    if (surface_hit) {
        float3 hp = state.ray.origin + surfaceT * state.ray.direction;
        surface_color = shadeSurfaceAt(getSurfaceScene(), hp, surfaceN);
    }
    // Volume composites over surface_color (= shaded surface or bg).
    float4 backColor = surface_color;
    float4 finalColor;

    if constexpr (Mode == FinalizeMode::SINGLE_HIT) {
        // Single-sample mode: check for hit in state.sample
        if (!isnan(state.sample)) {
            float4 hit_color = applyTransferFunction(state.sample);
            hit_color.w = 1.0f;
            finalColor = over(hit_color, backColor);
        } else {
            finalColor = (launchParams.enablePointLight && state.is_light_hit())
                ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
                : backColor;   // surface (shaded) or bg
        }
    } else {
        // MIS-weighted mode: use accumulated weighted colors in RGB space
        const MultiWaveExtras& extras = mw_extras[ray_idx];
        if (extras.mis_weight_sum > 1e-10f) {
            // Compute normalized weighted average color: sum(w_i * c_i) / sum(w_i)
            float inv_weight = 1.0f / extras.mis_weight_sum;
            float4 hit_color = make_float4(
                extras.mis_weighted_color.x * inv_weight,
                extras.mis_weighted_color.y * inv_weight,
                extras.mis_weighted_color.z * inv_weight,
                1.0f
            );
            finalColor = over(hit_color, backColor);
        } else if (!isnan(extras.best_hit_value)) {
            // Fallback to closest hit if MIS weights degenerate
            float4 hit_color = applyTransferFunction(extras.best_hit_value);
            hit_color.w = 1.0f;
            finalColor = over(hit_color, backColor);
        } else {
            finalColor = (launchParams.enablePointLight && state.is_light_hit())
                ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
                : backColor;
        }
    }

    // Store world-space hit position for temporal reprojection (rendered pixels only)
    if (launchParams.enableReprojection && launchParams.reprojWorldPos) {
        bool validHit = false;
        float hitT_world = 0.0f;
        if constexpr (Mode == FinalizeMode::SINGLE_HIT) {
            if (!isnan(state.sample) && launchParams.macrocellGrid) {
                const MacrocellGrid& grid = *launchParams.macrocellGrid;
                float3 wbs = grid.bounds.max - grid.bounds.min;
                float3 w2g = make_float3(float(grid.dims.x)/wbs.x, float(grid.dims.y)/wbs.y, float(grid.dims.z)/wbs.z);
                float3 gd = state.ray.direction * w2g;
                float gdl = length_f3(gd);
                if (gdl > 1e-8f) {
                    hitT_world = state.ray.range.x + state.t_grid / gdl;
                    validHit = true;
                }
            }
        } else {
            const MultiWaveExtras& ext = mw_extras[ray_idx];
            if (ext.best_hit_t < 1e19f) {
                hitT_world = ext.best_hit_t;
                validHit = true;
            }
        }
        if (!validHit && surface_hit) {
            hitT_world = surfaceT;
            validHit = true;
        }
        if (validHit) {
            float3 hp = state.ray.origin + hitT_world * state.ray.direction;
            reprojStoreHit(ray_idx, hp);
        } else {
            reprojStoreMiss(ray_idx);
        }
    }

    // Mode-dependent post-render: divergence vs STBN accumulation
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetMode == 1
        && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        // STBN Thresholding: accumulate into shared accumBuffer and display running mean
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else if (launchParams.enableRayBudgeting &&
             (launchParams.rayBudgetMode == 2 || launchParams.rayBudgetMode == 3)
             && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        // Weighted/Quantile STBN: divergence for next frame + STBN-style accumulation
        bool updateDivergence =
            (launchParams.rayBudgetMode != 3) ||
            (launchParams.stbnAdaptivity > 1e-6f &&
             ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u));
        if (updateDivergence) {
            rayBudgetComputeDivergence(finalColor, ray_idx);
        }
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else
    {
        // Histogram mode (or budgeting disabled): divergence + standard accumulation
        float divergence = rayBudgetComputeDivergence(finalColor, ray_idx);

        // Apply accumulation blending if enabled (shared logic)
        if (launchParams.enableAccumulation && launchParams.accumID > 0 && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            float4 accum_color = launchParams.accumBuffer[accum_idx];

            float weight_new = 1.0f / (float)(launchParams.accumID + 1);
            float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);

            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;

            launchParams.accumBuffer[accum_idx] = finalColor;
        }
        else if (launchParams.enableAccumulation && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }

        // Ray budgeting: assign skip countdown based on divergence percentile
        rayBudgetAssignSkip(ray_idx, divergence);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

// Explicit instantiation for unified finalize kernel
template __global__ void unified_finalize_kernel<FinalizeMode::SINGLE_HIT>(unsigned char*, TraversalState*, MultiWaveExtras*, int, int);
template __global__ void unified_finalize_kernel<FinalizeMode::MIS_WEIGHTED>(unsigned char*, TraversalState*, MultiWaveExtras*, int, int);

//=============================================================================
// WAVEFRONT KERNEL LAUNCHERS
//=============================================================================

void renderer::launch::wavefront::launch_wavefront_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    wf_init_rays_kernel<<<grid_size, block_size>>>(
        ray_states, active_ray_count, width, height, grid
    );
}

void renderer::launch::wavefront::launch_wavefront_traverse(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid)
{
#if 0  // DISABLED: ray-level Morton sort -------------------------------------- measuring overhead vs benefit
    // Compact active rays and sort by macrocell Morton code.
    // This groups spatially nearby rays together so each TC batch
    // of 16 samples comes from the same 3D neighbourhood.
    const int* sorted_indices = nullptr;
    int active_count = 0;
    ray_coherence::compact_and_sort(ray_states, width * height, sorted_indices, active_count);

    if (active_count == 0) return;

    // Launch 1D over sorted active rays (no wasted threads on inactive pixels)
    constexpr int BLOCK = 128;
    dim3 block_1d(BLOCK);
    dim3 grid_1d((active_count + BLOCK - 1) / BLOCK);

    wf_traverse_kernel<<<grid_1d, block_1d>>>(
        ray_states, sample_coords, sample_ray_indices, sample_count,
        batch_capacity, width, height, grid,
        sorted_indices, active_count
    );
#else
    // Fallback: 2D pixel-grid launch -------------------------------------- inactive rays early-exit in kernel.
    // Eliminates 4 kernel launches + 1 CPU sync per iteration.
    dim3 block_2d(16, 8);  // 128 threads
    dim3 grid_2d((width  + block_2d.x - 1) / block_2d.x,
                 (height + block_2d.y - 1) / block_2d.y);

    wf_traverse_kernel<<<grid_2d, block_2d>>>(
        ray_states, sample_coords, sample_ray_indices, sample_count,
        batch_capacity, width, height, grid,
        nullptr, 0  // null sorted_indices ----------------------------------------- kernel uses 2D pixel-grid mode
    );
#endif
}

void renderer::launch::wavefront::launch_wavefront_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    unified_finalize_kernel<FinalizeMode::SINGLE_HIT><<<grid_size, block_size>>>(
        framebuffer, ray_states, nullptr, width, height
    );
}

//=============================================================================
// MULTI-WAVEFRONT INIT / FINALIZE LAUNCHERS (shared kernels)
//=============================================================================

void renderer::launch::wavefront::launch_multiwave_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    wf_init_rays_kernel<<<grid_size, block_size>>>(
        ray_states, active_ray_count, width, height, grid
    );
}

void renderer::launch::wavefront::launch_multiwave_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    // Use unified finalize kernel with MIS_WEIGHTED mode
    unified_finalize_kernel<FinalizeMode::MIS_WEIGHTED><<<grid_size, block_size>>>(
        framebuffer, ray_states, mw_extras, width, height
    );
}

//=============================================================================
// WAVEFRONT SHADOW RAY KERNELS
//=============================================================================

/**
 * @brief Shadow init mode - determines how primary color is computed
 *
 * SINGLE_HIT: Primary color from state.sample via transfer function (wavefront tracker)
 * MIS_WEIGHTED: Primary color from MIS-weighted accumulation (multi-wavefront tracker)
 */
enum class ShadowInitMode {
    SINGLE_HIT,
    MIS_WEIGHTED
};

/**
 * @brief Initialize shadow rays from primary hit points
 *
 * For each pixel that had a primary hit:
 * 1. Computes and stores the primary color (mode-dependent)
 * 2. Constructs a shadow ray from hit point toward the point light
 * 3. Initializes DDA traversal for the shadow ray
 * 4. Marks the ray as active for shadow traversal
 *
 * For pixels without hits, stores had_primary_hit=false and active=false.
 * The existing wf_traverse_kernel + INR evaluate loop is reused for shadow rays.
 */
template<ShadowInitMode Mode>
__global__ void wf_shadow_init_kernel(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height,
    MacrocellGrid* grid_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int ray_idx = y * width + x;
    TraversalState& state = ray_states[ray_idx];

    bool had_volume_hit = false;
    float hitT = 0.0f;
    float primary_scalar = nanf("");

    if constexpr (Mode == ShadowInitMode::SINGLE_HIT) {
        if (!isnan(state.sample)) {
            had_volume_hit = true;
            primary_scalar = state.sample;
            // Reconstruct hitT from DDA state: t_world = range.x + t_grid / grid_dir_length
            float3 world_bounds_size = grid_ptr->bounds.max - grid_ptr->bounds.min;
            float3 world_to_grid_scale = make_float3(
                float(grid_ptr->dims.x) / world_bounds_size.x,
                float(grid_ptr->dims.y) / world_bounds_size.y,
                float(grid_ptr->dims.z) / world_bounds_size.z
            );
            float3 grid_dir = state.ray.direction * world_to_grid_scale;
            float grid_dir_length = length_f3(grid_dir);
            if (grid_dir_length > 1e-8f) {
                hitT = state.ray.range.x + state.t_grid / grid_dir_length;
            }
        }
    } else {
        // MIS-weighted multi-wavefront
        MultiWaveExtras& extras = mw_extras[ray_idx];
        if (extras.mis_weight_sum > 1e-10f || !isnan(extras.best_hit_value)) {
            had_volume_hit = true;
            hitT = extras.best_hit_t;
            primary_scalar = extras.best_hit_value;
        }
    }

    float surfaceT = FLT_MAX;
    float3 surfaceN;
    bool surface_hit = !state.is_budget_skipped() &&
                       getSurfaceHitForPixel(ray_idx, surfaceT, surfaceN);
    bool primary_is_surface = !had_volume_hit &&
                              surface_hit &&
                              !(launchParams.enablePointLight && state.is_light_hit());
    if (primary_is_surface) {
        hitT = surfaceT;
    }

    bool had_hit = had_volume_hit || primary_is_surface;

    // Store primary results
    state.set_had_primary_hit(had_hit);

    // Reprojection: store world-space hit position BEFORE overwriting ray with shadow ray.
    // IMPORTANT: skip budget-skipped pixels — their reprojWorldPos from the
    // previous frame must be preserved so future reprojection can warp it.
    // Budget-skipped pixels have NaN sample (default ctor) → had_hit=false,
    // so without this guard we'd overwrite valid volume hits with w=0 misses.
    if (launchParams.enableReprojection && launchParams.reprojWorldPos &&
        !state.is_budget_skipped()) {
        if (had_hit && hitT > 0.0f && hitT < 1e19f) {
            float3 hp = state.ray.origin + hitT * state.ray.direction;
            reprojStoreHit(ray_idx, hp);
        } else {
            reprojStoreMiss(ray_idx);
        }
    }

    if (primary_is_surface) {
        state.ray.t = nanf("");
        state.sample = nanf("");
        state.set_active(false);
        return;
    }

    // Setup shadow ray if we had a primary hit and point light is enabled
    if (!had_hit || !launchParams.enablePointLight) {
        state.set_active(false);
        return;
    }

    // Construct shadow ray: from hit point toward the light
    float3 hit_point = state.ray.origin + hitT * state.ray.direction;
    float3 base_to_light = launchParams.pointLightPosition - hit_point;
    float base_light_dist = length_f3(base_to_light);
    if (base_light_dist <= kSurfaceShadowEps) {
        state.set_active(false);
        return;
    }
    float3 base_light_dir = base_to_light * (1.0f / base_light_dist);
    float3 shadow_origin = hit_point + base_light_dir * kSurfaceShadowEps;
    float3 to_light = launchParams.pointLightPosition - shadow_origin;
    float light_dist = length_f3(to_light);
    if (light_dist <= kSurfaceShadowEps) {
        state.set_active(false);
        return;
    }
    float3 light_dir = to_light * (1.0f / light_dist);

    Ray shadow_ray;
    shadow_ray.origin = shadow_origin;
    shadow_ray.direction = light_dir;
    shadow_ray.range = make_float2(0.0f, light_dist);
    shadow_ray.t = primary_scalar;

    state.ray = shadow_ray;
    state.t_grid = 0.0f;
    state.set_active(false);
    state.sample = nanf("");
    state.collision_product = randf(state.seed);

    // Intersect shadow ray with volume bounds
    float t_near, t_far;
    bool box_hit = grid_ptr && intersect_box(shadow_ray,
        launchParams.inrBounds->min, launchParams.inrBounds->max,
        t_near, t_far);

    if (!box_hit) {
        return;
    }

    t_near = fmaxf(t_near, 0.0f);
    t_far = fminf(t_far, light_dist);
    if (t_far <= t_near) {
        return;
    }
    shadow_ray.range = make_float2(t_near, t_far);
    shadow_ray.t = state.ray.t;
    state.ray = shadow_ray;

    // Setup DDA for shadow ray
    const MacrocellGrid& grid = *grid_ptr;
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );

    float3 grid_dir_unnormalized = shadow_ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);

    if (grid_dir_length <= 1e-8f) {
        state.set_active(false);
        return;
    }

    float3 grid_direction = grid_dir_unnormalized * (1.0f / grid_dir_length);
    float3 world_start = shadow_ray.origin + t_near * shadow_ray.direction;
    float3 grid_start = (world_start - grid.bounds.min) * world_to_grid_scale;
    float t_max_grid = (t_far - t_near) * grid_dir_length;

    dda::DDAState dda_state;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    if (!dda::dda_init(dda_state, grid_start, grid_direction, t_max_grid, gridSize)) {
        return;
    }

    // Reinitialize traversal state for shadow ray
    state.dda = dda_state;
    state.t_grid = 0.0f;
    state.set_active(true);
}

// Explicit template instantiation for shadow init kernel
template __global__ void wf_shadow_init_kernel<ShadowInitMode::SINGLE_HIT>(TraversalState*, MultiWaveExtras*, int, int, MacrocellGrid*);
template __global__ void wf_shadow_init_kernel<ShadowInitMode::MIS_WEIGHTED>(TraversalState*, MultiWaveExtras*, int, int, MacrocellGrid*);

/**
 * @brief Shadow finalize kernel - applies shadow shading and writes to framebuffer
 *
 * Uses the same shading calculation as the non-wavefront delta tracker:
 * If shadow ray hit: darken primary color by light intensity factor
 * If no shadow hit: keep primary color as-is
 *
 * Applies accumulation blending if enabled.
 */
__global__ void wf_shadow_finalize_kernel(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int ray_idx = y * width + x;
    const TraversalState& state = ray_states[ray_idx];

    // Ray budgeting: handle skipped pixels
    if (state.is_budget_skipped()) {
        if (launchParams.accumBuffer) {
            if (launchParams.enableReprojection || launchParams.rayBudgetMode == 0) {
                set_pixel(framebuffer, x, y, width, launchParams.accumBuffer[ray_idx]);
            } else {
                set_pixel(framebuffer, x, y, width, stbnGetDisplayColor(ray_idx));
            }
        }
        return;
    }

    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;

    if (state.is_had_primary_hit()) {
        if (isnan(state.ray.t)) {
            // Surface primary.  state.ray still holds the *primary* ray (it
            // wasn't overwritten with a shadow ray in this branch), so we can
            // re-fetch the hit point and shade with Lambertian + self-shadow.
            float surfT;
            float3 surfN;
            (void)getSurfaceHitForPixel(ray_idx, surfT, surfN);
            float3 hp = state.ray.origin + surfT * state.ray.direction;
            finalColor = shadeSurfaceAt(getSurfaceScene(), hp, surfN);
        } else {
            // Check if shadow ray found a hit (same as delta tracker shading)
            // Shadow hit is indicated by a non-NaN sample value after shadow traversal
            bool shadow_hit = !isnan(state.sample);
            shadow_hit = shadow_hit || surfaceOccludesLight(state.ray);

            // Recompute primary volume color from scalar stashed in ray.t during shadow_init.
            float4 color = applyTransferFunction(state.ray.t);
            color.w = 1.0f;
            calculateAttenuation(color, shadow_hit);
            finalColor = color;
        }
    } else {
        finalColor = (launchParams.enablePointLight && state.is_light_hit())
            ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
            : bg;
    }

    // Reprojection was moved to shadow_init (before ray overwrite) — no work needed here

    // Mode-dependent post-render: divergence vs STBN accumulation
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetMode == 1
        && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else if (launchParams.enableRayBudgeting &&
             (launchParams.rayBudgetMode == 2 || launchParams.rayBudgetMode == 3)
             && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        // Weighted/Quantile STBN: divergence + STBN accumulation
        bool updateDivergence =
            (launchParams.rayBudgetMode != 3) ||
            (launchParams.stbnAdaptivity > 1e-6f &&
             ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u));
        if (updateDivergence) {
            rayBudgetComputeDivergence(finalColor, ray_idx);
        }
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else
    {
        // Compute divergence BEFORE accumulation blend
        float divergence = rayBudgetComputeDivergence(finalColor, ray_idx);

        // Apply accumulation blending if enabled
        if (launchParams.enableAccumulation && launchParams.accumBuffer && launchParams.accumID > 0) {
            int accum_idx = y * width + x;
            float4 accum_color = launchParams.accumBuffer[accum_idx];

            float weight_new = 1.0f / (float)(launchParams.accumID + 1);
            float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);

            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;

            launchParams.accumBuffer[accum_idx] = finalColor;
        }
        else if (launchParams.enableAccumulation && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }

        // Ray budgeting: assign skip countdown based on divergence percentile
        rayBudgetAssignSkip(ray_idx, divergence);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

//=============================================================================
// SHADOW KERNEL LAUNCHERS
//=============================================================================

void renderer::launch::wavefront::launch_wavefront_shadow_init_single(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    wf_shadow_init_kernel<ShadowInitMode::SINGLE_HIT><<<grid_size, block_size>>>(
        ray_states, nullptr, width, height, grid
    );
}

void renderer::launch::wavefront::launch_wavefront_shadow_init_mis(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    wf_shadow_init_kernel<ShadowInitMode::MIS_WEIGHTED><<<grid_size, block_size>>>(
        ray_states, mw_extras, width, height, grid
    );
}

void renderer::launch::wavefront::launch_wavefront_shadow_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    wf_shadow_finalize_kernel<<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}

//=============================================================================
// LAZY CACHE CLEAR KERNEL
//=============================================================================

__global__ void clear_lazy_cache_kernel(cudaSurfaceObject_t cache, uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    // Write NaN to indicate uninitialized/invalid cache entry
    float nan_val = __int_as_float(0x7FC00000);  // Quiet NaN
    surf3Dwrite(nan_val, cache, x * sizeof(float), y, z);
}

void renderer::launch::cache::launch_clear_lazy_cache(cudaSurfaceObject_t cache, uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );

    clear_lazy_cache_kernel<<<grid_size, block_size>>>(cache, dims);
    // Note: No cudaDeviceSynchronize() - let it run async
}

//=============================================================================
// TEMPORAL CACHE CLEAR KERNEL (float2: value, time)
//=============================================================================

__global__ void clear_temporal_cache_kernel(cudaSurfaceObject_t cache, uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    float nan_val = __int_as_float(0x7FC00000);  // Quiet NaN
    float2 init_val = make_float2(nan_val, 0.0f);
    surf3Dwrite(init_val, cache, x * sizeof(float2), y, z);
}

void renderer::launch::cache::launch_clear_temporal_cache(cudaSurfaceObject_t cache, uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );

    clear_temporal_cache_kernel<<<grid_size, block_size>>>(cache, dims);
}

//=============================================================================
// ACCUMULATION CACHE CLEAR KERNEL (float + uint: sum, count)
//=============================================================================

__global__ void clear_accumulation_cache_kernel(
    cudaSurfaceObject_t value_cache,
    cudaSurfaceObject_t counter_cache,
    uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    // Reset value to 0.0f and counter to 0u
    surf3Dwrite(0.0f, value_cache, x * sizeof(float), y, z);
    surf3Dwrite(0u, counter_cache, x * sizeof(unsigned int), y, z);
}

void renderer::launch::cache::launch_clear_accumulation_cache(
    cudaSurfaceObject_t value_cache,
    cudaSurfaceObject_t counter_cache,
    uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );

    clear_accumulation_cache_kernel<<<grid_size, block_size>>>(value_cache, counter_cache, dims);
}

//=============================================================================
// RESERVOIR CACHE CLEAR KERNEL (float4: value, W_sum, w_selected, M)
//=============================================================================

/**
 * @brief Reset all reservoir voxels to empty state (M = 0).
 *
 * Writing all-zeros sets M = 0.0f which the device-side hasValidSample()
 * test treats as "empty", causing a full INR evaluation on next access.
 */
__global__ void clear_reservoir_cache_kernel(cudaSurfaceObject_t cache, uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    float4 empty = make_float4(0.0f, 0.0f, 0.0f, 0.0f);  // M (.w) = 0 ----------------------------------------- empty
    surf3Dwrite(empty, cache, x * sizeof(float4), y, z);
}

void renderer::launch::cache::launch_clear_reservoir_cache(cudaSurfaceObject_t cache, uint3 dims)
{
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );

    clear_reservoir_cache_kernel<<<grid_size, block_size>>>(cache, dims);
}
