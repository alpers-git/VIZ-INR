/**
 * @file standard_kernels.cu
 * @brief Standard (non-wavefront) renderer kernels.
 *
 * Contains render_kernel (ray marching / delta tracking / macrocell visualizer)
 * and scale_framebuffer_kernel.  These kernels use FCNNModelDevice (scalar,
 * one sample per thread) -------------------------------------- they do NOT need the WMMA / tensor-core pipeline.
 *
 * Kept in a separate translation unit so it compiles WITHOUT including
 * fcnn_model_tc.cuh / wmma_linear.cuh.  This file compiles in parallel
 * with renderer.cu (which has the WMMA-heavy wavefront/batched kernels),
 * cutting the wall-clock build time roughly in half for clean builds and
 * dramatically improving incremental build times.
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "launch/standard_launch.h"
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "core/launch_parameters.h"
#include "inr/fcnn_model.cuh"   // scalar model only -------------------------------------- NO wmma_linear.cuh pulled in
#include "inr/siren_model.cuh"  // scalar SIREN model (also WMMA-free) for SIREN dispatch
#include "inr/coordnet_model.cuh" // scalar CoordNet model (WMMA-free) for CoordNet dispatch
#include "core/renderer.h"
#include "accel/macrocell_grid.cuh"
#include "dda.h"
#include "sampler.cuh"
#include "surface/surface_bvh.cuh"

// launchParams is DEFINED in renderer.cu.  Declare it extern here so device
// code in this TU can access the same constant-memory symbol.
extern __constant__ LaunchParameters launchParams;

// Include shared device helpers AFTER launchParams is declared.
#include "renderer_device_helpers.cuh"

// kLightMarkerRadius, kLightMarkerColor*, and DefaultINRModel are defined in
// renderer_device_helpers.cuh (already included above).

// Surface helpers (mirrors the equivalent functions in wavefront_kernels.cu)
constexpr float kSurfaceShadowEps = 1e-4f;

static __device__ __forceinline__
const surface::SurfaceScene* getSurfaceScene()
{
    return reinterpret_cast<const surface::SurfaceScene*>(launchParams.surfaceScene);
}

static __device__ __forceinline__
float4 shadeSurfaceAt(const surface::SurfaceScene* scene, float3 hit_point, float3 normal)
{
    if (!scene) return make_float4(0.70f, 0.70f, 0.70f, 1.0f);
    float3 base = scene->diffuse_color;
    if (!launchParams.enablePointLight)
        return make_float4(base.x, base.y, base.z, 1.0f);
    float3 to_light = launchParams.pointLightPosition - hit_point;
    float  light_dist = length_f3(to_light);
    if (light_dist <= kSurfaceShadowEps * 2.0f)
        return make_float4(base.x, base.y, base.z, 1.0f);
    float3 light_dir = to_light * (1.0f / light_dist);
    float  NdotL     = fmaxf(dot(normal, light_dir), 0.0f);
    bool occluded = surface::surface_any_hit(scene,
        hit_point + light_dir * kSurfaceShadowEps, light_dir,
        0.0f, light_dist - kSurfaceShadowEps);
    float intensity     = launchParams.pointLightIntensity;
    float ambient       = launchParams.ambientTerm;
    float diffuse_term  = (occluded ? 0.0f : 1.0f) * NdotL * intensity * (1.0f - ambient);
    float3 c = make_float3(
        base.x * (ambient + diffuse_term),
        base.y * (ambient + diffuse_term),
        base.z * (ambient + diffuse_term));
    return make_float4(c.x, c.y, c.z, 1.0f);
}

//=============================================================================
// RENDERING STRATEGY IMPLEMENTATIONS
//=============================================================================

template<typename INRModel, typename Sampler>
__device__ void ray_march_impl(const Ray &ray, float dt, float2 range,
    Sampler sampler, RayPayload &payload)
{
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
    // Derive the step budget from the actual marching interval so fine-dt
    // models (e.g. SIREN, dt ~ 0.003) still cross the whole volume instead of
    // dying after a fixed 50 steps and dropping the far side of the volume.
    // Capped to bound worst-case cost; early alpha termination usually stops
    // well before the cap in dense regions.
    constexpr int kMaxMarchSteps = 2048;
    const int max_steps = max(1, min(kMaxMarchSteps,
                                     (int)ceilf((range.y - range.x) / dt)));
    const float timeStep = launchParams.timeStep;

    int step_count = 0;
    while (t < range.y && step_count < max_steps)
    {
        float3 sample_pos = ray.origin + t * ray.direction;
        float value = sampler.sample(make_float4(sample_pos.x, sample_pos.y, sample_pos.z, timeStep));

        float4 sample_color = applyTransferFunction(value);
        sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);

        accumulated_color = over(accumulated_color, sample_color);

        if (accumulated_color.w >= EARLY_TERMINATION_ALPHA)
        {
            accumulated_color.w = 1.0f;
            break;
        }

        t += dt;
        step_count++;
    }
    payload.color = accumulated_color;
    payload.hit   = (accumulated_color.w > 0.0f);
    payload.hitT  = t;
}

template<CacheStrategy Cache, typename INRModel>
__device__ void ray_march(const Ray &ray, float dt, float2 range,
    unsigned int &seed, RayPayload &payload)
{
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);

    // Stochastic sub-step entry offset: breaks up the fixed depth grid that
    // otherwise produces ringing/banding on high-frequency INRs.  The TEA seed
    // includes frameID, so the offset decorrelates per frame and temporal
    // accumulation averages the resulting noise into a smooth result.
    range.x += randf(seed) * dt;

    if constexpr (Cache == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        AccumulationCacheMem* d_cache = reinterpret_cast<AccumulationCacheMem*>(launchParams.accumulationCache);
        auto sampler = makeAccumulationSampler(model, d_cache, seed);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else {
        auto sampler = makeDirectSampler(model);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    }
}

template<typename INRModel, typename Sampler>
__device__ void delta_tracking_impl(
    const Ray &ray, float dt, float2 range,
    MacrocellGrid* grid_ptr, unsigned int &seed,
    Sampler sampler, RayPayload &payload)
{
    payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    payload.hit   = false;
    payload.hitT  = range.y;
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return;

    const MacrocellGrid& grid = *grid_ptr;
    const float3 bounds_min = grid.bounds.min;
    const float3 bounds_max = grid.bounds.max;
    const uint3 dims = grid.dims;
    const float timeStep = launchParams.timeStep;

    const float3 world_bounds_size = bounds_max - bounds_min;
    const float3 world_to_grid_scale = make_float3(
        float(dims.x) / world_bounds_size.x,
        float(dims.y) / world_bounds_size.y,
        float(dims.z) / world_bounds_size.z
    );

    const float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    const float grid_dir_length = length_f3(grid_dir_unnormalized);

    if (grid_dir_length <= 1e-8f) {
        payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        payload.hit   = false;
        return;
    }

    const float inv_grid_dir_length = 1.0f / grid_dir_length;
    const float3 grid_direction  = grid_dir_unnormalized * inv_grid_dir_length;
    const float  world_per_grid  = inv_grid_dir_length;

    const float  range_min    = range.x;
    const float  range_max    = range.y;
    const float3 ray_origin    = ray.origin;
    const float3 ray_direction = ray.direction;
    const int dims_x = (int)dims.x;
    const int dims_y = (int)dims.y;
    const int dims_z = (int)dims.z;

    auto process_cell = [&seed, &payload, &grid, &sampler,
                         dims_x, dims_y, dims_z, dt, grid_dir_length,
                         range_min, range_max, world_per_grid,
                         ray_origin, ray_direction, timeStep]
                        (int3 cellIdx, float cell_t0_grid, float cell_t1_grid) -> bool {
        if (cellIdx.x < 0 || cellIdx.x >= dims_x ||
            cellIdx.y < 0 || cellIdx.y >= dims_y ||
            cellIdx.z < 0 || cellIdx.z >= dims_z)
            return true;

        const float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        if (majorant < 1e-6f) return true;

        const float inv_majorant    = 1.0f / majorant;
        const int cell_linear_idx   = grid.getIndex(cellIdx.x, cellIdx.y, cellIdx.z);

        float t_grid = cell_t0_grid;
        while (t_grid < cell_t1_grid) {
            const float u = randf(seed);
            const float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
            t_grid += step_grid;
            if (t_grid >= cell_t1_grid) break;

            const float t_world = range_min + t_grid * world_per_grid;
            if (t_world >= range_max) return false;

            const float3 world_pos = ray_origin + t_world * ray_direction;
            const float scalar = sampler.sample(
                make_float4(world_pos.x, world_pos.y, world_pos.z, timeStep));

            float2 current_minmax = grid.d_minmax[cell_linear_idx];
            if (scalar < current_minmax.x || scalar > current_minmax.y) {
                grid.d_minmax[cell_linear_idx] = make_float2(
                    fminf(current_minmax.x, scalar),
                    fmaxf(current_minmax.y, scalar)
                );
                if (grid.d_correction_count)
                    atomicAdd(grid.d_correction_count, 1u);
            }
            if (grid.d_ev) {
                constexpr float EV_ALPHA = 0.1f;
                // Center-weighted EMA: samples near cell center have more influence
                float3 wbs = grid.bounds.max - grid.bounds.min;
                float fx = (world_pos.x - grid.bounds.min.x) / wbs.x * grid.dims.x - cellIdx.x;
                float fy = (world_pos.y - grid.bounds.min.y) / wbs.y * grid.dims.y - cellIdx.y;
                float fz = (world_pos.z - grid.bounds.min.z) / wbs.z * grid.dims.z - cellIdx.z;
                float center_w = (1.0f - 2.0f * fabsf(fx - 0.5f))
                               * (1.0f - 2.0f * fabsf(fy - 0.5f))
                               * (1.0f - 2.0f * fabsf(fz - 0.5f));
                float alpha = EV_ALPHA * fmaxf(center_w, 0.01f);
                float old_ev = grid.d_ev[cell_linear_idx];
                grid.d_ev[cell_linear_idx] = old_ev + alpha * (scalar - old_ev);
            }

            const float4 sample_color = applyTransferFunction(scalar);
            const float collision_test = randf(seed);
            if (collision_test < sample_color.w * inv_majorant) {
                payload.color = sample_color;
                payload.hit   = true;
                payload.hitT  = t_world;
                payload.color.w = 1.0f;
                return false;
            }
        }
        return true;
    };

    const float3 world_start = ray_origin + range_min * ray_direction;
    const float3 grid_start  = (world_start - bounds_min) * world_to_grid_scale;
    const float  t_max_grid  = (range_max - range_min) * grid_dir_length;
    const dda::uint3_dda grid_dims_struct = {dims.x, dims.y, dims.z};

    dda::dda3(grid_start, grid_direction, t_max_grid, grid_dims_struct, process_cell, false);
}

template<CacheStrategy Cache, typename INRModel>
__device__ void delta_tracking(const Ray &ray, float dt, float2 range,
    MacrocellGrid* grid_ptr, unsigned int &seed, RayPayload &payload)
{
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);

    if constexpr (Cache == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        AccumulationCacheMem* d_cache = reinterpret_cast<AccumulationCacheMem*>(launchParams.accumulationCache);
        auto sampler = makeAccumulationSampler(model, d_cache, seed);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else {
        auto sampler = makeDirectSampler(model);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    }
}

__device__ void visualize_macrocells(const Ray &ray, float dt, float2 range,
    MacrocellGrid* grid_ptr, unsigned int &seed, RayPayload &payload)
{
    payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    payload.hit   = false;
    payload.hitT  = range.y;
    if (!grid_ptr || !grid_ptr->d_majorants_texture) return;

    const MacrocellGrid& grid = *grid_ptr;
    const float3 bounds_min = grid.bounds.min;
    const float3 bounds_max = grid.bounds.max;
    const uint3 dims = grid.dims;

    const float3 world_bounds_size = bounds_max - bounds_min;
    const float3 world_to_grid_scale = make_float3(
        float(dims.x) / world_bounds_size.x,
        float(dims.y) / world_bounds_size.y,
        float(dims.z) / world_bounds_size.z
    );

    const float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    const float  grid_dir_length = length_f3(grid_dir_unnormalized);
    if (grid_dir_length <= 1e-8f) return;

    const float  inv_grid_dir_length = 1.0f / grid_dir_length;
    const float3 grid_direction      = grid_dir_unnormalized * inv_grid_dir_length;

    const int dims_x = (int)dims.x;
    const int dims_y = (int)dims.y;
    const int dims_z = (int)dims.z;

    const float hThresh = launchParams.macrocellHomogeneityThreshold;
    const float falloff = launchParams.homogeneityStochasticFalloff;
    const float dcStart = launchParams.distanceCullStart;
    const float dcBias  = launchParams.distanceCullBias;

    auto process_cell = [&](int3 cellIdx, float t_grid_enter, float) -> bool {
        if (cellIdx.x < 0 || cellIdx.x >= dims_x ||
            cellIdx.y < 0 || cellIdx.y >= dims_y ||
            cellIdx.z < 0 || cellIdx.z >= dims_z)
            return true;
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        float4 c;
        bool homog_culled = false;
        if (hThresh > 0.0f) {
            float2 mm = grid.getMinMax(cellIdx.x, cellIdx.y, cellIdx.z);
            float range = mm.y - mm.x;
            if (range < hThresh) {
                c = make_float4(1.0f, 0.0f, 0.0f, majorant);       // hard skip: red
                homog_culled = true;
            } else if (falloff > 0.0f && range < hThresh + falloff) {
                c = make_float4(1.0f, 0.5f, 0.0f, majorant);       // stochastic zone: orange
                homog_culled = true;
            }
        }
        if (!homog_culled && dcStart > 0.0f) {
            float t_world = range.x + t_grid_enter * inv_grid_dir_length;
            float effective_start = dcStart * (1.0f - dcBias);
            if (t_world > effective_start) {
                float p_skip = fminf((t_world - effective_start) / dcStart, 1.0f);
                // Blend blue intensity with skip probability
                c = make_float4(0.3f, 0.5f, 1.0f, majorant * p_skip + majorant * (1.0f - p_skip));  // blue
            } else {
                c = make_float4(1.0f, 1.0f, 1.0f, majorant);       // full INR: white
            }
        } else if (!homog_culled) {
            c = make_float4(1.0f, 1.0f, 1.0f, majorant);           // full INR: white
        }
        payload.color = over(payload.color, c);
        payload.hit   = true;
        return true;
    };

    const float  range_min    = range.x;
    const float  range_max    = range.y;
    const float3 world_start  = ray.origin + range_min * ray.direction;
    const float3 grid_start   = (world_start - bounds_min) * world_to_grid_scale;
    const float  t_max_grid   = (range_max - range_min) * grid_dir_length;
    const dda::uint3_dda grid_dims_struct = {dims.x, dims.y, dims.z};

    dda::dda3(grid_start, grid_direction, t_max_grid, grid_dims_struct, process_cell, false);
}

//=============================================================================
// RENDER KERNEL
//=============================================================================

template<RenderStrategy Strategy, CacheStrategy Cache, typename INRModel>
__global__ __launch_bounds__(256)
void render_kernel(unsigned char *framebuffer, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int pixel_idx = y * width + x;

    // Ray budgeting: check whether this pixel should be skipped this frame
    // forceFullFrame bypasses all skip logic (scene parameter change)
    if (launchParams.enableRayBudgeting && !launchParams.forceFullFrame)
    {
        if (launchParams.rayBudgetMode == 1) {
            // STBN Thresholding: active from frame 0 (no baseline needed)
            if (!stbnShouldRender(x, y, launchParams.frameID)) {
                if (launchParams.accumBuffer) {
                    float4 display = launchParams.enableReprojection
                        ? launchParams.accumBuffer[pixel_idx]
                        : stbnGetDisplayColor(pixel_idx);
                    set_pixel(framebuffer, x, y, width, display);
                }
                return;
            }
        } else if (launchParams.rayBudgetMode == 2) {
            // Variance-weighted STBN + anti-starvation
            if (!stbnAntiStarvation(
                    stbnShouldRenderWeighted(x, y, launchParams.frameID, pixel_idx), pixel_idx)) {
                if (launchParams.accumBuffer) {
                    float4 display = launchParams.enableReprojection
                        ? launchParams.accumBuffer[pixel_idx]
                        : stbnGetDisplayColor(pixel_idx);
                    set_pixel(framebuffer, x, y, width, display);
                }
                return;
            }
        } else if (launchParams.rayBudgetMode == 3) {
            // Variance-Quantile STBN + anti-starvation
            if (!stbnAntiStarvation(
                    stbnShouldRenderQuantile(x, y, launchParams.frameID, pixel_idx), pixel_idx)) {
                if (launchParams.accumBuffer) {
                    float4 display = launchParams.enableReprojection
                        ? launchParams.accumBuffer[pixel_idx]
                        : stbnGetDisplayColor(pixel_idx);
                    set_pixel(framebuffer, x, y, width, display);
                }
                return;
            }
        } else if ((launchParams.accumID > 0 || launchParams.budgetDivergenceReprojected) &&
                   launchParams.rayBudgetBuffer && launchParams.accumBuffer) {
            // Variance Thresholding mode: needs baseline or reprojected data
            unsigned char skip = launchParams.rayBudgetBuffer[pixel_idx];
            if (skip > 0) {
                launchParams.rayBudgetBuffer[pixel_idx] = skip - 1;
                set_pixel(framebuffer, x, y, width, launchParams.accumBuffer[pixel_idx]);
                return;
            }
        }
    }

    rayBudgetRecordPrimaryLaunch(pixel_idx);

    uint2 pixel_id   = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);

    // TEA hash for proper frame-to-frame decorrelation (avoids macrocell grid artifacts)
    unsigned int seed = seed_tea(pixel_id.y * resolution.x + pixel_id.x, launchParams.frameID);

    float2 jitter = make_float2(randf(seed), randf(seed));

    const Camera &camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);

    float3 box_min  = launchParams.inrBounds->min;
    float3 box_max  = launchParams.inrBounds->max;
    float3 bgColor  = launchParams.backgroundColor;
    float  dt       = launchParams.dt;

    float t_light = 0.0f;
    bool light_hit = launchParams.enablePointLight &&
                     intersect_sphere(ray, launchParams.pointLightPosition, kLightMarkerRadius, t_light);

    // Surface BVH intersection (marcher only; wavefront does this in wf_init_rays_kernel)
    float surf_t = FLT_MAX;
    float3 surf_n = make_float3(0.0f, 0.0f, 0.0f);
    bool surface_hit = false;
    if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
        if (launchParams.surfaceScene)
            surface_hit = surface::surface_closest_hit(getSurfaceScene(),
                ray.origin, ray.direction, 0.0f, FLT_MAX, surf_t, surf_n);
        // Surface in front of the light sphere hides the light marker
        if (surface_hit && light_hit && surf_t < t_light)
            light_hit = false;
    }

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);

    float4 finalColor = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    RayPayload payload;
    payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    payload.hit   = false;
    payload.hitT  = 0.0f;
    bool march_done = false;
    if (hit)
    {
        t_near = fmaxf(t_near, 0.0f);
        float primary_t_near = t_near;

        // Marcher: surface entirely in front of the volume near plane → shade it, skip marching
        if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
            if (surface_hit && surf_t <= t_near) {
                float3 hp = ray.origin + surf_t * ray.direction;
                finalColor = shadeSurfaceAt(getSurfaceScene(), hp, surf_n);
                march_done = true;
            }
        }

        if (!march_done) {
            if (light_hit) {
                t_far = fminf(t_far, t_light);
                if (t_far <= t_near) {
                    set_pixel(framebuffer, x, y, width,
                        make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f));
                    return;
                }
            }

            // Marcher: clamp far bound at surface so marching stops at the mesh
            float march_far = t_far;
            if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
                if (surface_hit) march_far = fminf(t_far, surf_t);
            }

            if constexpr (Strategy == RenderStrategy::RAY_MARCHER)
                ray_march<Cache, INRModel>(ray, dt, make_float2(t_near, march_far), seed, payload);
            else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER)
                delta_tracking<Cache, INRModel>(ray, dt, make_float2(t_near, t_far),
                    launchParams.macrocellGrid, seed, payload);
            else if constexpr (Strategy == RenderStrategy::MAJORANT_VISUALIZER)
                visualize_macrocells(ray, dt, make_float2(t_near, t_far),
                    launchParams.macrocellGrid, seed, payload);

            if (launchParams.enablePointLight && payload.color.w > 0.0f)
            {
                Ray shadow_ray;
                shadow_ray.origin    = ray.origin + payload.hitT * ray.direction;
                shadow_ray.direction = normalize(launchParams.pointLightPosition - shadow_ray.origin);
                RayPayload shadow_payload;
                intersect_box(shadow_ray, box_min, box_max, t_near, t_far);
                t_near = fmaxf(t_near, 0.0f);

                if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
                    // Check if the surface mesh occludes the light from the volume hit point
                    bool surf_shadow = false;
                    if (launchParams.surfaceScene) {
                        float light_dist = length_f3(launchParams.pointLightPosition - shadow_ray.origin);
                        surf_shadow = surface::surface_any_hit(getSurfaceScene(),
                            shadow_ray.origin, shadow_ray.direction,
                            kSurfaceShadowEps, light_dist - kSurfaceShadowEps);
                    }
                    ray_march<Cache, INRModel>(shadow_ray, dt, make_float2(t_near, t_far), seed, shadow_payload);
                    bool in_shadow = shadow_payload.hit || surf_shadow;
                    if (!in_shadow) {
                        payload.color.x = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity * payload.color.x + 0.1f;
                        payload.color.y = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity * payload.color.y + 0.1f;
                        payload.color.z = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity * payload.color.z + 0.1f;
                    } else {
                        payload.color.x *= 0.1f;
                        payload.color.y *= 0.1f;
                        payload.color.z *= 0.1f;
                    }
                } else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
                    delta_tracking<Cache, INRModel>(shadow_ray, dt,
                        make_float2(t_near, t_far), launchParams.macrocellGrid, seed, shadow_payload);
                    calculateAttenuation(payload.color, shadow_payload.hit);
                } else if constexpr (Strategy == RenderStrategy::MAJORANT_VISUALIZER) {
                    visualize_macrocells(shadow_ray, dt,
                        make_float2(t_near, t_far), launchParams.macrocellGrid, seed, shadow_payload);
                }
            }

            // Marcher: surface within or behind the volume acts as the compositing background
            float4 backColor = finalColor;
            if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
                if (surface_hit && surf_t > primary_t_near) {
                    float3 hp = ray.origin + surf_t * ray.direction;
                    backColor = shadeSurfaceAt(getSurfaceScene(), hp, surf_n);
                }
            }
            finalColor = over(payload.color, backColor);
        }
    }
    else if (light_hit)
    {
        finalColor = make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f);
    }
    else if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
        // Volume AABB not hit but surface may still be visible
        if (surface_hit) {
            float3 hp = ray.origin + surf_t * ray.direction;
            finalColor = shadeSurfaceAt(getSurfaceScene(), hp, surf_n);
        }
    }

    // Store world-space hit position for temporal reprojection (rendered pixels only)
    if (launchParams.enableReprojection && launchParams.reprojWorldPos) {
        if (hit && payload.hit && payload.hitT > 0.0f) {
            float3 hp = ray.origin + payload.hitT * ray.direction;
            reprojStoreHit(pixel_idx, hp);
        } else {
            reprojStoreMiss(pixel_idx);
        }
    }

    // Mode-dependent post-render: divergence vs STBN accumulation
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetMode == 1
        && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        // STBN Thresholding: accumulate into shared accumBuffer and display running mean
        stbnAccumulate(pixel_idx, finalColor);
        finalColor = stbnGetDisplayColor(pixel_idx);
    }
    else if (launchParams.enableRayBudgeting &&
             (launchParams.rayBudgetMode == 2 || launchParams.rayBudgetMode == 3)
             && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        // Weighted/Quantile STBN: compute divergence for next frame, then STBN-style accumulation.
        // Quantile mode updates divergence sparsely and reuses it between update frames.
        bool updateDivergence =
            (launchParams.rayBudgetMode != 3) ||
            (launchParams.stbnAdaptivity > 1e-6f &&
             ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u));
        if (updateDivergence) {
            rayBudgetComputeDivergence(finalColor, pixel_idx);
        }
        stbnAccumulate(pixel_idx, finalColor);
        finalColor = stbnGetDisplayColor(pixel_idx);
    }
    else
    {
        // Histogram mode (or budgeting disabled): divergence + standard accumulation
        float divergence = rayBudgetComputeDivergence(finalColor, pixel_idx);

        if (launchParams.enableAccumulation && launchParams.accumBuffer && launchParams.accumID > 0)
        {
            int accum_idx    = y * width + x;
            float4 accum_color = launchParams.accumBuffer[accum_idx];
            const float weight_new = 1.0f / (float)(launchParams.accumID + 1);
            const float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);
            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }
        else if (launchParams.enableAccumulation && launchParams.accumBuffer)
        {
            launchParams.accumBuffer[y * width + x] = finalColor;
        }

        // Ray budgeting: assign skip countdown based on divergence percentile
        rayBudgetAssignSkip(pixel_idx, divergence);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

//=============================================================================
// FRAMEBUFFER SCALING
//=============================================================================

__global__ void scale_framebuffer_kernel(unsigned char *src, unsigned char *dst,
                                         int src_width, int src_height,
                                         int dst_width, int dst_height)
{
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_width || dst_y >= dst_height) return;

    float scale_x = (float)src_width  / (float)dst_width;
    float scale_y = (float)src_height / (float)dst_height;
    int src_x = min((int)(dst_x * scale_x), src_width  - 1);
    int src_y = min((int)(dst_y * scale_y), src_height - 1);

    int src_idx = (src_y * src_width  + src_x) * 4;
    int dst_idx = (dst_y * dst_width  + dst_x) * 4;
    dst[dst_idx + 0] = src[src_idx + 0];
    dst[dst_idx + 1] = src[src_idx + 1];
    dst[dst_idx + 2] = src[src_idx + 2];
    dst[dst_idx + 3] = src[src_idx + 3];
}

//=============================================================================
// EXPLICIT INSTANTIATIONS
//=============================================================================

template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::NONE,        DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::LAZY,        DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::TSS,         DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::ACCUMULATION,DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::NONE,        DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::LAZY,        DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::TSS,         DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::ACCUMULATION,DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE,   DefaultINRModel>(unsigned char*, int, int);

// SIREN scalar instantiations (selected at runtime when inrModelType is a SIREN
// variant).  Mirrors the FCNN/DefaultINRModel set above.
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::NONE,        neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::LAZY,        neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::TSS,         neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::ACCUMULATION,neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::NONE,        neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::LAZY,        neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::TSS,         neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::ACCUMULATION,neural::SIRENModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE,   neural::SIRENModelDevice>(unsigned char*, int, int);

// CoordNet scalar instantiations (selected when inrModelType == COORDNET_SCALAR).
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::NONE,        neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::LAZY,        neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::TSS,         neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER,    CacheStrategy::ACCUMULATION,neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::NONE,        neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::LAZY,        neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::TSS,         neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER,  CacheStrategy::ACCUMULATION,neural::CoordNetModelDevice>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE,   neural::CoordNetModelDevice>(unsigned char*, int, int);

//=============================================================================
// HOST LAUNCH FUNCTIONS
//=============================================================================

template<typename INRModel>
static void launch_render_impl(RenderStrategy strategy, CacheStrategy cache,
                               unsigned char* fb, int w, int h,
                               dim3 grid, dim3 block, MacrocellGrid* /*mc*/)
{
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER:
            switch (cache) {
                case CacheStrategy::TSS:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::TSS, INRModel><<<grid, block>>>(fb, w, h); break;
                case CacheStrategy::LAZY:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::LAZY, INRModel><<<grid, block>>>(fb, w, h); break;
                case CacheStrategy::ACCUMULATION:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::ACCUMULATION, INRModel><<<grid, block>>>(fb, w, h); break;
                default:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::NONE, INRModel><<<grid, block>>>(fb, w, h); break;
            }
            break;
        case RenderStrategy::DELTA_TRACKER:
            switch (cache) {
                case CacheStrategy::TSS:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::TSS, INRModel><<<grid, block>>>(fb, w, h); break;
                case CacheStrategy::LAZY:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::LAZY, INRModel><<<grid, block>>>(fb, w, h); break;
                case CacheStrategy::ACCUMULATION:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::ACCUMULATION, INRModel><<<grid, block>>>(fb, w, h); break;
                default:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::NONE, INRModel><<<grid, block>>>(fb, w, h); break;
            }
            break;
        case RenderStrategy::MAJORANT_VISUALIZER:
            render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE, INRModel><<<grid, block>>>(fb, w, h);
            break;
    }
}

void renderer::launch::standard::launch_render_2D(
    unsigned char *framebuffer, int width, int height,
    int strategy, int modelType, int cacheStrategy, MacrocellGrid* macrocellGrid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width  + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    if (strategy < 0 || strategy > 2) {
        printf("Invalid strategy: %d\n", strategy);
        return;
    }

    // The standard (scalar) kernels read launchParams.inrModel and reinterpret
    // it as the chosen INRModel type, so we must pick the type matching the
    // loaded model.  Both SIREN variants use the scalar SIRENModelDevice here
    // (the batched pointer is only consumed by the wavefront pipeline).
    const bool is_siren =
        (modelType == (int)neural::INRModelType::SIREN_SCALAR ||
         modelType == (int)neural::INRModelType::SIREN_BATCHED);
    const bool is_coordnet =
        (modelType == (int)neural::INRModelType::COORDNET_SCALAR ||
         modelType == (int)neural::INRModelType::COORDNET_BATCHED);

    if (is_coordnet) {
        launch_render_impl<neural::CoordNetModelDevice>(
            static_cast<RenderStrategy>(strategy),
            static_cast<CacheStrategy>(cacheStrategy),
            framebuffer, width, height, grid_size, block_size, macrocellGrid);
    } else if (is_siren) {
        launch_render_impl<neural::SIRENModelDevice>(
            static_cast<RenderStrategy>(strategy),
            static_cast<CacheStrategy>(cacheStrategy),
            framebuffer, width, height, grid_size, block_size, macrocellGrid);
    } else {
        launch_render_impl<DefaultINRModel>(
            static_cast<RenderStrategy>(strategy),
            static_cast<CacheStrategy>(cacheStrategy),
            framebuffer, width, height, grid_size, block_size, macrocellGrid);
    }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
}

void renderer::launch::standard::launch_scale_framebuffer(unsigned char *src, unsigned char *dst,
                                         int src_width, int src_height,
                                         int dst_width, int dst_height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((dst_width  + block_size.x - 1) / block_size.x,
                   (dst_height + block_size.y - 1) / block_size.y);

    scale_framebuffer_kernel<<<grid_size, block_size>>>(src, dst,
        src_width, src_height, dst_width, dst_height);
}
