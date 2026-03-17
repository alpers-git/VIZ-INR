/**
 * @file multiwave_kernels.cu
 * @brief Multi-wavefront traversal and sample-processing kernels.
 *
 * Split from renderer.cu to enable parallel compilation.  These kernels do NOT
 * require the heavy WMMA / tensor-core headers, significantly reducing compile
 * time for this translation unit.
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "launch/wavefront_launch.h"
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "core/launch_parameters.h"
#include "inr/fcnn_model.cuh"
#include "accel/macrocell_grid.cuh"
#include "dda.h"
#include "wavefront/wavefront_types.cuh"

// launchParams is DEFINED in renderer.cu -------------------------------------- declare extern here.
extern __constant__ LaunchParameters launchParams;

// Include headers that require launchParams to be declared/defined first.
#include "renderer_device_helpers.cuh"
#include "ray_coherence.cuh"  // uses morton_utils.cuh (lightweight, no CUB kernels)

//=============================================================================
// MULTI-WAVE EXTRAS INITIALIZATION
//=============================================================================

/**
 * @brief Initialize all MultiWaveExtras to their default-constructed values.
 *
 * Called once per frame before traversal. cudaMalloc leaves GPU memory
 * uninitialized, so we must explicitly set best_hit_value = NaN,
 * best_hit_t = 1e20f, and zero the persistent accumulators.
 * Miss rays (never active) never call extras.reset(), so without this
 * initialization they would have best_hit_value = 0.0f, incorrectly
 * triggering the TF fallback path in the finalize kernel.
 */
__global__ void mwf_init_extras_kernel(MultiWaveExtras* mw_extras, int count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    mw_extras[idx] = MultiWaveExtras();  // default ctor: NaN/1e20f/0 for all fields
}

void renderer::launch::wavefront::launch_init_mw_extras(MultiWaveExtras* mw_extras, int count)
{
    if (count <= 0) return;
    dim3 block(256);
    dim3 grid((count + 255) / 256);
    mwf_init_extras_kernel<<<grid, block>>>(mw_extras, count);
}

//=============================================================================
// MULTI-WAVEFRONT DELTA TRACKING KERNELS
// Note: Uses wf_init_rays_kernel (in renderer_wavefront.cu) for initialization.
// Multi-wave accumulators live in MultiWaveExtras (separate buffer, mw_extras).
//=============================================================================

/**
 * @brief Multi-wave traverse kernel - collect samples from multiple cells ahead
 *
 * Each ray generates up to numWaves samples from consecutive DDA cells per iteration.
 * All samples are batched for INR evaluation, then collision tests are performed.
 *
 * Key design for multi-sample acceptance:
 * - Ray continues traversing even after finding hits (does NOT terminate on first hit)
 * - MIS accumulators (mis_weight_sum, mis_weighted_color) persist across iterations
 * - Each hit contributes to the final weighted average via transmittance weighting
 * - Ray only terminates when it exits the volume or exceeds iteration limit
 */
__global__ __launch_bounds__(128)
void mwf_traverse_kernel(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid_ptr,
    const int* sorted_ray_indices,  // non-null -> 1D sorted mode
    int active_ray_count)
{
    int ray_idx;
    if (sorted_ray_indices) {
        int flat = blockIdx.x * blockDim.x + threadIdx.x;
        if (flat >= active_ray_count) return;
        ray_idx = sorted_ray_indices[flat];
    } else {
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
    const int numWaves = launchParams.numWaves;

    MultiWaveExtras& extras = mw_extras[ray_idx];

    // Compute coordinate conversion factors
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );

    // Compute grid direction and length
    float3 grid_dir_unnormalized = state.ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    float inv_grid_dir_length = 1.0f / grid_dir_length;
    float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};

    const float range_x = state.ray.range.x;
    const float range_y = state.ray.range.y;
    const float3 ray_origin = state.ray.origin;
    const float3 ray_direction = state.ray.direction;
    unsigned int& seed = state.seed;

    int samples_collected = 0;
    int steps = 0;
    constexpr int MAX_STEPS_PER_LAUNCH = 128;

    // Reset per-iteration bookkeeping; persistent accumulators are NOT reset
    extras.reset();

    // Lambda for multi-wave delta tracking
    auto process_cell = [&seed, &state, &extras, &steps, &samples_collected, &grid,
                         sample_coords, sample_ray_indices, sample_t_values,
                         sample_collision_products, sample_tau, sample_count,
                         dt, grid_dir_length, inv_grid_dir_length,
                         range_x, range_y, ray_origin, ray_direction,
                         timeStep, ray_idx, batch_capacity, numWaves]
                        (int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        constexpr int MAX_STEPS_PER_LAUNCH = 128;
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);

        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }

        const float inv_majorant = 1.0f / majorant;

        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                return dda::TraverseAction::PAUSE;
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

            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;

            float t_before = t_grid;
            t_grid += step_grid;

            if (t_grid >= cell_t1) {
                float clamped_advance = cell_t1 - t_before;
                extras.accumulated_tau += majorant * (clamped_advance * inv_grid_dir_length) * dt;
                break;
            }

            float step_world = step_grid * inv_grid_dir_length;
            extras.accumulated_tau += majorant * step_world * dt;

            float t_world = range_x + t_grid * inv_grid_dir_length;
            if (t_world >= range_y) {
                return dda::TraverseAction::STOP;
            }

            float3 sample_world_pos = ray_origin + t_world * ray_direction;
            float collision_product = randf(seed) * majorant;

            // Homogeneity culling: inline collision test without INR
            {
                float hThresh = launchParams.macrocellHomogeneityThreshold;
                if (hThresh > 0.0f) {
                    float2 mm = grid.getMinMax(cellIdx.x, cellIdx.y, cellIdx.z);
                    float range = mm.y - mm.x;
                    float falloff = launchParams.homogeneityStochasticFalloff;
                    bool skip = (range < hThresh);
                    if (!skip && falloff > 0.0f && range < hThresh + falloff) {
                        float p = (range - hThresh) / falloff;
                        skip = (randf(seed) > p);
                    }
                    if (skip) {
                        float scalar = launchParams.useExpectedValue
                            ? grid.getExpectedValue(cellIdx.x, cellIdx.y, cellIdx.z)
                            : (mm.x + mm.y) * 0.5f;
                        float4 color = applyTransferFunction(scalar);
                        if (collision_product < color.w) {
                            // Hit -------------------------------------- accumulate MIS weight inline
                            float eff_tau = fmaxf(extras.accumulated_tau, extras.resolved_tau);
                            float w = expf(-eff_tau);
                            atomicAdd(&extras.mis_weight_sum, w);
                            atomicAdd(&extras.mis_weighted_color.x, w * color.x);
                            atomicAdd(&extras.mis_weighted_color.y, w * color.y);
                            atomicAdd(&extras.mis_weighted_color.z, w * color.z);
                            if (t_world < extras.best_hit_t) {
                                extras.best_hit_t = t_world;
                                extras.best_hit_value = scalar;
                            }
                        }
                        continue;  // Null or hit -------------------------------------- continue collecting samples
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
                    if (collision_product < color.w) {
                        float eff_tau = fmaxf(extras.accumulated_tau, extras.resolved_tau);
                        float w = expf(-eff_tau);
                        atomicAdd(&extras.mis_weight_sum, w);
                        atomicAdd(&extras.mis_weighted_color.x, w * color.x);
                        atomicAdd(&extras.mis_weighted_color.y, w * color.y);
                        atomicAdd(&extras.mis_weighted_color.z, w * color.z);
                        if (t_world < extras.best_hit_t) {
                            extras.best_hit_t = t_world;
                            extras.best_hit_value = scalar;
                        }
                    }
                    continue;
                }
            }

            int sample_idx = atomicAdd(sample_count, 1);

            if (sample_idx < batch_capacity) {
                sample_coords[sample_idx] = make_float4(sample_world_pos.x, sample_world_pos.y, sample_world_pos.z, timeStep);
                sample_ray_indices[sample_idx] = ray_idx;
                sample_t_values[sample_idx] = t_world;
                sample_collision_products[sample_idx] = collision_product;
                sample_tau[sample_idx] = extras.accumulated_tau;

                samples_collected++;
                extras.num_pending_samples++;

                if (samples_collected >= numWaves) {
                    return dda::TraverseAction::PAUSE;
                }
            } else {
                // Buffer overflow - revert tau contribution
                extras.accumulated_tau -= majorant * step_world * dt;
                t_grid -= step_grid;
                atomicSub(sample_count, 1);
                return dda::TraverseAction::PAUSE;
            }
        }

        return dda::TraverseAction::CONTINUE;
    };

    // Run resumable DDA traversal
    dda::TraverseAction result = dda::dda3(
        state.dda, state.t_grid, grid_direction, gridSize, process_cell
    );

    if (result == dda::TraverseAction::STOP && samples_collected == 0) {
        state.set_active(false);  // Ray exited grid without any samples
    }
}

//=============================================================================
// MULTI-WAVEFRONT SAMPLE PROCESSING (MIS weighting)
//=============================================================================

/**
 * @brief Process evaluated samples with MIS weighting for multi-sample acceptance
 *
 * For each sample that passes the collision test (real scatter event), we compute
 * an MIS weight based on transmittance:
 *
 *   w_i = T(x_i) = exp(-tau_i)
 *
 * where tau_i is the accumulated optical depth to sample i along the ray.
 *
 * Unlike single-scattering delta tracking, this kernel does NOT terminate the ray
 * after finding a hit. Instead, it accumulates weighted color contributions from ALL
 * scatter events along the ray path. The final color is computed in finalize:
 *
 *   color = sum(w_i * c_i) / sum(w_i)
 */
__global__ void mwf_process_samples_kernel(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid_ptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;

    int ray_idx = sample_ray_indices[idx];
    MultiWaveExtras& extras = mw_extras[ray_idx];

    float scalar = sample_values[idx];
    float t_world = sample_t_values[idx];
    float collision_product = sample_collision_products[idx];
    float tau = sample_tau[idx];

    if (!grid_ptr) return;

    const MacrocellGrid& grid = *grid_ptr;
    float4 coord = sample_coords[idx];

    // Convert world position to grid cell for min/max statistics update
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    float3 normalized = (world_pos - grid.bounds.min);
    normalized.x /= world_bounds_size.x;
    normalized.y /= world_bounds_size.y;
    normalized.z /= world_bounds_size.z;

    int cellX = min(max(0, (int)(normalized.x * grid.dims.x)), (int)grid.dims.x - 1);
    int cellY = min(max(0, (int)(normalized.y * grid.dims.y)), (int)grid.dims.y - 1);
    int cellZ = min(max(0, (int)(normalized.z * grid.dims.z)), (int)grid.dims.z - 1);

    if (grid.d_minmax) {
        int cell_linear_idx = grid.getIndex(cellX, cellY, cellZ);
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
            float fx = normalized.x * grid.dims.x - cellX;
            float fy = normalized.y * grid.dims.y - cellY;
            float fz = normalized.z * grid.dims.z - cellZ;
            float center_w = (1.0f - 2.0f * fabsf(fx - 0.5f))
                           * (1.0f - 2.0f * fabsf(fy - 0.5f))
                           * (1.0f - 2.0f * fabsf(fz - 0.5f));
            float alpha = EV_ALPHA * fmaxf(center_w, 0.01f);
            float old_ev = grid.d_ev[cell_linear_idx];
            grid.d_ev[cell_linear_idx] = old_ev + alpha * (scalar - old_ev);
        }
    }

    float4 sample_color = applyTransferFunction(scalar);

    // Collision test: collision_product = rand * majorant, test product < alpha
    if (collision_product < sample_color.w) {
        // Hit! Compute MIS weight using resolved-front clamping
        float effective_tau = fmaxf(tau, extras.resolved_tau);
        float mis_weight = expf(-effective_tau);

        atomicAdd(&extras.mis_weight_sum, mis_weight);
        atomicAdd(&extras.mis_weighted_color.x, mis_weight * sample_color.x);
        atomicAdd(&extras.mis_weighted_color.y, mis_weight * sample_color.y);
        atomicAdd(&extras.mis_weighted_color.z, mis_weight * sample_color.z);

        // Track closest hit for fallback when MIS degenerates
        if (t_world < extras.best_hit_t) {
            extras.best_hit_t     = t_world;
            extras.best_hit_value = scalar;
        }
    }

    atomicSub(&extras.num_pending_samples, 1);
}

//=============================================================================
// RESOLVED FRONT UPDATE
//=============================================================================

/**
 * @brief Update resolved tau front for multi-wavefront tracking
 *
 * After each wavefront iteration:
 *   resolved_tau = max(resolved_tau, accumulated_tau)
 *
 * Ensures future samples cannot claim survival probability from unresolved regions.
 */
__global__ void mwf_update_resolved_front_kernel(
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
    if (!ray_states[ray_idx].is_active())
        return;

    MultiWaveExtras& extras = mw_extras[ray_idx];
    extras.resolved_tau = fmaxf(extras.resolved_tau, extras.accumulated_tau);
}

//=============================================================================
// MULTI-WAVEFRONT KERNEL LAUNCHERS
//=============================================================================

void renderer::launch::wavefront::launch_multiwave_traverse(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    int* sample_count,
    int batch_capacity,
    int num_waves,
    int width,
    int height,
    MacrocellGrid* grid)
{
    // Compact + sort active rays by macrocell Morton code
    const int* sorted_indices = nullptr;
    int active_count = 0;
    ray_coherence::compact_and_sort(ray_states, width * height, sorted_indices, active_count);

    if (active_count == 0) return;

    constexpr int BLOCK = 128;
    dim3 block_1d(BLOCK);
    dim3 grid_1d((active_count + BLOCK - 1) / BLOCK);

    mwf_traverse_kernel<<<grid_1d, block_1d>>>(
        ray_states, mw_extras,
        sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_products,
        sample_tau, sample_count,
        batch_capacity, width, height, grid,
        sorted_indices, active_count
    );
}

void renderer::launch::wavefront::launch_multiwave_process_samples(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid)
{
    if (sample_count <= 0) return;

    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);

    mwf_process_samples_kernel<<<grid_size, block_size>>>(
        ray_states, mw_extras,
        sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_products,
        sample_tau, sample_values,
        sample_count, grid
    );
}

void renderer::launch::wavefront::launch_multiwave_update_resolved_front(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    mwf_update_resolved_front_kernel<<<grid_size, block_size>>>(
        ray_states, mw_extras, width, height
    );
}
