/**
 * @file renderer_multiwave.cu
 * @brief Multi-wavefront traversal and sample-processing kernels.
 *
 * Split from renderer.cu to enable parallel compilation.  These kernels do NOT
 * require the heavy WMMA / tensor-core headers, significantly reducing compile
 * time for this translation unit.
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"
#include "macrocellGrid.cuh"
#include "dda.h"
#include "wavefrontTracker.cuh"

// launchParams is DEFINED in renderer.cu — declare extern here.
extern __constant__ LaunchParameters launchParams;

// Include headers that require launchParams to be declared/defined first.
#include "renderer_device_helpers.cuh"
#include "ray_coherence.cuh"  // uses morton_utils.cuh (lightweight, no CUB kernels)

//=============================================================================
// MULTI-WAVEFRONT DELTA TRACKING KERNELS
// Note: Uses wf_init_rays_kernel (in renderer_wavefront.cu) for initialization
// since TraversalState and MultiWaveTraversalState are now unified.
//=============================================================================

/**
 * @brief Multi-wave traverse kernel - collect samples from multiple cells ahead
 *
 * Each ray generates up to numWaves samples from consecutive DDA cells per iteration.
 * All samples are batched for INR evaluation, then collision tests are performed.
 *
 * Key design for multi-sample acceptance:
 * - Ray continues traversing even after finding hits (does NOT terminate on first hit)
 * - MIS accumulators (mis_weight_sum, mis_weighted_value) persist across iterations
 * - Each hit contributes to the final weighted average via transmittance weighting
 * - Ray only terminates when it exits the volume or exceeds iteration limit
 */
__global__ void mwf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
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
    if (!state.active)
        return;

    // Note: We do NOT terminate after finding a hit - we continue traversing
    // to collect multiple samples along the ray for MIS-weighted accumulation

    if (!grid_ptr)
        return;

    const MacrocellGrid& grid = *grid_ptr;
    const float dt = launchParams.dt;
    const float timeStep = launchParams.timeStep;
    const int numWaves = launchParams.numWaves;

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

    // Reset pending samples count for this iteration
    // Note: MIS accumulators (mis_weight_sum, mis_weighted_value) are NOT reset
    // They accumulate contributions from ALL hits along the entire ray path
    state.num_pending_samples = 0;

    // Lambda for multi-wave delta tracking - explicit captures for compiler optimization
    auto process_cell = [&seed, &state, &steps, &samples_collected, &grid,
                         sample_coords, sample_ray_indices, sample_t_values,
                         sample_collision_thresholds, sample_tau, sample_majorants, sample_count,
                         dt, grid_dir_length, inv_grid_dir_length,
                         range_x, range_y, ray_origin, ray_direction,
                         timeStep, ray_idx, batch_capacity, numWaves]
                        (int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        constexpr int MAX_STEPS_PER_LAUNCH = 128;
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);

        // Track optical depth through empty cells too
        // Empty cells contribute 0 to tau, so skip is correct
        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }

        const float inv_majorant = 1.0f / majorant;

        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                // Tau is already accumulated step-by-step below; just pause
                return dda::TraverseAction::PAUSE;
            }

            // Sample exponential distance
            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;

            float t_before = t_grid;
            t_grid += step_grid;

            if (t_grid >= cell_t1) {
                // Only count tau up to cell boundary (not the overshoot)
                float clamped_advance = cell_t1 - t_before;
                state.accumulated_tau += majorant * (clamped_advance * inv_grid_dir_length) * dt;
                break;
            }

            // Step stays within cell - count full tau contribution
            float step_world = step_grid * inv_grid_dir_length;
            state.accumulated_tau += majorant * step_world * dt;

            float t_world = range_x + t_grid * inv_grid_dir_length;
            if (t_world >= range_y) {
                return dda::TraverseAction::STOP;
            }

            // Compute world position for INR sample
            float3 sample_world_pos = ray_origin + t_world * ray_direction;

            // Pre-generate collision test random number
            float collision_threshold = randf(seed);

            // Atomically allocate a slot in the sample buffer
            int sample_idx = atomicAdd(sample_count, 1);

            if (sample_idx < batch_capacity) {
                // Store sample request with additional info for later collision test
                sample_coords[sample_idx] = make_float4(sample_world_pos.x, sample_world_pos.y, sample_world_pos.z, timeStep);
                sample_ray_indices[sample_idx] = ray_idx;
                sample_t_values[sample_idx] = t_world;
                sample_collision_thresholds[sample_idx] = collision_threshold;

                // Store MIS-related data: optical depth to this point and local majorant
                sample_tau[sample_idx] = state.accumulated_tau;
                sample_majorants[sample_idx] = majorant;

                samples_collected++;
                state.num_pending_samples++;

                // Stop collecting once we have numWaves samples for this ray
                if (samples_collected >= numWaves) {
                    return dda::TraverseAction::PAUSE;
                }
            } else {
                // Buffer overflow - revert tau contribution
                state.accumulated_tau -= majorant * step_world * dt;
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

    // Handle traversal result
    if (result == dda::TraverseAction::STOP && samples_collected == 0) {
        state.active = false;  // Ray exited grid without any samples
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
 * scatter events along the ray path. The weighting is done in COLOR SPACE (RGB),
 * not scalar space, because the transfer function is non-linear.
 *
 * The final color is computed in finalize:
 *
 *   color = sum(w_i * c_i) / sum(w_i)
 *
 * where c_i = TransferFunction(scalar_i) is the RGB color at sample i.
 * This gives a transmittance-weighted average of all hit colors, with closer
 * samples (higher transmittance) contributing more to the final result.
 */
__global__ void mwf_process_samples_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,       // Optical depth to each sample
    float* sample_majorants, // Majorant at each sample
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid_ptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;

    int ray_idx = sample_ray_indices[idx];
    TraversalState& state = ray_states[ray_idx];

    float scalar = sample_values[idx];
    float t_world = sample_t_values[idx];
    float collision_threshold = sample_collision_thresholds[idx];
    float tau = sample_tau[idx];
    float majorant = sample_majorants[idx];

    // Get majorant for collision test (may differ from stored due to grid lookup precision)
    if (!grid_ptr) return;

    const MacrocellGrid& grid = *grid_ptr;
    float4 coord = sample_coords[idx];

    // Convert world position to grid cell for majorant lookup
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    float3 normalized = (world_pos - grid.bounds.min);
    normalized.x /= world_bounds_size.x;
    normalized.y /= world_bounds_size.y;
    normalized.z /= world_bounds_size.z;

    int cellX = min(max(0, (int)(normalized.x * grid.dims.x)), (int)grid.dims.x - 1);
    int cellY = min(max(0, (int)(normalized.y * grid.dims.y)), (int)grid.dims.y - 1);
    int cellZ = min(max(0, (int)(normalized.z * grid.dims.z)), (int)grid.dims.z - 1);

    // Update min/max statistics (cell derived from world position for statistics)
    if (grid.d_minmax) {
        int cell_linear_idx = grid.getIndex(cellX, cellY, cellZ);
        float2 current_minmax = grid.d_minmax[cell_linear_idx];
        grid.d_minmax[cell_linear_idx] = make_float2(
            fminf(current_minmax.x, scalar),
            fmaxf(current_minmax.y, scalar)
        );
    }

    // Apply transfer function for collision test
    float4 sample_color = applyTransferFunction(scalar);

    // Use the stored traversal majorant for the collision test, NOT the re-derived
    // cell_majorant. Near macrocell boundaries, floating-point cell re-derivation can
    // place the sample in a different cell, causing an incorrect collision probability
    // and visible gridding artifacts.
    const float inv_majorant = (majorant > 1e-6f) ? (1.0f / majorant) : 0.0f;

    // Collision test
    if (collision_threshold < sample_color.w * inv_majorant) {
        // Hit! Compute MIS weight using resolved-front clamping
        //
        // Resolved-front clamping: A sample never claims survival probability
        // from an unresolved region. We clamp tau to the resolved front.
        float effective_tau = fmaxf(tau, state.resolved_tau);
        float transmittance = expf(-effective_tau);
        float mis_weight = transmittance;

        // Atomically accumulate MIS weight and weighted COLOR (in RGB space)
        // The transfer function is non-linear, so we must weight colors, not scalars
        // Using atomicAdd for thread-safe accumulation across samples from same ray
        atomicAdd(&state.mis_weight_sum, mis_weight);

        // Accumulate weighted RGB color (sample_color already has TF applied)
        atomicAdd(&state.mis_weighted_color.x, mis_weight * sample_color.x);
        atomicAdd(&state.mis_weighted_color.y, mis_weight * sample_color.y);
        atomicAdd(&state.mis_weighted_color.z, mis_weight * sample_color.z);

        // Track the best (closest) hit for fallback/visualization
        // This is still useful for debugging and as the reference point
        float old_best = state.best_hit_t;
        if (t_world < old_best) {
            state.best_hit_t = t_world;
            state.best_hit_value = scalar;
            state.best_hit_weight = mis_weight;
        }
    }

    // Decrement pending samples
    atomicSub(&state.num_pending_samples, 1);

    // Note: We do NOT mark inactive here - the ray continues collecting samples
    // until it exits the volume. The traverse kernel handles termination.
}

//=============================================================================
// RESOLVED FRONT UPDATE
//=============================================================================

/**
 * @brief Update resolved tau front for multi-wavefront tracking
 *
 * After each wavefront iteration, we advance the resolved front:
 *   resolved_tau = max(resolved_tau, accumulated_tau)
 *
 * This ensures that future samples cannot claim survival probability from
 * regions that haven't been fully resolved yet, improving stability for numWaves > 1.
 */
__global__ void mwf_update_resolved_front_kernel(
    TraversalState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int ray_idx = y * width + x;
    TraversalState& state = ray_states[ray_idx];

    // Only update active rays
    if (!state.active)
        return;

    // Advance the resolved front: resolved_tau = max(resolved_tau, accumulated_tau)
    // This guarantees that samples never claim survival from unresolved regions
    state.resolved_tau = fmaxf(state.resolved_tau, state.accumulated_tau);
}

//=============================================================================
// MULTI-WAVEFRONT KERNEL LAUNCHERS
//=============================================================================

extern "C" void launch_multiwave_traverse(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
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
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants, sample_count,
        batch_capacity, width, height, grid,
        sorted_indices, active_count
    );
}

extern "C" void launch_multiwave_process_samples(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid)
{
    if (sample_count <= 0) return;

    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);

    mwf_process_samples_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants, sample_values,
        sample_count, grid
    );
}

extern "C" void launch_multiwave_update_resolved_front(
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    mwf_update_resolved_front_kernel<<<grid_size, block_size>>>(
        ray_states, width, height
    );
}
