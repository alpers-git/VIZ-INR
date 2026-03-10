#pragma once

/**
 * @file optix_rt_tracker.h
 * @brief Host-side manager for the OptiX RT-core wavefront tracker.
 *
 * Manages OptiX context, pipeline, SBT, and a sparse compacted BVH
 * over non-empty macrocell AABBs.
 */

#include <cuda_runtime.h>
#include <optix.h>

struct MacrocellGrid;
struct TraversalStateRT;
struct LaunchParameters;

class OptiXRTTracker {
public:
    OptiXRTTracker();
    ~OptiXRTTracker();

    OptiXRTTracker(const OptiXRTTracker&) = delete;
    OptiXRTTracker& operator=(const OptiXRTTracker&) = delete;

    /** Initialize OptiX context, compile module, build pipeline. */
    void initialize();

    /** Build (or rebuild) a sparse, compacted BVH over non-empty macrocells. */
    void buildAccelStructure(MacrocellGrid* d_grid);

    /** Launch one traversal iteration (raygen handles pending collision test + trace). */
    void trace(
        TraversalStateRT* ray_states,
        float4* sample_coords,
        int* sample_ray_indices,
        int* sample_count,
        int batch_capacity,
        int width, int height,
        const LaunchParameters& lp,
        MacrocellGrid* d_grid);

    bool isReady() const { return gas_handle_ != 0; }
    void markDirty() { needs_rebuild_ = true; }
    void cleanup();

private:
    void createContext();
    void createModule();
    void createPipeline();
    void buildSBT();

    // OptiX objects
    OptixDeviceContext   context_     = nullptr;
    OptixModule          module_      = nullptr;
    OptixPipeline        pipeline_    = nullptr;
    OptixProgramGroup    raygen_pg_   = nullptr;
    OptixProgramGroup    miss_pg_     = nullptr;
    OptixProgramGroup    hitgroup_pg_ = nullptr;

    // Shader Binding Table
    OptixShaderBindingTable sbt_ = {};
    CUdeviceptr d_raygen_record_   = 0;
    CUdeviceptr d_miss_record_     = 0;
    CUdeviceptr d_hitgroup_record_ = 0;

    // Acceleration structure (sparse + compacted)
    OptixTraversableHandle gas_handle_ = 0;
    CUdeviceptr d_gas_output_  = 0;
    size_t      gas_output_size_ = 0;

    // Per-primitive data (one entry per NON-EMPTY macrocell only)
    CUdeviceptr d_aabb_buffer_     = 0;    // OptixAabb array
    CUdeviceptr d_cell_idx_buffer_ = 0;    // int3 array (primIdx → cell coords)
    int         num_primitives_    = 0;

    // Launch params buffer (device, reused across frames)
    CUdeviceptr d_launch_params_ = 0;

    bool initialized_    = false;
    bool needs_rebuild_  = true;
};
