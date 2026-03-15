#pragma once

/**
 * @file optix_rt_types.h
 * @brief Shared types between OptiX device programs (PTX) and host code.
 *
 * Included by both the OptiX .cu programs (compiled to PTX)
 * and the host-side tracker code.  Keep free of __constant__ symbols.
 */

#include <cuda_runtime.h>
#include <vector_types.h>

struct Camera;
struct TransferFunction;
template<typename T> struct AABox;

/**
 * @brief Launch parameters uploaded to OptiX via optixLaunch.
 *
 * Self-contained snapshot — device programs read only from this struct.
 */
struct RTLaunchParams {
    // --- wavefront buffers ---
    void*   ray_states;           // TraversalState*
    float4* sample_coords;
    int*    sample_ray_indices;
    int*    sample_count;
    int     batch_capacity;
    int     width, height;

    // --- BVH handle ---
    unsigned long long traversable;  // OptixTraversableHandle

    // --- volume rendering params ---
    Camera*           camera;
    AABox<float3>*    inrBounds;
    TransferFunction* transferFunction;
    float  dt;
    float  timeStep;
    unsigned int frameID;
    float  macrocellHomogeneityThreshold;
    bool   useExpectedValue;
    float  homogeneityStochasticFalloff;
    float  distanceCullStart;
    float  distanceCullBias;

    // --- grid geometry ---
    float3 grid_bounds_min;
    float3 grid_bounds_max;
    uint3  grid_dims;

    // --- grid data (device pointers) ---
    float2* d_minmax;
    float*  d_ev;
    unsigned int* d_correction_count;

    // --- majorant 3D texture (TF-modulated, same as grid.getMajorant()) ---
    cudaTextureObject_t majorants_texture;

    // --- per-primitive cell index (sparse BVH: primIdx → cell coords) ---
    int3* d_prim_cell_idx;

    // --- point light ---
    bool   enablePointLight;
    float3 pointLightPosition;

    // --- ray budgeting ---
    bool          enableRayBudgeting;
    bool          forceFullFrame;
    int           rayBudgetMode;
    unsigned char* rayBudgetBuffer;
    unsigned int  accumID;
};

// --- SBT record types ---

struct alignas(16) SbtRecordHeader {
    char header[32];  // OPTIX_SBT_RECORD_HEADER_SIZE
};

struct RaygenRecord  { SbtRecordHeader header; };
struct MissRecord    { SbtRecordHeader header; };
struct HitGroupRecord{ SbtRecordHeader header; };
