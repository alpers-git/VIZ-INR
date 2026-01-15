#pragma once

#include <cuda_runtime.h>
#include <vector_types.h>
#include <vector_functions.h>
#include <math.h>

#define DDA_FAST 1

// Define infinity for DDA traversal
#define DDA_INF __int_as_float(0x7f800000)

namespace dda {

/**
 * @brief Helper functions for component-wise access and manipulation
 */
#if DDA_FAST
inline __device__ int get(int3 v, int dim)
{
    return dim == 0 ? v.x : (dim == 1 ? v.y : v.z);
}

inline __device__ float get(float3 v, int dim)
{
    return dim == 0 ? v.x : (dim == 1 ? v.y : v.z);
}

inline __device__ void set(float3 &vec, int dim, float value)
{
    if (dim == 0) vec.x = value;
    else if (dim == 1) vec.y = value;
    else if (dim == 2) vec.z = value;
}

inline __device__ void set(int3 &vec, int dim, int value)
{
    if (dim == 0) vec.x = value;
    else if (dim == 1) vec.y = value;
    else if (dim == 2) vec.z = value;
}

inline __device__ int smallestDim(float3 v)
{
    return v.x <= fminf(v.y, v.z) ? 0 : (v.y <= fminf(v.x, v.z) ? 1 : 2);
}
#else
inline __device__ int get(int3 v, int dim)
{
    return (&v.x)[dim];
}

inline __device__ float get(float3 v, int dim)
{
    return (&v.x)[dim];
}

inline __device__ void set(float3 &vec, int dim, float value)
{
    (&vec.x)[dim] = value;
}

inline __device__ void set(int3 &vec, int dim, int value)
{
    (&vec.x)[dim] = value;
}

inline __device__ int smallestDim(float3 v)
{
    if (v.x <= v.y && v.x <= v.z) return 0;
    if (v.y <= v.x && v.y <= v.z) return 1;
    return 2;
}
#endif

// Float3 helper functions with dda_ prefix to avoid conflicts
inline __device__ float3 dda_floor(float3 v)
{
    return make_float3(floorf(v.x), floorf(v.y), floorf(v.z));
}

inline __device__ float3 dda_rcp(float3 v) 
{ 
    return make_float3(1.0f / v.x, 1.0f / v.y, 1.0f / v.z); 
}

inline __device__ float3 dda_abs(float3 v) 
{ 
    return make_float3(fabsf(v.x), fabsf(v.y), fabsf(v.z)); 
}

inline __device__ float dda_reduce_max(float3 v) 
{ 
    return fmaxf(fmaxf(v.x, v.y), v.z); 
}

inline __device__ float dda_reduce_min(float3 v) 
{ 
    return fminf(fminf(v.x, v.y), v.z); 
}

inline __device__ float3 dda_min(float3 a, float3 b)
{
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}

inline __device__ float3 dda_max(float3 a, float3 b)
{
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

/**
 * @brief Simple box structure for bounds
 */
struct box3f {
    float3 lower;
    float3 upper;
    
    __device__ box3f() : lower(make_float3(0.0f, 0.0f, 0.0f)), upper(make_float3(0.0f, 0.0f, 0.0f)) {}
    __device__ box3f(float3 l, float3 u) : lower(l), upper(u) {}
};

/**
 * @brief Unsigned integer vector
 */
struct uint3_dda {
    unsigned int x, y, z;
    
    __device__ uint3_dda() : x(0), y(0), z(0) {}
    __device__ uint3_dda(unsigned int vx, unsigned int vy, unsigned int vz) : x(vx), y(vy), z(vz) {}
};

//=============================================================================
// RESTARTABLE DDA STATE
//=============================================================================

/**
 * @brief Minimal state structure for restartable DDA traversal
 * 
 * This struct stores only the essential state needed to pause and resume DDA.
 * Step direction and stop conditions are computed on-the-fly from the grid
 * direction passed to dda_step().
 */
struct DDAState {
    // Current cell position
    int3 cell;
    
    // Distance to next cell boundary in each axis (relative to volume entry)
    float3 t_next;
    
    // t value at current cell end (relative to volume entry)  
    float cell_t1;
    
    // Maximum t value (ray exit from grid, relative to volume entry)
    float t_max;
    
    // Default constructor - zero initialize
    __device__ __host__ DDAState() : 
        cell(make_int3(0, 0, 0)),
        t_next(make_float3(0.0f, 0.0f, 0.0f)),
        cell_t1(0.0f),
        t_max(0.0f) {}
};

/**
 * @brief Initialize DDA state for restartable traversal
 * 
 * @param state     Output DDA state
 * @param org       Ray origin in grid space (after coordinate transform)
 * @param dir       Normalized ray direction in grid space
 * @param tMax      Maximum t value (ray length in grid space)
 * @param gridSize  Grid dimensions
 * @return true if ray intersects grid, false otherwise
 */
inline __device__ bool dda_init(
    DDAState& state,
    float3 org,
    float3 dir,
    float tMax,
    uint3_dda gridSize)
{
    const float3 f_size = make_float3((float)gridSize.x, (float)gridSize.y, (float)gridSize.z);
    const float3 rcp_dir = dda_rcp(dir);
    const float3 abs_rcp_dir = dda_abs(rcp_dir);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    
    // Compute ray-box intersection
    float3 t_lo = make_float3(-org.x * rcp_dir.x, -org.y * rcp_dir.y, -org.z * rcp_dir.z);
    float3 t_hi = make_float3((f_size.x - org.x) * rcp_dir.x, 
                               (f_size.y - org.y) * rcp_dir.y, 
                               (f_size.z - org.z) * rcp_dir.z);
    
    float3 t_nr = dda_min(t_lo, t_hi);
    float3 t_fr = dda_max(t_lo, t_hi);
    
    // Handle zero direction components
    if (dir.x == 0.0f) {
        if (org.x < 0.0f || org.x > f_size.x) {
            return false;
        }
        t_nr.x = -DDA_INF;
        t_fr.x = +DDA_INF;
    }
    if (dir.y == 0.0f) {
        if (org.y < 0.0f || org.y > f_size.y) {
            return false;
        }
        t_nr.y = -DDA_INF;
        t_fr.y = +DDA_INF;
    }
    if (dir.z == 0.0f) {
        if (org.z < 0.0f || org.z > f_size.z) {
            return false;
        }
        t_nr.z = -DDA_INF;
        t_fr.z = +DDA_INF;
    }
    
    float ray_t0 = fmaxf(0.0f, dda_reduce_max(t_nr));
    float ray_t1 = fminf(tMax, dda_reduce_min(t_fr));
    
    if (ray_t0 > ray_t1) {
        return false;
    }
    
    // Store t_max relative to volume entry
    state.t_max = ray_t1 - ray_t0;
    
    // Compute first cell
    float3 org_in_volume = org + make_float3(ray_t0 * dir.x, ray_t0 * dir.y, ray_t0 * dir.z);
    float3 f_cell = dda_max(zero, dda_min(f_size - make_float3(1.0f, 1.0f, 1.0f), dda_floor(org_in_volume)));
    
    float3 f_cell_end = make_float3(
        dir.x > 0.0f ? f_cell.x + 1.0f : f_cell.x,
        dir.y > 0.0f ? f_cell.y + 1.0f : f_cell.y,
        dir.z > 0.0f ? f_cell.z + 1.0f : f_cell.z
    );
    
    // t_next relative to volume entry (ray_t0)
    state.t_next = make_float3(
        (dir.x == 0.0f) ? DDA_INF : (fabsf(f_cell_end.x - org_in_volume.x) * abs_rcp_dir.x),
        (dir.y == 0.0f) ? DDA_INF : (fabsf(f_cell_end.y - org_in_volume.y) * abs_rcp_dir.y),
        (dir.z == 0.0f) ? DDA_INF : (fabsf(f_cell_end.z - org_in_volume.z) * abs_rcp_dir.z)
    );
    
    state.cell = make_int3((int)f_cell.x, (int)f_cell.y, (int)f_cell.z);
    
    // Initialize cell end bound (relative to volume entry)
    float t_closest = dda_reduce_min(state.t_next);
    state.cell_t1 = fminf(t_closest, state.t_max);
    
    return true;
}

/**
 * @brief Step to next cell in DDA traversal
 * 
 * Call this after processing the current cell. Updates state to point to the
 * next cell along the ray.
 * 
 * @param state     DDA state to update
 * @param dir       Normalized ray direction in grid space (same as passed to dda_init)
 * @param gridSize  Grid dimensions (same as passed to dda_init)
 * @return true if there is another cell to process, false if traversal is complete
 */
inline __device__ bool dda_step(DDAState& state, float3 dir, uint3_dda gridSize)
{
    float t_closest = dda_reduce_min(state.t_next);
    
    // Compute t_step and cell_delta on-the-fly
    float3 t_step = dda_abs(dda_rcp(dir));
    
    // Step to next cell in each axis that hit the boundary
    if (state.t_next.x == t_closest) {
        state.t_next.x += t_step.x;
        state.cell.x += (dir.x > 0.0f) ? 1 : -1;
        int stop_x = (dir.x > 0.0f) ? (int)gridSize.x : -1;
        if (state.cell.x == stop_x) {
            return false;
        }
    }
    if (state.t_next.y == t_closest) {
        state.t_next.y += t_step.y;
        state.cell.y += (dir.y > 0.0f) ? 1 : -1;
        int stop_y = (dir.y > 0.0f) ? (int)gridSize.y : -1;
        if (state.cell.y == stop_y) {
            return false;
        }
    }
    if (state.t_next.z == t_closest) {
        state.t_next.z += t_step.z;
        state.cell.z += (dir.z > 0.0f) ? 1 : -1;
        int stop_z = (dir.z > 0.0f) ? (int)gridSize.z : -1;
        if (state.cell.z == stop_z) {
            return false;
        }
    }
    
    // Update cell end bound
    float new_t_closest = dda_reduce_min(state.t_next);
    state.cell_t1 = fminf(new_t_closest, state.t_max);
    
    return true;
}

//=============================================================================
// RESUMABLE DDA TRAVERSAL FOR BATCHED RENDERING
//=============================================================================

/**
 * @brief Result codes for resumable DDA traversal
 */
enum class TraverseAction {
    CONTINUE,   // Continue to next cell
    PAUSE,      // Pause traversal (e.g., need async INR evaluation)
    STOP        // Stop traversal (hit found or ray exited)
};

/**
 * @brief Resumable DDA traversal with position tracking
 * 
 * Like dda_traverse() but tracks position within cells via t_current, allowing
 * traversal to pause mid-cell and resume later. Ideal for batched rendering
 * where INR evaluation happens asynchronously between kernel launches.
 * 
 * The lambda receives:
 *   - cell: current cell indices
 *   - t_current: reference to current t position (can be modified by lambda)
 *   - cell_t1: cell exit t value
 * 
 * Lambda should return:
 *   - CONTINUE: done with this cell, move to next
 *   - PAUSE: pause traversal, will resume from current t_current
 *   - STOP: stop traversal completely (hit or exit)
 * 
 * @param state      DDA state (from dda_init, modified in place)
 * @param t_current  Current t position within traversal (modified in place)
 * @param dir        Normalized ray direction in grid space
 * @param gridSize   Grid dimensions
 * @param lambda     Callback: TraverseAction lambda(int3 cell, float& t_current, float cell_t1)
 * @return The action that caused traversal to end (PAUSE or STOP)
 */
template <typename Lambda>
inline __device__ TraverseAction dda3(
    DDAState& state,
    float& t_current,
    float3 dir,
    uint3_dda gridSize,
    const Lambda& lambda)
{
    while (true) {
        // Advance to next cell if we've crossed the boundary
        while (t_current >= state.cell_t1) {
            t_current = state.cell_t1;
            if (!dda_step(state, dir, gridSize)) {
                return TraverseAction::STOP;  // Exited grid
            }
        }
        
        // Process current cell
        TraverseAction action = lambda(state.cell, t_current, state.cell_t1);
        
        if (action != TraverseAction::CONTINUE) {
            return action;  // PAUSE or STOP
        }
        
        // Lambda returned CONTINUE - advance t_current to cell boundary
        t_current = state.cell_t1;
    }
}

//=============================================================================
// ORIGINAL DDA3 FUNCTION (unchanged for compatibility)
//=============================================================================

template <typename Lambda>
inline __device__ void dda3(
    float3 org, float3 dir, float tMax, uint3_dda gridSize, const Lambda &lambda, bool dbg = false)
{
    const box3f bounds = {make_float3(0.0f, 0.0f, 0.0f), make_float3((float)gridSize.x, (float)gridSize.y, (float)gridSize.z)};
    const float3 floor_org = dda_floor(org);
    const float3 floor_org_plus_one = dda_floor(org) + make_float3(1.0f, 1.0f, 1.0f);
    const float3 rcp_dir = dda_rcp(dir);
    const float3 abs_rcp_dir = dda_abs(dda_rcp(dir));
    const float3 f_size = make_float3((float)gridSize.x, (float)gridSize.y, (float)gridSize.z);

    float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    float3 t_lo_tmp = zero - org;
    float3 t_lo = make_float3(t_lo_tmp.x * rcp_dir.x, t_lo_tmp.y * rcp_dir.y, t_lo_tmp.z * rcp_dir.z);
    
    float3 t_hi_tmp = f_size - org;
    float3 t_hi = make_float3(t_hi_tmp.x * rcp_dir.x, t_hi_tmp.y * rcp_dir.y, t_hi_tmp.z * rcp_dir.z);
    
    float3 t_nr = dda_min(t_lo, t_hi);
    float3 t_fr = dda_max(t_lo, t_hi);
    
    if (dir.x == 0.0f) {
        if (org.x < 0.0f || org.x > f_size.x)
            return;
        t_nr.x = -DDA_INF;
        t_nr.x = +DDA_INF;
    }
    if (dir.y == 0.0f) {
        if (org.y < 0.0f || org.y > f_size.y)
            return;
        t_nr.y = -DDA_INF;
        t_nr.y = +DDA_INF;
    }
    if (dir.z == 0.0f) {
        if (org.z < 0.0f || org.z > f_size.z)
            return;
        t_nr.z = -DDA_INF;
        t_nr.z = +DDA_INF;
    }

    float ray_t0 = fmaxf(0.0f, dda_reduce_max(t_nr));
    float ray_t1 = fminf(tMax, dda_reduce_min(t_fr));
    
    if (dbg)
        printf("t range for volume %f %f\n", ray_t0, ray_t1);
    if (ray_t0 > ray_t1)
        return;

    // compute first cell that ray is in:
    float3 org_in_volume = org + make_float3(ray_t0 * dir.x, ray_t0 * dir.y, ray_t0 * dir.z);
    if (dbg)
        printf("org in vol %f %f %f size %u %u %u\n",
               org_in_volume.x,
               org_in_volume.y,
               org_in_volume.z,
               gridSize.x,
               gridSize.y,
               gridSize.z);
    
    float3 f_cell = dda_max(zero, dda_min(f_size - make_float3(1.0f, 1.0f, 1.0f), dda_floor(org_in_volume)));
    float3 f_cell_end = {
        dir.x > 0.0f ? f_cell.x + 1.0f : f_cell.x,
        dir.y > 0.0f ? f_cell.y + 1.0f : f_cell.y,
        dir.z > 0.0f ? f_cell.z + 1.0f : f_cell.z,
    };
    
    if (dbg)
        printf("f_cell_end %f %f %f\n", f_cell_end.x, f_cell_end.y, f_cell_end.z);

    float3 t_step = dda_abs(rcp_dir);
    if (dbg)
        printf("t_step %f %f %f\n", t_step.x, t_step.y, t_step.z);
    
    float3 t_next = {
        ((dir.x == 0.0f) ? DDA_INF : (fabsf(f_cell_end.x - org_in_volume.x) * t_step.x)),
        ((dir.y == 0.0f) ? DDA_INF : (fabsf(f_cell_end.y - org_in_volume.y) * t_step.y)),
        ((dir.z == 0.0f) ? DDA_INF : (fabsf(f_cell_end.z - org_in_volume.z) * t_step.z))
    };
    
    if (dbg)
        printf("t_next %f %f %f\n", t_next.x, t_next.y, t_next.z);
    
    const int3 stop = {
        dir.x > 0.0f ? (int)gridSize.x : -1,
        dir.y > 0.0f ? (int)gridSize.y : -1,
        dir.z > 0.0f ? (int)gridSize.z : -1
    };
    
    if (dbg)
        printf("stop %i %i %i\n", stop.x, stop.y, stop.z);
    
    const int3 cell_delta = {
        (dir.x > 0.0f ? +1 : -1), 
        (dir.y > 0.0f ? +1 : -1), 
        (dir.z > 0.0f ? +1 : -1)
    };
    
    if (dbg)
        printf("cell_delta %i %i %i\n", cell_delta.x, cell_delta.y, cell_delta.z);
    
    int3 cell = make_int3((int)f_cell.x, (int)f_cell.y, (int)f_cell.z);
    float next_cell_begin = 0.0f;
    
    while (1) {
        float t_closest = dda_reduce_min(t_next);
        const float cell_t0 = ray_t0 + next_cell_begin;
        const float cell_t1 = ray_t0 + fminf(t_closest, tMax);
        
        if (dbg)
            printf("cell %i %i %i dists %f %f %f closest %f t %f %f\n",
                   cell.x,
                   cell.y,
                   cell.z,
                   t_next.x,
                   t_next.y,
                   t_next.z,
                   t_closest,
                   cell_t0,
                   cell_t1);
        
        bool wantToGoOn = lambda(cell, cell_t0, cell_t1);
        if (!wantToGoOn)
            return;
        
        next_cell_begin = t_closest;
        
        if (t_next.x == t_closest) {
            t_next.x += t_step.x;
            cell.x += cell_delta.x;
            if (cell.x == stop.x)
                return;
        }
        if (t_next.y == t_closest) {
            t_next.y += t_step.y;
            cell.y += cell_delta.y;
            if (cell.y == stop.y)
                return;
        }
        if (t_next.z == t_closest) {
            t_next.z += t_step.z;
            cell.z += cell_delta.z;
            if (cell.z == stop.z)
                return;
        }
    }
};

}  // namespace dda
