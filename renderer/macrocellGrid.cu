#include <cuda_runtime.h>
#include <iostream>
#include "macrocellGrid.cuh"
#include "transferFunction.h"
#include "INR/fcnn_model.cuh"

// Static storage for the single majorants array used by the texture
static cudaArray* s_majorants_array = nullptr;

// Forward declaration of UpdateMajorants kernel (defined later in this file)
__global__ void UpdateMajorants(MacrocellGrid grid, const TransferFunction tf, cudaSurfaceObject_t surface);

//=============================================================================
// ERROR HANDLING
//=============================================================================

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        } \
    } while(0)

//=============================================================================
// MACROCELL GRID LAUNCH IMPLEMENTATION
//=============================================================================

/**
 * @brief Host function implementation for launchComputeMacrocells
 * 
 * This is defined in the .cu file so it can use kernel launch syntax.
 */
void MacrocellGrid::launchComputeMacrocells(neural::FCNNModelDevice* model, float time) {
    if (d_minmax == nullptr) {
        printf("ERROR: Macrocell grid not allocated. Call allocate() first.\n");
        return;
    }
    
    // Launch configuration: 4x4x4 block size (64 threads per block processing 4x4x4 macrocells)
    dim3 block_size(4, 4, 4);
    dim3 grid_size(
        (dims.x + 3) / 4,  // Round up division for 4x4x4 blocks
        (dims.y + 3) / 4,
        (dims.z + 3) / 4
    );
    
    printf("Computing macrocell grid: %u x %u x %u cells\n", dims.x, dims.y, dims.z);
    printf("  Kernel launch: grid(%u, %u, %u) block(%u, %u, %u)\n", 
           grid_size.x, grid_size.y, grid_size.z,
           block_size.x, block_size.y, block_size.z);
    
    // Launch the kernel - pass this by value to allow proper kernel parameter marshalling
    computeMacrocellGrid<<<grid_size, block_size>>>(*this, model, time);
    
    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Macrocell computation kernel failed: %s\n", cudaGetErrorString(err));
    } else {
        printf("  Macrocell grid computation complete!\n");
    }
}

/**
 * @brief Allocate grid resources including the majorants texture bound to a single CUDA array
 */
void MacrocellGrid::allocate(uint3 gridDims, const AABox<float3>& worldBounds) {
    dims = gridDims;
    bounds = worldBounds;

    // Compute cell size
    float3 extent = bounds.size();
    cellSize = make_float3(
        extent.x / dims.x,
        extent.y / dims.y,
        extent.z / dims.z
    );

    // Allocate device memory for min/max
    size_t numCells = size_t(dims.x) * size_t(dims.y) * size_t(dims.z);
    CUDA_CHECK(cudaMalloc(&d_minmax, numCells * sizeof(float2)));

    // Allocate a single 3D CUDA array for majorant storage (enable surface writes)
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    CUDA_CHECK(cudaMalloc3DArray(&s_majorants_array, &channelDesc,
                                 make_cudaExtent(dims.x, dims.y, dims.z), cudaArraySurfaceLoadStore));

    // Create texture object for read-only access to the array
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = s_majorants_array;

    cudaTextureDesc texDesc{};
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    CUDA_CHECK(cudaCreateTextureObject(&d_majorants_texture, &resDesc, &texDesc, nullptr));
}

/**
 * @brief Host function implementation for launchUpdateMajorants
 * 
 * Launches the UpdateMajorants kernel which writes directly to the single 3D CUDA array via a transient surface.
 */
void MacrocellGrid::launchUpdateMajorants(const TransferFunction& tf) {
    if (d_minmax == nullptr) {
        printf("ERROR: Macrocell grid not allocated. Call allocate() first.\n");
        return;
    }
    
    if (s_majorants_array == nullptr || d_majorants_texture == 0) {
        printf("ERROR: Majorant array/texture not allocated. Call allocate() first.\n");
        return;
    }
    
    // Launch configuration: one thread per macrocell
    dim3 block_size(8, 8, 2);  // 128 threads per block
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    // Create a transient surface object bound to the array for kernel writes
    cudaResourceDesc surfResDesc{};
    surfResDesc.resType = cudaResourceTypeArray;
    surfResDesc.res.array.array = s_majorants_array;
    cudaSurfaceObject_t surface = 0;
    CUDA_CHECK(cudaCreateSurfaceObject(&surface, &surfResDesc));

    // Launch the update kernel - writes to s_majorants_array via surface
    UpdateMajorants<<<grid_size, block_size>>>(*this, tf, surface);
    
    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("ERROR: Majorant update kernel failed: %s\n", cudaGetErrorString(err));
    }

    // Destroy transient surface
    if (surface) CUDA_CHECK(cudaDestroySurfaceObject(surface));
}

//=============================================================================
// MACROCELL GRID COMPUTATION KERNEL
//=============================================================================

/**
 * @brief Optimized shared-memory kernel for computing macrocell grid
 * 
 * This version uses shared memory to cache vertex values and share
 * computations between adjacent cells for better efficiency.
 * 
 * Each block processes a 4x4x4 region of macrocells (64 cells) and evaluates
 * a 5x5x5 grid of vertices (125 points total).
 * 
 * @param grid Output grid structure
 * @param model INR model pointer
 * @param time Time coordinate
 */
template<typename INRModel>
__global__ void computeMacrocellGrid(
    MacrocellGrid grid,
    INRModel* model,
    float time)
{
    // Block processes 4x4x4 macrocells
    constexpr int BLOCK_CELLS = 4;
    constexpr int BLOCK_VERTS = BLOCK_CELLS + 1;  // 5x5x5 vertices
    
    // Shared memory for vertex values
    __shared__ float vertex_values[5][5][5];
    
    // Global macrocell indices for this block
    int block_cx = blockIdx.x * BLOCK_CELLS;
    int block_cy = blockIdx.y * BLOCK_CELLS;
    int block_cz = blockIdx.z * BLOCK_CELLS;
    
    // Each thread evaluates multiple vertices
    int tid = threadIdx.z * (BLOCK_CELLS * BLOCK_CELLS) + 
              threadIdx.y * BLOCK_CELLS + 
              threadIdx.x;
    int num_threads = BLOCK_CELLS * BLOCK_CELLS * BLOCK_CELLS;
    int num_verts = BLOCK_VERTS * BLOCK_VERTS * BLOCK_VERTS;
    
    // Distribute vertex evaluations across threads
    for (int v = tid; v < num_verts; v += num_threads) {
        int vz = v / (BLOCK_VERTS * BLOCK_VERTS);
        int vy = (v / BLOCK_VERTS) % BLOCK_VERTS;
        int vx = v % BLOCK_VERTS;
        
        // World position of this vertex
        float3 pos = grid.bounds.min + make_float3(
            (block_cx + vx) * grid.cellSize.x,
            (block_cy + vy) * grid.cellSize.y,
            (block_cz + vz) * grid.cellSize.z
        );
        
        // Clamp to bounds
        pos.x = fminf(pos.x, grid.bounds.max.x);
        pos.y = fminf(pos.y, grid.bounds.max.y);
        pos.z = fminf(pos.z, grid.bounds.max.z);
        
        // Evaluate INR at this vertex
        vertex_values[vz][vy][vx] = model->evaluate(pos.x, pos.y, pos.z, time);
    }
    
    // Synchronize all threads to ensure shared memory is filled
    __syncthreads();
    
    // Now compute min/max for this thread's macrocell
    int local_cx = threadIdx.x;
    int local_cy = threadIdx.y;
    int local_cz = threadIdx.z;
    
    int global_cx = block_cx + local_cx;
    int global_cy = block_cy + local_cy;
    int global_cz = block_cz + local_cz;
    
    if (global_cx >= grid.dims.x || global_cy >= grid.dims.y || global_cz >= grid.dims.z)
        return;
    
    // Get 8 corner values from shared memory
    float corners[8];
    corners[0] = vertex_values[local_cz    ][local_cy    ][local_cx    ];
    corners[1] = vertex_values[local_cz    ][local_cy    ][local_cx + 1];
    corners[2] = vertex_values[local_cz    ][local_cy + 1][local_cx    ];
    corners[3] = vertex_values[local_cz    ][local_cy + 1][local_cx + 1];
    corners[4] = vertex_values[local_cz + 1][local_cy    ][local_cx    ];
    corners[5] = vertex_values[local_cz + 1][local_cy    ][local_cx + 1];
    corners[6] = vertex_values[local_cz + 1][local_cy + 1][local_cx    ];
    corners[7] = vertex_values[local_cz + 1][local_cy + 1][local_cx + 1];
    
    // Evaluate center point (not in shared memory to avoid bank conflicts)
    float3 cell_min = grid.bounds.min + make_float3(
        global_cx * grid.cellSize.x,
        global_cy * grid.cellSize.y,
        global_cz * grid.cellSize.z
    );
    float3 center = cell_min + grid.cellSize * 0.5f;
    float center_val = model->evaluate(center.x, center.y, center.z, time);
    
    // Compute min/max
    float min_val = corners[0];
    float max_val = corners[0];
    
#pragma unroll 8
    for (int i = 1; i < 8; ++i) {
        min_val = fminf(min_val, corners[i]);
        max_val = fmaxf(max_val, corners[i]);
    }
    
    min_val = fminf(min_val, center_val);
    max_val = fmaxf(max_val, center_val);
    
    // Store result
    int idx = grid.getIndex(global_cx, global_cy, global_cz);
    grid.d_minmax[idx] = make_float2(min_val, max_val);
}

//=============================================================================
// MAJORANT UPDATE KERNEL
//=============================================================================

/**
 * @brief Update majorant values from macrocell min/max bounds using transfer function
 * 
 * For each macrocell, iterates over the transfer function texels between the min and max
 * values stored in d_minmax, finding the maximum opacity (alpha) value.
 * 
 * Each thread processes one macrocell:
 * 1. Get the [min, max] range from d_minmax[cellID]
 * 2. Map the range to transfer function texture coordinates
 * 3. Iterate over texels in the mapped range
 * 4. Find the maximum opacity value
 * 5. Store via surface into 3D array
 */
__global__ void UpdateMajorants(
    MacrocellGrid grid,
    const TransferFunction tf,
    cudaSurfaceObject_t surface)
{
    // One thread per macrocell in the grid
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    // Bounds check
    if (cx >= grid.dims.x || cy >= grid.dims.y || cz >= grid.dims.z)
        return;
    
    // Get linear index for this cell
    int cell_idx = grid.getIndex(cx, cy, cz);
    
    // Get min/max values for this macrocell
    float2 minmax = grid.d_minmax[cell_idx];
    float min_val = minmax.x;
    float max_val = minmax.y;
    
    // Compute majorant opacity value
    float majorant = 0.0f;
    
    // Handle empty/degenerate cases
    if (max_val < min_val) {
        majorant = 0.0f;
    }
    else if (min_val == max_val) {
        majorant = min_val;
    }
    else {
        // Map value range to transfer function normalized space [0, 1]
        // First, normalize values to tf's value range
        float norm_min = (min_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
        float norm_max = (max_val - tf.valueRange.x) / (tf.valueRange.y - tf.valueRange.x);
        
        // Clamp to [0, 1]
        norm_min = fmaxf(0.0f, fminf(1.0f, norm_min));
        norm_max = fmaxf(0.0f, fminf(1.0f, norm_max));
        
        // Ensure min <= max after normalization
        if (norm_min > norm_max) {
            float temp = norm_min;
            norm_min = norm_max;
            norm_max = temp;
        }
        
        // Sample the transfer function across the range
        float max_opacity = 0.0f;
        float texel_count = 256.0f;  // Assume 256 texels in the transfer function (typical resolution)
        
        // Calculate starting and ending texel indices
        int addr_min = max(0, (int)floor(norm_min * texel_count));
        int addr_max = min((int)ceil(norm_max * texel_count) - 1, (int)(texel_count - 1));
        
        // Iterate through all texels in the range
        for (int i = addr_min; i <= addr_max; ++i) {
            // Sample at texel center: (i + 0.5) / texel_count
            float4 color = tex1D<float4>(tf.colormapTexture, (float(i) + 0.5f) / texel_count);
            float opacity = color.w * tf.opacityScale;
            max_opacity = fmaxf(max_opacity, opacity);
        }
        
        // Also sample at the boundary points for accuracy
        float4 color_min = tf.sample(norm_min);
        max_opacity = fmaxf(max_opacity, color_min.w * tf.opacityScale);
        
        float4 color_max = tf.sample(norm_max);
        max_opacity = fmaxf(max_opacity, color_max.w * tf.opacityScale);
        
        majorant = max_opacity;
    }
    
    // Write majorant value directly to 3D array via provided surface
    // Note: x coordinate is in bytes for surf3Dwrite
    surf3Dwrite(majorant, surface, cx * sizeof(float), cy, cz);
}

//=============================================================================
// MACROCELL GRID CLEANUP
//=============================================================================

/**
 * @brief Host implementation for cleanupMajorants
 * 
 * Properly destroys the texture object and frees the 3D CUDA array.
 */
void MacrocellGrid::cleanupMajorants() {
    // Destroy texture
    if (d_majorants_texture) {
        CUDA_CHECK(cudaDestroyTextureObject(d_majorants_texture));
        d_majorants_texture = 0;
    }
    // Free the single array if allocated
    if (s_majorants_array) {
        CUDA_CHECK(cudaFreeArray(s_majorants_array));
        s_majorants_array = nullptr;
    }
}

/**
 * @brief Host implementation for cleanup
 * 
 * Cleans up all device memory associated with the MacrocellGrid,
 * including minmax buffer and majorant texture.
 */
void MacrocellGrid::cleanup() {
    if (d_minmax) {
        CUDA_CHECK(cudaFree(d_minmax));
        d_minmax = nullptr;
    }
    cleanupMajorants();
}

//=============================================================================
// C WRAPPER FUNCTIONS FOR HOST CODE
//=============================================================================

/**
 * @brief C wrapper to clean up a MacrocellGrid from host code
 * 
 * This function allows renderer.cpp (compiled as C++) to clean up the MacrocellGrid
 * without needing to include the full CUDA header.
 * 
 * @param d_grid Device pointer to the MacrocellGrid to clean up
 */
extern "C" void cleanup_macrocell_grid(MacrocellGrid* d_grid) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Call the cleanup method
    h_grid.cleanup();
}

/**
 * @brief C wrapper to allocate and initialize a MacrocellGrid on device
 * 
 * @param gridDims Dimensions of the grid (x, y, z)
 * @param boundsMin Minimum corner of world bounds
 * @param boundsMax Maximum corner of world bounds
 * @return Device pointer to allocated MacrocellGrid
 */
extern "C" MacrocellGrid* allocate_macrocell_grid(uint3 gridDims, float3 boundsMin, float3 boundsMax) {
    AABox<float3> bounds;
    bounds.min = boundsMin;
    bounds.max = boundsMax;
    
    // Create on host
    MacrocellGrid h_grid;
    h_grid.allocate(gridDims, bounds);
    
    // Allocate on device
    MacrocellGrid* d_grid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grid, sizeof(MacrocellGrid)));
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
    
    return d_grid;
}

/**
 * @brief C wrapper to launch macrocell computation
 * 
 * @param d_grid Device pointer to MacrocellGrid
 * @param d_model Device pointer to INR model
 * @param time Time coordinate for model evaluation
 */
extern "C" void launch_compute_macrocells(MacrocellGrid* d_grid, void* d_model, float time) {
    if (!d_grid) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Launch computation
    h_grid.launchComputeMacrocells(reinterpret_cast<neural::FCNNModelDevice*>(d_model), time);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
}

/**
 * @brief C wrapper to launch majorant update
 * 
 * @param d_grid Device pointer to MacrocellGrid
 * @param h_tf Host pointer to TransferFunction
 */
extern "C" void launch_update_majorants(MacrocellGrid* d_grid, TransferFunction* h_tf) {
    if (!d_grid || !h_tf) return;
    
    // Copy grid from device to host
    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
    
    // Launch update
    h_grid.launchUpdateMajorants(*h_tf);
    
    // Copy back to device
    CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
}
