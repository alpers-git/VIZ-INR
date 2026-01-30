#pragma once

#include <vector_types.h>
#include <algorithm>

// Handle CUDA types for both CUDA and C++ compilation
#ifdef __CUDACC__
    #include <cuda_runtime.h>
#else
    // When compiling with C++ compiler, provide stubs for CUDA keywords and types
    #ifndef __host__
        #define __host__
    #endif
    #ifndef __device__
        #define __device__
    #endif
    // Use unsigned long long as placeholder for cudaTextureObject_t in C++ compilation
    typedef unsigned long long cudaTextureObject_t;
#endif

/**
 * @brief GPU-compatible transfer function structure
 * 
 * This struct holds a 1D texture for colormap + transparency mapping
 * and the value range it's mapped to. The texture is stored in CUDA
 * texture memory for optimal cached access during rendering.
 */
struct TransferFunction {
    // CUDA texture object for the colormap (RGBA)
    cudaTextureObject_t colormapTexture;
    
    // Value range that the colormap is mapped to
    float2 valueRange;  // x = min value, y = max value
    float opacityScale; // Scale factor for opacity
    
    /**
     * @brief Default constructor
     */
    __host__ __device__ TransferFunction() 
        : colormapTexture(0),
          valueRange({0.0f, 1.0f}),
          opacityScale(1.0f) {}
    
    /**
     * @brief Constructor with value range
     */
    __host__ __device__ TransferFunction(float minVal, float maxVal)
        : colormapTexture(0),
          valueRange({minVal, maxVal}),
          opacityScale(1.0f) {}
    
    /**
     * @brief Sample the transfer function at a normalized position [0,1]
     * @param t Normalized position in the colormap [0,1]
     * @return RGBA color (float4)
     * 
     * Note: This function is only available in device code (CUDA kernels)
     */
    __device__ inline float4 sample(float t) const;
    
    /**
     * @brief Map a value to the colormap using the value range
     * @param value The input value to map
     * @return RGBA color with scaled opacity
     * 
     * Note: This function is only available in device code (CUDA kernels)
     */
    __device__ inline float4 map(float value) const;
    
    /**
     * @brief Get the normalized position for a value
     * @param value The input value
     * @return Normalized position [0,1]
     */
    __host__ __device__ inline float normalize(float value) const {
        float t = (value - valueRange.x) / (valueRange.y - valueRange.x);
#ifdef __CUDA_ARCH__
        // Device code - use CUDA intrinsics
        return fmaxf(0.0f, fminf(1.0f, t));
#else
        // Host code - use standard library
        return std::max(0.0f, std::min(1.0f, t));
#endif
    }
};

/**
 * @brief Helper class for managing transfer function resources on CPU side
 * 
 * This class handles the creation and destruction of CUDA texture objects
 * and provides methods to upload colormap data to GPU.
 */
class TransferFunctionManager {
public:
    /**
     * @brief Create a transfer function texture from RGBA data
     * @param colormapData Host array of RGBA values (float4 array)
     * @param width Number of entries in the colormap
     * @param minValue Minimum value of the range
     * @param maxValue Maximum value of the range
     * @return TransferFunction struct with initialized texture
     */
    static TransferFunction create(const float4* colormapData, int width, 
                                   float minValue = 0.0f, float maxValue = 1.0f);
    
    /**
     * @brief Create a transfer function texture from separate color and alpha arrays
     * @param colorData Host array of RGB values (float3 array)
     * @param alphaData Host array of alpha values (float array)
     * @param width Number of entries in the colormap
     * @param minValue Minimum value of the range
     * @param maxValue Maximum value of the range
     * @return TransferFunction struct with initialized texture
     */
    static TransferFunction create(const float3* colorData, const float* alphaData, int width,
                                   float minValue = 0.0f, float maxValue = 1.0f);
    
    /**
     * @brief Update an existing transfer function's colormap
     * @param tf Transfer function to update
     * @param colormapData New RGBA data
     * @param width Number of entries
     */
    static void update(TransferFunction& tf, const float4* colormapData, int width);
    
    /**
     * @brief Update the value range of a transfer function
     * @param tf Transfer function to update
     * @param minValue New minimum value
     * @param maxValue New maximum value
     */
    static void updateRange(TransferFunction& tf, float minValue, float maxValue);
    
    /**
     * @brief Destroy a transfer function and free its resources
     * @param tf Transfer function to destroy
     */
    static void destroy(TransferFunction& tf);
    
private:
    /**
     * @brief Create CUDA texture object from RGBA array
     */
    static cudaTextureObject_t createTextureObject(const float4* data, int width);
};

// =============================================================================
// Device Function Implementations (only compiled in CUDA files)
// =============================================================================

#ifdef __CUDACC__
__device__ inline float4 TransferFunction::sample(float t) const {
    // Sample the 1D texture using hardware interpolation
    return tex1D<float4>(colormapTexture, t);
}

__device__ inline float4 TransferFunction::map(float value) const {
    // Normalize value to [0,1] based on value range
    float t = (value - valueRange.x) / (valueRange.y - valueRange.x);
    // Clamp to [0,1]
    t = fmaxf(0.0f, fminf(1.0f, t));
    float4 sam = sample(t);
    sam.w = sam.w * opacityScale;
    return sam;
}
#endif // __CUDACC__
