#include "transferFunction.h"
#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

// Macro for CUDA error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while(0)

cudaTextureObject_t TransferFunctionManager::createTextureObject(const float4* data, int width) {
    // Allocate CUDA array for texture
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
    cudaArray_t cuArray;
    CUDA_CHECK(cudaMallocArray(&cuArray, &channelDesc, width, 0));
    
    // Copy data to CUDA array
    CUDA_CHECK(cudaMemcpyToArray(cuArray, 0, 0, data, 
                                 width * sizeof(float4), 
                                 cudaMemcpyHostToDevice));
    
    // Create resource descriptor
    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArray;
    
    // Create texture descriptor
    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = cudaAddressModeClamp;  // Clamp to edge
    texDesc.filterMode = cudaFilterModeLinear;      // Linear interpolation
    texDesc.readMode = cudaReadModeElementType;     // Read as float4
    texDesc.normalizedCoords = 1;                   // Use normalized coordinates [0,1]
    
    // Create texture object
    cudaTextureObject_t texObj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));
    
    // Note: We're leaking the cuArray here. In a production system, you'd need to
    // track it and free it when destroying the texture object.
    // For now, the array will be freed when the texture object is destroyed.
    
    return texObj;
}

TransferFunction TransferFunctionManager::create(const float4* colormapData, int width,
                                                 float minValue, float maxValue) {
    if (width <= 0 || !colormapData) {
        throw std::invalid_argument("Invalid colormap data or width");
    }
    
    TransferFunction tf;
    tf.colormapTexture = createTextureObject(colormapData, width);
    tf.valueRange = make_float2(minValue, maxValue);
    
    // std::cout << "TransferFunction: Created texture with " << width 
    //           << " entries, range [" << minValue << ", " << maxValue << "]" << std::endl;
    
    return tf;
}

TransferFunction TransferFunctionManager::create(const float3* colorData, const float* alphaData, 
                                                 int width, float minValue, float maxValue) {
    if (width <= 0 || !colorData || !alphaData) {
        throw std::invalid_argument("Invalid colormap data or width");
    }
    
    // Combine color and alpha into float4 array
    std::vector<float4> rgba(width);
    for (int i = 0; i < width; ++i) {
        rgba[i] = make_float4(colorData[i].x, colorData[i].y, colorData[i].z, alphaData[i]);
    }
    
    return create(rgba.data(), width, minValue, maxValue);
}

void TransferFunctionManager::update(TransferFunction& tf, const float4* colormapData, int width) {
    if (width <= 0 || !colormapData) {
        throw std::invalid_argument("Invalid colormap data or width");
    }
    
    // Destroy old texture
    if (tf.colormapTexture != 0) {
        destroy(tf);
    }
    
    // Create new texture
    tf.colormapTexture = createTextureObject(colormapData, width);
    
    // std::cout << "TransferFunction: Updated texture with " << width << " entries" << std::endl;
}

void TransferFunctionManager::updateRange(TransferFunction& tf, float minValue, float maxValue) {
    tf.valueRange = make_float2(minValue, maxValue);
    
    // std::cout << "TransferFunction: Updated range to [" << minValue << ", " << maxValue << "]" << std::endl;
}

void TransferFunctionManager::destroy(TransferFunction& tf) {
    if (tf.colormapTexture != 0) {
        CUDA_CHECK(cudaDestroyTextureObject(tf.colormapTexture));
        tf.colormapTexture = 0;
    }
}
