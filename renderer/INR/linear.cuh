#pragma once

#include "common.cuh"

namespace neural {

/**
 * Fully connected linear layer
 * y = weight @ x + bias
 * 
 * Weight matrix stored in row-major order: [NumOutputs, NumInputs]
 * Each row of the weight matrix corresponds to one output feature
 */
template<int NumInputs, int NumOutputs>
struct Linear : IModule<NumInputs, NumOutputs> {
    const float* weight;  // [NumOutputs * NumInputs] row-major
    const float* bias;    // [NumOutputs]
    
    __device__ Linear(const float* w, const float* b) : weight(w), bias(b) {}
    
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll
        for (int row = 0; row < NumOutputs; ++row) {
            float acc = bias[row];
            
            #pragma unroll
            for (int col = 0; col < NumInputs; ++col) {
                acc += weight[row * NumInputs + col] * x[col];
            }
            
            y[row] = acc;
        }
    }
};

/**
 * Linear layer with activation function
 * Combines linear transformation with activation in one step
 */
template<int NumInputs, int NumOutputs, typename Activation>
struct LinearWithActivation : IModule<NumInputs, NumOutputs> {
    const float* weight;
    const float* bias;
    Activation activation;
    
    __device__ LinearWithActivation(const float* w, const float* b) 
        : weight(w), bias(b) {}
    
    __device__ void forward(const float* x, float* y) const {
        float temp[NumOutputs];
        
        // Linear transformation
        #pragma unroll
        for (int row = 0; row < NumOutputs; ++row) {
            float acc = bias[row];
            
            #pragma unroll
            for (int col = 0; col < NumInputs; ++col) {
                acc += weight[row * NumInputs + col] * x[col];
            }
            
            temp[row] = acc;
        }
        
        // Apply activation
        activation.forward(temp, y);
    }
};

} // namespace neural
