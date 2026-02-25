#pragma once

#include "common.cuh"

namespace neural {

/**
 * Base interface for activation functions
 */
template<int NumFeatures>
struct IActivation : IModule<NumFeatures, NumFeatures> {
    // Interface: Modules should implement forward()
};

/**
 * ReLU activation function
 * y = max(x, 0)
 */
template<int NumFeatures>
struct ReLU : IActivation<NumFeatures> {
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll 8
        for (int i = 0; i < NumFeatures; ++i) {
            y[i] = fmaxf(x[i], 0.0f);
        }
    }
};

/**
 * Swish activation function (SiLU)
 * y = x / (1 + exp(-x))
 */
template<int NumFeatures>
struct Swish : IActivation<NumFeatures> {
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll 8
        for (int i = 0; i < NumFeatures; ++i) {
            y[i] = x[i] / (1.0f + expf(-x[i]));
        }
    }
};

/**
 * Sigmoid activation function
 * y = 1 / (1 + exp(-x))
 */
template<int NumFeatures>
struct Sigmoid : IActivation<NumFeatures> {
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll 8
        for (int i = 0; i < NumFeatures; ++i) {
            y[i] = 1.0f / (1.0f + expf(-x[i]));
        }
    }
};

/**
 * Identity activation (no activation)
 * y = x
 */
template<int NumFeatures>
struct NoActivation : IActivation<NumFeatures> {
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll 8
        for (int i = 0; i < NumFeatures; ++i) {
            y[i] = x[i];
        }
    }
};

} // namespace neural
