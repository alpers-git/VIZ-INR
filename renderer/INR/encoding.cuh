#pragma once

#include "common.cuh"

namespace neural {

/**
 * Positional encoding using sinusoidal functions
 * Encodes input coordinates into a higher dimensional space using:
 * [x, sin(2^0 * x), cos(2^0 * x), sin(2^1 * x), cos(2^1 * x), ..., sin(2^(NumFreqs-1) * x), cos(2^(NumFreqs-1) * x)]
 * 
 * Output dimension: NumInputs * (NumFreqs * 2 + 1)
 */
template<int NumInputs, int NumFreqs>
struct Posenc : IModule<NumInputs, NumInputs * (NumFreqs * 2 + 1)> {
    
    __device__ void forward(const float* x, float* out) const {
        constexpr int NumOutputs = NumInputs * (NumFreqs * 2 + 1);
        
        // Copy input values first
        #pragma unroll
        for (int i = 0; i < NumInputs; ++i) {
            out[i] = x[i];
        }
        
        // Apply sinusoidal encoding at different frequencies
        #pragma unroll
        for (int i = 0; i < NumFreqs; ++i) {
            float f = powf(2.0f, static_cast<float>(i));
            
            #pragma unroll
            for (int j = 0; j < NumInputs; ++j) {
                float s, c;
                sincosf(f * x[j], &s, &c);
                out[NumInputs + 2 * NumInputs * i + j] = s;
                out[2 * NumInputs + 2 * NumInputs * i + j] = c;
            }
        }
    }
};

/**
 * Gaussian Fourier Features
 * Maps input coordinates through random Gaussian matrix followed by sin/cos
 * output = [cos(2π * B @ x), sin(2π * B @ x)]
 * 
 * where B is a [NumInputs, NumFeatures] Gaussian random matrix
 * Output dimension: NumFeatures * 2
 */
template<int NumInputs, int NumFeatures>
struct GaussianFourierFeatures : IModule<NumInputs, NumFeatures * 2> {
    const float* gaussian_matrix;  // [NumInputs * NumFeatures] stored row-major by NumFeatures
    
    __device__ GaussianFourierFeatures(const float* B) : gaussian_matrix(B) {}
    
    __device__ void forward(const float* x, float* out) const {
        constexpr float TWO_PI = 6.28318530718f;
        
        // Compute B @ x for each feature
        float projections[NumFeatures];
        
        #pragma unroll
        for (int j = 0; j < NumFeatures; ++j) {
            float acc = 0.0f;
            
            #pragma unroll
            for (int i = 0; i < NumInputs; ++i) {
                acc += gaussian_matrix[i * NumFeatures + j] * x[i];
            }
            
            projections[j] = acc * TWO_PI;
        }
        
        // Apply sin and cos
        #pragma unroll
        for (int i = 0; i < NumFeatures; ++i) {
            float s, c;
            sincosf(projections[i], &s, &c);
            out[i] = c;  // cosine first
            out[i + NumFeatures] = s;  // then sine
        }
    }
};

/**
 * Simple scaling layer
 * y = x * scale
 */
template<int NumFeatures>
struct Scale : IModule<NumFeatures, NumFeatures> {
    float scale;
    
    __device__ Scale(float s) : scale(s) {}
    
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll
        for (int i = 0; i < NumFeatures; ++i) {
            y[i] = x[i] * scale;
        }
    }
};

} // namespace neural
