#pragma once

namespace neural {

/**
 * Base interface concept for neural network modules
 * All modules should implement a forward function
 */
template<int NumInputs, int NumOutputs>
struct IModule {
    // Interface: Modules should implement forward()
    // __device__ void forward(const float* input, float* output) const;
};

/**
 * Identity module - passes input through unchanged
 */
template<int NumInputs>
struct Identity : IModule<NumInputs, NumInputs> {
    __device__ void forward(const float* x, float* y) const {
        #pragma unroll 8
        for (int i = 0; i < NumInputs; ++i) {
            y[i] = x[i];
        }
    }
};

/**
 * Sequential chain of two modules
 * Connects the output of ModuleA to the input of ModuleB
 */
template<int NumInputs, int Mid, int NumOutputs, 
         typename ModuleA, typename ModuleB>
struct SequentialChain : IModule<NumInputs, NumOutputs> {
    ModuleA first;
    ModuleB second;
    
    __device__ void forward(const float* x, float* y) const {
        float intermediate[Mid];
        first.forward(x, intermediate);
        second.forward(intermediate, y);
    }
};

} // namespace neural
