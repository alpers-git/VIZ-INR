#pragma once

#include "common.cuh"
#include "activation.cuh"
#include "linear.cuh"
#include "encoding.cuh"
#include "inr_model_interface.cuh"

namespace neural {

/**
 * FCNN Model for Implicit Neural Representation
 * Architecture:
 * 1. Gaussian Fourier Features encoding (4 -> 256)
 * 2. 5 Linear layers with Swish activation (256 -> 256)
 * 3. Final linear layer (256 -> 1)
 * 4. Scale by scale_lac
 * 
 * This matches the architecture from the training code.
 */
template<int NumInputs = 4, int NumFeatures = 128, int HiddenDim = 256, int NumLayers = 5>
struct FCNNModel {
    // Gaussian feature encoding parameters
    const float* gaussian_matrix;  // [NumInputs, NumFeatures]
    
    // Network layers
    const float* layer0_weight;  // [HiddenDim, HiddenDim]
    const float* layer0_bias;
    
    const float* layer1_weight;
    const float* layer1_bias;
    
    const float* layer2_weight;
    const float* layer2_bias;
    
    const float* layer3_weight;
    const float* layer3_bias;
    
    const float* layer4_weight;
    const float* layer4_bias;
    
    const float* layer5_weight;  // [1, HiddenDim]
    const float* layer5_bias;
    
    float scale_lac;
    
    /**
     * Initialize the model with pointers to GPU memory
     */
    __device__ FCNNModel(
        const float* gauss,
        const float* l0_w, const float* l0_b,
        const float* l1_w, const float* l1_b,
        const float* l2_w, const float* l2_b,
        const float* l3_w, const float* l3_b,
        const float* l4_w, const float* l4_b,
        const float* l5_w, const float* l5_b,
        float scale
    ) : gaussian_matrix(gauss),
        layer0_weight(l0_w), layer0_bias(l0_b),
        layer1_weight(l1_w), layer1_bias(l1_b),
        layer2_weight(l2_w), layer2_bias(l2_b),
        layer3_weight(l3_w), layer3_bias(l3_b),
        layer4_weight(l4_w), layer4_bias(l4_b),
        layer5_weight(l5_w), layer5_bias(l5_b),
        scale_lac(scale) {}
    
    /**
     * Forward pass through the network
     * @param input Normalized input coordinates [NumInputs]
     * @param output Output value (single float)
     */
    __device__ void forward(const float* input, float* output) const {
        constexpr int EncodedDim = NumFeatures * 2;  // cos and sin
        
        // Step 1: Gaussian Fourier Features
        float encoded[EncodedDim];
        GaussianFourierFeatures<NumInputs, NumFeatures> encoding(gaussian_matrix);
        encoding.forward(input, encoded);
        
        // Step 2: Hidden layers with Swish activation
        float hidden0[HiddenDim];
        LinearWithActivation<EncodedDim, HiddenDim, Swish<HiddenDim>> 
            layer0(layer0_weight, layer0_bias);
        layer0.forward(encoded, hidden0);
        
        float hidden1[HiddenDim];
        LinearWithActivation<HiddenDim, HiddenDim, Swish<HiddenDim>> 
            layer1(layer1_weight, layer1_bias);
        layer1.forward(hidden0, hidden1);
        
        float hidden2[HiddenDim];
        LinearWithActivation<HiddenDim, HiddenDim, Swish<HiddenDim>> 
            layer2(layer2_weight, layer2_bias);
        layer2.forward(hidden1, hidden2);
        
        float hidden3[HiddenDim];
        LinearWithActivation<HiddenDim, HiddenDim, Swish<HiddenDim>> 
            layer3(layer3_weight, layer3_bias);
        layer3.forward(hidden2, hidden3);
        
        float hidden4[HiddenDim];
        LinearWithActivation<HiddenDim, HiddenDim, Swish<HiddenDim>> 
            layer4(layer4_weight, layer4_bias);
        layer4.forward(hidden3, hidden4);
        
        // Step 3: Output layer (no activation)
        float raw_output;
        Linear<HiddenDim, 1> layer5(layer5_weight, layer5_bias);
        layer5.forward(hidden4, &raw_output);
        
        // Step 4: Scale output
        *output = raw_output * scale_lac;
    }
    
    /**
     * Convenience method for single coordinate evaluation
     * @param coords float4 containing (x, y, z, t) in order: {t, z, y, x}
     */
    __device__ float evaluate(float4 coords) const {
        float input[NumInputs] = {coords.w, coords.z, coords.y, coords.x};  // t, z, y, x
        float output;
        forward(input, &output);
        return output;
    }
};

/**
 * Simplified FCNN Model wrapper that can be called from kernel
 * Stores device pointers to all weight data
 * 
 * Uses CRTP to inherit from INRModelBase for interface compatibility.
 * This is a scalar evaluation model (one sample per thread).
 */
struct FCNNModelDevice : public INRModelBase<FCNNModelDevice> {
    // Evaluation tag for compile-time dispatch
    using EvalTag = ScalarEvalTag;
    
    // Model parameters on device
    float* d_gaussian_matrix;
    float* d_weights[6];  // Pointers to weight matrices for each layer
    float* d_biases[6];   // Pointers to bias vectors for each layer
    float scale_lac;
    
    // Geometry parameters for coordinate normalization
    int nangles;
    int nrows;
    int ncols;
    
    /**
     * Normalize coordinates from world space to [-1, 1]
     */
    __device__ void normalize_coordinates(float t, float x, float y, float z, float* normalized) const {
        normalized[0] = -1.0f + (t / nangles) * 2.0f;  // time
        normalized[1] = -1.0f + (z / nrows) * 2.0f;    // z
        normalized[2] = -1.0f + (y / ncols) * 2.0f;    // y
        normalized[3] = -1.0f + (x / ncols) * 2.0f;    // x
    }
    
    /**
     * Implementation of the CRTP evaluate interface
     * @param coord float4 containing (x, y, z, t) coordinates
     */
    __device__ float evaluate_impl(float4 coord) const {
        // Create model instance
        FCNNModel<4, 128, 256, 5> model(
            d_gaussian_matrix,
            d_weights[0], d_biases[0],
            d_weights[1], d_biases[1],
            d_weights[2], d_biases[2],
            d_weights[3], d_biases[3],
            d_weights[4], d_biases[4],
            d_weights[5], d_biases[5],
            scale_lac
        );
        
        // Run inference
        return model.evaluate(coord);
    }
    
    /**
     * Legacy evaluate method - calls CRTP interface
     * @param coord float4 containing (x, y, z, t) coordinates  
     */
    __device__ float evaluate(float4 coord) const {
        return evaluate_impl(coord);
    }
};

} // namespace neural
