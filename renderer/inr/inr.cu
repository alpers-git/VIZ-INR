#include <cuda_runtime.h>
#include "fcnn_model.cuh"
#include "fcnn_model_tc.cuh"
#include "inr.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>

// Macro for CUDA error checking (non-throwing version for extern C functions)
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            return nullptr; \
        } \
    } while(0)

struct LayerData {
    std::vector<float> weight;
    std::vector<float> bias;
    int in_features;
    int out_features;
};

/**
 * Load INR weights from binary file to GPU memory
 * @param weights_path Path to the weights file
 * @return Pointer to FCNNModelDevice on GPU, or nullptr on error
 */
namespace INR {
// NOTE: Host-side evaluate kernels removed - all INR evaluation happens
// directly in GPU rendering kernels (core/launch_params.cu, accel/macrocell_grid.cu) via
// FCNNModelDevice::evaluate() called through launchParams.inrModel.

/**
 * Load weights from binary file to GPU device memory
 * @param weights_path Path to the binary weights file
 * @return Pointer to FCNNModelDevice on GPU, or nullptr on error
 */
neural::FCNNModelDevice* load_weights_to_gpu(const std::string& weights_path) {
    std::ifstream file(weights_path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open weights file: " << weights_path << std::endl;
        return nullptr;
    }
    
    // Read header
    int num_layers, gauss_rows, gauss_cols;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_rows), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_cols), sizeof(int));
    
    std::cout << "Loading INR weights: " << num_layers << " layers, Gaussian " 
              << gauss_rows << "x" << gauss_cols << std::endl;
    
    // Read Gaussian features matrix
    size_t gauss_size = gauss_rows * gauss_cols;
    std::vector<float> h_gaussian(gauss_size);
    file.read(reinterpret_cast<char*>(h_gaussian.data()), gauss_size * sizeof(float));
    
    // Read layer data
    std::vector<LayerData> layers(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        file.read(reinterpret_cast<char*>(&layers[i].in_features), sizeof(int));
        file.read(reinterpret_cast<char*>(&layers[i].out_features), sizeof(int));
        
        size_t weight_size = layers[i].in_features * layers[i].out_features;
        layers[i].weight.resize(weight_size);
        file.read(reinterpret_cast<char*>(layers[i].weight.data()), weight_size * sizeof(float));
        
        layers[i].bias.resize(layers[i].out_features);
        file.read(reinterpret_cast<char*>(layers[i].bias.data()), layers[i].out_features * sizeof(float));
    }
    file.close();
    
    // Allocate model struct on host
    neural::FCNNModelDevice* h_model = new neural::FCNNModelDevice();
    
    // Upload Gaussian matrix
    size_t gauss_bytes = gauss_size * sizeof(float);
    cudaMalloc(&h_model->d_gaussian_matrix, gauss_bytes);
    cudaMemcpy(h_model->d_gaussian_matrix, h_gaussian.data(), gauss_bytes, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload Gaussian matrix to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    // Upload each layer's weights and biases
    for (int i = 0; i < num_layers && i < 6; ++i) {
        size_t weight_bytes = layers[i].weight.size() * sizeof(float);
        size_t bias_bytes = layers[i].bias.size() * sizeof(float);
        
        cudaMalloc(&h_model->d_weights[i], weight_bytes);
        cudaMemcpy(h_model->d_weights[i], layers[i].weight.data(), weight_bytes, cudaMemcpyHostToDevice);
        
        cudaMalloc(&h_model->d_biases[i], bias_bytes);
        cudaMemcpy(h_model->d_biases[i], layers[i].bias.data(), bias_bytes, cudaMemcpyHostToDevice);
        
        if (cudaGetLastError() != cudaSuccess) {
            std::cerr << "Failed to upload layer " << i << " to GPU" << std::endl;
            delete h_model;
            return nullptr;
        }
    }
    
    // Set model parameters (FCNN-specific configuration)
    h_model->scale_lac = FCNNModel::kScaleLac;
    h_model->nangles = FCNNModel::kNAngles;
    h_model->nrows = FCNNModel::kNRows;
    h_model->ncols = FCNNModel::kNCols;
    
    // Allocate device copy of the model struct itself
    neural::FCNNModelDevice* d_model;
    cudaMalloc(&d_model, sizeof(neural::FCNNModelDevice));
    cudaMemcpy(d_model, h_model, sizeof(neural::FCNNModelDevice), cudaMemcpyHostToDevice);
    
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload model struct to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    delete h_model;  // Clean up host struct, return device pointer
    
    std::cout << "INR model weights uploaded to GPU successfully!" << std::endl;
    return d_model;
}

/**
 * Load weights from binary file to GPU device memory for batched (tensor core) model
 * @param weights_path Path to the binary weights file
 * @return Pointer to FCNNModelDeviceBatched on GPU, or nullptr on error
 */
neural::FCNNModelDeviceBatched* load_batched_weights_to_gpu(const std::string& weights_path) {
    std::ifstream file(weights_path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open weights file for batched model: " << weights_path << std::endl;
        return nullptr;
    }
    
    // Read header
    int num_layers, gauss_rows, gauss_cols;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_rows), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_cols), sizeof(int));
    
    std::cout << "Loading batched INR weights: " << num_layers << " layers, Gaussian " 
              << gauss_rows << "x" << gauss_cols << std::endl;
    
    // Read Gaussian features matrix
    size_t gauss_size = gauss_rows * gauss_cols;
    std::vector<float> h_gaussian(gauss_size);
    file.read(reinterpret_cast<char*>(h_gaussian.data()), gauss_size * sizeof(float));
    
    // Read layer data
    std::vector<LayerData> layers(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        file.read(reinterpret_cast<char*>(&layers[i].in_features), sizeof(int));
        file.read(reinterpret_cast<char*>(&layers[i].out_features), sizeof(int));
        
        size_t weight_size = layers[i].in_features * layers[i].out_features;
        layers[i].weight.resize(weight_size);
        file.read(reinterpret_cast<char*>(layers[i].weight.data()), weight_size * sizeof(float));
        
        layers[i].bias.resize(layers[i].out_features);
        file.read(reinterpret_cast<char*>(layers[i].bias.data()), layers[i].out_features * sizeof(float));
    }
    file.close();
    
    // Allocate model struct on host
    neural::FCNNModelDeviceBatched* h_model = new neural::FCNNModelDeviceBatched();
    
    // Upload Gaussian matrix
    size_t gauss_bytes = gauss_size * sizeof(float);
    cudaMalloc(&h_model->d_gaussian_matrix, gauss_bytes);
    cudaMemcpy(h_model->d_gaussian_matrix, h_gaussian.data(), gauss_bytes, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload Gaussian matrix to GPU (batched)" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    // Upload each layer's weights and biases
    for (int i = 0; i < num_layers && i < 6; ++i) {
        size_t weight_bytes = layers[i].weight.size() * sizeof(float);
        size_t bias_bytes = layers[i].bias.size() * sizeof(float);
        
        // Upload FP32 weights (used by scalar fallback path + output layer 5)
        cudaMalloc(&h_model->d_weights[i], weight_bytes);
        cudaMemcpy(h_model->d_weights[i], layers[i].weight.data(), weight_bytes, cudaMemcpyHostToDevice);
        
        cudaMalloc(&h_model->d_biases[i], bias_bytes);
        cudaMemcpy(h_model->d_biases[i], layers[i].bias.data(), bias_bytes, cudaMemcpyHostToDevice);
        
        // Pre-convert hidden layers 0-4 to FP16 for tensor core path
        // Halves global memory bandwidth during WMMA weight tile loading
        if (i < 5) {
            size_t num_weights = layers[i].weight.size();
            size_t fp16_bytes = num_weights * sizeof(__half);
            std::vector<__half> h_weights_fp16(num_weights);
            for (size_t j = 0; j < num_weights; ++j) {
                h_weights_fp16[j] = __float2half_rn(layers[i].weight[j]);
            }
            cudaMalloc(&h_model->d_weights_fp16[i], fp16_bytes);
            cudaMemcpy(h_model->d_weights_fp16[i], h_weights_fp16.data(), fp16_bytes, cudaMemcpyHostToDevice);
        }
        
        if (cudaGetLastError() != cudaSuccess) {
            std::cerr << "Failed to upload layer " << i << " to GPU (batched)" << std::endl;
            delete h_model;
            return nullptr;
        }
    }
    
    // Set model parameters (FCNN-specific configuration)
    h_model->scale_lac = FCNNModel::kScaleLac;
    h_model->nangles = FCNNModel::kNAngles;
    h_model->nrows = FCNNModel::kNRows;
    h_model->ncols = FCNNModel::kNCols;
    
    // Allocate device copy of the model struct itself
    neural::FCNNModelDeviceBatched* d_model;
    cudaMalloc(&d_model, sizeof(neural::FCNNModelDeviceBatched));
    cudaMemcpy(d_model, h_model, sizeof(neural::FCNNModelDeviceBatched), cudaMemcpyHostToDevice);
    
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload batched model struct to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    delete h_model;  // Clean up host struct, return device pointer
    
    std::cout << "Batched INR model weights uploaded to GPU successfully!" << std::endl;
    return d_model;
}

} // namespace INR

// ============================================================================
// FCNNModel Implementation
// ============================================================================

namespace INR {

FCNNModel::~FCNNModel() {
    if (device_model_) {
        // TODO: Implement proper cleanup of GPU memory for scalar model
        // For now, relies on RAII
    }
    if (device_model_batched_) {
        // TODO: Implement proper cleanup of GPU memory for batched model
        // For now, relies on RAII
    }
}

bool FCNNModel::initialize() {
    if (isReady()) {
        return true;  // Already initialized
    }
    
    // Convert .pth path to _weights.bin if necessary
    std::string weights_path = model_path_;
    if (model_path_.length() > 4 && 
        model_path_.substr(model_path_.length() - 4) == ".pth") {
        weights_path = model_path_.substr(0, model_path_.length() - 4) + "_weights.bin";
        std::cout << "Converting .pth path to weights path: " << weights_path << std::endl;
    }
    
    // Load scalar model (standard per-sample evaluation)
    device_model_ = load_weights_to_gpu(weights_path);
    if (!device_model_) {
        return false;
    }
    
    // Load batched model (tensor core optimized for wavefront rendering)
    device_model_batched_ = load_batched_weights_to_gpu(weights_path);
    if (!device_model_batched_) {
        std::cerr << "Warning: Could not load batched model, tensor core rendering unavailable" << std::endl;
        // Continue anyway - scalar model is sufficient for most rendering modes
    }
    
    return true;
}

// Single coordinate evaluation kernel
__global__ void evaluate_single_kernel(neural::FCNNModelDevice* model, float4 coords, float* output) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *output = model->evaluate(coords);
    }
}

// Batch coordinate evaluation kernel
__global__ void evaluate_batch_kernel(neural::FCNNModelDevice* model, const float4* coords, float* output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = model->evaluate(coords[idx]);
    }
}

float FCNNModel::evaluate(float4 coords) const {
    if (!device_model_) return 0.0f;
    
    float* d_output;
    cudaMalloc(&d_output, sizeof(float));
    
    evaluate_single_kernel<<<1, 1>>>(static_cast<neural::FCNNModelDevice*>(device_model_), coords, d_output);
    cudaDeviceSynchronize();
    
    float result;
    cudaMemcpy(&result, d_output, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    
    return result;
}

float* FCNNModel::evaluate(const float4* d_coordinates, size_t count) const {
    if (!device_model_ || count == 0) return nullptr;
    
    float* d_output;
    cudaMalloc(&d_output, count * sizeof(float));
    
    const int block_size = 256;
    const int num_blocks = (count + block_size - 1) / block_size;
    
    evaluate_batch_kernel<<<num_blocks, block_size>>>(
        static_cast<neural::FCNNModelDevice*>(device_model_), d_coordinates, d_output, count);
    cudaDeviceSynchronize();
    
    return d_output;  // Caller must free this
}

std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox) {
    // Check file extension to determine model type
    size_t dot_pos = modelPath.find_last_of('.');
    if (dot_pos != std::string::npos) {
        std::string extension = modelPath.substr(dot_pos + 1);
        std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
        
        if (extension == "bin" || extension == "pth") {
            // For now, assume all models are FCNN
            return std::make_unique<FCNNModel>(modelPath, bbox);
        }
    }
    
    std::cerr << "Unknown model format: " << modelPath << std::endl;
    std::cerr << "Supported formats: .bin, .pth" << std::endl;
    return nullptr;
}

} // namespace INR
