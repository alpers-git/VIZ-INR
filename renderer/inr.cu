#include <cuda_runtime.h>
#include "INR/fcnn_model.cuh"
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

extern "C" void* allocate_inr_model() {
    neural::FCNNModelDevice* model = new neural::FCNNModelDevice();
    return reinterpret_cast<void*>(model);
}

extern "C" void* load_inr_weights_to_gpu(const char* weights_path) {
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
    
    // Allocate model struct
    neural::FCNNModelDevice* model = new neural::FCNNModelDevice();
    
    // Upload Gaussian matrix
    size_t gauss_bytes = gauss_size * sizeof(float);
    CUDA_CHECK(cudaMalloc(&model->d_gaussian_matrix, gauss_bytes));
    CUDA_CHECK(cudaMemcpy(model->d_gaussian_matrix, h_gaussian.data(), gauss_bytes, cudaMemcpyHostToDevice));
    
    // Upload each layer's weights and biases
    for (int i = 0; i < num_layers && i < 6; ++i) {
        size_t weight_bytes = layers[i].weight.size() * sizeof(float);
        size_t bias_bytes = layers[i].bias.size() * sizeof(float);
        
        CUDA_CHECK(cudaMalloc(&model->d_weights[i], weight_bytes));
        CUDA_CHECK(cudaMemcpy(model->d_weights[i], layers[i].weight.data(), weight_bytes, cudaMemcpyHostToDevice));
        
        CUDA_CHECK(cudaMalloc(&model->d_biases[i], bias_bytes));
        CUDA_CHECK(cudaMemcpy(model->d_biases[i], layers[i].bias.data(), bias_bytes, cudaMemcpyHostToDevice));
    }
    
    // Set model parameters
    model->scale_lac = 0.1f;  // From config
    model->nangles = 181;
    model->nrows = 512;
    model->ncols = 512;
    
    // Allocate device copy
    neural::FCNNModelDevice* d_model;
    CUDA_CHECK(cudaMalloc(&d_model, sizeof(neural::FCNNModelDevice)));
    CUDA_CHECK(cudaMemcpy(d_model, model, sizeof(neural::FCNNModelDevice), cudaMemcpyHostToDevice));
    
    delete model;  // Clean up host struct, return device pointer
    
    std::cout << "INR model weights uploaded to GPU successfully!" << std::endl;
    return reinterpret_cast<void*>(d_model);
}

extern "C" void free_inr_model(void* model_ptr) {
    if (!model_ptr) return;
    
    // Note: This doesn't free the individual weight arrays
    // Should be enhanced to properly clean up all allocations
    cudaFree(model_ptr);
}
