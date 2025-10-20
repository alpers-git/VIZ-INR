#include "inr.h"
#include <iostream>
#include <memory>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <cstring>

namespace INR {

std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox) {
    // Check file extension to determine model type
    size_t dot_pos = modelPath.find_last_of('.');
    if (dot_pos != std::string::npos) {
        std::string extension = modelPath.substr(dot_pos + 1);
        std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
        
        if (extension == "bin") {
            return std::make_unique<FCNNModel>(modelPath, bbox);
        } else if (extension == "pth") {
            // For .pth files, look for corresponding .bin file
            std::string binPath = modelPath.substr(0, modelPath.length() - 4) + "_weights.bin";
            std::cout << "Looking for binary weights file: " << binPath << std::endl;
            return std::make_unique<FCNNModel>(binPath, bbox);
        }
    }
    
    std::cerr << "Unknown model format: " << modelPath << std::endl;
    std::cerr << "Supported formats: .bin, .pth (requires corresponding _weights.bin file)" << std::endl;
    return nullptr;
}

// ============================================================================
// FCNNModel Implementation
// ============================================================================

FCNNModel::FCNNModel(const std::string& binPath, AABox<float3> bbox)
    : INRModelBase(binPath) {
    bounding_box_ = bbox;
}

FCNNModel::~FCNNModel() = default;

bool FCNNModel::initialize(ExecutionMode mode) {
    execution_mode_ = mode;
    
    if (mode == ExecutionMode::CUDA) {
        std::cerr << "Warning: CUDA mode not yet implemented, using CPU" << std::endl;
        execution_mode_ = ExecutionMode::CPU;
    }
    
    ready_ = loadWeights(model_path_);
    return ready_;
}

bool FCNNModel::isReady() const {
    return ready_;
}

bool FCNNModel::loadWeights(const std::string& binPath) {
    std::ifstream file(binPath, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Error: Cannot open weights file: " << binPath << std::endl;
        return false;
    }
    
    std::cout << "Loading weights from: " << binPath << std::endl;
    
    // Read header: num_layers, gauss_rows, gauss_cols
    int num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_rows_), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_cols_), sizeof(int));
    
    std::cout << "  Number of layers: " << num_layers << std::endl;
    std::cout << "  Gaussian features shape: [" << gauss_rows_ << ", " << gauss_cols_ << "]" << std::endl;
    
    // Read Gaussian features
    size_t gauss_size = gauss_rows_ * gauss_cols_;
    gaussian_features_.resize(gauss_size);
    file.read(reinterpret_cast<char*>(gaussian_features_.data()), gauss_size * sizeof(float));
    
    std::cout << "  First 5 Gaussian features: ";
    for (int i = 0; i < std::min(5, (int)gauss_size); ++i) {
        std::cout << gaussian_features_[i] << " ";
    }
    std::cout << std::endl;
    
    // Read layers
    layers_.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        Layer& layer = layers_[i];
        
        // Read dimensions
        file.read(reinterpret_cast<char*>(&layer.out_features), sizeof(int));
        file.read(reinterpret_cast<char*>(&layer.in_features), sizeof(int));
        
        std::cout << "  Layer " << i << ": [" << layer.out_features << ", " << layer.in_features << "]" << std::endl;
        
        // Read weight matrix
        size_t weight_size = layer.out_features * layer.in_features;
        layer.weight.resize(weight_size);
        file.read(reinterpret_cast<char*>(layer.weight.data()), weight_size * sizeof(float));
        
        // Read bias vector
        layer.bias.resize(layer.out_features);
        file.read(reinterpret_cast<char*>(layer.bias.data()), layer.out_features * sizeof(float));
        
        std::cout << "    Weight[0:5]: ";
        for (int j = 0; j < std::min(5, (int)weight_size); ++j) {
            std::cout << layer.weight[j] << " ";
        }
        std::cout << std::endl;
        
        std::cout << "    Bias[0:5]: ";
        for (int j = 0; j < std::min(5, layer.out_features); ++j) {
            std::cout << layer.bias[j] << " ";
        }
        std::cout << std::endl;
    }
    
    file.close();
    std::cout << "Weights loaded successfully!" << std::endl;
    return true;
}

void FCNNModel::normalizeCoordinates(float t, float x, float y, float z, float* normalized) const {
    normalized[0] = -1.0f + (t / nangles_) * 2.0f;  // time
    normalized[1] = -1.0f + (z / nrows_) * 2.0f;    // z
    normalized[2] = -1.0f + (y / ncols_) * 2.0f;    // y
    normalized[3] = -1.0f + (x / ncols_) * 2.0f;    // x
}

float FCNNModel::swish(float x) const {
    return x / (1.0f + std::exp(-x));
}

void FCNNModel::matmul(const float* input, int in_size, const Layer& layer, float* output) const {
    // Perform: output = weight @ input + bias
    // weight is [out_features, in_features] stored row-major
    
    for (int i = 0; i < layer.out_features; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < layer.in_features; ++j) {
            sum += layer.weight[i * layer.in_features + j] * input[j];
        }
        output[i] = sum + layer.bias[i];
    }
}

float FCNNModel::evaluate(float x, float y, float z, float t) const {
    if (!isReady()) {
        std::cerr << "Model not ready for inference" << std::endl;
        return 0.0f;
    }
    
    // Step 1: Normalize coordinates
    float normalized[4];
    normalizeCoordinates(t, x, y, z, normalized);
    
    // Step 2: Apply Gaussian features (Fourier feature encoding)
    // ff = input @ gauss * 2 * pi
    // Then concatenate [cos(ff), sin(ff)]
    std::vector<float> ff(gauss_cols_);
    for (int j = 0; j < gauss_cols_; ++j) {
        float sum = 0.0f;
        for (int i = 0; i < gauss_rows_; ++i) {
            sum += normalized[i] * gaussian_features_[i * gauss_cols_ + j];
        }
        ff[j] = sum * 2.0f * 3.14159265358979323846f;
    }
    
    // Concatenate cos and sin
    std::vector<float> features(gauss_cols_ * 2);
    for (int i = 0; i < gauss_cols_; ++i) {
        features[i] = std::cos(ff[i]);
        features[i + gauss_cols_] = std::sin(ff[i]);
    }
    
    // Step 3: Pass through FCNN layers
    std::vector<float> input = features;
    std::vector<float> output;
    
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        output.resize(layer.out_features);
        
        // Linear transformation
        matmul(input.data(), layer.in_features, layer, output.data());
        
        // Apply Swish activation (except for last layer)
        if (i < layers_.size() - 1) {
            for (int j = 0; j < layer.out_features; ++j) {
                output[j] = swish(output[j]);
            }
        }
        
        input = output;
    }
    
    // Step 4: Scale by scale_lac
    float result = output[0] * scale_lac_;
    
    return result;
}

std::vector<float> FCNNModel::evaluateBatch(const std::vector<std::vector<float>>& coordinates) const {
    std::vector<float> results;
    results.reserve(coordinates.size());
    
    for (const auto& coord : coordinates) {
        if (coord.size() >= 4) {
            results.push_back(evaluate(coord[0], coord[1], coord[2], coord[3]));
        } else if (coord.size() >= 3) {
            results.push_back(evaluate(coord[0], coord[1], coord[2], 0.0f));
        } else {
            std::cerr << "Invalid coordinate size: " << coord.size() << std::endl;
            results.push_back(0.0f);
        }
    }
    
    return results;
}

AABox<float3> FCNNModel::getBoundingBox() const {
    return bounding_box_;
}

std::string FCNNModel::getModelInfo() const {
    if (!isReady()) {
        return "FCNNModel: Not initialized";
    }
    
    std::string info = "FCNNModel Info:\n";
    info += "Execution Mode: CPU\n";
    info += "Model Path: " + getModelPath() + "\n";
    info += "Gaussian Features: [" + std::to_string(gauss_rows_) + ", " + std::to_string(gauss_cols_) + "]\n";
    info += "Number of Layers: " + std::to_string(layers_.size()) + "\n";
    info += "Scale Factor: " + std::to_string(scale_lac_) + "\n";
    
    // Calculate memory usage
    size_t total_params = gaussian_features_.size();
    for (const auto& layer : layers_) {
        total_params += layer.weight.size() + layer.bias.size();
    }
    
    size_t memory_bytes = total_params * sizeof(float);
    float memory_mb = memory_bytes / (1024.0f * 1024.0f);
    
    info += "Total Parameters: " + std::to_string(total_params) + "\n";
    info += "Memory Usage: " + std::to_string(memory_mb) + " MB\n";
    
    return info;
}

} // namespace INR
