#include "inr.h"
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <algorithm>
#include <fstream>

using namespace nvinfer1;

namespace INR {

// PIMPL implementation for TensorRTINRModel to hide TensorRT dependencies
class TensorRTModel::Impl {
public:
    // TensorRT logger
    class Logger : public ILogger {
        void log(Severity severity, const char* msg) noexcept override {
            if (severity <= Severity::kWARNING) {
                std::cout << "[TensorRT] " << msg << std::endl;
            }
        }
    } logger;

    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    
    // Geometry configuration for coordinate normalization
    int nangles = 180;  // time steps
    int nrows = 512;    // z dimension
    int ncols = 512;    // y and x dimensions

    std::vector<float> normalizeCoordinates(float t, float x, float y, float z) const {
        float norm_t = -1.0f + (t / nangles) * 2.0f;     // time coordinate
        float norm_z = -1.0f + (z / nrows) * 2.0f;       // z coordinate  
        float norm_y = -1.0f + (y / ncols) * 2.0f;       // y coordinate
        float norm_x = -1.0f + (x / ncols) * 2.0f;       // x coordinate
        return {norm_t, norm_z, norm_y, norm_x};
    }

    bool buildEngine(const std::string& onnxPath) {
        // Create TensorRT builder, network and parser
        auto builder = std::unique_ptr<IBuilder>(createInferBuilder(logger));
        if (!builder) {
            std::cerr << "Error creating TensorRT builder" << std::endl;
            return false;
        }
        
        const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
        auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
        if (!network) {
            std::cerr << "Error creating TensorRT network" << std::endl;
            return false;
        }
        
        auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
        if (!parser) {
            std::cerr << "Error creating ONNX parser" << std::endl;
            return false;
        }
        
        // Parse the ONNX file
        if (!parser->parseFromFile(onnxPath.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
            std::cerr << "Error parsing ONNX file: " << onnxPath << std::endl;
            return false;
        }
        
        // Create optimization profile for dynamic shapes
        auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
        if (!config) {
            std::cerr << "Error creating builder config" << std::endl;
            return false;
        }
        
        auto input = network->getInput(0);
        auto dims = input->getDimensions();
        
        auto profile = builder->createOptimizationProfile();
        if (!profile) {
            std::cerr << "Error creating optimization profile" << std::endl;
            return false;
        }
        
        // Set up the profile for dynamic input dimensions
        Dims minDims = dims;
        Dims optDims = dims;
        Dims maxDims = dims;
        
        minDims.d[0] = 1;     // min batch size
        minDims.d[1] = 1;     // min sequence length
        
        optDims.d[0] = 1;     // optimal batch size
        optDims.d[1] = 1;     // optimal sequence length
        
        maxDims.d[0] = 1;     // max batch size
        maxDims.d[1] = 1;     // max sequence length
        
        profile->setDimensions(input->getName(), OptProfileSelector::kMIN, minDims);
        profile->setDimensions(input->getName(), OptProfileSelector::kOPT, optDims);
        profile->setDimensions(input->getName(), OptProfileSelector::kMAX, maxDims);
        
        config->addOptimizationProfile(profile);
        
        auto serializedEngine = std::unique_ptr<IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        if (!serializedEngine) {
            std::cerr << "Error building serialized engine" << std::endl;
            return false;
        }
        
        auto runtime = std::unique_ptr<IRuntime>(createInferRuntime(logger));
        if (!runtime) {
            std::cerr << "Error creating runtime" << std::endl;
            return false;
        }
        
        engine = std::unique_ptr<ICudaEngine>(runtime->deserializeCudaEngine(
            serializedEngine->data(), serializedEngine->size()));
        if (!engine) {
            std::cerr << "Error deserializing engine" << std::endl;
            return false;
        }
        
        // Create execution context
        context = std::unique_ptr<IExecutionContext>(engine->createExecutionContext());
        if (!context) {
            std::cerr << "Error creating execution context" << std::endl;
            return false;
        }
        
        return true;
    }
};

TensorRTModel::TensorRTModel(const std::string& onnxPath, AABox<float3> bbox) 
    : INRModelBase(onnxPath), pimpl_(std::make_unique<Impl>()) {
    bounding_box_ = bbox;
}

TensorRTModel::~TensorRTModel() = default;

bool TensorRTModel::initialize(ExecutionMode mode) {
    execution_mode_ = mode;
    
    if (mode == ExecutionMode::CPU) {
        std::cerr << "Warning: TensorRTModel does not support CPU mode, using CUDA" << std::endl;
        execution_mode_ = ExecutionMode::CUDA;
    }
    
    ready_ = pimpl_->buildEngine(model_path_);
    return ready_;
}

bool TensorRTModel::isReady() const {
    return ready_ && pimpl_->engine && pimpl_->context;
}

float TensorRTModel::evaluate(float x, float y, float z, float t) const {
    if (!isReady()) {
        std::cerr << "Model not ready for inference" << std::endl;
        return 0.0f;
    }
    
    // Normalize coordinates (note: internal model expects t, x, y, z order)
    auto normalized = pimpl_->normalizeCoordinates(t, x, y, z);
    
    // Allocate GPU memory
    void* d_input;
    void* d_output;
    size_t input_size = 4 * sizeof(float);
    size_t output_size = 1 * sizeof(float);
    
    cudaMalloc(&d_input, input_size);
    cudaMalloc(&d_output, output_size);
    
    // Copy input data to GPU
    cudaMemcpy(d_input, normalized.data(), input_size, cudaMemcpyHostToDevice);
    
    // Set input/output bindings
    void* bindings[] = {d_input, d_output};
    
    // Execute inference
    bool success = pimpl_->context->executeV2(bindings);
    
    float result = 0.0f;
    if (success) {
        // Copy output back to host
        cudaMemcpy(&result, d_output, output_size, cudaMemcpyDeviceToHost);
    } else {
        std::cerr << "Inference failed" << std::endl;
    }
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    
    return result;
}

std::vector<float> TensorRTModel::evaluateBatch(const std::vector<std::vector<float>>& coordinates) const {
    std::vector<float> results;
    results.reserve(coordinates.size());
    
    for (const auto& coord : coordinates) {
        if (coord.size() >= 4) {
            // Coordinates are in [x, y, z, t] order
            results.push_back(evaluate(coord[0], coord[1], coord[2], coord[3]));
        } else if (coord.size() >= 3) {
            // 3D coordinates [x, y, z] with t=0
            results.push_back(evaluate(coord[0], coord[1], coord[2], 0.0f));
        } else {
            std::cerr << "Invalid coordinate size: " << coord.size() << std::endl;
            results.push_back(0.0f);
        }
    }
    
    return results;
}

std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox) {
    // Check file extension to determine model type
    size_t dot_pos = modelPath.find_last_of('.');
    if (dot_pos != std::string::npos) {
        std::string extension = modelPath.substr(dot_pos + 1);
        std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
        
        if (extension == "onnx") {
            return std::make_unique<TensorRTModel>(modelPath, bbox);
        }
    }
    
    // Default to TensorRT for now
    std::cerr << "Unknown model format, defaulting to TensorRT" << std::endl;
    return std::make_unique<TensorRTModel>(modelPath, bbox);
}

std::string TensorRTModel::getModelInfo() const {
    if (!isReady()) {
        return "Model not initialized";
    }
    
    std::string info = "TensorRT Model Info:\n";
    info += "Execution Mode: " + std::string(execution_mode_ == ExecutionMode::CUDA ? "CUDA" : "CPU") + "\n";
    info += "Model Path: " + getModelPath() + "\n";
    
    // Calculate total model size
    size_t totalSize = 0;
    size_t originalFileSize = 0;
    
    // Get original ONNX file size
    std::ifstream file(getModelPath(), std::ios::binary | std::ios::ate);
    if (file.good()) {
        originalFileSize = file.tellg();
    }
    
    // Get the serialized engine size (approximate memory footprint)
    if (pimpl_->engine) {
        // Calculate approximate size based on the serialized engine
        std::unique_ptr<IHostMemory> serializedEngine(pimpl_->engine->serialize());
        if (serializedEngine) {
            totalSize = serializedEngine->size();
        }
    }
    
    // Helper function to format size
    auto formatSize = [](size_t size) -> std::string {
        if (size < 1024) {
            return std::to_string(size) + " bytes";
        } else if (size < 1024 * 1024) {
            return std::to_string(static_cast<int>(size / 1024.0 * 100) / 100.0) + " KB";
        } else if (size < 1024 * 1024 * 1024) {
            return std::to_string(static_cast<int>(size / (1024.0 * 1024.0) * 100) / 100.0) + " MB";
        } else {
            return std::to_string(static_cast<int>(size / (1024.0 * 1024.0 * 1024.0) * 100) / 100.0) + " GB";
        }
    };
    
    // Add size information
    if (originalFileSize > 0) {
        info += "Original ONNX Size: " + formatSize(originalFileSize) + "\n";
    }
    
    if (totalSize > 0) {
        info += "TensorRT Engine Size: " + formatSize(totalSize) + "\n";
        if (originalFileSize > 0) {
            double ratio = static_cast<double>(totalSize) / originalFileSize;
            info += "Size Ratio (Engine/ONNX): " + std::to_string(static_cast<int>(ratio * 100) / 100.0) + "x\n";
        }
    } else {
        info += "TensorRT Engine Size: Unable to determine\n";
    }
    
    return info;
}

AABox<float3> TensorRTModel::getBoundingBox() const {
    // For simplicity, return a fixed bounding box
    // In practice, this should be derived from the model's training data or metadata
    return AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)};
}

} // namespace INR