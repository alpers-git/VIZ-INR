#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <argparse/argparse.hpp>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

using namespace nvinfer1;

int main(int argc, char* argv[]) {
    argparse::ArgumentParser program("viewer");
    
    program.add_argument("-i", "--inr")
        .required()
        .help("Path to the ONNX model file to load");
    
    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    std::string inr_path = program.get<std::string>("--inr");

    // Check if ONNX file exists
    std::ifstream file(inr_path);
    if (!file.good()) {
        std::cerr << "Error: ONNX file not found: " << inr_path << std::endl;
        return 1;
    }
    file.close();
    
    std::cout << "Loading ONNX model: " << inr_path << std::endl;
    
    // Create TensorRT logger
    class Logger : public ILogger {
        void log(Severity severity, const char* msg) noexcept override {
            if (severity <= Severity::kWARNING) {
                std::cout << "[TensorRT] " << msg << std::endl;
            }
        }
    } logger;
    
    // Create TensorRT builder, network and parser
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(logger));
    if (!builder) {
        std::cerr << "Error creating TensorRT builder" << std::endl;
        return 1;
    }
    
    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network) {
        std::cerr << "Error creating TensorRT network" << std::endl;
        return 1;
    }
    
    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
    if (!parser) {
        std::cerr << "Error creating ONNX parser" << std::endl;
        return 1;
    }
    
    // Parse the ONNX file
    if (!parser->parseFromFile(inr_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::cerr << "Error parsing ONNX file: " << inr_path << std::endl;
        return 1;
    }
    
    std::cout << "Successfully loaded ONNX model with " << network->getNbInputs() 
              << " inputs and " << network->getNbOutputs() << " outputs" << std::endl;
    
    // Print input/output information
    for (int i = 0; i < network->getNbInputs(); ++i) {
        auto input = network->getInput(i);
        std::cout << "Input " << i << ": " << input->getName() << std::endl;
    }
    
    for (int i = 0; i < network->getNbOutputs(); ++i) {
        auto output = network->getOutput(i);
        std::cout << "Output " << i << ": " << output->getName() << std::endl;
    }
    
    // Build the engine
    std::cout << "Building TensorRT engine..." << std::endl;
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        std::cerr << "Error creating builder config" << std::endl;
        return 1;
    }
    
    // Get input tensor information
    auto input = network->getInput(0);
    auto dims = input->getDimensions();
    std::cout << "Input dimensions: ";
    for (int i = 0; i < dims.nbDims; i++) {
        std::cout << dims.d[i] << " ";
    }
    std::cout << std::endl;
    
    // Create optimization profile for dynamic shapes
    auto profile = builder->createOptimizationProfile();
    if (!profile) {
        std::cerr << "Error creating optimization profile" << std::endl;
        return 1;
    }
    
    // Set up the profile for the input tensor
    // Input dimensions are (-1, -1, 4) - dynamic batch size and sequence length, fixed 4 coordinates
    Dims minDims = dims;
    Dims optDims = dims;
    Dims maxDims = dims;
    
    // Set dimensions for dynamic axes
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
        return 1;
    }
    
    auto runtime = std::unique_ptr<IRuntime>(createInferRuntime(logger));
    if (!runtime) {
        std::cerr << "Error creating runtime" << std::endl;
        return 1;
    }
    
    auto engine = std::unique_ptr<ICudaEngine>(runtime->deserializeCudaEngine(
        serializedEngine->data(), serializedEngine->size()));
    if (!engine) {
        std::cerr << "Error deserializing engine" << std::endl;
        return 1;
    }
    
    // Create execution context
    auto context = std::unique_ptr<IExecutionContext>(engine->createExecutionContext());
    if (!context) {
        std::cerr << "Error creating execution context" << std::endl;
        return 1;
    }
    
    std::cout << "Engine built successfully!" << std::endl;
    
    // Geometry configuration for coordinate normalization
    // These values should match the config from S03_001/config_parallel_S03_001.yaml
    // For S03_001: nangles=180, nrows=512, ncols=512
    const int nangles = 180;  // time steps
    const int nrows = 512;    // z dimension
    const int ncols = 512;    // y and x dimensions
    
    // Function to normalize coordinates from original space to [-1, +1] range
    auto normalize_coordinates = [&](float t, float z, float y, float x) -> std::vector<float> {
        float norm_t = -1.0f + (t / nangles) * 2.0f;     // time coordinate
        float norm_z = -1.0f + (z / nrows) * 2.0f;       // z coordinate  
        float norm_y = -1.0f + (y / ncols) * 2.0f;       // y coordinate
        float norm_x = -1.0f + (x / ncols) * 2.0f;       // x coordinate
        return {norm_t, norm_z, norm_y, norm_x};
    };
    
    // Query coordinates (raw coordinates)
    std::vector<std::vector<float>> test_coordinates = {
        {100.0f, 100.0f, 100.0f, 100.0f},
        {0.0f, 250.0f, 260.0f, 180.0f}
    };
    
    for (size_t batch = 0; batch < test_coordinates.size(); ++batch) {
        std::cout << "\nQuerying coordinates [" << test_coordinates[batch][0] << ", " 
                  << test_coordinates[batch][1] << ", " << test_coordinates[batch][2] 
                  << ", " << test_coordinates[batch][3] << "]:" << std::endl;
        
        // Normalize coordinates
        auto normalized = normalize_coordinates(
            test_coordinates[batch][0],  // t
            test_coordinates[batch][1],  // z
            test_coordinates[batch][2],  // y
            test_coordinates[batch][3]   // x
        );
        
        std::cout << "Normalized to [" << normalized[0] << ", " 
                  << normalized[1] << ", " << normalized[2] 
                  << ", " << normalized[3] << "]" << std::endl;
        
        // Allocate GPU memory
        void* d_input;
        void* d_output;
        size_t input_size = 4 * sizeof(float);  // 4 coordinates
        size_t output_size = 1 * sizeof(float); // Assuming 1 output value
        
        cudaMalloc(&d_input, input_size);
        cudaMalloc(&d_output, output_size);
        
        // Copy normalized input data to GPU
        cudaMemcpy(d_input, normalized.data(), input_size, cudaMemcpyHostToDevice);
        
        // Set input/output bindings
        void* bindings[] = {d_input, d_output};
        
        // Execute inference
        bool success = context->executeV2(bindings);
        if (!success) {
            std::cerr << "Inference failed" << std::endl;
            cudaFree(d_input);
            cudaFree(d_output);
            continue;
        }
        
        // Copy output back to host
        float output_value;
        cudaMemcpy(&output_value, d_output, output_size, cudaMemcpyDeviceToHost);
        
        std::cout << "Output value: " << output_value << std::endl;
        
        // Cleanup
        cudaFree(d_input);
        cudaFree(d_output);
    }
    
    return 0;
}