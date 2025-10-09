#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <argparse/argparse.hpp>
#include <NvInfer.h>
#include <NvOnnxParser.h>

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
                std::cout << msg << std::endl;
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
    
    return 0;
}