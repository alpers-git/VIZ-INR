#include <argparse/argparse.hpp>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "glfwHandler.h"
#include "inr.h"

int main(int argc, char* argv[]) {
    argparse::ArgumentParser program("viewer");
    
    program.add_argument("-i", "--inr")
        .required()
        .help("Path to the INR model file to load (ONNX)");
    
    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    std::string inr_path = program.get<std::string>("--inr");

    // Check if model file exists
    std::ifstream file(inr_path);
    if (!file.good()) {
        std::cerr << "Error: Model file not found: " << inr_path << std::endl;
        return 1;
    }
    file.close();

    std::cout << "Loading INR model: " << inr_path << std::endl;

    // Create INR model using factory function
    auto model = INR::createINRModel(inr_path);
    if (!model) {
        std::cerr << "Failed to create INR model" << std::endl;
        return 1;
    }

    // Initialize the model
    if (!model->initialize(INR::INRModelBase::ExecutionMode::CUDA)) {
        std::cerr << "Failed to initialize INR model" << std::endl;
        return 1;
    }

    std::cout << "INR model loaded and initialized successfully" << std::endl;

    // Test coordinates
    std::vector<std::vector<float>> test_coords = {
        {100.0f, 100.0f, 100.0f, 100.0f}, // x, y, z, t
        {250.0f, 210.0f, 200.0f, 0.0f}    // x, y, z, t
    };

    std::cout << "\nTesting individual coordinate evaluation:" << std::endl;
    for (const auto& coords : test_coords) {
        float result = model->evaluate(coords[0], coords[1], coords[2], coords[3]);
        std::cout << "Coords [x=" << coords[0] << ", y=" << coords[1] 
                  << ", z=" << coords[2] << ", t=" << coords[3] << "] -> " 
                  << result << std::endl;
    }

    std::cout << "\nTesting batch coordinate evaluation:" << std::endl;
    std::vector<float> batch_results = model->evaluateBatch(test_coords);
    for (size_t i = 0; i < test_coords.size(); ++i) {
        const auto& coords = test_coords[i];
        std::cout << "Coords [x=" << coords[0] << ", y=" << coords[1] 
                  << ", z=" << coords[2] << ", t=" << coords[3] << "] -> " 
                  << batch_results[i] << std::endl;
    }
    
    std::cout << "\nINR evaluation completed successfully!" << std::endl;


    return 0;
}
