#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <string>
#include "INR/inr.h"

// Simple CLI: test_batching --inr <path> --num 100000 --seed 42
int main(int argc, char** argv) {
    std::string modelPath;
    size_t numPoints = 100000;
    int seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--inr" && i + 1 < argc) modelPath = argv[++i];
        else if (arg == "--num" && i + 1 < argc) numPoints = static_cast<size_t>(std::stoull(argv[++i]));
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
    }

    if (modelPath.empty()) {
        std::cerr << "Usage: test_batching --inr <path> [--num N] [--seed S]" << std::endl;
        return 1;
    }

    auto model = INR::createINRModel(modelPath, AABox<float3>{make_float3(-1.f, -1.f, -1.f), make_float3(1.f, 1.f, 1.f)});
    if (!model) {
        std::cerr << "Failed to create INR model" << std::endl;
        return 1;
    }
    if (!model->initialize() || !model->isReady()) {
        std::cerr << "Model initialization failed" << std::endl;
        return 1;
    }

    // Note: CPU evaluation is no longer supported. GPU-based evaluation only.
    std::cout << "Model initialized for GPU processing." << std::endl;
    std::cout << model->getModelInfo() << std::endl;
    return 0;
}
