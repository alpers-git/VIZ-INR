#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <string>
#include "inr.h"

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
    if (!model->initialize(INR::INRModelBase::ExecutionMode::CPU) || !model->isReady()) {
        std::cerr << "Model initialization failed" << std::endl;
        return 1;
    }

    // Generate coordinates within nominal [0..ncols], [0..nrows], [0..nrows], t in [0..nangles]
    // We will just use a reasonable range consistent with normalizeCoordinates usage
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> tDist(0.f, 1.f);
    std::uniform_real_distribution<float> xDist(-1.f, 1.f);
    std::uniform_real_distribution<float> yDist(-1.f, 1.f);
    std::uniform_real_distribution<float> zDist(-1.f, 1.f);

    std::vector<std::vector<float>> coords;
    coords.reserve(numPoints);
    for (size_t i = 0; i < numPoints; ++i) {
        coords.push_back({xDist(rng), yDist(rng), zDist(rng), tDist(rng)});
    }

    // Single-threaded (scalar) evaluation
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> scalarResults;
    scalarResults.resize(numPoints);
    for (size_t i = 0; i < numPoints; ++i) {
        const auto& c = coords[i];
        scalarResults[i] = model->evaluate(c[0], c[1], c[2], c[3]);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    // Batched evaluation
    auto t2 = std::chrono::high_resolution_clock::now();
    std::vector<float> batchResults = model->evaluateBatch(coords);
    auto t3 = std::chrono::high_resolution_clock::now();

    // Compare correctness
    double maxAbsDiff = 0.0;
    double mse = 0.0;
    for (size_t i = 0; i < numPoints; ++i) {
        double diff = static_cast<double>(scalarResults[i]) - static_cast<double>(batchResults[i]);
        double ad = std::abs(diff);
        if (ad > maxAbsDiff) maxAbsDiff = ad;
        mse += diff * diff;
    }
    mse /= static_cast<double>(numPoints);

    auto scalarMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto batchMs = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "Points: " << numPoints << "\n";
    std::cout << "Scalar time: " << scalarMs << " ms\n";
    std::cout << "Batch time : " << batchMs << " ms\n";
    if (batchMs > 0.0) {
        std::cout << "Speedup    : " << (scalarMs / batchMs) << "x\n";
    }
    std::cout << "Max |diff| : " << maxAbsDiff << "\n";
    std::cout << "MSE         : " << mse << "\n";

    // Return non-zero if mismatch beyond a small tolerance
    const double tol = 1e-6; // double because of accumulation; values are float
    if (maxAbsDiff > tol) {
        std::cerr << "Batching mismatch exceeds tolerance: " << maxAbsDiff << " > " << tol << std::endl;
        return 2;
    }

    return 0;
}
