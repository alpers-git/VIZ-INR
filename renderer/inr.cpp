#include "inr.h"
#include <iostream>
#include <memory>
#include <algorithm>

namespace INR {

std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox) {
    // Check file extension to determine model type
    size_t dot_pos = modelPath.find_last_of('.');
    if (dot_pos != std::string::npos) {
        std::string extension = modelPath.substr(dot_pos + 1);
        std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
        
        if (extension == "bin") {
            // Use standard architecture: 4 inputs, 128 Gaussian cols, 256 hidden, 5 hidden layers, 1 output
            return std::make_unique<FCNNModelStandard>(modelPath, bbox);
        } else if (extension == "pth") {
            // For .pth files, look for corresponding .bin file
            std::string binPath = modelPath.substr(0, modelPath.length() - 4) + "_weights.bin";
            std::cout << "Looking for binary weights file: " << binPath << std::endl;
            return std::make_unique<FCNNModelStandard>(binPath, bbox);
        }
    }
    
    std::cerr << "Unknown model format: " << modelPath << std::endl;
    std::cerr << "Supported formats: .bin, .pth (requires corresponding _weights.bin file)" << std::endl;
    return nullptr;
}

} // namespace INR
