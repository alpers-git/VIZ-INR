#pragma once

#include <string>
#include <vector>
#include <memory>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "mathHelpers.h"

namespace INR {

/**
 * Abstract base class for Implicit Neural Representation models
 * Provides a unified interface for loading and querying INR models
 */
class INRModelBase {
public:
    enum class ExecutionMode {
        CPU,
        CUDA
    };

    /**
     * Constructor that loads the model from file
     * @param modelPath Path to the model file (binary weights, checkpoint, etc.)
     */
    explicit INRModelBase(const std::string& modelPath) : model_path_(modelPath) {}
    
    virtual ~INRModelBase() = default;

    /**
     * Initialize the model and prepare for inference
     * @param mode Execution mode (CPU or CUDA)
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize(ExecutionMode mode = ExecutionMode::CUDA) = 0;

    /**
     * Check if the model is ready for inference
     * @return true if model is initialized and ready
     */
    virtual bool isReady() const = 0;

    /**
     * Evaluate the INR at given 4D coordinates (x, y, z, t)
     * @param x X spatial coordinate  
     * @param y Y spatial coordinate
     * @param z Z spatial coordinate
     * @param t Time coordinate
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float x, float y, float z, float t) const = 0;

    /**
     * Evaluate the INR at given 3D coordinates (x, y, z) with t=0
     * @param x X spatial coordinate
     * @param y Y spatial coordinate  
     * @param z Z spatial coordinate
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float x, float y, float z) const {
        return evaluate(x, y, z, 0.0f);
    }

    /**
     * Batch evaluation for multiple coordinates
     * @param coordinates Vector of coordinate vectors [x, y, z, t]
     * @return Vector of evaluated values
     */
    virtual std::vector<float> evaluateBatch(const std::vector<std::vector<float>>& coordinates) const = 0;

    /**
     * Returns the bounding box of the model in 3D space
     * @return AABox<float3> representing min and max corners of the bounding box
     */
    virtual AABox<float3> getBoundingBox() const = 0;


    /**
     * Get the current execution mode
     * @return Current execution mode
     */
    virtual ExecutionMode getExecutionMode() const = 0;

    /**
     * Get the model file path
     * @return Path to the model file
     */
    const std::string& getModelPath() const { return model_path_; }

    /**
     * Prints model information
     * Override in derived classes to provide specific details
     */
    virtual std::string getModelInfo() const = 0;

protected:
    std::string model_path_;
    AABox<float3> bounding_box_;
};

/**
 * Fully Connected Neural Network model for INR with compile-time architecture
 * Template parameters define the network structure at compile time for maximum efficiency
 * 
 * @tparam InputDim Input dimension (typically 4 for t,x,y,z)
 * @tparam GaussCols Number of Gaussian feature columns (typically 128)
 * @tparam HiddenDim Hidden layer dimension (typically 256)
 * @tparam NumHiddenLayers Number of hidden layers (typically 5)
 * @tparam OutputDim Output dimension (typically 1)
 */
template<int InputDim = 4, int GaussCols = 128, int HiddenDim = 256, int NumHiddenLayers = 5, int OutputDim = 1>
class FCNNModel : public INRModelBase {
public:
    static constexpr int kInputDim = InputDim;
    static constexpr int kGaussCols = GaussCols;
    static constexpr int kHiddenDim = HiddenDim;
    static constexpr int kNumHiddenLayers = NumHiddenLayers;
    static constexpr int kOutputDim = OutputDim;
    static constexpr int kEncodedDim = GaussCols * 2; // cos + sin
    static constexpr int kTotalLayers = NumHiddenLayers + 1; // hidden + output layer
    
    // Calculate sizes for weight and bias arrays at compile time
    static constexpr int kLayer0WeightSize = kEncodedDim * HiddenDim;
    static constexpr int kLayer0BiasSize = HiddenDim;
    static constexpr int kHiddenWeightSize = HiddenDim * HiddenDim;
    static constexpr int kHiddenBiasSize = HiddenDim;
    static constexpr int kOutputWeightSize = HiddenDim * OutputDim;
    static constexpr int kOutputBiasSize = OutputDim;
    
    // Total sizes
    static constexpr int kTotalWeightSize = kLayer0WeightSize + 
                                            (NumHiddenLayers - 1) * kHiddenWeightSize + 
                                            kOutputWeightSize;
    static constexpr int kTotalBiasSize = kLayer0BiasSize + 
                                          (NumHiddenLayers - 1) * kHiddenBiasSize + 
                                          kOutputBiasSize;
    
    // Offsets into the weight array for each layer
    static constexpr int kLayer0WeightOffset = 0;
    static constexpr int kLayer0BiasOffset = 0;
    
    // Helper to compute hidden layer offsets at compile time
    static constexpr int getHiddenWeightOffset(int layer_idx) {
        return kLayer0WeightSize + layer_idx * kHiddenWeightSize;
    }
    static constexpr int getHiddenBiasOffset(int layer_idx) {
        return kLayer0BiasSize + layer_idx * kHiddenBiasSize;
    }
    static constexpr int kOutputWeightOffset = kLayer0WeightSize + (NumHiddenLayers - 1) * kHiddenWeightSize;
    static constexpr int kOutputBiasOffset = kLayer0BiasSize + (NumHiddenLayers - 1) * kHiddenBiasSize;
    
    explicit FCNNModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)});
    ~FCNNModel() override = default;

    bool initialize(ExecutionMode mode = ExecutionMode::CPU) override;
    bool isReady() const override { return ready_; }
    
    float evaluate(float x, float y, float z, float t) const override;
    std::vector<float> evaluateBatch(const std::vector<std::vector<float>>& coordinates) const override;

    AABox<float3> getBoundingBox() const override { return bounding_box_; }
    std::string getModelInfo() const override;
    ExecutionMode getExecutionMode() const override { return execution_mode_; }

private:
    // Model parameters - single contiguous arrays for cache efficiency
    float gaussian_features_[InputDim * GaussCols];  // [InputDim, GaussCols] row-major
    float weights_[kTotalWeightSize];                // All layer weights in one array
    float biases_[kTotalBiasSize];                   // All layer biases in one array
    
    // Geometry for coordinate normalization
    int nangles_ = 181;
    int nrows_ = 512;
    int ncols_ = 512;
    float scale_lac_ = 0.1f;
    
    ExecutionMode execution_mode_ = ExecutionMode::CPU;
    bool ready_ = false;
    
    // Helper functions
    bool loadWeights(const std::string& binPath);
    
    inline void normalizeCoordinates(float t, float x, float y, float z, float* normalized) const {
        normalized[0] = -1.0f + (t / nangles_) * 2.0f;  // time
        normalized[1] = -1.0f + (z / nrows_) * 2.0f;    // z
        normalized[2] = -1.0f + (y / ncols_) * 2.0f;    // y
        normalized[3] = -1.0f + (x / ncols_) * 2.0f;    // x
    }
    
    inline float swish(float x) const {
        return x / (1.0f + std::exp(-x));
    }
    
    // Templated matrix multiplication with compile-time loop unrolling
    // Uses direct array indexing into the flat weight/bias arrays
    template<int InSize, int OutSize>
    inline void matmul(const float* input, const float* weights, const float* biases, float* output) const {
        // #pragma unroll
        for (int i = 0; i < OutSize; ++i) {
            float sum = biases[i];
            // #pragma unroll
            for (int j = 0; j < InSize; ++j) {
                sum += weights[i * InSize + j] * input[j];
            }
            output[i] = sum;
        }
    }
};

// Type alias for the standard architecture used in the project
using FCNNModelStandard = FCNNModel<4, 128, 256, 5, 1>;

// ============================================================================
// Template Implementation (must be in header for templates)
// ============================================================================

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::FCNNModel(
    const std::string& binPath, AABox<float3> bbox)
    : INRModelBase(binPath) {
    bounding_box_ = bbox;
}

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
bool FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::initialize(ExecutionMode mode) {
    execution_mode_ = mode;
    
    if (mode == ExecutionMode::CUDA) {
        std::cerr << "Warning: CUDA mode not yet implemented, using CPU" << std::endl;
        execution_mode_ = ExecutionMode::CPU;
    }
    
    ready_ = loadWeights(model_path_);
    return ready_;
}

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
bool FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::loadWeights(const std::string& binPath) {
    std::ifstream file(binPath, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Error: Cannot open weights file: " << binPath << std::endl;
        return false;
    }
    
    std::cout << "Loading weights from: " << binPath << std::endl;
    
    // Read header: num_layers, gauss_rows, gauss_cols
    int num_layers, gauss_rows, gauss_cols;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_rows), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_cols), sizeof(int));
    
    // Validate dimensions match template parameters
    if (gauss_rows != InputDim || gauss_cols != GaussCols || num_layers != kTotalLayers) {
        std::cerr << "Error: Weight file dimensions don't match template parameters!" << std::endl;
        std::cerr << "  Expected: gauss[" << InputDim << "," << GaussCols << "], layers=" << kTotalLayers << std::endl;
        std::cerr << "  Got:      gauss[" << gauss_rows << "," << gauss_cols << "], layers=" << num_layers << std::endl;
        return false;
    }
    
    std::cout << "  Number of layers: " << num_layers << std::endl;
    std::cout << "  Gaussian features shape: [" << gauss_rows << ", " << gauss_cols << "]" << std::endl;
    
    // Read Gaussian features
    file.read(reinterpret_cast<char*>(gaussian_features_), InputDim * GaussCols * sizeof(float));
    
    // Read layers directly into flat arrays for better cache efficiency
    int weight_offset = 0;
    int bias_offset = 0;
    
    // Layer 0: encoded -> hidden
    int in_features, out_features;
    file.read(reinterpret_cast<char*>(&out_features), sizeof(int));
    file.read(reinterpret_cast<char*>(&in_features), sizeof(int));
    if (in_features != kEncodedDim || out_features != HiddenDim) {
        std::cerr << "Error: Layer 0 dimensions mismatch!" << std::endl;
        return false;
    }
    file.read(reinterpret_cast<char*>(&weights_[weight_offset]), kLayer0WeightSize * sizeof(float));
    file.read(reinterpret_cast<char*>(&biases_[bias_offset]), kLayer0BiasSize * sizeof(float));
    std::cout << "  Layer 0: [" << out_features << ", " << in_features << "] at weights[" << weight_offset << "], biases[" << bias_offset << "]" << std::endl;
    weight_offset += kLayer0WeightSize;
    bias_offset += kLayer0BiasSize;
    
    // Hidden layers: hidden -> hidden
    // #pragma unroll
    for (int i = 0; i < NumHiddenLayers - 1; ++i) {
        file.read(reinterpret_cast<char*>(&out_features), sizeof(int));
        file.read(reinterpret_cast<char*>(&in_features), sizeof(int));
        if (in_features != HiddenDim || out_features != HiddenDim) {
            std::cerr << "Error: Layer " << (i+1) << " dimensions mismatch!" << std::endl;
            return false;
        }
        file.read(reinterpret_cast<char*>(&weights_[weight_offset]), kHiddenWeightSize * sizeof(float));
        file.read(reinterpret_cast<char*>(&biases_[bias_offset]), kHiddenBiasSize * sizeof(float));
        std::cout << "  Layer " << (i+1) << ": [" << out_features << ", " << in_features << "] at weights[" << weight_offset << "], biases[" << bias_offset << "]" << std::endl;
        weight_offset += kHiddenWeightSize;
        bias_offset += kHiddenBiasSize;
    }
    
    // Output layer: hidden -> output
    file.read(reinterpret_cast<char*>(&out_features), sizeof(int));
    file.read(reinterpret_cast<char*>(&in_features), sizeof(int));
    if (in_features != HiddenDim || out_features != OutputDim) {
        std::cerr << "Error: Output layer dimensions mismatch!" << std::endl;
        return false;
    }
    file.read(reinterpret_cast<char*>(&weights_[weight_offset]), kOutputWeightSize * sizeof(float));
    file.read(reinterpret_cast<char*>(&biases_[bias_offset]), kOutputBiasSize * sizeof(float));
    std::cout << "  Layer " << NumHiddenLayers << ": [" << out_features << ", " << in_features << "] at weights[" << weight_offset << "], biases[" << bias_offset << "]" << std::endl;
    
    file.close();
    std::cout << "Weights loaded successfully into flat arrays!" << std::endl;
    std::cout << "  Total weights: " << kTotalWeightSize << " floats (" << (kTotalWeightSize * sizeof(float) / 1024.0f) << " KB)" << std::endl;
    std::cout << "  Total biases: " << kTotalBiasSize << " floats (" << (kTotalBiasSize * sizeof(float) / 1024.0f) << " KB)" << std::endl;
    return true;
}

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
float FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::evaluate(
    float x, float y, float z, float t) const {
    
    if (!ready_) {
        std::cerr << "Model not ready for inference" << std::endl;
        return 0.0f;
    }
    
    // Step 1: Normalize coordinates
    float normalized[InputDim];
    normalizeCoordinates(t, x, y, z, normalized);
    
    // Step 2: Apply Gaussian features (Fourier feature encoding)
    float ff[GaussCols];
    constexpr float TWO_PI = 6.28318530717958647692f;
    
    // #pragma unroll
    for (int j = 0; j < GaussCols; ++j) {
        float sum = 0.0f;
        // #pragma unroll
        for (int i = 0; i < InputDim; ++i) {
            sum += normalized[i] * gaussian_features_[i * GaussCols + j];
        }
        ff[j] = sum * TWO_PI;
    }
    
    // Concatenate cos and sin
    float encoded[kEncodedDim];
    // #pragma unroll
    for (int i = 0; i < GaussCols; ++i) {
        encoded[i] = std::cos(ff[i]);
        encoded[i + GaussCols] = std::sin(ff[i]);
    }
    
    // Step 3: First layer - use flat weight/bias arrays with computed offsets
    float hidden0[HiddenDim];
    matmul<kEncodedDim, HiddenDim>(encoded, 
                                    &weights_[kLayer0WeightOffset], 
                                    &biases_[kLayer0BiasOffset], 
                                    hidden0);
    
    // Apply Swish activation
    // #pragma unroll
    for (int i = 0; i < HiddenDim; ++i) {
        hidden0[i] = swish(hidden0[i]);
    }
    
    // Step 4: Hidden layers with ping-pong buffers
    float buffer_a[HiddenDim];
    float buffer_b[HiddenDim];
    
    // Copy hidden0 to buffer_a
    // #pragma unroll
    for (int i = 0; i < HiddenDim; ++i) {
        buffer_a[i] = hidden0[i];
    }
    
    // Process hidden layers - accessing flat arrays with compile-time offsets
    // #pragma unroll
    for (int layer_idx = 0; layer_idx < NumHiddenLayers - 1; ++layer_idx) {
        float* input_buffer = (layer_idx % 2 == 0) ? buffer_a : buffer_b;
        float* output_buffer = (layer_idx % 2 == 0) ? buffer_b : buffer_a;
        
        // Compute offsets (compiler will optimize this for unrolled loops)
        const int weight_offset = getHiddenWeightOffset(layer_idx);
        const int bias_offset = getHiddenBiasOffset(layer_idx);
        
        matmul<HiddenDim, HiddenDim>(input_buffer, 
                                      &weights_[weight_offset], 
                                      &biases_[bias_offset], 
                                      output_buffer);
        
        // Apply Swish activation
        // #pragma unroll
        for (int i = 0; i < HiddenDim; ++i) {
            output_buffer[i] = swish(output_buffer[i]);
        }
    }
    
    // Determine which buffer has the final hidden layer output
    float* final_hidden = ((NumHiddenLayers - 1) % 2 == 0) ? buffer_b : buffer_a;
    
    // Step 5: Output layer (no activation)
    float output[OutputDim];
    matmul<HiddenDim, OutputDim>(final_hidden, 
                                  &weights_[kOutputWeightOffset], 
                                  &biases_[kOutputBiasOffset], 
                                  output);
    
    // Step 6: Scale by scale_lac
    return output[0] * scale_lac_;
}

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
std::vector<float> FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::evaluateBatch(
    const std::vector<std::vector<float>>& coordinates) const {
    if (!ready_) {
        std::cerr << "Model not ready for inference" << std::endl;
        return {};
    }

    const size_t N = coordinates.size();
    std::vector<float> results(N, 0.0f);
    if (N == 0) return results;

    constexpr float TWO_PI = 6.28318530717958647692f;

    // Parallelize across samples; each thread keeps its buffers local
    #pragma omp parallel for schedule(static)
    for (long long idx = 0; idx < static_cast<long long>(N); ++idx) {
        const auto& coord = coordinates[idx];
        if (coord.size() < 3) {
            // Invalid; leave result as 0
            continue;
        }

        const float x = coord[0];
        const float y = coord[1];
        const float z = coord[2];
        const float t = coord.size() >= 4 ? coord[3] : 0.0f;

        // Local buffers on stack
        float normalized[InputDim];
        float ff[GaussCols];
        float encoded[kEncodedDim];
        float hidden0[HiddenDim];
        float buffer_a[HiddenDim];
        float buffer_b[HiddenDim];

        // Normalize
        normalizeCoordinates(t, x, y, z, normalized);

        // Fourier features
        for (int j = 0; j < GaussCols; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < InputDim; ++i) {
                sum += normalized[i] * gaussian_features_[i * GaussCols + j];
            }
            ff[j] = sum * TWO_PI;
        }
        for (int i = 0; i < GaussCols; ++i) {
            encoded[i] = std::cos(ff[i]);
            encoded[i + GaussCols] = std::sin(ff[i]);
        }

        // Layer 0 + swish
        matmul<kEncodedDim, HiddenDim>(encoded,
                                       &weights_[kLayer0WeightOffset],
                                       &biases_[kLayer0BiasOffset],
                                       hidden0);
        for (int i = 0; i < HiddenDim; ++i) {
            hidden0[i] = swish(hidden0[i]);
        }

        // Copy to buffer_a
        for (int i = 0; i < HiddenDim; ++i) buffer_a[i] = hidden0[i];

        // Hidden layers ping-pong
        for (int layer_idx = 0; layer_idx < NumHiddenLayers - 1; ++layer_idx) {
            const int weight_offset = getHiddenWeightOffset(layer_idx);
            const int bias_offset = getHiddenBiasOffset(layer_idx);
            float* in_buf = ((layer_idx % 2) == 0) ? buffer_a : buffer_b;
            float* out_buf = ((layer_idx % 2) == 0) ? buffer_b : buffer_a;
            matmul<HiddenDim, HiddenDim>(in_buf,
                                         &weights_[weight_offset],
                                         &biases_[bias_offset],
                                         out_buf);
            for (int i = 0; i < HiddenDim; ++i) {
                out_buf[i] = swish(out_buf[i]);
            }
        }

        const bool final_in_b = ((NumHiddenLayers - 1) % 2 == 0);
        float* final_hidden = final_in_b ? buffer_b : buffer_a;

        float out[OutputDim];
        matmul<HiddenDim, OutputDim>(final_hidden,
                                     &weights_[kOutputWeightOffset],
                                     &biases_[kOutputBiasOffset],
                                     out);
        results[idx] = out[0] * scale_lac_;
    }

    return results;
}

template<int InputDim, int GaussCols, int HiddenDim, int NumHiddenLayers, int OutputDim>
std::string FCNNModel<InputDim, GaussCols, HiddenDim, NumHiddenLayers, OutputDim>::getModelInfo() const {
    if (!ready_) {
        return "FCNNModel: Not initialized";
    }
    
    std::string info = "FCNNModel Info (Compile-time optimized):\n";
    // info += "Execution Mode: CPU\n";
    info += "Model Path: " + getModelPath() + "\n";
    info += "Architecture: [" + std::to_string(InputDim) + " -> " + std::to_string(GaussCols) + "*2";
    for (int i = 0; i < NumHiddenLayers; ++i) {
        info += " -> " + std::to_string(HiddenDim);
    }
    info += " -> " + std::to_string(OutputDim) + "]\n";
    info += "Scale Factor: " + std::to_string(scale_lac_) + "\n";
    
    // Calculate memory usage (all stack-allocated now!)
    constexpr size_t gauss_params = InputDim * GaussCols;
    constexpr size_t layer0_params = kEncodedDim * HiddenDim + HiddenDim;
    constexpr size_t hidden_params = (NumHiddenLayers - 1) * (HiddenDim * HiddenDim + HiddenDim);
    constexpr size_t output_params = HiddenDim * OutputDim + OutputDim;
    constexpr size_t total_params = gauss_params + layer0_params + hidden_params + output_params;
    constexpr size_t memory_bytes = total_params * sizeof(float);
    constexpr float memory_mb = memory_bytes / (1024.0f * 1024.0f);
    
    info += "Total Parameters: " + std::to_string(total_params) + "\n";
    info += "Memory Usage: " + std::to_string(memory_mb) + " MB (stack-allocated)\n";
    
    return info;
}

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file (.bin or .pth)
 * @param bbox Bounding box for the model in 3D space
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox);

} // namespace INR