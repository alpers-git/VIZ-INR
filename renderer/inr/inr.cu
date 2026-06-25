#include <cuda_runtime.h>
#include "fcnn_model.cuh"
#include "fcnn_model_tc.cuh"
#include "siren_model.cuh"
#include "siren_model_tc.cuh"
#include "coordnet_model.cuh"
#include "coordnet_model_tc.cuh"
#include "inr.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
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

/**
 * Load INR weights from binary file to GPU memory
 * @param weights_path Path to the weights file
 * @return Pointer to FCNNModelDevice on GPU, or nullptr on error
 */
namespace INR {
// NOTE: Host-side evaluate kernels removed - all INR evaluation happens
// directly in GPU rendering kernels (core/launch_params.cu, accel/macrocell_grid.cu) via
// FCNNModelDevice::evaluate() called through launchParams.inrModel.

/**
 * Load weights from binary file to GPU device memory
 * @param weights_path Path to the binary weights file
 * @return Pointer to FCNNModelDevice on GPU, or nullptr on error
 */
neural::FCNNModelDevice* load_weights_to_gpu(const std::string& weights_path) {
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
    
    // Allocate model struct on host
    neural::FCNNModelDevice* h_model = new neural::FCNNModelDevice();
    
    // Upload Gaussian matrix
    size_t gauss_bytes = gauss_size * sizeof(float);
    cudaMalloc(&h_model->d_gaussian_matrix, gauss_bytes);
    cudaMemcpy(h_model->d_gaussian_matrix, h_gaussian.data(), gauss_bytes, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload Gaussian matrix to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    // Upload each layer's weights and biases
    for (int i = 0; i < num_layers && i < 6; ++i) {
        size_t weight_bytes = layers[i].weight.size() * sizeof(float);
        size_t bias_bytes = layers[i].bias.size() * sizeof(float);
        
        cudaMalloc(&h_model->d_weights[i], weight_bytes);
        cudaMemcpy(h_model->d_weights[i], layers[i].weight.data(), weight_bytes, cudaMemcpyHostToDevice);
        
        cudaMalloc(&h_model->d_biases[i], bias_bytes);
        cudaMemcpy(h_model->d_biases[i], layers[i].bias.data(), bias_bytes, cudaMemcpyHostToDevice);
        
        if (cudaGetLastError() != cudaSuccess) {
            std::cerr << "Failed to upload layer " << i << " to GPU" << std::endl;
            delete h_model;
            return nullptr;
        }
    }
    
    // Set model parameters (FCNN-specific configuration)
    h_model->scale_lac = FCNNModel::kScaleLac;
    h_model->nangles = FCNNModel::kNAngles;
    h_model->nrows = FCNNModel::kNRows;
    h_model->ncols = FCNNModel::kNCols;
    
    // Allocate device copy of the model struct itself
    neural::FCNNModelDevice* d_model;
    cudaMalloc(&d_model, sizeof(neural::FCNNModelDevice));
    cudaMemcpy(d_model, h_model, sizeof(neural::FCNNModelDevice), cudaMemcpyHostToDevice);
    
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload model struct to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    delete h_model;  // Clean up host struct, return device pointer
    
    std::cout << "INR model weights uploaded to GPU successfully!" << std::endl;
    return d_model;
}

/**
 * Load weights from binary file to GPU device memory for batched (tensor core) model
 * @param weights_path Path to the binary weights file
 * @return Pointer to FCNNModelDeviceBatched on GPU, or nullptr on error
 */
neural::FCNNModelDeviceBatched* load_batched_weights_to_gpu(const std::string& weights_path) {
    std::ifstream file(weights_path, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open weights file for batched model: " << weights_path << std::endl;
        return nullptr;
    }
    
    // Read header
    int num_layers, gauss_rows, gauss_cols;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_rows), sizeof(int));
    file.read(reinterpret_cast<char*>(&gauss_cols), sizeof(int));
    
    std::cout << "Loading batched INR weights: " << num_layers << " layers, Gaussian " 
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
    
    // Allocate model struct on host
    neural::FCNNModelDeviceBatched* h_model = new neural::FCNNModelDeviceBatched();
    
    // Upload Gaussian matrix
    size_t gauss_bytes = gauss_size * sizeof(float);
    cudaMalloc(&h_model->d_gaussian_matrix, gauss_bytes);
    cudaMemcpy(h_model->d_gaussian_matrix, h_gaussian.data(), gauss_bytes, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload Gaussian matrix to GPU (batched)" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    // Upload each layer's weights and biases
    for (int i = 0; i < num_layers && i < 6; ++i) {
        size_t weight_bytes = layers[i].weight.size() * sizeof(float);
        size_t bias_bytes = layers[i].bias.size() * sizeof(float);
        
        // Upload FP32 weights (used by scalar fallback path + output layer 5)
        cudaMalloc(&h_model->d_weights[i], weight_bytes);
        cudaMemcpy(h_model->d_weights[i], layers[i].weight.data(), weight_bytes, cudaMemcpyHostToDevice);
        
        cudaMalloc(&h_model->d_biases[i], bias_bytes);
        cudaMemcpy(h_model->d_biases[i], layers[i].bias.data(), bias_bytes, cudaMemcpyHostToDevice);
        
        // Pre-convert hidden layers 0-4 to FP16 for tensor core path
        // Halves global memory bandwidth during WMMA weight tile loading
        if (i < 5) {
            size_t num_weights = layers[i].weight.size();
            size_t fp16_bytes = num_weights * sizeof(__half);
            std::vector<__half> h_weights_fp16(num_weights);
            for (size_t j = 0; j < num_weights; ++j) {
                h_weights_fp16[j] = __float2half_rn(layers[i].weight[j]);
            }
            cudaMalloc(&h_model->d_weights_fp16[i], fp16_bytes);
            cudaMemcpy(h_model->d_weights_fp16[i], h_weights_fp16.data(), fp16_bytes, cudaMemcpyHostToDevice);
        }
        
        if (cudaGetLastError() != cudaSuccess) {
            std::cerr << "Failed to upload layer " << i << " to GPU (batched)" << std::endl;
            delete h_model;
            return nullptr;
        }
    }
    
    // Set model parameters (FCNN-specific configuration)
    h_model->scale_lac = FCNNModel::kScaleLac;
    h_model->nangles = FCNNModel::kNAngles;
    h_model->nrows = FCNNModel::kNRows;
    h_model->ncols = FCNNModel::kNCols;
    
    // Allocate device copy of the model struct itself
    neural::FCNNModelDeviceBatched* d_model;
    cudaMalloc(&d_model, sizeof(neural::FCNNModelDeviceBatched));
    cudaMemcpy(d_model, h_model, sizeof(neural::FCNNModelDeviceBatched), cudaMemcpyHostToDevice);
    
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload batched model struct to GPU" << std::endl;
        delete h_model;
        return nullptr;
    }
    
    delete h_model;  // Clean up host struct, return device pointer
    
    std::cout << "Batched INR model weights uploaded to GPU successfully!" << std::endl;
    return d_model;
}

} // namespace INR

// ============================================================================
// FCNNModel Implementation
// ============================================================================

namespace INR {

FCNNModel::~FCNNModel() {
    if (device_model_) {
        // TODO: Implement proper cleanup of GPU memory for scalar model
        // For now, relies on RAII
    }
    if (device_model_batched_) {
        // TODO: Implement proper cleanup of GPU memory for batched model
        // For now, relies on RAII
    }
}

bool FCNNModel::initialize() {
    if (isReady()) {
        return true;  // Already initialized
    }
    
    // Convert .pth path to _weights.bin if necessary
    std::string weights_path = model_path_;
    if (model_path_.length() > 4 && 
        model_path_.substr(model_path_.length() - 4) == ".pth") {
        weights_path = model_path_.substr(0, model_path_.length() - 4) + "_weights.bin";
        std::cout << "Converting .pth path to weights path: " << weights_path << std::endl;
    }
    
    // Load scalar model (standard per-sample evaluation)
    device_model_ = load_weights_to_gpu(weights_path);
    if (!device_model_) {
        return false;
    }
    
    // Load batched model (tensor core optimized for wavefront rendering)
    device_model_batched_ = load_batched_weights_to_gpu(weights_path);
    if (!device_model_batched_) {
        std::cerr << "Warning: Could not load batched model, tensor core rendering unavailable" << std::endl;
        // Continue anyway - scalar model is sufficient for most rendering modes
    }
    
    return true;
}

// Single coordinate evaluation kernel
__global__ void evaluate_single_kernel(neural::FCNNModelDevice* model, float4 coords, float* output) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *output = model->evaluate(coords);
    }
}

// Batch coordinate evaluation kernel
__global__ void evaluate_batch_kernel(neural::FCNNModelDevice* model, const float4* coords, float* output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = model->evaluate(coords[idx]);
    }
}

float FCNNModel::evaluate(float4 coords) const {
    if (!device_model_) return 0.0f;
    
    float* d_output;
    cudaMalloc(&d_output, sizeof(float));
    
    evaluate_single_kernel<<<1, 1>>>(static_cast<neural::FCNNModelDevice*>(device_model_), coords, d_output);
    cudaDeviceSynchronize();
    
    float result;
    cudaMemcpy(&result, d_output, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    
    return result;
}

float* FCNNModel::evaluate(const float4* d_coordinates, size_t count) const {
    if (!device_model_ || count == 0) return nullptr;
    
    float* d_output;
    cudaMalloc(&d_output, count * sizeof(float));
    
    const int block_size = 256;
    const int num_blocks = (count + block_size - 1) / block_size;
    
    evaluate_batch_kernel<<<num_blocks, block_size>>>(
        static_cast<neural::FCNNModelDevice*>(device_model_), d_coordinates, d_output, count);
    cudaDeviceSynchronize();
    
    return d_output;  // Caller must free this
}

// ----------------------------------------------------------------------------
// Helper: peek at binary file's first 4 bytes to detect SIREN magic.
// SIREN magic is 'SIRN' little-endian = 0x4E524953.
// FCNN binaries start with `num_layers` (a positive small int such as 6), which
// is definitely distinct from this magic value, so the test is unambiguous.
// ----------------------------------------------------------------------------
static bool is_siren_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!f) return false;
    return magic == 0x4E524953u;  // 'SIRN'
}

// CoordNet magic 'CORD' little-endian = 0x44524F43.  Same unambiguous sniff as
// SIREN: distinct from FCNN's leading small positive num_layers int.
static bool is_coordnet_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!f) return false;
    return magic == 0x44524F43u;  // 'CORD'
}

// ----------------------------------------------------------------------------
// Helper: also peek for SIREN magic at the (possibly converted) weights path.
// PyTorch checkpoints (.pth / .pt) are rewritten to `<stem>_weights.bin`
// because the renderer only consumes the exported binary form.
// ----------------------------------------------------------------------------
static std::string resolve_weights_path(const std::string& modelPath) {
    auto ends_with = [&](const char* suffix) {
        size_t n = std::strlen(suffix);
        return modelPath.length() > n &&
               modelPath.compare(modelPath.length() - n, n, suffix) == 0;
    };
    if (ends_with(".pth"))
        return modelPath.substr(0, modelPath.length() - 4) + "_weights.bin";
    if (ends_with(".pt"))
        return modelPath.substr(0, modelPath.length() - 3) + "_weights.bin";
    return modelPath;
}

std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox) {
    // Check file extension first
    size_t dot_pos = modelPath.find_last_of('.');
    if (dot_pos == std::string::npos) {
        std::cerr << "Unknown model format: " << modelPath << std::endl;
        std::cerr << "Supported formats: .bin, .pth" << std::endl;
        return nullptr;
    }
    std::string extension = modelPath.substr(dot_pos + 1);
    std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
    if (extension != "bin" && extension != "pth" && extension != "pt") {
        std::cerr << "Unknown model format: " << modelPath << std::endl;
        std::cerr << "Supported formats: .bin, .pth, .pt" << std::endl;
        return nullptr;
    }

    // Sniff the binary header (post .pth -> _weights.bin conversion) so we
    // can pick FCNN vs SIREN.  Default is FCNN to preserve existing behaviour.
    std::string weights_path = resolve_weights_path(modelPath);
    if (is_siren_binary(weights_path)) {
        std::cout << "Detected SIREN binary at: " << weights_path << std::endl;
        return std::make_unique<SIRENModel>(modelPath, bbox);
    }
    if (is_coordnet_binary(weights_path)) {
        std::cout << "Detected CoordNet binary at: " << weights_path << std::endl;
        return std::make_unique<CoordNetModel>(modelPath, bbox);
    }
    return std::make_unique<FCNNModel>(modelPath, bbox);
}

} // namespace INR

// ============================================================================
// SIRENModel Implementation
// ============================================================================

namespace INR {

namespace {

struct SIRENHeader {
    uint32_t magic;        // 'SIRN' = 0x4E524953
    int32_t  version;      // = 1
    int32_t  num_hidden;   // sine layers (the final linear layer is implicit)
    int32_t  in_dim;
    int32_t  hidden_dim;
    int32_t  out_dim;
    float    omega_0;
    float    u_min;
    float    u_max;
    int32_t  T, Z, Y, X;
};

struct SIRENLayerData {
    std::vector<float> weight;
    std::vector<float> bias;
    int in_features = 0;
    int out_features = 0;
};

// Read the SIREN binary into host-side storage shared by both scalar and
// batched device upload paths (the file is opened twice today; keeping a
// single shared loader here avoids re-reading from disk).
struct SIRENHostData {
    SIRENHeader header{};
    std::vector<SIRENLayerData> layers; // length = num_hidden + 1
    bool ok = false;
};

static SIRENHostData read_siren_binary(const std::string& path) {
    SIRENHostData data;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open SIREN weights file: " << path << std::endl;
        return data;
    }
    f.read(reinterpret_cast<char*>(&data.header), sizeof(SIRENHeader));
    if (!f || data.header.magic != 0x4E524953u) {
        std::cerr << "Not a SIREN binary (bad magic): " << path << std::endl;
        return data;
    }
    if (data.header.version != 1) {
        std::cerr << "Unsupported SIREN binary version: " << data.header.version << std::endl;
        return data;
    }
    if (data.header.in_dim != 4 || data.header.hidden_dim != 256
        || data.header.out_dim != 1 || data.header.num_hidden != 5) {
        std::cerr << "Unexpected SIREN dimensions  in=" << data.header.in_dim
                  << " hidden=" << data.header.hidden_dim
                  << " out=" << data.header.out_dim
                  << " num_hidden=" << data.header.num_hidden
                  << "  -- expected 4 / 256 / 1 / 5" << std::endl;
        return data;
    }

    int total_layers = data.header.num_hidden + 1;
    data.layers.resize(total_layers);
    for (int i = 0; i < total_layers; ++i) {
        f.read(reinterpret_cast<char*>(&data.layers[i].out_features), sizeof(int));
        f.read(reinterpret_cast<char*>(&data.layers[i].in_features),  sizeof(int));
        size_t wsz = size_t(data.layers[i].out_features) * size_t(data.layers[i].in_features);
        size_t bsz = size_t(data.layers[i].out_features);
        data.layers[i].weight.resize(wsz);
        data.layers[i].bias.resize(bsz);
        f.read(reinterpret_cast<char*>(data.layers[i].weight.data()), wsz * sizeof(float));
        f.read(reinterpret_cast<char*>(data.layers[i].bias.data()),   bsz * sizeof(float));
    }
    if (!f) {
        std::cerr << "SIREN binary truncated: " << path << std::endl;
        return data;
    }
    data.ok = true;
    return data;
}

} // namespace (anonymous)

// Compute affine (scale, offset) per axis from (min, max) so that
//   inr_p = world_p * scale + offset    maps [min, max] -> [-1, 1].
// When min == -1 and max == +1 this is the identity (scale=1, offset=0).
static inline void compute_affine(float4 mn, float4 mx,
                                  float4& scale, float4& offset) {
    auto axis = [](float lo, float hi, float& s, float& o) {
        float w = hi - lo;
        if (w < 1e-12f) { s = 0.f; o = 0.f; return; }
        s = 2.0f / w;
        o = -1.0f - 2.0f * lo / w;   // == -(lo+hi)/w == -(hi+lo)/(hi-lo)
    };
    axis(mn.x, mx.x, scale.x, offset.x);
    axis(mn.y, mx.y, scale.y, offset.y);
    axis(mn.z, mx.z, scale.z, offset.z);
    axis(mn.w, mx.w, scale.w, offset.w);
}

// Upload the SIREN scalar device model.  Returns the device-side
// SIRENModelDevice* (struct itself lives in device memory).
static neural::SIRENModelDevice* load_siren_weights_to_gpu(const SIRENHostData& host,
                                                           float4 input_min,
                                                           float4 input_max) {
    neural::SIRENModelDevice h{};
    h.omega_0 = host.header.omega_0;
    h.u_min   = host.header.u_min;
    h.u_max   = host.header.u_max;
    h.nframes = host.header.T;
    h.nslices = host.header.Z;
    h.nrows   = host.header.Y;
    h.ncols   = host.header.X;
    compute_affine(input_min, input_max, h.input_scale, h.input_offset);
    for (int i = 0; i < (int)host.layers.size() && i < 6; ++i) {
        size_t wb = host.layers[i].weight.size() * sizeof(float);
        size_t bb = host.layers[i].bias.size()   * sizeof(float);
        cudaMalloc(&h.d_weights[i], wb);
        cudaMemcpy(h.d_weights[i], host.layers[i].weight.data(), wb, cudaMemcpyHostToDevice);
        cudaMalloc(&h.d_biases[i],  bb);
        cudaMemcpy(h.d_biases[i],   host.layers[i].bias.data(),  bb, cudaMemcpyHostToDevice);
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload SIREN scalar weights to GPU" << std::endl;
        return nullptr;
    }
    neural::SIRENModelDevice* d_model = nullptr;
    cudaMalloc(&d_model, sizeof(neural::SIRENModelDevice));
    cudaMemcpy(d_model, &h, sizeof(neural::SIRENModelDevice), cudaMemcpyHostToDevice);
    return d_model;
}

// Upload the SIREN batched (tensor-core) device model.
static neural::SIRENModelDeviceBatched* load_siren_batched_weights_to_gpu(const SIRENHostData& host,
                                                                          float4 input_min,
                                                                          float4 input_max) {
    neural::SIRENModelDeviceBatched h{};
    h.omega_0 = host.header.omega_0;
    h.u_min   = host.header.u_min;
    h.u_max   = host.header.u_max;
    h.nframes = host.header.T;
    h.nslices = host.header.Z;
    h.nrows   = host.header.Y;
    h.ncols   = host.header.X;
    compute_affine(input_min, input_max, h.input_scale, h.input_offset);

    for (int i = 0; i < (int)host.layers.size() && i < 6; ++i) {
        size_t wb = host.layers[i].weight.size() * sizeof(float);
        size_t bb = host.layers[i].bias.size()   * sizeof(float);
        cudaMalloc(&h.d_weights[i], wb);
        cudaMemcpy(h.d_weights[i], host.layers[i].weight.data(), wb, cudaMemcpyHostToDevice);
        cudaMalloc(&h.d_biases[i],  bb);
        cudaMemcpy(h.d_biases[i],   host.layers[i].bias.data(),  bb, cudaMemcpyHostToDevice);

        // FP16 mirror for the 4 hidden 256->256 layers used by the WMMA path.
        // Layer indices 1..4 in storage map to hidden_weights_fp16[0..3].
        if (i >= 1 && i <= 4) {
            size_t n = host.layers[i].weight.size();
            std::vector<__half> hh(n);
            for (size_t j = 0; j < n; ++j) hh[j] = __float2half_rn(host.layers[i].weight[j]);
            __half* d_fp16 = nullptr;
            cudaMalloc(&d_fp16, n * sizeof(__half));
            cudaMemcpy(d_fp16, hh.data(), n * sizeof(__half), cudaMemcpyHostToDevice);
            h.d_hidden_weights_fp16[i - 1] = d_fp16;
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload SIREN batched weights to GPU" << std::endl;
        return nullptr;
    }
    neural::SIRENModelDeviceBatched* d_model = nullptr;
    cudaMalloc(&d_model, sizeof(neural::SIRENModelDeviceBatched));
    cudaMemcpy(d_model, &h, sizeof(neural::SIRENModelDeviceBatched), cudaMemcpyHostToDevice);
    return d_model;
}

SIRENModel::~SIRENModel() {
    // GPU memory is released on process exit; mirror FCNNModel behaviour for now.
}

void SIRENModel::setInputDomain(float4 min_xyzt, float4 max_xyzt) {
    input_min_ = min_xyzt;
    input_max_ = max_xyzt;
    if (isReady()) {
        // Model already on GPU: patch the small affine block in-place.  Used
        // when the renderer wants to tweak the domain after initial upload.
        float4 scale, offset;
        compute_affine(input_min_, input_max_, scale, offset);
        if (device_model_) {
            auto* dev = static_cast<neural::SIRENModelDevice*>(device_model_);
            cudaMemcpy(&dev->input_scale,  &scale,  sizeof(float4), cudaMemcpyHostToDevice);
            cudaMemcpy(&dev->input_offset, &offset, sizeof(float4), cudaMemcpyHostToDevice);
        }
        if (device_model_batched_) {
            auto* dev = static_cast<neural::SIRENModelDeviceBatched*>(device_model_batched_);
            cudaMemcpy(&dev->input_scale,  &scale,  sizeof(float4), cudaMemcpyHostToDevice);
            cudaMemcpy(&dev->input_offset, &offset, sizeof(float4), cudaMemcpyHostToDevice);
        }
    }
}

bool SIRENModel::initialize() {
    if (isReady()) return true;

    std::string weights_path = resolve_weights_path(model_path_);
    if (weights_path != model_path_) {
        std::cout << "Resolved checkpoint path to SIREN weights binary: " << weights_path << std::endl;
    }

    SIRENHostData host = read_siren_binary(weights_path);
    if (!host.ok) return false;

    std::cout << "Loaded SIREN binary: hidden_dim=" << host.header.hidden_dim
              << " num_hidden=" << host.header.num_hidden
              << " omega_0=" << host.header.omega_0
              << " u_in=[" << host.header.u_min << ", " << host.header.u_max << "]"
              << " shape=(T=" << host.header.T << ", Z=" << host.header.Z
              << ", Y=" << host.header.Y << ", X=" << host.header.X << ")"
              << std::endl;

    // Log the input-domain mapping the user will see.  When min==-1, max==+1
    // the affine reduces to identity, so existing runs are unaffected.
    std::cout << "SIREN input domain: "
              << "x[" << input_min_.x << ", " << input_max_.x << "]  "
              << "y[" << input_min_.y << ", " << input_max_.y << "]  "
              << "z[" << input_min_.z << ", " << input_max_.z << "]  "
              << "t[" << input_min_.w << ", " << input_max_.w << "]" << std::endl;

    device_model_ = load_siren_weights_to_gpu(host, input_min_, input_max_);
    if (!device_model_) return false;

    device_model_batched_ = load_siren_batched_weights_to_gpu(host, input_min_, input_max_);
    if (!device_model_batched_) {
        std::cerr << "Warning: SIREN batched model upload failed, scalar path only" << std::endl;
    }
    std::cout << "SIREN model weights uploaded to GPU successfully." << std::endl;
    return true;
}

__global__ static void siren_eval_single_kernel(neural::SIRENModelDevice* m, float4 c, float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = m->evaluate(c);
}
__global__ static void siren_eval_batch_kernel(neural::SIRENModelDevice* m, const float4* c, float* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = m->evaluate(c[i]);
}

float SIRENModel::evaluate(float4 coords) const {
    if (!device_model_) return 0.0f;
    float* d_out;
    cudaMalloc(&d_out, sizeof(float));
    siren_eval_single_kernel<<<1, 1>>>(static_cast<neural::SIRENModelDevice*>(device_model_), coords, d_out);
    cudaDeviceSynchronize();
    float result;
    cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    return result;
}

float* SIRENModel::evaluate(const float4* d_coordinates, size_t count) const {
    if (!device_model_ || count == 0) return nullptr;
    float* d_out;
    cudaMalloc(&d_out, count * sizeof(float));
    const int block_size = 256;
    const int num_blocks = (int)((count + block_size - 1) / block_size);
    siren_eval_batch_kernel<<<num_blocks, block_size>>>(
        static_cast<neural::SIRENModelDevice*>(device_model_), d_coordinates, d_out, (int)count);
    cudaDeviceSynchronize();
    return d_out;
}

} // namespace INR

// ============================================================================
// CoordNetModel Implementation
// ============================================================================

namespace INR {

namespace {

struct CoordNetHeader {
    uint32_t magic;        // 'CORD' = 0x44524F43
    int32_t  version;      // = 1
    int32_t  in_dim, out_dim;
    int32_t  init_features, num_res;
    float    omega_0, u_min, u_max;
    int32_t  T, Z, Y, X;
    int32_t  num_blocks;
};

struct CoordNetLinear {
    std::vector<float> weight; // row-major [out, in]
    std::vector<float> bias;
    int out_features = 0, in_features = 0;
};

struct CoordNetBlock {
    int in_features = 0, out_features = 0;
    int has_transform = 0;
    CoordNetLinear net0, net1, transform;
};

struct CoordNetHostData {
    CoordNetHeader header{};
    std::vector<CoordNetBlock> blocks;
    bool ok = false;
};

static bool read_cn_linear(std::ifstream& f, CoordNetLinear& L) {
    f.read(reinterpret_cast<char*>(&L.out_features), sizeof(int));
    f.read(reinterpret_cast<char*>(&L.in_features),  sizeof(int));
    if (!f || L.out_features <= 0 || L.in_features <= 0) return false;
    size_t wsz = size_t(L.out_features) * size_t(L.in_features);
    L.weight.resize(wsz);
    L.bias.resize(L.out_features);
    f.read(reinterpret_cast<char*>(L.weight.data()), wsz * sizeof(float));
    f.read(reinterpret_cast<char*>(L.bias.data()),   size_t(L.out_features) * sizeof(float));
    return (bool)f;
}

static CoordNetHostData read_coordnet_binary(const std::string& path) {
    CoordNetHostData data;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open CoordNet weights file: " << path << std::endl;
        return data;
    }
    f.read(reinterpret_cast<char*>(&data.header), sizeof(CoordNetHeader));
    if (!f || data.header.magic != 0x44524F43u) {
        std::cerr << "Not a CoordNet binary (bad magic): " << path << std::endl;
        return data;
    }
    if (data.header.version != 1) {
        std::cerr << "Unsupported CoordNet binary version: " << data.header.version << std::endl;
        return data;
    }
    int nb = data.header.num_blocks;
    if (nb <= 0 || nb > neural::CoordNetModelDevice::MAX_BLOCKS) {
        std::cerr << "CoordNet num_blocks out of range: " << nb << std::endl;
        return data;
    }
    data.blocks.resize(nb);
    for (int k = 0; k < nb; ++k) {
        CoordNetBlock& B = data.blocks[k];
        f.read(reinterpret_cast<char*>(&B.in_features),  sizeof(int));
        f.read(reinterpret_cast<char*>(&B.out_features), sizeof(int));
        f.read(reinterpret_cast<char*>(&B.has_transform), sizeof(int));
        if (!f) { std::cerr << "CoordNet truncated at block " << k << std::endl; return data; }
        if (!read_cn_linear(f, B.net0) || !read_cn_linear(f, B.net1)) {
            std::cerr << "CoordNet block " << k << " linear read failed" << std::endl; return data;
        }
        if (B.has_transform && !read_cn_linear(f, B.transform)) {
            std::cerr << "CoordNet block " << k << " transform read failed" << std::endl; return data;
        }
        if (B.out_features > neural::CoordNetModelDevice::MAX_WIDTH) {
            std::cerr << "CoordNet block " << k << " width " << B.out_features
                      << " exceeds MAX_WIDTH" << std::endl; return data;
        }
    }
    data.ok = true;
    return data;
}

static float* upload_floats(const std::vector<float>& v) {
    float* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(float));
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

} // anonymous namespace

static neural::CoordNetModelDevice* load_coordnet_weights_to_gpu(const CoordNetHostData& host,
                                                                 float4 input_min,
                                                                 float4 input_max) {
    neural::CoordNetModelDevice h{};
    h.omega_0 = host.header.omega_0;
    h.u_min   = host.header.u_min;
    h.u_max   = host.header.u_max;
    h.nframes = host.header.T;
    h.nslices = host.header.Z;
    h.nrows   = host.header.Y;
    h.ncols   = host.header.X;
    compute_affine(input_min, input_max, h.input_scale, h.input_offset);

    h.num_blocks = (int)host.blocks.size();
    for (int k = 0; k < h.num_blocks; ++k) {
        const CoordNetBlock& B = host.blocks[k];
        h.blk_in[k]   = B.in_features;
        h.blk_out[k]  = B.out_features;
        h.blk_flag[k] = B.has_transform;
        h.w0[k] = upload_floats(B.net0.weight);
        h.b0[k] = upload_floats(B.net0.bias);
        h.w1[k] = upload_floats(B.net1.weight);
        h.b1[k] = upload_floats(B.net1.bias);
        if (B.has_transform) {
            h.wt[k] = upload_floats(B.transform.weight);
            h.bt[k] = upload_floats(B.transform.bias);
        } else {
            h.wt[k] = nullptr;
            h.bt[k] = nullptr;
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload CoordNet weights to GPU" << std::endl;
        return nullptr;
    }
    neural::CoordNetModelDevice* d_model = nullptr;
    cudaMalloc(&d_model, sizeof(neural::CoordNetModelDevice));
    cudaMemcpy(d_model, &h, sizeof(neural::CoordNetModelDevice), cudaMemcpyHostToDevice);
    return d_model;
}

static __half* upload_halfs(const std::vector<float>& v) {
    std::vector<__half> hh(v.size());
    for (size_t i = 0; i < v.size(); ++i) hh[i] = __float2half_rn(v[i]);
    __half* d = nullptr;
    cudaMalloc(&d, hh.size() * sizeof(__half));
    cudaMemcpy(d, hh.data(), hh.size() * sizeof(__half), cudaMemcpyHostToDevice);
    return d;
}

// Build the tensor-core batched CoordNet model: fp32 weights for every block
// (scalar front/back + per-sample fallback) plus fp16 mirrors for the WMMA-
// eligible blocks (both in & out multiples of 16).
static neural::CoordNetModelDeviceBatched* load_coordnet_batched_weights_to_gpu(
    const CoordNetHostData& host, float4 input_min, float4 input_max) {
    neural::CoordNetModelDeviceBatched h{};
    h.omega_0 = host.header.omega_0;
    h.u_min   = host.header.u_min;
    h.u_max   = host.header.u_max;
    h.nframes = host.header.T;
    h.nslices = host.header.Z;
    h.nrows   = host.header.Y;
    h.ncols   = host.header.X;
    compute_affine(input_min, input_max, h.input_scale, h.input_offset);

    h.num_blocks = (int)host.blocks.size();
    for (int k = 0; k < h.num_blocks; ++k) {
        const CoordNetBlock& B = host.blocks[k];
        h.blk_in[k]   = B.in_features;
        h.blk_out[k]  = B.out_features;
        h.blk_flag[k] = B.has_transform;
        h.w0[k] = upload_floats(B.net0.weight); h.b0[k] = upload_floats(B.net0.bias);
        h.w1[k] = upload_floats(B.net1.weight); h.b1[k] = upload_floats(B.net1.bias);
        if (B.has_transform) {
            h.wt[k] = upload_floats(B.transform.weight); h.bt[k] = upload_floats(B.transform.bias);
        } else { h.wt[k] = nullptr; h.bt[k] = nullptr; }

        // WMMA-eligible iff both dims are multiples of 16 (so net0/net1/transform
        // all tile cleanly).  Upload fp16 mirrors for those blocks only.
        const bool wmma = (B.in_features % 16 == 0) && (B.out_features % 16 == 0);
        h.blk_wmma[k] = wmma ? 1 : 0;
        h.w0_h[k] = wmma ? upload_halfs(B.net0.weight) : nullptr;
        h.w1_h[k] = wmma ? upload_halfs(B.net1.weight) : nullptr;
        h.wt_h[k] = (wmma && B.has_transform) ? upload_halfs(B.transform.weight) : nullptr;
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "Failed to upload CoordNet batched weights to GPU" << std::endl;
        return nullptr;
    }
    neural::CoordNetModelDeviceBatched* d_model = nullptr;
    cudaMalloc(&d_model, sizeof(neural::CoordNetModelDeviceBatched));
    cudaMemcpy(d_model, &h, sizeof(neural::CoordNetModelDeviceBatched), cudaMemcpyHostToDevice);
    return d_model;
}

CoordNetModel::~CoordNetModel() {
    // GPU memory released on process exit; mirrors FCNN/SIREN behaviour.
}

void CoordNetModel::setInputDomain(float4 min_xyzt, float4 max_xyzt) {
    input_min_ = min_xyzt;
    input_max_ = max_xyzt;
    if (isReady() && device_model_) {
        float4 scale, offset;
        compute_affine(input_min_, input_max_, scale, offset);
        auto* dev = static_cast<neural::CoordNetModelDevice*>(device_model_);
        cudaMemcpy(&dev->input_scale,  &scale,  sizeof(float4), cudaMemcpyHostToDevice);
        cudaMemcpy(&dev->input_offset, &offset, sizeof(float4), cudaMemcpyHostToDevice);
        if (device_model_batched_) {
            auto* devb = static_cast<neural::CoordNetModelDeviceBatched*>(device_model_batched_);
            cudaMemcpy(&devb->input_scale,  &scale,  sizeof(float4), cudaMemcpyHostToDevice);
            cudaMemcpy(&devb->input_offset, &offset, sizeof(float4), cudaMemcpyHostToDevice);
        }
    }
}

bool CoordNetModel::initialize() {
    if (isReady()) return true;

    std::string weights_path = resolve_weights_path(model_path_);
    if (weights_path != model_path_)
        std::cout << "Resolved checkpoint path to CoordNet weights binary: " << weights_path << std::endl;

    CoordNetHostData host = read_coordnet_binary(weights_path);
    if (!host.ok) return false;

    std::cout << "Loaded CoordNet binary: init_features=" << host.header.init_features
              << " num_res=" << host.header.num_res
              << " num_blocks=" << host.header.num_blocks
              << " omega_0=" << host.header.omega_0
              << " u=[" << host.header.u_min << ", " << host.header.u_max << "]"
              << " shape=(T=" << host.header.T << ", Z=" << host.header.Z
              << ", Y=" << host.header.Y << ", X=" << host.header.X << ")" << std::endl;
    std::cout << "CoordNet input domain: "
              << "x[" << input_min_.x << ", " << input_max_.x << "]  "
              << "y[" << input_min_.y << ", " << input_max_.y << "]  "
              << "z[" << input_min_.z << ", " << input_max_.z << "]  "
              << "t[" << input_min_.w << ", " << input_max_.w << "]" << std::endl;

    device_model_ = load_coordnet_weights_to_gpu(host, input_min_, input_max_);
    if (!device_model_) return false;

    // Tensor-core batched model (WMMA on the multiple-of-16 ResBlocks). Optional:
    // if it fails the scalar path still renders, just slower.
    device_model_batched_ = load_coordnet_batched_weights_to_gpu(host, input_min_, input_max_);
    if (!device_model_batched_)
        std::cerr << "Warning: CoordNet batched (tensor-core) model upload failed, scalar path only" << std::endl;

    std::cout << "CoordNet model weights uploaded to GPU successfully." << std::endl;
    return true;
}

__global__ static void coordnet_eval_single_kernel(neural::CoordNetModelDevice* m, float4 c, float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = m->evaluate(c);
}
__global__ static void coordnet_eval_batch_kernel(neural::CoordNetModelDevice* m, const float4* c, float* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = m->evaluate(c[i]);
}

float CoordNetModel::evaluate(float4 coords) const {
    if (!device_model_) return 0.0f;
    float* d_out;
    cudaMalloc(&d_out, sizeof(float));
    coordnet_eval_single_kernel<<<1, 1>>>(static_cast<neural::CoordNetModelDevice*>(device_model_), coords, d_out);
    cudaDeviceSynchronize();
    float result;
    cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    return result;
}

float* CoordNetModel::evaluate(const float4* d_coordinates, size_t count) const {
    if (!device_model_ || count == 0) return nullptr;
    float* d_out;
    cudaMalloc(&d_out, count * sizeof(float));
    const int block_size = 256;
    const int num_blocks = (int)((count + block_size - 1) / block_size);
    coordnet_eval_batch_kernel<<<num_blocks, block_size>>>(
        static_cast<neural::CoordNetModelDevice*>(device_model_), d_coordinates, d_out, (int)count);
    cudaDeviceSynchronize();
    return d_out;
}

} // namespace INR
