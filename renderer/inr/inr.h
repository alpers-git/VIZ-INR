#pragma once

#include <string>
#include <memory>
#include <iostream>
#include "../mathHelpers.h"

namespace INR {

/**
 * Enum for identifying model types at runtime
 * Used for CPU-side dispatch to correct GPU template instantiations
 */
enum class ModelType {
    FCNN,           // Fully Connected Neural Network with Gaussian Fourier Features
    SIREN,          // Sinusoidal Representation Network (no encoding, sin activations)
    COORDNET,       // CoordNet (TVCG'23) residual sine-MLP (scalar path only)
    // Future model types can be added here:
    // TRIPLANE,    // Triplane-based representation
    // HASHGRID,    // Hash grid encoding (InstantNGP style)
};

/**
 * Abstract base class for Implicit Neural Representation models
 * Defines the interface for GPU-based INR evaluation
 */
class INRModelBase {
public:
    /**
     * Constructor that loads the model from file
     * @param modelPath Path to the model file (binary weights, checkpoint, etc.)
     */
    explicit INRModelBase(const std::string& modelPath) : model_path_(modelPath) {}
    
    virtual ~INRModelBase() = default;

    /**
     * Get the model type for CPU-side dispatch to GPU template instantiations
     * @return ModelType enum identifying this model's concrete type
     */
    virtual ModelType getModelType() const = 0;

    /**
     * Initialize the model - load weights from file to GPU memory
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize() = 0;

    /**
     * Check if the model is ready for inference
     * @return true if model is initialized and ready
     */
    virtual bool isReady() const = 0;

    /**
     * Returns the bounding box of the model in 3D space
     * @return AABox<float3> representing min and max corners of the bounding box
     */
    virtual AABox<float3> getBoundingBox() const = 0;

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

    /**
     * GPU-based single coordinate evaluation using float4
     * @param coords float4 containing (x, y, z, t) coordinates
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float4 coords) const = 0;

    /**
     * GPU-based batch evaluation with parallel execution
     * @param d_coordinates Device pointer to array of float4 coordinates (x, y, z, t)
     * @param count Number of coordinates to evaluate
     * @return Device pointer to array of results (must be freed by caller)
     */
    virtual float* evaluate(const float4* d_coordinates, size_t count) const = 0;

    /**
     * Get the raw device pointer to the GPU model (scalar version)
     * Used by kernels that need direct access to the model structure
     * @return Opaque void pointer to device model, or nullptr if not ready
     */
    virtual void* getDeviceModel() const = 0;
    
    /**
     * Get the raw device pointer to the batched GPU model (tensor core version)
     * Used by wavefront/multi-wavefront trackers for batched evaluation
     * @return Opaque void pointer to batched device model, or nullptr if not supported
     */
    virtual void* getDeviceModelBatched() const { return nullptr; }

    /**
     * Set the world-space input domain that should map to the INR's expected
     * input space ([-1,1]^4 for SIREN).  The default (passing no override) is
     * the identity transform, which preserves existing behaviour for models
     * that don't need stretching (e.g. FCNN, or SIREN run on a unit cube).
     *
     * The min/max vectors are (x, y, z, t).  Implementations that don't need
     * a transform are free to ignore the call (the default below does so).
     *
     * Must be called BEFORE initialize() so the device upload picks up the
     * resulting affine remap.
     */
    virtual void setInputDomain(float4 /*min_xyzt*/, float4 /*max_xyzt*/) {
        /* default: ignored (e.g. FCNN passes raw coords to the encoder). */
    }

protected:
    std::string model_path_;
};

/**
 * Fully Connected Neural Network INR implementation
 * 
 * Architecture:
 * - Gaussian Fourier Features encoding (4 -> 256)
 * - 5 Linear layers with Swish activation (256 -> 256)
 * - Final linear layer (256 -> 1)
 * - Scale by scale_lac
 * 
 * FCNN-specific configuration:
 * - scale_lac: 0.1f (output scaling factor)
 * - nangles: 181 (temporal dimension size)
 * - nrows: 512 (z dimension size)
 * - ncols: 512 (x/y dimension size)
 */
class FCNNModel : public INRModelBase {
public:
    // FCNN network architecture and properties
    static constexpr int kNumInputs = 4;
    static constexpr int kNumFeatures = 128;
    static constexpr int kHiddenDim = 256;
    static constexpr int kNumLayers = 5;
    
    // FCNN-specific geometry and scaling parameters
    static constexpr float kScaleLac = 0.1f;
    static constexpr int kNAngles = 181;
    static constexpr int kNRows = 512;
    static constexpr int kNCols = 512;
    
    explicit FCNNModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)})
        : INRModelBase(binPath), bounding_box_(bbox) {}
    ~FCNNModel() override;

    ModelType getModelType() const override { return ModelType::FCNN; }
    bool initialize() override;
    bool isReady() const override { return device_model_ != nullptr; }
    AABox<float3> getBoundingBox() const override { return bounding_box_; }
    std::string getModelInfo() const override { 
        return "FCNNModel: 4D Fourier-encoded FCNN (128 features, 5 hidden layers, 256 dim)"; 
    }

    float evaluate(float4 coords) const override;
    float* evaluate(const float4* d_coordinates, size_t count) const override;
    void* getDeviceModel() const override { return device_model_; }
    void* getDeviceModelBatched() const override { return device_model_batched_; }

private:
    AABox<float3> bounding_box_;
    void* device_model_ = nullptr;          // Opaque pointer to neural::FCNNModelDevice on GPU
    void* device_model_batched_ = nullptr;  // Opaque pointer to neural::FCNNModelDeviceBatched on GPU
};

/**
 * Sinusoidal Representation Network (SIREN) INR implementation
 *
 * Architecture (per `D:/Data/INR/tangaroa/query.py`):
 * - net[0]      : Linear(4   -> H) + sin(omega_0 * .)
 * - net[1..L-1] : Linear(H   -> H) + sin(omega_0 * .)    (L-1 more sine layers)
 * - net[L]      : Linear(H   -> 1)
 * - output denormalised: u = (out+1) * 0.5 * (u_max - u_min) + u_min
 *
 * Binary file format (little-endian, packed):
 *   [magic:int32 = 'SIRN' = 0x4E524953]
 *   [version:int32 = 1]
 *   [num_hidden:int32]      (= 5 for tangaroa)
 *   [in_dim:int32]          (= 4)
 *   [hidden_dim:int32]      (= 256)
 *   [out_dim:int32]         (= 1)
 *   [omega_0:float32]
 *   [u_min:float32]
 *   [u_max:float32]
 *   [T:int32, Z:int32, Y:int32, X:int32]
 *   For each layer in [0 .. num_hidden]   (num_hidden + 1 layers in total):
 *     [out_features:int32, in_features:int32]
 *     [weight:float32 * out * in]   (PyTorch native row-major [out, in])
 *     [bias:float32 * out]
 */
class SIRENModel : public INRModelBase {
public:
    static constexpr int kInDim     = 4;
    static constexpr int kHiddenDim = 256;
    static constexpr int kNumHidden = 5;   // net[0..4] are sine; net[5] is linear

    explicit SIRENModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)})
        : INRModelBase(binPath), bounding_box_(bbox) {}
    ~SIRENModel() override;

    ModelType getModelType() const override { return ModelType::SIREN; }
    bool initialize() override;
    bool isReady() const override { return device_model_ != nullptr; }
    AABox<float3> getBoundingBox() const override { return bounding_box_; }
    std::string getModelInfo() const override {
        return "SIRENModel: 4D SIREN (256 hidden dim, 5 sine layers, omega_0=30)";
    }

    float evaluate(float4 coords) const override;
    float* evaluate(const float4* d_coordinates, size_t count) const override;
    void* getDeviceModel() const override { return device_model_; }
    void* getDeviceModelBatched() const override { return device_model_batched_; }

    /**
     * Set the world-space domain that maps to the SIREN's [-1,1]^4 input space.
     * min_xyzt = (xmin, ymin, zmin, tmin); same for max.  Default is identity
     * (i.e., world coord IS INR coord).  Must be called before initialize().
     */
    void setInputDomain(float4 min_xyzt, float4 max_xyzt) override;

private:
    AABox<float3> bounding_box_;
    void* device_model_         = nullptr; // neural::SIRENModelDevice on GPU
    void* device_model_batched_ = nullptr; // neural::SIRENModelDeviceBatched on GPU

    // World->INR input-space affine map.  Defaults below give identity.
    // The renderer's evaluate(world_coord) does:
    //     inr_coord = world_coord * input_scale_ + input_offset_
    // computed from min/max at initialize() time and uploaded with the model.
    float4 input_min_ = make_float4(-1.f, -1.f, -1.f, -1.f);
    float4 input_max_ = make_float4( 1.f,  1.f,  1.f,  1.f);
};

/**
 * CoordNet (TVCG'23) INR implementation — residual sine-MLP, scalar path only.
 *
 * Architecture (sine variant CoordNet(4,1,init,num_res)):
 *   ResBlock(4->64) ResBlock(64->128) ResBlock(128->256)
 *   [ResBlock(256->256)] * num_res   ResBlock(256->1)
 * Each ResBlock(in,out): y = 0.5*(sin(W1·sin(W0·x+b0)+b1) + skip), where skip is
 * x (in==out) or sin(Wt·x+bt) (in!=out); omega_0 = 30 throughout.
 *
 * Inputs are (t,z,y,x) in [-1,1]^4 (same as SIREN); output denormalised by
 * u = (out+1)*0.5*(u_max-u_min)+u_min.
 *
 * Binary file format (little-endian, packed):
 *   [magic:uint32 = 'CORD' = 0x44524F43]
 *   [version:int32 = 1]
 *   [in_dim:int32][out_dim:int32]
 *   [init_features:int32][num_res:int32]
 *   [omega_0:float][u_min:float][u_max:float]
 *   [T:int32, Z:int32, Y:int32, X:int32]
 *   [num_blocks:int32]            (= 3 + num_res + 1)
 *   For each block:
 *     [in:int32, out:int32, has_transform:int32]
 *     net.0     : [out, in]  weight[out*in] (row-major), bias[out]
 *     net.1     : [out, out] weight[out*out],            bias[out]
 *     if has_transform: [out, in] weight[out*in],        bias[out]
 */
class CoordNetModel : public INRModelBase {
public:
    explicit CoordNetModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)})
        : INRModelBase(binPath), bounding_box_(bbox) {}
    ~CoordNetModel() override;

    ModelType getModelType() const override { return ModelType::COORDNET; }
    bool initialize() override;
    bool isReady() const override { return device_model_ != nullptr; }
    AABox<float3> getBoundingBox() const override { return bounding_box_; }
    std::string getModelInfo() const override {
        return "CoordNetModel: 4D residual sine-MLP (CoordNet TVCG'23, scalar path)";
    }

    float evaluate(float4 coords) const override;
    float* evaluate(const float4* d_coordinates, size_t count) const override;
    void* getDeviceModel() const override { return device_model_; }
    // Tensor-core batched variant: WMMA on the multiple-of-16 layers (the 256/128
    // wide ResBlocks ~96% of FLOPs); front (4->64) / output (256->1) blocks stay
    // per-lane scalar.  See coordnet_model_tc.cuh.
    void* getDeviceModelBatched() const override { return device_model_batched_; }

    /// World->INR [-1,1]^4 domain mapping; identity by default. See SIRENModel.
    void setInputDomain(float4 min_xyzt, float4 max_xyzt) override;

private:
    AABox<float3> bounding_box_;
    void* device_model_ = nullptr;          // neural::CoordNetModelDevice on GPU
    void* device_model_batched_ = nullptr;  // neural::CoordNetModelDeviceBatched on GPU
    float4 input_min_ = make_float4(-1.f, -1.f, -1.f, -1.f);
    float4 input_max_ = make_float4( 1.f,  1.f,  1.f,  1.f);
};

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file (.bin or .pth)
 * @param bbox Bounding box for the model in 3D space
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox);

} // namespace INR