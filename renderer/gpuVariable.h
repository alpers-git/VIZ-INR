#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>

// Macro for CUDA error checking
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while(0)
#endif

/**
 * @brief Template class for managing CPU-GPU synchronized variables
 * 
 * This class handles the allocation and transfer of frequently updated variables
 * between CPU and GPU memory. It uses pinned host memory for fast DMA transfers
 * and maintains a dirty flag to avoid unnecessary copies.
 * 
 * @tparam T The type of variable to manage (e.g., Camera, TransferFunction)
 */
template<typename T>
class GPUVariable {
public:
    /**
     * @brief Constructor - allocates pinned host memory and device memory
     * @param stream CUDA stream for async operations (optional)
     */
    explicit GPUVariable(cudaStream_t stream = nullptr) 
        : h_data_pinned(nullptr),
          d_data(nullptr),
          stream(stream),
          dirty(false),
          ownsStream(false) {
        allocate();
    }
    
    /**
     * @brief Destructor - frees allocated memory
     */
    ~GPUVariable() {
        cleanup();
    }
    
    // Disable copy construction and assignment
    GPUVariable(const GPUVariable&) = delete;
    GPUVariable& operator=(const GPUVariable&) = delete;
    
    // Enable move construction and assignment
    GPUVariable(GPUVariable&& other) noexcept 
        : h_data_pinned(other.h_data_pinned),
          d_data(other.d_data),
          stream(other.stream),
          dirty(other.dirty),
          ownsStream(other.ownsStream) {
        other.h_data_pinned = nullptr;
        other.d_data = nullptr;
        other.stream = nullptr;
        other.ownsStream = false;
    }
    
    GPUVariable& operator=(GPUVariable&& other) noexcept {
        if (this != &other) {
            cleanup();
            h_data_pinned = other.h_data_pinned;
            d_data = other.d_data;
            stream = other.stream;
            dirty = other.dirty;
            ownsStream = other.ownsStream;
            other.h_data_pinned = nullptr;
            other.d_data = nullptr;
            other.stream = nullptr;
            other.ownsStream = false;
        }
        return *this;
    }
    
    /**
     * @brief Set the value and mark as dirty
     * @param value The new value to set
     */
    void set(const T& value) {
        *h_data_pinned = value;
        dirty = true;
    }
    
    /**
     * @brief Get the host-side value
     * @return Reference to the pinned host memory value
     */
    T& get() {
        return *h_data_pinned;
    }
    
    /**
     * @brief Get the host-side value (const version)
     * @return Const reference to the pinned host memory value
     */
    const T& get() const {
        return *h_data_pinned;
    }
    
    /**
     * @brief Get the device pointer
     * @return Device memory pointer
     */
    T* getDevicePtr() {
        return d_data;
    }
    
    /**
     * @brief Get the device pointer (const version)
     * @return Const device memory pointer
     */
    const T* getDevicePtr() const {
        return d_data;
    }
    
    /**
     * @brief Check if the variable needs updating
     * @return True if dirty flag is set
     */
    bool isDirty() const {
        return dirty;
    }
    
    /**
     * @brief Mark the variable as dirty (needs GPU update)
     */
    void markDirty() {
        dirty = true;
    }
    
    /**
     * @brief Update GPU memory if dirty (async transfer)
     * @return True if update was performed, false if not dirty
     */
    bool updateGPU() {
        if (dirty) {
            CUDA_CHECK(cudaMemcpyAsync(d_data, h_data_pinned, 
                                       sizeof(T), 
                                       cudaMemcpyHostToDevice, 
                                       stream));
            dirty = false;
            return true;
        }
        return false;
    }
    
    /**
     * @brief Force update GPU memory regardless of dirty flag
     */
    void forceUpdateGPU() {
        CUDA_CHECK(cudaMemcpyAsync(d_data, h_data_pinned, 
                                   sizeof(T), 
                                   cudaMemcpyHostToDevice, 
                                   stream));
        dirty = false;
    }
    
    /**
     * @brief Synchronize the stream (wait for async operations to complete)
     */
    void synchronize() {
        if (stream) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    
    /**
     * @brief Set a new CUDA stream for async operations
     * @param newStream The new CUDA stream to use
     */
    void setStream(cudaStream_t newStream) {
        stream = newStream;
    }

private:
    T* h_data_pinned;      // Pinned host memory (page-locked)
    T* d_data;             // Device memory
    cudaStream_t stream;   // CUDA stream for async operations
    bool dirty;            // Dirty flag - true if CPU value changed
    bool ownsStream;       // True if we created the stream
    
    /**
     * @brief Allocate pinned host and device memory
     */
    void allocate() {
        // Allocate pinned host memory for fast CPU->GPU transfers
        CUDA_CHECK(cudaMallocHost(&h_data_pinned, sizeof(T)));
        
        // Allocate device memory
        CUDA_CHECK(cudaMalloc(&d_data, sizeof(T)));
        
        // Initialize memory to zero
        std::memset(h_data_pinned, 0, sizeof(T));
        CUDA_CHECK(cudaMemset(d_data, 0, sizeof(T)));
    }
    
    /**
     * @brief Free allocated memory
     */
    void cleanup() {
        if (h_data_pinned) {
            CUDA_CHECK(cudaFreeHost(h_data_pinned));
            h_data_pinned = nullptr;
        }
        if (d_data) {
            CUDA_CHECK(cudaFree(d_data));
            d_data = nullptr;
        }
    }
};
