#pragma once

#include <vector_types.h>
#include <vector_functions.h>
#include <limits>
#include <algorithm>

#ifndef __CUDACC__
    #define __host__
    #define __device__
#endif

// Helper traits for AABox operations
template<typename T> struct AABoxTraits;

template<>
struct AABoxTraits<float> {
    __host__ __device__ static float makeT(float val) { return val; }
    __host__ __device__ static float minT(float a, float b) { return fminf(a, b); }
    __host__ __device__ static float maxT(float a, float b) { return fmaxf(a, b); }
    __host__ __device__ static bool allLessEqual(float a, float b) { return a <= b; }
    __host__ __device__ static bool allGreaterEqual(float a, float b) { return a >= b; }
    __host__ __device__ static float addT(float a, float b) { return a + b; }
    __host__ __device__ static float subT(float a, float b) { return a - b; }
    __host__ __device__ static float scaleT(float a, float s) { return a * s; }
    __host__ __device__ static float lengthT(float a) { return fabsf(a); }
    __host__ __device__ static float surfaceAreaT(float a) { return 2.0f; }
    __host__ __device__ static float volumeT(float a) { return a; }
};

template<>
struct AABoxTraits<float2> {
    __host__ __device__ static float2 makeT(float val) { return make_float2(val, val); }
    __host__ __device__ static float2 minT(float2 a, float2 b) { 
        return make_float2(fminf(a.x, b.x), fminf(a.y, b.y)); 
    }
    __host__ __device__ static float2 maxT(float2 a, float2 b) { 
        return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); 
    }
    __host__ __device__ static bool allLessEqual(float2 a, float2 b) { 
        return a.x <= b.x && a.y <= b.y; 
    }
    __host__ __device__ static bool allGreaterEqual(float2 a, float2 b) { 
        return a.x >= b.x && a.y >= b.y; 
    }
    __host__ __device__ static float2 addT(float2 a, float2 b) { 
        return make_float2(a.x + b.x, a.y + b.y); 
    }
    __host__ __device__ static float2 subT(float2 a, float2 b) { 
        return make_float2(a.x - b.x, a.y - b.y); 
    }
    __host__ __device__ static float2 scaleT(float2 a, float s) { 
        return make_float2(a.x * s, a.y * s); 
    }
    __host__ __device__ static float lengthT(float2 a) { 
        return sqrtf(a.x * a.x + a.y * a.y); 
    }
    __host__ __device__ static float surfaceAreaT(float2 a) { 
        return 2.0f * (a.x + a.y);
    }
    __host__ __device__ static float volumeT(float2 a) { 
        return a.x * a.y;
    }
};

template<>
struct AABoxTraits<float3> {
    __host__ __device__ static float3 makeT(float val) { return make_float3(val, val, val); }
    __host__ __device__ static float3 minT(float3 a, float3 b) { 
        return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); 
    }
    __host__ __device__ static float3 maxT(float3 a, float3 b) { 
        return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); 
    }
    __host__ __device__ static bool allLessEqual(float3 a, float3 b) { 
        return a.x <= b.x && a.y <= b.y && a.z <= b.z; 
    }
    __host__ __device__ static bool allGreaterEqual(float3 a, float3 b) { 
        return a.x >= b.x && a.y >= b.y && a.z >= b.z; 
    }
    __host__ __device__ static float3 addT(float3 a, float3 b) { 
        return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); 
    }
    __host__ __device__ static float3 subT(float3 a, float3 b) { 
        return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); 
    }
    __host__ __device__ static float3 scaleT(float3 a, float s) { 
        return make_float3(a.x * s, a.y * s, a.z * s); 
    }
    __host__ __device__ static float lengthT(float3 a) { 
        return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z); 
    }
    __host__ __device__ static float surfaceAreaT(float3 a) { 
        return 2.0f * (a.x * a.y + a.y * a.z + a.z * a.x);
    }
    __host__ __device__ static float volumeT(float3 a) { 
        return a.x * a.y * a.z;
    }
};

template<>
struct AABoxTraits<float4> {
    __host__ __device__ static float4 makeT(float val) { return make_float4(val, val, val, val); }
    __host__ __device__ static float4 minT(float4 a, float4 b) { 
        return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)); 
    }
    __host__ __device__ static float4 maxT(float4 a, float4 b) { 
        return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); 
    }
    __host__ __device__ static bool allLessEqual(float4 a, float4 b) { 
        return a.x <= b.x && a.y <= b.y && a.z <= b.z && a.w <= b.w; 
    }
    __host__ __device__ static bool allGreaterEqual(float4 a, float4 b) { 
        return a.x >= b.x && a.y >= b.y && a.z >= b.z && a.w >= b.w; 
    }
    __host__ __device__ static float4 addT(float4 a, float4 b) { 
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); 
    }
    __host__ __device__ static float4 subT(float4 a, float4 b) { 
        return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); 
    }
    __host__ __device__ static float4 scaleT(float4 a, float s) { 
        return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); 
    }
    __host__ __device__ static float lengthT(float4 a) { 
        return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w); 
    }
    __host__ __device__ static float surfaceAreaT(float4 a) { 
        return 2.0f * (a.x*a.y*a.z + a.x*a.y*a.w + a.x*a.z*a.w + a.y*a.z*a.w);
    }
    __host__ __device__ static float volumeT(float4 a) { 
        return a.x * a.y * a.z * a.w;
    }
};

// Axis-Aligned Bounding Box template class
template<typename T>
class AABox {
public:
    using Traits = AABoxTraits<T>;
    
    T min;
    T max;
    
    // Default constructor - initialize to invalid/empty box
    __host__ __device__ AABox() {
        reset();
    }
    
    // Constructor with min/max values
    __host__ __device__ AABox(const T& minVal, const T& maxVal) 
        : min(minVal), max(maxVal) {}
    
    // Reset to invalid state (min = +INF, max = -INF)
    __host__ __device__ void reset() {
        const float inf = std::numeric_limits<float>::infinity();
        min = Traits::makeT(inf);
        max = Traits::makeT(-inf);
    }
    
    // Check if box is valid (min <= max for all components)
    __host__ __device__ bool isValid() const {
        return Traits::allLessEqual(min, max);
    }
    
    // Extend box to include a point
    __host__ __device__ void extend(const T& point) {
        min = Traits::minT(min, point);
        max = Traits::maxT(max, point);
    }
    
    // Extend box to include another box
    __host__ __device__ void extend(const AABox<T>& other) {
        if (other.isValid()) {
            min = Traits::minT(min, other.min);
            max = Traits::maxT(max, other.max);
        }
    }
    
    // Union with another box (same as extend)
    __host__ __device__ AABox<T> unionWith(const AABox<T>& other) const {
        AABox<T> result = *this;
        result.extend(other);
        return result;
    }
    
    // Intersection with another box
    __host__ __device__ AABox<T> intersection(const AABox<T>& other) const {
        AABox<T> result;
        result.min = Traits::maxT(min, other.min);
        result.max = Traits::minT(max, other.max);
        return result;
    }
    
    // Check if box contains a point
    __host__ __device__ bool contains(const T& point) const {
        return Traits::allGreaterEqual(point, min) && Traits::allLessEqual(point, max);
    }
    
    // Check if box intersects another box
    __host__ __device__ bool intersects(const AABox<T>& other) const {
        return Traits::allLessEqual(min, other.max) && Traits::allGreaterEqual(max, other.min);
    }
    
    // Get center of box
    __host__ __device__ T center() const {
        return Traits::scaleT(Traits::addT(min, max), 0.5f);
    }
    
    // Get size/extent of box
    __host__ __device__ T size() const {
        return Traits::subT(max, min);
    }
    
    // Get diagonal length
    __host__ __device__ float diagonal() const {
        T s = size();
        return Traits::lengthT(s);
    }
    
    // Get surface area (2D: perimeter, 3D: surface area, 4D: hypervolume boundary)
    __host__ __device__ float surfaceArea() const {
        T s = size();
        return Traits::surfaceAreaT(s);
    }
    
    // Get volume (1D: length, 2D: area, 3D: volume, 4D: hypervolume)
    __host__ __device__ float volume() const {
        T s = size();
        return Traits::volumeT(s);
    }
};

// Type aliases for common usage
using AABox1D = AABox<float>;
using AABox2D = AABox<float2>;
using AABox3D = AABox<float3>;
using AABox4D = AABox<float4>;
