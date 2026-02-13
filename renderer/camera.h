#pragma once

#include <vector_types.h>
#include <vector_functions.h>
#include <cmath>    // fabsf, sinf, cosf, sqrtf, atan2f, acosf, fminf, fmaxf
#include <iostream>
#include <iomanip>

#if !defined(__CUDACC__) && !defined(__host__)
    #define __host__
#endif

#if !defined(__CUDACC__) && !defined(__device__)
    #define __device__
#endif

class Camera {
public:
    // Constructor
    __host__ Camera(float3 position = {0.0f, 0.0f, 5.0f},
                    float3 gaze = {0.0f, 0.0f, 0.0f},
                    float3 up = {0.0f, 1.0f, 0.0f},
                    float fov_degrees = 60.0f)
        : position(position), 
          gaze(gaze), 
          up(up),
          fov(fov_degrees),
          orbitMode(false),
          orbitRadius(0.0f),
          orbitTheta(0.0f),
          orbitPhi(0.0f) {
        updateOrbitParameters();
        updateBasis();
    }

    // Get camera basis vectors
    __host__ __device__ float3 getPosition() const { return position; }
    __host__ __device__ float3 getGaze() const { return gaze; }
    __host__ __device__ float3 getUp() const { return up; }
    __host__ __device__ float3 getForward() const { return forward; }
    __host__ __device__ float3 getRight() const { return right; }
    __host__ __device__ float getFov() const { return fov; }
    
    __host__ void setFov(float fov_degrees) { fov = fov_degrees; }
    
    // Print camera parameters in command-line argument format
    __host__ void printCameraArgs() const {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Camera parameters: -c "
                  << position.x << " " << position.y << " " << position.z << " "
                  << gaze.x << " " << gaze.y << " " << gaze.z << " "
                  << up.x << " " << up.y << " " << up.z << " "
                  << fov << std::endl;
    }
    
    // Get eye vector (from gaze to position)
    __host__ __device__ float3 getEyeVector() const {
        return make_float3(position.x - gaze.x, 
                          position.y - gaze.y, 
                          position.z - gaze.z);
    }
    
    // Orbit mode control
    __host__ void setOrbitMode(bool enabled) { 
        orbitMode = enabled;
        if (enabled) {
            updateOrbitParameters();
        }
    }
    __host__ bool isOrbitMode() const { return orbitMode; }
    
    // Direct camera control (for gaze mode)
    __host__ void setPosition(float3 pos) {
        position = pos;
        if (orbitMode) {
            updateOrbitParameters();
        }
        updateBasis();
    }
    
    __host__ void setGaze(float3 g) {
        gaze = g;
        if (orbitMode) {
            updateOrbitParameters();
        }
        updateBasis();
    }
    
    __host__ void setUp(float3 u) {
        up = normalize(u);
        updateBasis();
    }
    
    // Toggle up vector along a specific axis
    __host__ void toggleUpAxis(char axis) {
        float3 currentUp = getUp();
        float3 targetAxis;
        
        // Determine the target axis direction
        switch(axis) {
            case 'x': case 'X':
                targetAxis = make_float3(1.0f, 0.0f, 0.0f);
                break;
            case 'y': case 'Y':
                targetAxis = make_float3(0.0f, 1.0f, 0.0f);
                break;
            case 'z': case 'Z':
                targetAxis = make_float3(0.0f, 0.0f, 1.0f);
                break;
            default:
                return;
        }
        
        // Check if current up is already along this axis (positive or negative)
        float dotProduct = dot(currentUp, targetAxis);
        
        if (dotProduct > 0.9f) {
            // Currently positive, flip to negative
            setUp(make_float3(-targetAxis.x, -targetAxis.y, -targetAxis.z));
        } else if (dotProduct < -0.9f) {
            // Currently negative, flip to positive
            setUp(targetAxis);
        } else {
            // Not aligned with this axis, set to positive
            setUp(targetAxis);
        }
    }
    
    // Orbit camera controls - trackball style (rotate around screen-relative axes)
    __host__ void orbitRotate(float deltaScreen_X, float deltaScreen_Y) {
        if (!orbitMode) return;
        
        // Get eye vector (from gaze to camera)
        float3 eyeVec = getEyeVector();
        float radius = length(eyeVec);
        
        if (radius < 1e-6f) return;
        
        // Get current basis vectors (right and up in screen space)
        // These must be captured BEFORE any rotation
        float3 screenRight = right;
        float3 screenUp = up;
        
        // Create rotation axes - use the camera's current up vector
        // Horizontal drag (deltaScreen_X) rotates around the camera's UP vector
        float3 axisY = screenUp;
        
        // Vertical drag (deltaScreen_Y) rotates around the RIGHT axis (screen space)
        float3 axisX = screenRight;
        
        // Apply both rotations to the initial eye vector
        float3 rotatedEye = eyeVec;
        
        // Rotate around camera up axis for horizontal movement
        if (fabsf(deltaScreen_X) > 1e-6f) {
            rotatedEye = rotateAroundAxis(rotatedEye, axisY, deltaScreen_X);
        }
        
        // Rotate around screen-right axis for vertical movement
        if (fabsf(deltaScreen_Y) > 1e-6f) {
            rotatedEye = rotateAroundAxis(rotatedEye, axisX, deltaScreen_Y);
        }
        
        // Update position based on the final rotated eye vector
        position.x = gaze.x + rotatedEye.x;
        position.y = gaze.y + rotatedEye.y;
        position.z = gaze.z + rotatedEye.z;
        
        updateBasis();
    }
    
    __host__ void orbitZoom(float deltaRadius) {
        if (!orbitMode) return;
        
        // Get current eye vector and its length
        float3 eyeVec = getEyeVector();
        float currentRadius = length(eyeVec);
        
        if (currentRadius < 1e-6f) return;
        
        // Calculate new radius
        float newRadius = fmaxf(0.1f, currentRadius + deltaRadius);
        
        // Scale the eye vector to new radius while preserving direction
        float scale = newRadius / currentRadius;
        float3 newEyeVec = make_float3(
            eyeVec.x * scale,
            eyeVec.y * scale,
            eyeVec.z * scale
        );
        
        // Update position while keeping gaze fixed
        position.x = gaze.x + newEyeVec.x;
        position.y = gaze.y + newEyeVec.y;
        position.z = gaze.z + newEyeVec.z;
        
        updateBasis();
    }
    
    __host__ void orbitPan(float deltaX, float deltaY) {
        if (!orbitMode) return;
        
        // Pan the gaze point using camera's right and up vectors
        float3 panOffset = make_float3(
            right.x * deltaX + up.x * deltaY,
            right.y * deltaX + up.y * deltaY,
            right.z * deltaX + up.z * deltaY
        );
        
        gaze.x += panOffset.x;
        gaze.y += panOffset.y;
        gaze.z += panOffset.z;
        
        position.x += panOffset.x;
        position.y += panOffset.y;
        position.z += panOffset.z;
        
        updateBasis();
    }
    
    // Unified pan method (works in both orbit and gaze modes)
    __host__ void pan(float deltaX, float deltaY) {
        if (orbitMode) {
            orbitPan(deltaX, deltaY);
        } else {
            // In gaze mode, pan both position and gaze point
            float3 panOffset = make_float3(
                right.x * deltaX + up.x * deltaY,
                right.y * deltaX + up.y * deltaY,
                right.z * deltaX + up.z * deltaY
            );
            
            position.x += panOffset.x;
            position.y += panOffset.y;
            position.z += panOffset.z;
            
            gaze.x += panOffset.x;
            gaze.y += panOffset.y;
            gaze.z += panOffset.z;
            
            updateBasis();
        }
    }
    
    // Unified zoom method (works in both orbit and gaze modes)
    __host__ void zoom(float deltaDistance) {
        if (orbitMode) {
            orbitZoom(deltaDistance);
        } else {
            // In gaze mode, move camera along forward direction
            position.x += forward.x * deltaDistance;
            position.y += forward.y * deltaDistance;
            position.z += forward.z * deltaDistance;
            
            updateBasis();
        }
    }
    
    // Gaze mode camera controls
    __host__ void translate(float3 delta) {
        position.x += delta.x;
        position.y += delta.y;
        position.z += delta.z;
        
        gaze.x += delta.x;
        gaze.y += delta.y;
        gaze.z += delta.z;
        
        if (orbitMode) {
            updateOrbitParameters();
        }
        updateBasis();
    }
    
    __host__ void rotate(float yaw, float pitch) {
        if (orbitMode) return; // Use orbitRotate in orbit mode
        
        // Get direction vector
        float3 dir = getEyeVector();
        float radius = length(dir);
        
        // Convert to spherical coordinates
        float theta = atan2f(dir.x, dir.z);
        float phi = acosf(dir.y / radius);
        
        // Apply rotation
        theta += yaw;
        phi += pitch;
        
        // Clamp phi
        const float epsilon = 0.01f;
        phi = fmaxf(epsilon, fminf(3.14159f - epsilon, phi));
        
        // Convert back to Cartesian
        float sinPhi = sinf(phi);
        position.x = gaze.x + radius * sinPhi * sinf(theta);
        position.y = gaze.y + radius * cosf(phi);
        position.z = gaze.z + radius * sinPhi * cosf(theta);
        
        updateBasis();
    }

    // Get orbit parameters (useful for UI/debugging)
    __host__ float getOrbitRadius() const { 
        return length(getEyeVector());
    }
    __host__ float getOrbitTheta() const { return orbitTheta; }
    __host__ float getOrbitPhi() const { return orbitPhi; }

private:
    // Core camera state (always maintained)
    float3 position;  // Camera position in world space
    float3 gaze;      // Point the camera is looking at
    float3 up;        // Up vector
    float fov;        // Field of view in degrees
    
    // Derived basis vectors
    float3 forward;   // Normalized direction from position to gaze
    float3 right;     // Right vector
    
    // Orbit mode state
    bool orbitMode;
    float orbitRadius;  // Distance from gaze point (cached)
    float orbitTheta;   // Azimuthal angle (cached)
    float orbitPhi;     // Polar angle (cached)
    
    // Helper functions
    __host__ __device__ float3 normalize(float3 v) const {
        float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
        if (len < 1e-6f) return make_float3(0.0f, 0.0f, 1.0f);
        return make_float3(v.x / len, v.y / len, v.z / len);
    }
    
    __host__ __device__ float length(float3 v) const {
        return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    }
    
    __host__ __device__ float dot(float3 a, float3 b) const {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    
    __host__ __device__ float3 cross(float3 a, float3 b) const {
        return make_float3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        );
    }
    
    // Rodrigues' rotation formula: rotate vector v around axis by angle theta
    __host__ __device__ float3 rotateAroundAxis(float3 v, float3 axis, float angle) const {
        axis = normalize(axis);
        float cosAngle = cosf(angle);
        float sinAngle = sinf(angle);
        
        // v_rot = v * cos(θ) + (k × v) * sin(θ) + k * (k · v) * (1 - cos(θ))
        float3 crossProd = cross(axis, v);
        float dotProd = dot(axis, v);
        
        float3 result = make_float3(
            v.x * cosAngle + crossProd.x * sinAngle + axis.x * dotProd * (1.0f - cosAngle),
            v.y * cosAngle + crossProd.y * sinAngle + axis.y * dotProd * (1.0f - cosAngle),
            v.z * cosAngle + crossProd.z * sinAngle + axis.z * dotProd * (1.0f - cosAngle)
        );
        
        return result;
    }
    
    __host__ void updateBasis() {
        // Calculate forward vector (from position to gaze)
        forward = normalize(make_float3(
            gaze.x - position.x,
            gaze.y - position.y,
            gaze.z - position.z
        ));
        
        // Use the camera's current up vector as reference (not world up)
        float3 referenceUp = up;
        
        // Check if forward is nearly parallel to the reference up (gimbal lock case)
        float upDot = fabsf(dot(forward, referenceUp));
        if (upDot > 0.99f) {
            // Use an alternative reference that's perpendicular to forward
            // Try world Z first, then world X if that's also parallel
            referenceUp = make_float3(0.0f, 0.0f, 1.0f);
            if (fabsf(dot(forward, referenceUp)) > 0.99f) {
                referenceUp = make_float3(1.0f, 0.0f, 0.0f);
            }
        }
        
        // Calculate right vector using reference up
        right = normalize(cross(forward, referenceUp));
        
        // Recalculate up to ensure orthogonality (this maintains the general direction of the original up)
        up = normalize(cross(right, forward));
    }
    
    __host__ void updateOrbitParameters() {
        // Calculate orbit parameters from current position and gaze
        float3 eyeVec = getEyeVector();
        orbitRadius = length(eyeVec);
        
        if (orbitRadius > 1e-6f) {
            orbitTheta = atan2f(eyeVec.x, eyeVec.z);
            orbitPhi = acosf(fmaxf(-1.0f, fminf(1.0f, eyeVec.y / orbitRadius)));
        } else {
            orbitTheta = 0.0f;
            orbitPhi = 1.5708f; // 90 degrees
            orbitRadius = 0.1f;
        }
    }
    
    __host__ void updatePositionFromOrbit() {
        // Calculate position from spherical coordinates
        float sinPhi = sinf(orbitPhi);
        position.x = gaze.x + orbitRadius * sinPhi * sinf(orbitTheta);
        position.y = gaze.y + orbitRadius * cosf(orbitPhi);
        position.z = gaze.z + orbitRadius * sinPhi * cosf(orbitTheta);
    }
};
