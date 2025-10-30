cmake_minimum_required(VERSION 3.25)

project(viewer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA configuration
set(CUDA_TOOLKIT_ROOT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6" CACHE PATH "CUDA installation path")

# Set CUDA architecture for your specific GPU (compile for only ONE to speed up builds)
# Adjust based on your GPU: 75 (RTX 20-series), 86 (RTX 30-series), 89 (RTX 40-series)
set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA architecture to compile for")

# Enable separable compilation for faster incremental builds
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Add argparse header-only library
add_subdirectory(submodules/argparse)

#--------------------GLFW---------------------#
set(GLFW_BUILD_DOCS OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE STRING "" FORCE)
set(GLFW_INSTALL        OFF CACHE STRING "" FORCE)
add_subdirectory(submodules/glfw)
set_property(TARGET glfw PROPERTY FOLDER "submodules/glfw" )
#----------------------------------------------#

#--------------------ImGui--------------------#
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/imgui")
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_demo.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC 
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)
target_link_libraries(imgui PUBLIC glfw)
#----------------------------------------------#

#--------------------ImTFN--------------------#
set(IMTFN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/ImTFN")
add_library(imtfn STATIC
    ${IMTFN_DIR}/transfer_function_widget.cpp
    ${IMTFN_DIR}/gl_core_4_5.c
)
target_include_directories(imtfn PUBLIC 
    ${IMTFN_DIR}
)
target_link_libraries(imtfn PUBLIC imgui opengl32)
target_compile_definitions(imtfn PUBLIC
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)
#----------------------------------------------#

add_executable(viewer
    camera.h
    glfwHandler.cpp
    gpuVariable.h
    launchParameters.h
    inr.h
    inr.cpp
    inr.cu
    mathHelpers.h
    transferFunction.h
    transferFunction.cpp
    renderer.h
    renderer.cpp
    renderer.cu
    viewer.cpp
    ../macrocell.cu)

target_include_directories(viewer PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/include
)
target_link_libraries(viewer PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64/cudart.lib
    glfw
    imgui
    imtfn
    argparse
    opengl32
)

target_compile_definitions(viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)

# CUDA-specific compilation options for faster builds
set_target_properties(viewer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Reduce CUDA compilation time
target_compile_options(viewer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math          # Enable fast math for performance
        --expt-relaxed-constexpr # Faster constexpr compilation
    >
)
