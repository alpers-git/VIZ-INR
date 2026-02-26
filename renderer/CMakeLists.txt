cmake_minimum_required(VERSION 3.25)

# ---------------------------------------------------------------------------
# CUDA compiler detection -------- must happen BEFORE project() so CMake's CUDA
# language setup uses it.  On Linux the toolkit is often not on PATH; on
# Windows the installer puts nvcc on PATH automatically.
# Priority: user-supplied cache > PATH > common install locations.
# ---------------------------------------------------------------------------
# CMAKE_CUDA_ARCHITECTURES must also be set before project() or CMake may
# validate an empty cached value and abort.  Set it here; the later set()
# with FORCE keeps it correct across reconfigures.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "CMAKE_CUDA_ARCHITECTURES-NOTFOUND")
    set(CMAKE_CUDA_ARCHITECTURES "89-real" CACHE STRING "CUDA architectures to compile for" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_COMPILER OR
   CMAKE_CUDA_COMPILER STREQUAL "CMAKE_CUDA_COMPILER-NOTFOUND")
    find_program(_found_nvcc
        NAMES nvcc
        HINTS
            $ENV{CUDA_PATH}/bin          # Windows: set by CUDA installer
            /usr/local/cuda/bin          # Linux: canonical symlink
            /usr/local/cuda-13.0/bin
            /usr/local/cuda-12.6/bin
            /usr/local/cuda-12/bin
    )
    if(_found_nvcc)
        set(CMAKE_CUDA_COMPILER "${_found_nvcc}" CACHE FILEPATH "CUDA compiler" FORCE)
        # Derive toolkit root so find_package(CUDAToolkit) locates headers/libs
        get_filename_component(_cuda_bin_dir "${_found_nvcc}" DIRECTORY)
        get_filename_component(_cuda_root    "${_cuda_bin_dir}" DIRECTORY)
        set(CUDAToolkit_ROOT "${_cuda_root}" CACHE PATH "CUDA Toolkit root" FORCE)
    endif()
    unset(_found_nvcc)
    unset(_cuda_bin_dir)
    unset(_cuda_root)
endif()

project(viewer LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDAToolkit: provides CUDA::cudart (-------- cudart.lib on Windows, libcudart.so on Linux)
find_package(CUDAToolkit REQUIRED)
# OpenGL: provides OpenGL::GL (-------- opengl32.lib on Windows, libGL.so on Linux)
find_package(OpenGL REQUIRED)

#=============================================================================
# BUILD ACCELERATION SETTINGS
#=============================================================================

# 1. Target ONLY your GPU architecture (RTX 4070 = sm_89)
#    "89-real" = cubin only, no PTX forward-compatibility pass (faster compile).
#    Change this if you have a different GPU.
# Force-set so cached "89" from old builds doesn't override it
set(CMAKE_CUDA_ARCHITECTURES "89-real" CACHE STRING "CUDA architectures to compile for" FORCE)

# 2. Enable parallel CUDA compilation within each file (use all CPU threads)
#    This uses multiple threads for CUDA's internal compilation phases
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads 0")

# 3. Enable multi-processor compilation for MSVC (C++ files ONLY, not CUDA)
if(MSVC)
    # Apply /MP only to CXX compiler, not CUDA
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /MP")
    # Disable minimal rebuild (incompatible with /MP)
    string(REPLACE "/Gm" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()

# 4. Separable compilation ON - required so core/launch_params.cu and the
#    split pipeline translation units share the __constant__ LaunchParameters
#    launchParams symbol via nvlink.
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# 5. -lineinfo only for Debug / RelWithDebInfo -------- adds symbol work in every build
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR NOT CMAKE_BUILD_TYPE)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# NOTE: --generate-code arch=compute_89,code=sm_89 was removed.
#   CMAKE_CUDA_ARCHITECTURES "89-real" already emits -gencode arch=compute_89,code=sm_89.
#   Having both caused ptxas to compile every kernel twice.

# NOTE: -Xptxas -O3 was removed -------- ptxas defaults to -O3 already.

# 6. Relaxed constexpr for templates
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

# Add argparse header-only library
add_subdirectory(submodules/argparse)

#--------------------GLFW---------------------#
set(GLFW_BUILD_DOCS     OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE STRING "" FORCE)
set(GLFW_INSTALL        OFF CACHE STRING "" FORCE)
# Disable Wayland on Linux: requires xkbcommon which may not be installed.
# X11 support (also detected by GLFW) is sufficient for the viewer.
if(UNIX AND NOT APPLE)
    set(GLFW_BUILD_WAYLAND OFF CACHE STRING "" FORCE)
endif()
add_subdirectory(submodules/glfw)
set_property(TARGET glfw PROPERTY FOLDER "submodules/glfw" )
# On Linux, imgui_impl_glfw.cpp directly calls XFlush and other X11 symbols;
# libX11 must be on the link line explicitly.
if(UNIX AND NOT APPLE)
    find_package(X11 REQUIRED)
endif()
#----------------------------------------------#

#--------------------ImGui--------------------#
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/imgui")
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp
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
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
if(UNIX AND NOT APPLE)
    target_link_libraries(imgui PUBLIC X11::X11)
endif()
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
target_link_libraries(imtfn PUBLIC imgui OpenGL::GL)
target_compile_definitions(imtfn PUBLIC
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)
#----------------------------------------------#

add_executable(viewer
    glfwHandler.cpp
    transferFunction.cpp
    inr/inr.cu
    core/renderer.cpp
    core/launch_params.cu
    pipelines/wavefront/wavefront_inr_eval_tc.cu
    pipelines/wavefront/wavefront_sort_kernels.cu
    pipelines/wavefront/wavefront_kernels.cu
    pipelines/wavefront/multiwave_kernels.cu
    pipelines/standard/standard_kernels.cu
    core/render_pipeline_factory.cu
    accel/macrocell_grid.cu
    wavefront/wavefront_tracking_driver.cu
    viewer.cpp)

target_include_directories(viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)
# CUDA::cudart -------- cudart.lib on Windows, libcudart.so on Linux (cross-platform)
# OpenGL::GL  -------- opengl32.lib on Windows, libGL.so on Linux (cross-platform)
target_link_libraries(viewer PRIVATE
    CUDA::cudart
    glfw
    imgui
    imtfn
    argparse
    OpenGL::GL
)

# Spatial sort curve: OFF = Morton (Z-order), ON = Hilbert curve
option(USE_HILBERT_SORT "Use Hilbert curve instead of Morton (Z-order) for spatial sorting" OFF)
# Macrocell builder: OFF = legacy (8 corners + center), ON = half-step lattice + reduction.
option(LATTICE_REDUCTION_MC "Enable half-step lattice + reduction macrocell min/max builder" OFF)

target_compile_definitions(viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM
    -DRENDERER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    $<$<BOOL:${USE_HILBERT_SORT}>:USE_HILBERT_SORT>
    $<$<BOOL:${LATTICE_REDUCTION_MC}>:LATTICE_REDUCTION_MC>)

# Set CUDA-specific compile options for viewer
set_target_properties(viewer PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Enable OpenMP if available
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(viewer PRIVATE OpenMP::OpenMP_CXX)
endif()

#=============================================================================
# OFFLINE VIEWER -------- same sources as viewer, compiled with OFFLINE_VIEWER=1.
# Renders --num-frames frames headlessly and saves a PNG; no GLFW window or
# ImGui UI.  Build with: cmake --build . --target offline_viewer
#=============================================================================
add_executable(offline_viewer
    glfwHandler.cpp
    transferFunction.cpp
    inr/inr.cu
    core/renderer.cpp
    core/launch_params.cu
    pipelines/wavefront/wavefront_inr_eval_tc.cu
    pipelines/wavefront/wavefront_sort_kernels.cu
    pipelines/wavefront/wavefront_kernels.cu
    pipelines/wavefront/multiwave_kernels.cu
    pipelines/standard/standard_kernels.cu
    core/render_pipeline_factory.cu
    accel/macrocell_grid.cu
    wavefront/wavefront_tracking_driver.cu
    viewer.cpp)

target_include_directories(offline_viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(offline_viewer PRIVATE
    CUDA::cudart
    glfw
    imgui
    imtfn
    argparse
    OpenGL::GL
)
target_compile_definitions(offline_viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM
    -DOFFLINE_VIEWER=1
    -DRENDERER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    $<$<BOOL:${USE_HILBERT_SORT}>:USE_HILBERT_SORT>
    $<$<BOOL:${LATTICE_REDUCTION_MC}>:LATTICE_REDUCTION_MC>)
set_target_properties(offline_viewer PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
if (OpenMP_CXX_FOUND)
    target_link_libraries(offline_viewer PRIVATE OpenMP::OpenMP_CXX)
endif()

# Test executable for batching correctness and performance
# add_executable(test_batching
#     inr/inr.h
#     inr/inr.cu
#     inr/fcnn_model.cuh
#     mathHelpers.h
#     testBatching.cpp)
# target_include_directories(test_batching PRIVATE
#     ${CUDAToolkit_INCLUDE_DIRS}
# )
# target_link_libraries(test_batching PRIVATE
#     argparse
#     CUDA::cudart
# )

# set_target_properties(test_batching PROPERTIES
#     CUDA_RESOLVE_DEVICE_SYMBOLS ON
# )

# if (OpenMP_CXX_FOUND)
#     target_link_libraries(test_batching PRIVATE OpenMP::OpenMP_CXX)
# endif()
