cmake_minimum_required(VERSION 3.5)

project(viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(viewer viewer.cpp)

# Find TensorRT-RTX libraries - user must set TENSORRT_RTX_ROOT if not in standard location
set(TENSORRT_RTX_ROOT "C:/ProgramData/NVIDIA Corporation/TensorRT-RTX-1.1.1.26" CACHE PATH "TensorRT-RTX installation path")

target_include_directories(viewer PRIVATE ${TENSORRT_RTX_ROOT}/include)
target_link_libraries(viewer PRIVATE 
    ${TENSORRT_RTX_ROOT}/lib/tensorrt_rtx_1_1.lib
    ${TENSORRT_RTX_ROOT}/lib/tensorrt_onnxparser_rtx_1_1.lib
)

# Place runtime binary inside the build directory's bin folder
foreach(OUTPUTCONFIG IN LISTS CMAKE_CONFIGURATION_TYPES)
  string(TOUPPER "${OUTPUTCONFIG}" OUTPUTCONFIG)
  set_target_properties(viewer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG} "${CMAKE_BINARY_DIR}/bin/${OUTPUTCONFIG}"
    OUTPUT_NAME viewer
  )
endforeach()

# Install rule (optional)
install(TARGETS viewer RUNTIME DESTINATION bin)
