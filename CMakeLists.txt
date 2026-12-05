# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(kernel_picker LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target architecture list, e.g. -DKP_CUDA_ARCH=75 or "75;86;89".
# Default is the local card: sm_75 (Turing / GTX 16xx / T4).
if(NOT DEFINED KP_CUDA_ARCH)
  set(KP_CUDA_ARCH "75" CACHE STRING "CUDA architectures to generate code for")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${KP_CUDA_ARCH}")

find_package(CUDAToolkit REQUIRED)

add_executable(kp
  src/main.cu
  src/device_props.cu
  src/bench.cu
  src/roofline.cu
  src/ops_matvec.cu
  src/ops_norm.cu
  src/ops_attn.cu
  src/ops_qkv.cu
  src/registry.cu
  src/profile.cu
  src/gguf.cu
  src/gemv.cu
  src/decode.cu
)

target_include_directories(kp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(kp PRIVATE CUDA::cudart)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

message(STATUS "kp: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
