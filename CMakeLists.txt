cmake_minimum_required(VERSION 3.22)
project(qwen_cuda_runtime LANGUAGES CXX CUDA)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${TORCH_PREFIX}")
# Torch's CMake package reads this environment variable before target properties.
set(ENV{TORCH_CUDA_ARCH_LIST} "8.6")
find_package(Torch REQUIRED)

add_library(_C SHARED
  csrc/registration.cpp
  csrc/rms_norm.cu
  csrc/activation.cu
  csrc/weight_only.cu
  csrc/rope_cache.cu
  csrc/paged_attention.cu
)
target_compile_features(_C PRIVATE cxx_std_17)
target_link_libraries(_C PRIVATE "${TORCH_LIBRARIES}" Python::Python)
target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-lineinfo;-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK>
)
set_target_properties(_C PROPERTIES
  CUDA_ARCHITECTURES 86
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/qwen_cuda_runtime"
)
