cmake_minimum_required(VERSION 3.24)
project(thdc_native LANGUAGES CXX CUDA)

add_library(thdc_native SHARED thdc_engine.cu)
target_compile_features(thdc_native PRIVATE cxx_std_17)
target_compile_definitions(thdc_native PRIVATE THDC_BUILD)
target_include_directories(thdc_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(thdc_native PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED YES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  # Pascal (GTX 10xx) .. Hopper, plus PTX for future GPUs.
  CUDA_ARCHITECTURES "61;70;75;80;86;89;90;90-virtual"
  CUDA_SEPARABLE_COMPILATION OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
