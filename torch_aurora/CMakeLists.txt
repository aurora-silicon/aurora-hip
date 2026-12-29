cmake_minimum_required(VERSION 3.20)
project(torch_aurora LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(Torch REQUIRED)
find_package(AuroraHIP CONFIG REQUIRED PATHS "${AURORA_HIP_PREFIX}" NO_DEFAULT_PATH)
find_program(HIPCC hipcc REQUIRED PATHS "${AURORA_HIP_PREFIX}/bin" NO_DEFAULT_PATH)
# hipcc needs the system Python's clang bindings, independent of the torch venv.
add_custom_command(OUTPUT aten_kernels.o
  COMMAND ${CMAKE_COMMAND} -E env "PATH=/usr/bin:$ENV{PATH}" "${HIPCC}"
          --clang-spv -O2 -fPIC -c "${CMAKE_CURRENT_SOURCE_DIR}/csrc/aten_kernels.cu"
          -o aten_kernels.o
  DEPENDS csrc/aten_kernels.cu "${HIPCC}" VERBATIM)
Python3_add_library(_C MODULE csrc/device.cpp csrc/allocator.cpp csrc/ops.cpp
                   ${CMAKE_CURRENT_BINARY_DIR}/aten_kernels.o)
target_compile_features(_C PRIVATE cxx_std_20)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} AuroraHIP::runtime AuroraHIP::blas)
set_target_properties(_C PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/torch_aurora")
configure_file(torch_aurora/__init__.py torch_aurora/__init__.py COPYONLY)

# Enable fused training kernels and FlashAttention-2 Fwd+Bwd by default when
# present in the installed AuroraHIP SDK.
option(AURORA_HAS_TRAIN_LIB "Use the SDK's fused training kernels (libaurora_train)" ON)
option(AURORA_HAS_FLASH_ATTN "Use the SDK's training FlashAttention-2 Fwd+Bwd" ON)
if(AURORA_HAS_TRAIN_LIB)
  if(TARGET AuroraHIP::train)
    target_link_libraries(_C PRIVATE AuroraHIP::train)
  else()
    find_library(TRAIN_LIB aurora_train REQUIRED PATHS "${AURORA_HIP_PREFIX}/lib" NO_DEFAULT_PATH)
    target_link_libraries(_C PRIVATE "${TRAIN_LIB}")
  endif()
  target_compile_definitions(_C PRIVATE AURORA_HAS_TRAIN_LIB)
endif()
if(AURORA_HAS_FLASH_ATTN)
  target_link_libraries(_C PRIVATE AuroraHIP::miopen)
  target_compile_definitions(_C PRIVATE AURORA_HAS_FLASH_ATTN)
endif()
