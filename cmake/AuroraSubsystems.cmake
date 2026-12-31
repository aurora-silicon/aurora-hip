# SPDX-License-Identifier: MIT
# Modular Aurora HIP subsystems: ANE acceleration (aurora_ane), quantized NAX
# & sorted MoE GEMMs (aurora_quant), and Gated DeltaNet + LoRA side-branch
# primitives (aurora_gdn).

set(AURORA_HIP_ENABLE_ANE "AUTO" CACHE STRING
    "Enable liblily_ane H16/H17 HWX compiler & ABI v3 runtime in aurora_ane (AUTO, ON, OFF)")
set_property(CACHE AURORA_HIP_ENABLE_ANE PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${AURORA_HIP_ENABLE_ANE}" _aurora_ane_mode)
if(NOT _aurora_ane_mode MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR
    "AURORA_HIP_ENABLE_ANE must be AUTO, ON, or OFF (got '${AURORA_HIP_ENABLE_ANE}')")
endif()

set(AURORA_HIP_BUNDLE_LILY_ANE "AUTO" CACHE STRING
    "Bundle liblily_ane into CMAKE_INSTALL_PREFIX/lib (AUTO, ON, OFF)")
set_property(CACHE AURORA_HIP_BUNDLE_LILY_ANE PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${AURORA_HIP_BUNDLE_LILY_ANE}" _aurora_bundle_lily_mode)
if(NOT _aurora_bundle_lily_mode MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR
    "AURORA_HIP_BUNDLE_LILY_ANE must be AUTO, ON, or OFF (got '${AURORA_HIP_BUNDLE_LILY_ANE}')")
endif()

set(AURORA_HIP_LILY_ANE_PREFIX "" CACHE PATH
    "Prefix containing lily_ane.h and liblily_ane.{so,a}")
set(AURORA_HIP_LILY_ANE_INCLUDE_DIR "" CACHE PATH
    "Explicit directory containing lily_ane.h")
set(AURORA_HIP_LILY_ANE_LIB "" CACHE FILEPATH
    "Explicit path to liblily_ane.so or liblily_ane.a")

set(AURORA_FOUND_LILY_ANE OFF)
set(_aurora_lily_ane_inc "${AURORA_HIP_LILY_ANE_INCLUDE_DIR}")
set(_aurora_lily_ane_lib "${AURORA_HIP_LILY_ANE_LIB}")
if(NOT _aurora_ane_mode STREQUAL "OFF")
  set(_lily_ane_inc_hints)
  set(_lily_ane_lib_hints)

  foreach(_prefix IN ITEMS "${AURORA_HIP_LILY_ANE_PREFIX}" "$ENV{AURORA_HIP_LILY_ANE_PREFIX}")
    if(_prefix)
      list(APPEND _lily_ane_inc_hints
        "${_prefix}/include"
        "${_prefix}/crates/lily-ane-ffi/include")
      list(APPEND _lily_ane_lib_hints
        "${_prefix}/lib"
        "${_prefix}/target/release")
    endif()
  endforeach()

  list(APPEND _lily_ane_inc_hints
    "${PROJECT_SOURCE_DIR}/../aurora-lily/crates/lily-ane-ffi/include"
    "${PROJECT_SOURCE_DIR}/../aurora-lily/lily-ane-ffi/crates/lily-ane-ffi/include")
  list(APPEND _lily_ane_lib_hints
    "${PROJECT_SOURCE_DIR}/../aurora-lily/target/release"
    "${PROJECT_SOURCE_DIR}/../aurora-lily/lily-ane-ffi/target/release")

  if(NOT _aurora_lily_ane_inc)
    unset(_found_lily_ane_inc CACHE)
    find_path(_found_lily_ane_inc lily_ane.h
      HINTS ${_lily_ane_inc_hints})
    if(_found_lily_ane_inc)
      set(_aurora_lily_ane_inc "${_found_lily_ane_inc}")
    endif()
    unset(_found_lily_ane_inc CACHE)
  endif()

  if(NOT _aurora_lily_ane_lib)
    unset(_found_lily_ane_lib CACHE)
    find_library(_found_lily_ane_lib NAMES lily_ane liblily_ane
      HINTS ${_lily_ane_lib_hints})
    if(_found_lily_ane_lib)
      set(_aurora_lily_ane_lib "${_found_lily_ane_lib}")
    endif()
    unset(_found_lily_ane_lib CACHE)
  endif()

  if(_aurora_lily_ane_inc AND _aurora_lily_ane_lib
     AND EXISTS "${_aurora_lily_ane_inc}/lily_ane.h"
     AND EXISTS "${_aurora_lily_ane_lib}")
    set(AURORA_FOUND_LILY_ANE ON)
    message(STATUS "aurora_ane: found liblily_ane at ${_aurora_lily_ane_lib} "
                   "(headers: ${_aurora_lily_ane_inc})")
  elseif(_aurora_ane_mode STREQUAL "ON")
    message(FATAL_ERROR
      "AURORA_HIP_ENABLE_ANE=ON but liblily_ane was not found. "
      "Set -DAURORA_HIP_LILY_ANE_PREFIX=<prefix> or explicit "
      "-DAURORA_HIP_LILY_ANE_INCLUDE_DIR / -DAURORA_HIP_LILY_ANE_LIB, "
      "or use AURORA_HIP_ENABLE_ANE=AUTO.")
  else()
    message(STATUS "aurora_ane: liblily_ane not found; building without "
                   "AURORA_HAS_LILY_ANE (Vulkan interop shaders & calibration enabled)")
  endif()
endif()

# -------------------------------------------------------------------------
# aurora_ane: ANE runtime, HWX backend, calibration, and interop shaders
# -------------------------------------------------------------------------
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/ane_shaders.hpp"
  COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/tools/ane_shaders.py"
          "${GLSLC}" "${CMAKE_CURRENT_BINARY_DIR}/generated/ane_shaders.hpp"
  DEPENDS tools/ane_shaders.py VERBATIM)
add_library(aurora_ane
  src/ane/calibration.cpp
  src/ane/interop_kernels.cpp
  src/ane/backend_lily.cpp
  src/ane/weights.cpp
  src/ane/runtime_program.cpp
  src/ane/split_dispatch.cpp
  src/ane/engine.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/generated/ane_shaders.hpp")
target_include_directories(aurora_ane PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(aurora_ane PUBLIC aurora_hipblas aurora_hip)
target_compile_options(aurora_ane PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
if(AURORA_FOUND_LILY_ANE)
  get_filename_component(_lily_ane_filename "${_aurora_lily_ane_lib}" NAME)
  if(_aurora_bundle_lily_mode STREQUAL "ON")
    set(_bundle_lily_ane ON)
  elseif(_aurora_bundle_lily_mode STREQUAL "OFF")
    set(_bundle_lily_ane OFF)
  elseif(_aurora_lily_ane_lib MATCHES "^/(usr/)?lib(64)?/")
    set(_bundle_lily_ane OFF)
  else()
    set(_bundle_lily_ane ON)
  endif()
  target_compile_definitions(aurora_ane PRIVATE AURORA_HAS_LILY_ANE=1)
  target_include_directories(aurora_ane PRIVATE "${_aurora_lily_ane_inc}")
  if(_bundle_lily_ane)
    target_link_libraries(aurora_ane PRIVATE
      $<BUILD_INTERFACE:${_aurora_lily_ane_lib}>
      $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/lib/${_lily_ane_filename}>)
    if(_aurora_lily_ane_lib MATCHES "\\.a$")
      install(FILES "${_aurora_lily_ane_lib}" DESTINATION lib)
    elseif(_aurora_lily_ane_lib MATCHES "\\.so")
      install(PROGRAMS "${_aurora_lily_ane_lib}" DESTINATION lib)
    endif()
  else()
    target_link_libraries(aurora_ane PRIVATE
      $<BUILD_INTERFACE:${_aurora_lily_ane_lib}>
      $<INSTALL_INTERFACE:${_aurora_lily_ane_lib}>)
  endif()
  if(_aurora_lily_ane_lib MATCHES "\\.a$")
    target_link_libraries(aurora_ane PRIVATE dl pthread m)
  endif()
  message(STATUS "aurora_ane: bundle liblily_ane = ${_bundle_lily_ane}")
endif()
set_target_properties(aurora_ane PROPERTIES INSTALL_RPATH "$ORIGIN" EXPORT_NAME ane)

# -------------------------------------------------------------------------
# aurora_quant: affine Q4/Q8, NVFP4/WHT, INT8-activation CoopMat & sorted MoE
# -------------------------------------------------------------------------
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/quant_nax_shaders.hpp"
  COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/tools/quant_nax_shaders.py"
          "${GLSLC}" "${CMAKE_CURRENT_BINARY_DIR}/generated/quant_nax_shaders.hpp"
  DEPENDS tools/quant_nax_shaders.py VERBATIM)
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/nvfp4_shaders.hpp"
  COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/tools/nvfp4_shaders.py"
          "${GLSLC}" "${CMAKE_CURRENT_BINARY_DIR}/generated/nvfp4_shaders.hpp"
  DEPENDS tools/nvfp4_shaders.py VERBATIM)
add_library(aurora_quant
  src/quant_nax.cpp
  src/nvfp4.cpp
  src/moe_sorted.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/generated/quant_nax_shaders.hpp"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/nvfp4_shaders.hpp")
target_include_directories(aurora_quant PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(aurora_quant PUBLIC aurora_hipblas aurora_hip)
target_compile_options(aurora_quant PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
set_target_properties(aurora_quant PROPERTIES INSTALL_RPATH "$ORIGIN" EXPORT_NAME quant)

# -------------------------------------------------------------------------
# aurora_gdn: Gated DeltaNet, INT8 state codec & fused LoRA side-branch
# -------------------------------------------------------------------------
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/gdn_shaders.hpp"
  COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/tools/gdn_shaders.py"
          "${GLSLC}" "${CMAKE_CURRENT_BINARY_DIR}/generated/gdn_shaders.hpp"
  DEPENDS tools/gdn_shaders.py VERBATIM)
add_library(aurora_gdn
  src/gdn.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/generated/gdn_shaders.hpp")
target_include_directories(aurora_gdn PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(aurora_gdn PUBLIC aurora_hip)
target_compile_options(aurora_gdn PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
set_target_properties(aurora_gdn PROPERTIES INSTALL_RPATH "$ORIGIN" EXPORT_NAME gdn)

set(AURORA_SUBSYSTEM_TARGETS aurora_ane aurora_quant aurora_gdn)

# -------------------------------------------------------------------------
# CTest executables
# -------------------------------------------------------------------------
if(BUILD_TESTING)
  add_executable(test_interop tests/interop.cpp)
  target_link_libraries(test_interop PRIVATE aurora_hip)
  add_test(NAME interop COMMAND test_interop)
  set_tests_properties(interop PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_ane tests/ane.cpp)
  target_link_libraries(test_ane PRIVATE aurora_ane aurora_hipblas aurora_hip)
  if(AURORA_FOUND_LILY_ANE)
    target_compile_definitions(test_ane PRIVATE AURORA_HAS_LILY_ANE=1)
    target_include_directories(test_ane PRIVATE "${_aurora_lily_ane_inc}")
    target_link_libraries(test_ane PRIVATE "${_aurora_lily_ane_lib}")
    if(_aurora_lily_ane_lib MATCHES "\\.a$")
      target_link_libraries(test_ane PRIVATE dl pthread m)
    endif()
  endif()
  add_test(NAME ane COMMAND test_ane)
  set_tests_properties(ane PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_quant_nax tests/quant_nax.cpp)
  target_link_libraries(test_quant_nax PRIVATE aurora_quant aurora_miopen aurora_hipblas aurora_hip)
  add_test(NAME quant_nax COMMAND test_quant_nax)
  set_tests_properties(quant_nax PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_nvfp4 tests/nvfp4.cpp)
  target_link_libraries(test_nvfp4 PRIVATE aurora_quant aurora_hip)
  add_test(NAME nvfp4 COMMAND test_nvfp4)
  set_tests_properties(nvfp4 PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_gdn tests/gdn.cpp)
  target_link_libraries(test_gdn PRIVATE aurora_gdn aurora_hip)
  add_test(NAME gdn COMMAND test_gdn)
  set_tests_properties(gdn PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_dispatch_barriers tests/dispatch_barriers.cpp)
  target_link_libraries(test_dispatch_barriers PRIVATE aurora_hip Vulkan::Vulkan)
  add_test(NAME dispatch_barriers COMMAND test_dispatch_barriers)
  set_tests_properties(dispatch_barriers PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Optional benchmark harness (excluded from default build and CTest).
add_executable(bench_ane_kernels EXCLUDE_FROM_ALL tests/bench_ane_kernels.cpp)
target_link_libraries(bench_ane_kernels PRIVATE
  aurora_ane aurora_quant aurora_hipblas aurora_hip)
target_compile_options(bench_ane_kernels PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
if(AURORA_FOUND_LILY_ANE)
  target_compile_definitions(bench_ane_kernels PRIVATE AURORA_HAS_LILY_ANE=1)
endif()
