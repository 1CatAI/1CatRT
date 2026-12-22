# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.0.1 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# SM86 is an isolated compatibility build. Keep the default Volta codegen intact.
option(ONECAT_EXPERIMENTAL_SM86 "Build the experimental SM86-only backend" OFF)
if(ONECAT_EXPERIMENTAL_SM86)
  set(ONECAT_ARCH 86-real)
  set(ONECAT_LIBRARY 1cat_sm86)
else()
  set(ONECAT_ARCH 70)
  set(ONECAT_LIBRARY 1cat_sm70)
endif()
set(CMAKE_CUDA_ARCHITECTURES "${ONECAT_ARCH}" CACHE STRING "Target CUDA architecture" FORCE)

project(onecat_sm70 VERSION 2.0.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

# L0 Runtime sources
set(ONECAT_RUNTIME_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/error.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abi_layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/device_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sm_partition.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vram_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pinned_ring.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/graph_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abort_coordinator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_trace.cpp"
)

# L1 Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cpp"
)

# L2 Capability-family AOT SM70 kernel sources
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

# Optional, offline AOT build. Only five reviewed device headers enter the
# compiler include path. The ordinary Volta and Ampere builds need none of them.
set(ONECAT_MARLIN_SOURCE "" CACHE PATH "Local SGLang checkout for SM86 FP8 Marlin")
set(marlin_src "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gemm/fp8_marlin.cu")
if(ONECAT_MARLIN_SOURCE)
  if(NOT ONECAT_EXPERIMENTAL_SM86)
    message(FATAL_ERROR "Marlin requires ONECAT_EXPERIMENTAL_SM86=ON")
  endif()
  set(ONECAT_LIBRARY 1cat_sm86_marlin)
  set(marlin_root "${ONECAT_MARLIN_SOURCE}/python/sglang/kernels/jit")
  set(marlin_inc "${CMAKE_CURRENT_BINARY_DIR}/marlin")
  function(onecat_marlin_header from to digest)
    file(SHA256 "${marlin_root}/${from}" actual)
    if(NOT actual STREQUAL digest)
      message(FATAL_ERROR "Unexpected Marlin source revision: ${from}")
    endif()
    configure_file("${marlin_root}/${from}" "${marlin_inc}/${to}" COPYONLY)
  endfunction()
  onecat_marlin_header(include/sgl_kernel/scalar_type.hpp sgl_kernel/scalar_type.hpp
    e1c15e090e603b230c14b0589455217773c4565b432549aed8126dfdffaa3e7b)
  onecat_marlin_header(csrc/gemm/marlin/marlin_template.h marlin_template.h
    b5455015463fa453d71c8466ae5ab980a7edc9887ee9b19a5cca6d07d5e22c41)
  onecat_marlin_header(csrc/gemm/marlin/marlin.cuh marlin.cuh
    bce2c9316e047749af8553b35a30a9d5decb062d174952b6d5e46f9096494419)
  onecat_marlin_header(csrc/gemm/marlin/marlin_dtypes.cuh marlin_dtypes.cuh
    fbddccaab5802b44e6167ee3747a207b88defeda2addbb04f737b85843b36185)
  onecat_marlin_header(csrc/gemm/marlin/dequant.h dequant.h
    f07f0e1284431bd630d605b438c054509573c495d66d3a2b2e017396d84887a0)
  configure_file(kernels/gemm/fp8_marlin_compat.cuh "${marlin_inc}/sgl_kernel/utils.cuh" COPYONLY)
  set_source_files_properties("${marlin_src}" PROPERTIES INCLUDE_DIRECTORIES "${marlin_inc}")
  set_source_files_properties(kernels/gemm/fp8_gemm_prefill.cu
    kernels/attention/paged_attention.cu kernels/attention/paged_attn_prefill_d256.cu
    kernels/ssm/gdn_chunk_prefill.cu
    kernels/gemm/dense_linear_unified.cu runtime/error.cpp "${marlin_src}"
    PROPERTIES COMPILE_DEFINITIONS ONECAT_SM86_MARLIN=1)
else()
  list(REMOVE_ITEM ONECAT_KERNEL_SRCS "${marlin_src}")
endif()

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_KERNEL_SRCS}
)

set_target_properties(1cat_sm70 PROPERTIES
  OUTPUT_NAME "${ONECAT_LIBRARY}"
  CUDA_ARCHITECTURES "${ONECAT_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

if(ONECAT_EXPERIMENTAL_SM86)
  target_compile_definitions(1cat_sm70 PUBLIC ONECAT_EXPERIMENTAL_SM86=1)
endif()

target_include_directories(1cat_sm70
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(1cat_sm70 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "${ONECAT_ARCH}"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm70
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

if(ONECAT_MARLIN_SOURCE)
  onecat_add_test_if_exists(test_fp8_marlin "tests/test_fp8_marlin")
  onecat_add_test_if_exists(test_sm86_prefill "tests/test_sm86_prefill")
  onecat_add_test_if_exists(test_sm86_decode "tests/test_sm86_decode")
  target_compile_definitions(1cat_sm70 INTERFACE ONECAT_SM86_MARLIN=1)
endif()
onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_launch_validation "tests/test_launch_validation")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_skinny_moe_plan "tests/test_skinny_moe_plan")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_tiered_kv "tests/test_tiered_kv")
onecat_add_test_if_exists(test_local_topk_ties "tests/test_local_topk_ties")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_dense_vision "tests/test_dense_vision")
onecat_add_test_if_exists(test_dflash2_silu_rows "tests/test_dflash2_silu_rows")
onecat_add_test_if_exists(test_dflash2_silu_variants "tests/test_dflash2_silu_variants")
onecat_add_test_if_exists(bench_dflash2_silu_mul "tests/bench_dflash2_silu_mul")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(bench_fp16_dense_tc "tests/bench_fp16_dense_tc")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_wave10_megafused "tests/test_wave10_megafused")
onecat_add_test_if_exists(test_wave10c_tp8_sharded "tests/test_wave10c_tp8_sharded")
onecat_add_test_if_exists(test_tp8_bridge8_pruned "tests/test_tp8_bridge8_pruned")
onecat_add_test_if_exists(test_comm_allgather_stress "tests/test_comm_allgather_stress")
if(TEST test_comm_allgather_stress)
  set_tests_properties(test_comm_allgather_stress PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_fp16_gemm_accuracy "tests/test_fp16_gemm_accuracy")

# Benchmark (not a CTest): local Top-K of FP16 logit rows, time per launch and exactness.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_local_topk.cu")
  add_executable(bench_local_topk tests/bench_local_topk.cu)
  target_include_directories(bench_local_topk PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_local_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_local_topk PROPERTIES
    CUDA_ARCHITECTURES "${ONECAT_ARCH}" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_local_topk PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.0.1 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.0.1 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
