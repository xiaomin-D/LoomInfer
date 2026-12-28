cmake_minimum_required(VERSION 3.24)
project(loom VERSION 0.1.0 LANGUAGES C CXX)

if(WIN32)
  message(FATAL_ERROR "Native Windows is unsupported; use Linux/WSL2 or macOS.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Place all shared libraries in build root so Rust FFI & CTests resolve RPATH cleanly
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

option(LOOM_ENABLE_CUDA "Build CUDA SM120 ops via kernels" ON)
option(LOOM_BUILD_TESTS "Build C++20 / CUDA unit tests (off by default so production builds omit test hooks)" OFF)
set(LOOM_KERNEL_DIR "" CACHE PATH "Path to kernels source directory (optional if LoomKernel is installed)")

# Enable CUDA at top-level scope when available (needed both by kernels and CUDA unit tests)
set(LOOM_CUDA_ENABLED FALSE)
if(LOOM_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "120a" CACHE STRING "CUDA architectures" FORCE)
    endif()
    enable_language(CUDA)
    set(LOOM_CUDA_ENABLED TRUE)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()

# ==============================================================================
# Resolve kernels (preinstalled LoomKernel package OR in-repo ./kernels)
# ==============================================================================
set(LOOM_USING_PREBUILT_KERNELS FALSE)
set(LOOM_EXTERNAL_KERNEL_LIB_DIR "")
if(NOT LOOM_KERNEL_DIR)
  find_package(LoomKernel CONFIG QUIET)
endif()

if(TARGET LoomKernel::device_ops AND TARGET LoomKernel::cpu_ops)
  set(LOOM_USING_PREBUILT_KERNELS TRUE)
  if(NOT LOOM_ENABLE_CUDA)
    set(LOOM_CUDA_ENABLED FALSE)
  endif()
  if(DEFINED LOOM_KERNEL_LIB_DIR AND EXISTS "${LOOM_KERNEL_LIB_DIR}")
    set(LOOM_EXTERNAL_KERNEL_LIB_DIR "${LOOM_KERNEL_LIB_DIR}")
  else()
    get_target_property(_lk_dev_loc LoomKernel::device_ops IMPORTED_LOCATION_RELEASE)
    if(NOT _lk_dev_loc)
      get_target_property(_lk_dev_loc LoomKernel::device_ops IMPORTED_LOCATION)
    endif()
    if(NOT _lk_dev_loc)
      get_target_property(_lk_dev_loc LoomKernel::device_ops IMPORTED_LOCATION_NOCONFIG)
    endif()
    if(NOT _lk_dev_loc)
      get_target_property(_lk_configs LoomKernel::device_ops IMPORTED_CONFIGURATIONS)
      foreach(_lk_cfg ${_lk_configs})
        get_target_property(_lk_dev_loc LoomKernel::device_ops "IMPORTED_LOCATION_${_lk_cfg}")
        if(_lk_dev_loc)
          break()
        endif()
      endforeach()
    endif()
    if(_lk_dev_loc)
      get_filename_component(LOOM_EXTERNAL_KERNEL_LIB_DIR "${_lk_dev_loc}" DIRECTORY)
    endif()
  endif()
  message(STATUS "[Loom] Using prebuilt/installed LoomKernel package (0 kernel recompile; CUDA=${LOOM_CUDA_ENABLED}, Metal=${LOOM_METAL_ENABLED}, libdir=${LOOM_EXTERNAL_KERNEL_LIB_DIR})")
else()
  if(NOT LOOM_KERNEL_DIR)
    foreach(_cand
        "$ENV{LOOM_KERNEL_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        "${CMAKE_CURRENT_SOURCE_DIR}/../kernels")
      if(_cand AND EXISTS "${_cand}/CMakeLists.txt")
        set(LOOM_KERNEL_DIR "${_cand}" CACHE PATH "Path to kernels source directory" FORCE)
        break()
      endif()
    endforeach()
  endif()
  if(NOT LOOM_KERNEL_DIR OR NOT EXISTS "${LOOM_KERNEL_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "[Loom] Could not locate kernels/CMakeLists.txt")
  endif()
  message(STATUS "[Loom] Building kernels from: ${LOOM_KERNEL_DIR}")
  add_subdirectory("${LOOM_KERNEL_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/kernels")
endif()

find_package(Threads REQUIRED)

# Helper for compiler warning flags (GCC/Clang on Linux/WSL2 & macOS)
function(loom_apply_warnings target_name)
  target_compile_options(${target_name} PRIVATE -Wall -Wextra)
endfunction()

# POSIX OS PAL backend (Linux/WSL2 & macOS)
set(LOOM_PAL_SRC runtime/memory/pal_posix.cpp)

# ==============================================================================
# Shared Core Engine Static Library (compiled once, reused by runner + all tests)
# ==============================================================================
add_library(loom_core STATIC
  ${LOOM_PAL_SRC}
  runtime/memory/hisparse_kv.cpp
  runtime/memory/shuttle_kv_pool.cpp
  runtime/memory/cache_paths.cpp
  runtime/memory/expert_cache.cpp
  runtime/engram/engram_token_map.cpp
  runtime/memory/shuttle/bus_calibrator.cpp
  runtime/memory/shuttle/dense_pager.cpp
  runtime/memory/shuttle/expert_l2_pool.cpp
  runtime/memory/shuttle/expert_l3_io.cpp
  runtime/memory/shuttle/hotset_store.cpp
  runtime/memory/shuttle/elastic_l1_arbiter.cpp
  runtime/loader/safetensors_loader.cpp
  runtime/runtime/loom_config.cpp
  runtime/runtime/tuning_config.cpp
  runtime/sampling/sampler.cpp
  runtime/speculative/dfly2_drafter.cpp
  runtime/speculative/spec_controller.cpp
  runtime/vision/hy4_vision_encoder.cpp
  runtime/vision/qwen4_vision_encoder.cpp
)
target_include_directories(loom_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime>
)
loom_apply_warnings(loom_core)
# Hide all internal C++ symbols inside loom_core so linking loom_core privately into
# libloom_runner.{so,dylib} exports ONLY LOOM_API C11 symbols and avoids dynamic ODR
# interposition when internal C++ unit tests also link loom_core directly.
set_target_properties(loom_core PROPERTIES
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_link_libraries(loom_core PUBLIC
  LoomKernel::device_ops
  LoomKernel::cpu_ops
  Threads::Threads
)

# Hy4-Flash model objects (compiled once, shared by loom_runner and Hy4 loader unit tests)
add_library(loom_hy4_objs OBJECT
  runtime/models/hy4_flash/hy4_init.cpp
  runtime/models/hy4_flash/hy4_weights.cpp
  runtime/models/hy4_flash/hy4_ops.cpp
  runtime/models/hy4_flash/hy4_moe.cpp
  runtime/models/hy4_flash/hy4_forward.cpp
  runtime/models/hy4_flash/hy4_prefill_lm.cpp
  runtime/models/hy4_flash/hy4_unified.cpp
  runtime/models/hy4_flash/hy4_prefix.cpp
)
loom_apply_warnings(loom_hy4_objs)
set_target_properties(loom_hy4_objs PROPERTIES
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_link_libraries(loom_hy4_objs PRIVATE loom_core)

# ==============================================================================
# Core Runtime: libloom_runner.{so,dylib} (1-2s incremental build, pure-C11 boundary)
# ==============================================================================
add_library(loom_runner SHARED
  runtime/models/registry.cpp
  runtime/models/mock_model.cpp
  $<TARGET_OBJECTS:loom_hy4_objs>
  runtime/models/qwen4_moe/qwen4_init.cpp
  runtime/models/qwen4_moe/qwen4_ple.cpp
  runtime/models/qwen4_moe/qwen4_seq.cpp
  runtime/models/qwen4_moe/qwen4_attention.cpp
  runtime/models/qwen4_moe/qwen4_moe.cpp
  runtime/models/qwen4_moe/qwen4_spec.cpp
  runtime/models/qwen4_moe/qwen4_backbone.cpp
  runtime/models/qwen4_moe/qwen4_forward.cpp
  runtime/models/qwen4_moe/qwen4_mtp.cpp
  runtime/models/qwen4_moe/qwen4_dflash2.cpp
  runtime/models/muse_glimmer/muse_glimmer_init.cpp
  runtime/models/muse_glimmer/muse_glimmer_forward.cpp
  runtime/models/muse_glimmer/muse_glimmer_dflash2.cpp
  runtime/models/muse_glimmer/muse_glimmer_seq.cpp
  runtime/models/dsv41_flash/dsv41_engram.cpp
  runtime/models/dsv41_flash/dsv41_init.cpp
  runtime/models/dsv41_flash/dsv41_seq.cpp
  runtime/models/dsv41_flash/dsv41_attention.cpp
  runtime/models/dsv41_flash/dsv41_moe.cpp
  runtime/models/dsv41_flash/dsv41_moe_prefetch.cpp
  runtime/models/dsv41_flash/dsv41_spec.cpp
  runtime/models/dsv41_flash/dsv41_batch.cpp
  runtime/models/dsv41_flash/dsv41_forward.cpp
  runtime/models/dsv41_flash/dsv41_dspark.cpp
  runtime/c_api.cpp
)
target_compile_definitions(loom_runner PRIVATE LOOM_RUNNER_EXPORTS)
target_include_directories(loom_runner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
)
target_include_directories(loom_runner PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime
)
loom_apply_warnings(loom_runner)
set_target_properties(loom_runner PROPERTIES
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_link_libraries(loom_runner PRIVATE
  loom_core
)
if(UNIX AND NOT APPLE)
  # Seal libloom_runner.so ELF dynsym strictly to the pure-C11 LOOM_API boundary
  # (also strips libstdc++ template/std::thread RTTI/weak exports emitted under GCC).
  set(_loom_runner_ver "${CMAKE_CURRENT_BINARY_DIR}/loom_runner.map")
  file(WRITE "${_loom_runner_ver}" "{\n  global:\n    loom_*;\n  local:\n    *;\n};\n")
  target_link_options(loom_runner PRIVATE
    "LINKER:--exclude-libs,ALL"
    "LINKER:--version-script=${_loom_runner_ver}"
  )
  set_property(TARGET loom_runner APPEND PROPERTY LINK_DEPENDS "${_loom_runner_ver}")
endif()
if(UNIX AND NOT APPLE)
  if(LOOM_USING_PREBUILT_KERNELS AND LOOM_EXTERNAL_KERNEL_LIB_DIR)
    # Propagate external LoomKernel prefix to build-tree RPATH and transitive GNU ld -rpath-link
    # while keeping INSTALL_RPATH strictly "$ORIGIN" for relocatable release tarballs.
    set_target_properties(loom_runner PROPERTIES
      BUILD_WITH_INSTALL_RPATH OFF
      BUILD_RPATH "$ORIGIN:${LOOM_EXTERNAL_KERNEL_LIB_DIR}"
      INSTALL_RPATH "$ORIGIN"
    )
    target_link_options(loom_runner INTERFACE
      "LINKER:-rpath-link,${LOOM_EXTERNAL_KERNEL_LIB_DIR}"
    )
  else()
    set_target_properties(loom_runner PROPERTIES
      BUILD_WITH_INSTALL_RPATH ON
      INSTALL_RPATH "$ORIGIN"
    )
  endif()
endif()

# ==============================================================================
# Standalone Verifier CLI (`loom-verify`, always built even with LOOM_BUILD_TESTS=OFF)
# ==============================================================================
add_executable(loom-verify tools/loom-verify/main.cpp)
target_compile_definitions(loom-verify PRIVATE LOOM_VERSION_STRING="${PROJECT_VERSION}")
target_include_directories(loom-verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include)
target_link_libraries(loom-verify PRIVATE loom_runner)
if(UNIX AND NOT APPLE)
  if(LOOM_CUDA_ENABLED)
    set(_verify_install_rpath "$ORIGIN/../lib:$ORIGIN:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib")
  else()
    set(_verify_install_rpath "$ORIGIN/../lib:$ORIGIN")
  endif()
  if(LOOM_USING_PREBUILT_KERNELS AND LOOM_EXTERNAL_KERNEL_LIB_DIR)
    set_target_properties(loom-verify PROPERTIES
      BUILD_WITH_INSTALL_RPATH OFF
      BUILD_RPATH "${_verify_install_rpath}:${LOOM_EXTERNAL_KERNEL_LIB_DIR}"
      INSTALL_RPATH "${_verify_install_rpath}"
    )
  else()
    set_target_properties(loom-verify PROPERTIES
      BUILD_WITH_INSTALL_RPATH ON
      INSTALL_RPATH "${_verify_install_rpath}"
    )
  endif()
endif()

# ==============================================================================
# Engine Unit & GPU Tests (`ctest`, gated by LOOM_BUILD_TESTS)
# ==============================================================================
if(LOOM_BUILD_TESTS)
  target_compile_definitions(loom_core PUBLIC LOOM_ENABLE_TEST_HOOKS=1)
  target_compile_definitions(loom_runner PRIVATE LOOM_ENABLE_TEST_HOOKS=1)
  enable_testing()

  add_executable(test_safetensors_loader tests/test_safetensors_loader.cpp)
  loom_apply_warnings(test_safetensors_loader)
  target_link_libraries(test_safetensors_loader PRIVATE loom_core)
  add_test(NAME safetensors_loader COMMAND test_safetensors_loader)
  set_tests_properties(safetensors_loader PROPERTIES LABELS "unit")

  add_executable(test_hy41_int4_loader
    tests/test_hy41_int4_loader.cpp
    $<TARGET_OBJECTS:loom_hy4_objs>
  )
  loom_apply_warnings(test_hy41_int4_loader)
  target_link_libraries(test_hy41_int4_loader PRIVATE loom_core)
  add_test(NAME hy41_int4_loader COMMAND test_hy41_int4_loader)
  set_tests_properties(hy41_int4_loader PROPERTIES LABELS "unit")

  add_executable(test_hy4_vision tests/test_hy4_vision.cpp)
  loom_apply_warnings(test_hy4_vision)
  target_link_libraries(test_hy4_vision PRIVATE loom_runner loom_core)
  add_test(NAME hy4_vision COMMAND test_hy4_vision)
  set_tests_properties(hy4_vision PROPERTIES LABELS "unit")

  add_executable(test_qwen4_vision tests/test_qwen4_vision.cpp)
  loom_apply_warnings(test_qwen4_vision)
  target_link_libraries(test_qwen4_vision PRIVATE loom_runner loom_core)
  add_test(NAME qwen4_vision COMMAND test_qwen4_vision --unit-only)
  set_tests_properties(qwen4_vision PROPERTIES LABELS "unit")

  add_executable(test_cpu_nvfp4_ops tests/test_cpu_nvfp4_ops.cpp)
  loom_apply_warnings(test_cpu_nvfp4_ops)
  target_link_libraries(test_cpu_nvfp4_ops PRIVATE loom_core)
  add_test(NAME cpu_nvfp4_ops COMMAND test_cpu_nvfp4_ops)
  set_tests_properties(cpu_nvfp4_ops PROPERTIES LABELS "unit")

  add_executable(test_cpu_int4_ops tests/test_cpu_int4_ops.cpp)
  loom_apply_warnings(test_cpu_int4_ops)
  target_link_libraries(test_cpu_int4_ops PRIVATE loom_core)
  add_test(NAME cpu_int4_ops COMMAND test_cpu_int4_ops)
  set_tests_properties(cpu_int4_ops PROPERTIES LABELS "unit")

  add_executable(test_dsv41_ops tests/test_dsv41_ops.cpp runtime/models/dsv41_flash/dsv41_engram.cpp)
  loom_apply_warnings(test_dsv41_ops)
  target_link_libraries(test_dsv41_ops PRIVATE loom_core)
  add_test(NAME dsv41_ops COMMAND test_dsv41_ops)
  set_tests_properties(dsv41_ops PROPERTIES LABELS "unit")

  if(LOOM_CUDA_ENABLED)
    if(CMAKE_CUDA_COMPILER)
      add_executable(test_cuda_nvfp4_gemm tests/test_cuda_nvfp4_gemm.cu)
      target_link_libraries(test_cuda_nvfp4_gemm PRIVATE loom_core)
      add_test(NAME cuda_nvfp4_gemm COMMAND test_cuda_nvfp4_gemm)
      set_tests_properties(cuda_nvfp4_gemm PROPERTIES LABELS "gpu")

      add_executable(test_cuda_int4_fp8block tests/test_cuda_int4_fp8block.cu)
      target_link_libraries(test_cuda_int4_fp8block PRIVATE loom_core)
      add_test(NAME cuda_int4_fp8block COMMAND test_cuda_int4_fp8block)
      set_tests_properties(cuda_int4_fp8block PROPERTIES LABELS "gpu")

      add_executable(test_cuda_hy4_vision tests/test_cuda_hy4_vision.cu)
      target_link_libraries(test_cuda_hy4_vision PRIVATE loom_core)
      add_test(NAME cuda_hy4_vision COMMAND test_cuda_hy4_vision)
      set_tests_properties(cuda_hy4_vision PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
    else()
      message(STATUS "[Loom] Skipping test_cuda_nvfp4_gemm.cu and test_cuda_int4_fp8block.cu (no nvcc, C++ CUDA runtime tests remain enabled)")
    endif()

    add_executable(test_cuda_layer_ops tests/test_cuda_layer_ops.cpp)
    loom_apply_warnings(test_cuda_layer_ops)
    target_link_libraries(test_cuda_layer_ops PRIVATE loom_core)
    add_test(NAME cuda_layer_ops COMMAND test_cuda_layer_ops)
    set_tests_properties(cuda_layer_ops PROPERTIES LABELS "gpu")

    add_executable(test_m3_heterogeneous tests/test_m3_heterogeneous.cpp)
    loom_apply_warnings(test_m3_heterogeneous)
    target_link_libraries(test_m3_heterogeneous PRIVATE loom_core)
    add_test(NAME m3_heterogeneous COMMAND test_m3_heterogeneous)
    set_tests_properties(m3_heterogeneous PROPERTIES LABELS "gpu")
  endif()

  add_executable(test_dfly2_speculative tests/test_dfly2_speculative.cpp)
  loom_apply_warnings(test_dfly2_speculative)
  target_link_libraries(test_dfly2_speculative PRIVATE loom_runner loom_core)
  if(LOOM_CUDA_ENABLED)
    add_test(NAME dfly2_speculative COMMAND test_dfly2_speculative)
    set_tests_properties(dfly2_speculative PROPERTIES LABELS "gpu")
  else()
    add_test(NAME dfly21_reference COMMAND test_dfly2_speculative --reference-only)
    set_tests_properties(dfly21_reference PROPERTIES LABELS "unit")
  endif()

  add_executable(test_shuttle_paging tests/test_shuttle_paging.cpp)
  loom_apply_warnings(test_shuttle_paging)
  target_link_libraries(test_shuttle_paging PRIVATE loom_core)
  add_test(NAME shuttle_paging COMMAND test_shuttle_paging)
  set_tests_properties(shuttle_paging PROPERTIES LABELS "unit")

  add_executable(test_shuttle_safety tests/test_shuttle_safety.cpp)
  loom_apply_warnings(test_shuttle_safety)
  target_link_libraries(test_shuttle_safety PRIVATE loom_core)
  add_test(NAME shuttle_safety COMMAND test_shuttle_safety)
  set_tests_properties(shuttle_safety PROPERTIES LABELS "unit")

  add_executable(test_sampler_config_capi tests/test_sampler_config_capi.cpp)
  loom_apply_warnings(test_sampler_config_capi)
  target_link_libraries(test_sampler_config_capi PRIVATE loom_runner loom_core)
  add_test(NAME sampler_config_capi COMMAND test_sampler_config_capi)
  set_tests_properties(sampler_config_capi PROPERTIES LABELS "unit")

  add_executable(test_spec_controller tests/test_spec_controller.cpp)
  loom_apply_warnings(test_spec_controller)
  target_link_libraries(test_spec_controller PRIVATE loom_core)
  add_test(NAME spec_controller COMMAND test_spec_controller)
  set_tests_properties(spec_controller PROPERTIES LABELS "unit")

  add_executable(test_workspace_arena tests/test_workspace_arena.cpp)
  loom_apply_warnings(test_workspace_arena)
  target_link_libraries(test_workspace_arena PRIVATE loom_core)
  add_test(NAME workspace_arena COMMAND test_workspace_arena)
  set_tests_properties(workspace_arena PROPERTIES LABELS "unit")

  add_executable(test_kv_prefix_cache tests/test_kv_prefix_cache.cpp)
  loom_apply_warnings(test_kv_prefix_cache)
  target_link_libraries(test_kv_prefix_cache PRIVATE loom_core)
  add_test(NAME kv_prefix_cache COMMAND test_kv_prefix_cache)
  set_tests_properties(kv_prefix_cache PROPERTIES LABELS "unit")

  add_executable(test_moe_executor tests/test_moe_executor.cpp)
  loom_apply_warnings(test_moe_executor)
  target_link_libraries(test_moe_executor PRIVATE loom_core)
  add_test(NAME moe_executor COMMAND test_moe_executor)
  set_tests_properties(moe_executor PROPERTIES LABELS "unit")

  add_executable(test_spec_step tests/test_spec_step.cpp)
  loom_apply_warnings(test_spec_step)
  target_link_libraries(test_spec_step PRIVATE loom_core)
  add_test(NAME spec_step COMMAND test_spec_step)
  set_tests_properties(spec_step PROPERTIES LABELS "unit")

  if(LOOM_CUDA_ENABLED OR LOOM_METAL_ENABLED)
    add_test(NAME qwen4_vision_gpu COMMAND test_qwen4_vision --gpu-only)
    set_tests_properties(qwen4_vision_gpu PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)

    add_executable(test_shuttle_kv_pool tests/test_shuttle_kv_pool.cpp)
    loom_apply_warnings(test_shuttle_kv_pool)
    target_link_libraries(test_shuttle_kv_pool PRIVATE loom_core)
    add_test(NAME shuttle_kv_pool COMMAND test_shuttle_kv_pool)
    set_tests_properties(shuttle_kv_pool PROPERTIES LABELS "gpu")

    foreach(_q4_suite
        qwen4_core_ops
        qwen4_prefill_paged_ops
        qwen4_edge_cases
        qwen4_fused_prep_ops
        muse_ops)
      add_executable(test_${_q4_suite} tests/test_${_q4_suite}.cpp)
      loom_apply_warnings(test_${_q4_suite})
      target_link_libraries(test_${_q4_suite} PRIVATE loom_core)
      add_test(NAME ${_q4_suite} COMMAND test_${_q4_suite})
      set_tests_properties(${_q4_suite} PROPERTIES LABELS "gpu")
    endforeach()
  endif()

  add_test(NAME loom_verify_smoke COMMAND loom-verify)
  set_tests_properties(loom_verify_smoke PROPERTIES LABELS "unit")
endif()
