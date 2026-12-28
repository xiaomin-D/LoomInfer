cmake_minimum_required(VERSION 3.24)
project(loom_kernel VERSION 0.1.0 LANGUAGES C CXX)

if(WIN32)
  message(FATAL_ERROR "Native Windows is unsupported; use Linux/WSL2 or macOS.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXCompilerFlag)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

option(LOOM_ENABLE_CUDA "Build CUDA SM120 ops library (requires CUDA Toolkit 12.8+)" ON)
option(LOOM_ENABLE_METAL "Build Apple Silicon Metal ops library on macOS" ON)
option(LOOM_NATIVE_CPU "Enable -march=native tuning on host x86_64 for local builds" ON)
option(LOOM_ENABLE_AVX512_RUNTIME_DISPATCH "Enable portable x86_64 runtime CPUID dispatch for AVX-512-BF16 kernels" ON)
# Legacy alias: honor -DLOOM_ENABLE_ZEN5_AVX512=ON|OFF if explicitly provided.
if(DEFINED LOOM_ENABLE_ZEN5_AVX512)
  set(_loom_native_cpu_effective "${LOOM_ENABLE_ZEN5_AVX512}")
else()
  set(_loom_native_cpu_effective "${LOOM_NATIVE_CPU}")
endif()
set(LOOM_CUTLASS_DIR "" CACHE PATH "Path to CUTLASS 4.0 root directory (containing include/cutlass)")

# Auto-discover CUTLASS 4.0 if not explicitly passed
if(NOT LOOM_CUTLASS_DIR)
  foreach(_cand
      "$ENV{CUTLASS_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass"
      "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/cutlass"
      "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/cutlass")
    if(_cand AND EXISTS "${_cand}/include/cutlass/cutlass.h")
      set(LOOM_CUTLASS_DIR "${_cand}" CACHE PATH "Path to CUTLASS 4.0 root directory" FORCE)
      break()
    endif()
  endforeach()
endif()

# ==============================================================================
# Library 1: libloom_device_ops.{so,dylib} (CUDA SM120 / Apple Metal 4 / CPU Stub)
# ==============================================================================
if(LOOM_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
endif()

set(LOOM_CUDA_ENABLED FALSE)
set(LOOM_METAL_ENABLED FALSE)
if(LOOM_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "120a" CACHE STRING "CUDA architectures" FORCE)
  endif()
  enable_language(CUDA)
  set(LOOM_CUDA_ENABLED TRUE)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

  add_library(loom_device_ops SHARED
    csrc/attention/mla_swa_bf16.cu
    csrc/attention/lowbit_kv_fp8tc.cu
    csrc/gemm/cutlass_nvfp4.cu
    csrc/gemm/bf16_gemm.cu
    csrc/gemm/fp8_w8a16_gemm.cu
    csrc/gemm/fp8_block128_gemm.cu
    csrc/gemm/fp8_prefill_cublaslt.cu
    csrc/gemm/mxfp8_decode_gemm.cu
    csrc/moe/nvfp4_decode_moe.cu
    csrc/moe/int4_g128_moe.cu
    csrc/moe/router_combine.cu
    csrc/elementwise/norm_rope_ihc.cu
    csrc/elementwise/runtime_mem.cu
    csrc/qwen4/qwen4_elementwise.cu
    csrc/qwen4/qwen4_gdn_attn.cu
    csrc/qwen4/qwen4_moe_linear.cu
    csrc/qwen4/qwen4_vision.cu
    csrc/common/kernel_config.cpp
    csrc/common/op_dispatch.cpp
    csrc/common/cuda_ext_tables.cpp
    csrc/dsv41/dsv41_quant_gemm.cu
    csrc/dsv41/dsv41_mhc_engram_gate.cu
    csrc/dsv41/dsv41_csa2_attn.cu
    csrc/hy4/hy4_vision.cu
    csrc/muse/muse_ops.cu
  )
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(loom_device_ops PRIVATE CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)

  if(LOOM_CUTLASS_DIR AND EXISTS "${LOOM_CUTLASS_DIR}/include/cutlass/cutlass.h")
    message(STATUS "[loom/kernels] Enabling CUTLASS 4.0 SM120 NVFP4 kernels from: ${LOOM_CUTLASS_DIR}")
    target_include_directories(loom_device_ops PRIVATE
      "${LOOM_CUTLASS_DIR}/include"
      "${LOOM_CUTLASS_DIR}/tools/util/include"
    )
    target_compile_definitions(loom_device_ops PRIVATE LOOM_HAS_CUTLASS_SM120=1)
    target_compile_options(loom_device_ops PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
  else()
    message(WARNING "[loom/kernels] CUTLASS 4.0 not found; SM120 NVFP4 GEMM ops will return -99")
  endif()
elseif(APPLE AND LOOM_ENABLE_METAL)
  enable_language(OBJCXX)
  set(LOOM_METAL_ENABLED TRUE)
  message(STATUS "[loom/kernels] Enabling Apple Silicon Metal 4 backend for libloom_device_ops")
  set(LOOM_METAL_SHADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/01_common.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/02_elementwise_hc.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/03_gdn_attn_dflash.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/04_gemm_router_argmax.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/05_fp8_nvfp4_moe.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/06_muse_ops.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/shaders/07_qwen4_vision.metal"
  )
  set(LOOM_METAL_EMBED_HDR "${CMAKE_CURRENT_BINARY_DIR}/generated/metal_shaders_embed.hpp")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  add_custom_command(
    OUTPUT "${LOOM_METAL_EMBED_HDR}"
    COMMAND ${CMAKE_COMMAND}
      "-DOUT_HEADER=${LOOM_METAL_EMBED_HDR}"
      "-DSHADER_FILES=${LOOM_METAL_SHADERS}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal_shaders.cmake"
    DEPENDS ${LOOM_METAL_SHADERS} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal_shaders.cmake"
    COMMENT "[loom/kernels] Embedding 7 standalone .metal shaders -> metal_shaders_embed.hpp"
    VERBATIM
  )
  add_library(loom_device_ops SHARED
    csrc/common/kernel_config.cpp
    csrc/common/op_dispatch.cpp
    csrc/metal/metal_runtime.mm
    csrc/metal/metal_ops.mm
    "${LOOM_METAL_EMBED_HDR}"
  )
  target_include_directories(loom_device_ops PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_options(loom_device_ops PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    -O3 -Wall -Wextra
  )
  target_link_libraries(loom_device_ops PRIVATE "-framework Metal" "-framework Foundation")
else()
  set(LOOM_METAL_ENABLED FALSE)
  message(STATUS "[loom/kernels] CUDA/Metal unavailable; building CPU-only stub for libloom_device_ops")
  add_library(loom_device_ops SHARED
    csrc/common/kernel_config.cpp
    csrc/common/op_dispatch.cpp
    csrc/cpu/cuda_ops_stub.cpp
  )
endif()

target_include_directories(loom_device_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set_target_properties(loom_device_ops PROPERTIES
  EXPORT_NAME device_ops
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  OBJCXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
add_library(LoomKernel::device_ops ALIAS loom_device_ops)

# ==============================================================================
# Library 2: libloom_cpu_ops.{so,dylib} (Runtime CPUID AVX-512-BF16 MoE & SpinPool)
# ==============================================================================
set(LOOM_CPU_OPS_SOURCES csrc/cpu/zen5_avx512_moe.cpp)
set(LOOM_CPU_RUNTIME_AVX512_ACTIVE FALSE)
if(LOOM_ENABLE_AVX512_RUNTIME_DISPATCH AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  check_cxx_compiler_flag("-mavx512bf16" LOOM_CXX_HAS_AVX512BF16)
  if(LOOM_CXX_HAS_AVX512BF16)
    list(APPEND LOOM_CPU_OPS_SOURCES csrc/cpu/cpu_ops_avx512.cpp)
    set(LOOM_CPU_RUNTIME_AVX512_ACTIVE TRUE)
  endif()
endif()

add_library(loom_cpu_ops SHARED ${LOOM_CPU_OPS_SOURCES})
target_compile_definitions(loom_cpu_ops PRIVATE LOOM_CPU_OPS_EXPORTS)
target_include_directories(loom_cpu_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
check_cxx_compiler_flag("-ffp-contract=off" LOOM_CXX_HAS_FP_CONTRACT_OFF)
target_compile_options(loom_cpu_ops PRIVATE -O3)
if(LOOM_CXX_HAS_FP_CONTRACT_OFF)
  # Ensure scalar/fallback CPU FP32 MoE accumulation is contraction-deterministic
  # (explicit AVX-512 FMA intrinsics remain unaffected).
  target_compile_options(loom_cpu_ops PRIVATE -ffp-contract=off)
endif()
if(LOOM_CPU_RUNTIME_AVX512_ACTIVE)
  message(STATUS "[loom/kernels] Enabling portable x86_64 runtime CPUID dispatch for AVX-512-BF16 kernels")
  target_compile_definitions(loom_cpu_ops PRIVATE LOOM_CPU_RUNTIME_AVX512=1)
  set_source_files_properties(csrc/cpu/cpu_ops_avx512.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mavx512bf16"
  )
  if(_loom_native_cpu_effective)
    set_source_files_properties(csrc/cpu/zen5_avx512_moe.cpp PROPERTIES
      COMPILE_OPTIONS "-march=native"
    )
  endif()
elseif(_loom_native_cpu_effective AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(loom_cpu_ops PRIVATE -march=native)
endif()
find_package(Threads REQUIRED)
target_link_libraries(loom_cpu_ops PRIVATE Threads::Threads)
set_target_properties(loom_cpu_ops PROPERTIES
  EXPORT_NAME cpu_ops
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
add_library(LoomKernel::cpu_ops ALIAS loom_cpu_ops)

if(UNIX AND NOT APPLE)
  if(LOOM_CUDA_ENABLED)
    set_target_properties(loom_device_ops PROPERTIES
      BUILD_WITH_INSTALL_RPATH ON
      INSTALL_RPATH "$ORIGIN:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
    )
  else()
    set_target_properties(loom_device_ops PROPERTIES
      BUILD_WITH_INSTALL_RPATH ON
      INSTALL_RPATH "$ORIGIN"
    )
  endif()
  set_target_properties(loom_cpu_ops PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN"
  )
  # Seal ELF dynsym strictly to the pure-C11 kernel ABI boundaries (strips libstdc++ weak exports).
  set(_loom_device_ops_ver "${CMAKE_CURRENT_BINARY_DIR}/loom_device_ops.map")
  file(WRITE "${_loom_device_ops_ver}" "{\n  global:\n    loom_*;\n  local:\n    *;\n};\n")
  target_link_options(loom_device_ops PRIVATE "LINKER:--version-script=${_loom_device_ops_ver}")
  set_property(TARGET loom_device_ops APPEND PROPERTY LINK_DEPENDS "${_loom_device_ops_ver}")

  set(_loom_cpu_ops_ver "${CMAKE_CURRENT_BINARY_DIR}/loom_cpu_ops.map")
  file(WRITE "${_loom_cpu_ops_ver}" "{\n  global:\n    loom_cpu_*;\n  local:\n    *;\n};\n")
  target_link_options(loom_cpu_ops PRIVATE "LINKER:--version-script=${_loom_cpu_ops_ver}")
  set_property(TARGET loom_cpu_ops APPEND PROPERTY LINK_DEPENDS "${_loom_cpu_ops_ver}")
endif()

# Expose capability booleans to parent CMake projects when included via add_subdirectory()
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(LOOM_CUDA_ENABLED ${LOOM_CUDA_ENABLED} PARENT_SCOPE)
  if(DEFINED LOOM_METAL_ENABLED)
    set(LOOM_METAL_ENABLED ${LOOM_METAL_ENABLED} PARENT_SCOPE)
  else()
    set(LOOM_METAL_ENABLED FALSE PARENT_SCOPE)
  endif()
endif()

# ==============================================================================
# Standalone CMake Install & Package Export (`find_package(LoomKernel)`)
# ==============================================================================
install(TARGETS loom_device_ops loom_cpu_ops
  EXPORT LoomKernelTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT LoomKernelTargets
  FILE LoomKernelTargets.cmake
  NAMESPACE LoomKernel::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LoomKernel
)
configure_package_config_file(
  cmake/LoomKernelConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/LoomKernelConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LoomKernel
  PATH_VARS CMAKE_INSTALL_LIBDIR
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/LoomKernelConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/LoomKernelConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/LoomKernelConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/LoomKernel
)
