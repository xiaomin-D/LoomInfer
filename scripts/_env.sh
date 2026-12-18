#!/usr/bin/env bash
# Shared environment discovery helpers for LoomInfer turnkey scripts.
# Sourced by scripts/{doctor,serve,bench,smoke_api,package_release}.sh.

if [ -z "${LOOM_ROOT:-}" ]; then
  LOOM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

LOOM_OS="$(uname -s)"
if [ "${LOOM_OS}" = "Darwin" ]; then
  LOOM_BUILD_DIR="${LOOM_BUILD_DIR:-build_mac}"
  LOOM_JOBS="${LOOM_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
  export LOOM_LIB_VAR="DYLD_LIBRARY_PATH"
else
  LOOM_BUILD_DIR="${LOOM_BUILD_DIR:-build}"
  LOOM_JOBS="${LOOM_JOBS:-$(nproc 2>/dev/null || echo 8)}"
  export LOOM_LIB_VAR="LD_LIBRARY_PATH"
fi

case "${LOOM_BUILD_DIR}" in
  /*) LOOM_BUILD_ABS="${LOOM_BUILD_DIR}" ;;
  *)  LOOM_BUILD_ABS="${LOOM_ROOT}/${LOOM_BUILD_DIR}" ;;
esac

loom_unset_proxies() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
}

loom_discover_lib_paths() {
  local paths=()
  paths+=("${LOOM_BUILD_ABS}")

  if [ "${LOOM_OS}" != "Darwin" ]; then
    if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
      export PATH="/usr/local/cuda/bin:${PATH}"
    fi
    local cand
    for cand in \
      /usr/lib/wsl/lib \
      /usr/local/cuda/lib64 \
      /usr/local/cuda/targets/x86_64-linux/lib \
      /usr/local/cuda-*/lib64 \
      /usr/lib/x86_64-linux-gnu; do
      if [ -d "${cand}" ]; then
        paths+=("${cand}")
      fi
    done

    # Discover pip/venv/conda NVIDIA runtime & cuBLAS shared libraries (nvidia-cublas-cu12, etc.).
    local py_roots=("${LOOM_ROOT}/.venv")
    if [ -n "${VIRTUAL_ENV:-}" ]; then
      py_roots+=("${VIRTUAL_ENV}")
    fi
    if [ -n "${CONDA_PREFIX:-}" ]; then
      py_roots+=("${CONDA_PREFIX}")
    fi
    if command -v python3 >/dev/null 2>&1; then
      local py_bin py_prefix
      py_bin="$(command -v python3)"
      py_prefix="$(dirname "$(dirname "${py_bin}")")"
      if [ -n "${py_prefix}" ] && [ -d "${py_prefix}" ]; then
        py_roots+=("${py_prefix}")
      fi
    fi
    py_roots+=("${HOME}/.local" "/usr/local" "/usr")
    local root d
    for root in "${py_roots[@]}"; do
      for d in "${root}"/lib/python*/site-packages/nvidia/*/lib \
               "${root}"/lib/python*/dist-packages/nvidia/*/lib; do
        if [ -d "${d}" ]; then
          paths+=("${d}")
        fi
      done
    done
  fi

  # Deduplicate while preserving order.
  local joined="" seen=":" p
  for p in "${paths[@]}"; do
    case "${seen}" in
      *":${p}:"*) ;;
      *)
        seen="${seen}${p}:"
        joined="${joined:+${joined}:}${p}"
        ;;
    esac
  done
  if [ "${LOOM_OS}" = "Darwin" ]; then
    if [ -n "${DYLD_LIBRARY_PATH:-}" ]; then
      joined="${joined}:${DYLD_LIBRARY_PATH}"
    fi
  else
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then
      joined="${joined}:${LD_LIBRARY_PATH}"
    fi
  fi
  printf '%s' "${joined}"
}

loom_export_lib_path() {
  local val
  val="$(loom_discover_lib_paths)"
  if [ "${LOOM_OS}" = "Darwin" ]; then
    export DYLD_LIBRARY_PATH="${val}"
  else
    export LD_LIBRARY_PATH="${val}"
  fi
  export LOOM_BUILD_DIR="${LOOM_BUILD_ABS}"
}

loom_find_server_bin() {
  if [ -n "${LOOM_BIN_DIR:-}" ] && [ -x "${LOOM_BIN_DIR}/loom-server" ]; then
    printf '%s' "${LOOM_BIN_DIR}/loom-server"
    return 0
  fi
  if [ -x "${LOOM_ROOT}/bin/loom-server" ]; then
    printf '%s' "${LOOM_ROOT}/bin/loom-server"
    return 0
  fi
  if [ -x "${LOOM_ROOT}/target/release/loom-server" ]; then
    printf '%s' "${LOOM_ROOT}/target/release/loom-server"
    return 0
  fi
  if command -v loom-server >/dev/null 2>&1; then
    command -v loom-server
    return 0
  fi
  return 1
}

loom_find_verify_bin() {
  if [ -n "${LOOM_BIN_DIR:-}" ] && [ -x "${LOOM_BIN_DIR}/loom-verify" ]; then
    printf '%s' "${LOOM_BIN_DIR}/loom-verify"
    return 0
  fi
  if [ -x "${LOOM_ROOT}/bin/loom-verify" ]; then
    printf '%s' "${LOOM_ROOT}/bin/loom-verify"
    return 0
  fi
  if [ -x "${LOOM_BUILD_ABS}/loom-verify" ]; then
    printf '%s' "${LOOM_BUILD_ABS}/loom-verify"
    return 0
  fi
  if command -v loom-verify >/dev/null 2>&1; then
    command -v loom-verify
    return 0
  fi
  return 1
}

loom_bin_needs_source_lib_path() {
  local bin_path="$1"
  case "${bin_path}" in
    "${LOOM_ROOT}/target/"*|"${LOOM_BUILD_ABS}/"*) return 0 ;;
    *) return 1 ;;
  esac
}

loom_resolve_bin_dir() {
  local target="$1"
  [ -n "${target}" ] || return 1
  local dir link
  while [ -L "${target}" ]; do
    dir="$(cd "$(dirname "${target}")" 2>/dev/null && pwd || true)"
    [ -n "${dir}" ] || break
    link="$(readlink "${target}" 2>/dev/null || true)"
    [ -n "${link}" ] || break
    case "${link}" in
      /*) target="${link}" ;;
      *)  target="${dir}/${link}" ;;
    esac
  done
  cd "$(dirname "${target}")" 2>/dev/null && pwd
}

loom_prepare_dsv41_model() {
  local model_dir="$1"
  if [ ! -f "${model_dir}/config.json" ]; then
    return 1
  fi
  if grep -qiE 'deepseek_v4|DeepSeek.*V4|engram_vocab_size' "${model_dir}/config.json" 2>/dev/null; then
    # Engram compressed token map is built natively in C++20 (<0.3s, zero Python) and cached under ~/.cache/loominfer/.
    return 0
  fi
  return 1
}

loom_ensure_built() {
  local need_rust="${1:-1}"
  local build_abs="${LOOM_BUILD_ABS}"
  local lib_ext="so"
  if [ "${LOOM_OS}" = "Darwin" ]; then
    lib_ext="dylib"
  fi
  local need_cpp=0
  local tests_cached_on=0
  if [ -f "${build_abs}/CMakeCache.txt" ] && grep -q '^LOOM_BUILD_TESTS:BOOL=ON$' "${build_abs}/CMakeCache.txt"; then
    tests_cached_on=1
    need_cpp=1
  fi
  if [ ! -f "${build_abs}/libloom_runner.${lib_ext}" ] || [ ! -f "${build_abs}/loom-verify" ]; then
    need_cpp=1
  fi
  if [ "${need_cpp}" -eq 1 ]; then
    if ! command -v cmake >/dev/null 2>&1; then
      echo "[loominfer] ERROR: cmake is required to build from source (run './scripts/doctor.sh' or install prebuilt binaries via './scripts/install.sh')." >&2
      return 1
    fi
    echo "[loominfer] Building C++/GPU runtime in ${build_abs}..." >&2
    if [ "${LOOM_OS}" != "Darwin" ] && ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
      export PATH="/usr/local/cuda/bin:${PATH}"
    fi
    local cmake_flags=(-DCMAKE_BUILD_TYPE=Release -DLOOM_BUILD_TESTS=OFF)
    if command -v ninja >/dev/null 2>&1; then
      cmake_flags+=(-G Ninja)
    fi
    if [ "${LOOM_OS}" != "Darwin" ]; then
      if command -v nvcc >/dev/null 2>&1; then
        cmake_flags+=(-DLOOM_ENABLE_CUDA=ON)
      else
        cmake_flags+=(-DLOOM_ENABLE_CUDA=OFF)
      fi
    fi
    if [ ! -f "${build_abs}/CMakeCache.txt" ]; then
      cmake -S "${LOOM_ROOT}" -B "${build_abs}" "${cmake_flags[@]}"
    elif [ "${tests_cached_on}" -eq 1 ]; then
      cmake -S "${LOOM_ROOT}" -B "${build_abs}" -DLOOM_BUILD_TESTS=OFF
    fi
    cmake --build "${build_abs}" -j "${LOOM_JOBS}"
  fi
  if [ "${need_rust}" -eq 1 ] && [ ! -x "${LOOM_ROOT}/target/release/loom-server" ]; then
    if ! command -v cargo >/dev/null 2>&1; then
      echo "[loominfer] ERROR: cargo (Rust toolchain) is required to build loom-server from source (run './scripts/doctor.sh' or install prebuilt binaries via './scripts/install.sh')." >&2
      return 1
    fi
    echo "[loominfer] Building pure-Rust loom-server (release)..." >&2
    LOOM_BUILD_DIR="${build_abs}" cargo build --release --locked --manifest-path "${LOOM_ROOT}/Cargo.toml"
  fi
}
