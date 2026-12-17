#!/usr/bin/env bash
# LoomInfer Environment Doctor — verifies toolchain, GPU backend, shared libs, build state & models.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

missing=0
ok_mark="[OK]  "
warn_mark="[WARN]"
miss_mark="[MISS]"

check_tool() {
  local label="$1" bin="$2" required="${3:-1}" version_cmd="$4"
  if command -v "${bin}" >/dev/null 2>&1; then
    local ver
    ver="$(eval "${version_cmd}" 2>/dev/null | head -n1 || true)"
    printf "  %s %-12s %s\n" "${ok_mark}" "${label}" "${ver:-found}"
  elif [ "${required}" -eq 1 ]; then
    printf "  %s %-12s NOT FOUND (required)\n" "${miss_mark}" "${label}"
    missing=1
  else
    printf "  %s %-12s NOT FOUND (optional)\n" "${warn_mark}" "${label}"
  fi
}

PREBUILT_SERVER="$(loom_find_server_bin || true)"
PREBUILT_VERIFY="$(loom_find_verify_bin || true)"
HAVE_PREBUILT=0
if [ -n "${PREBUILT_SERVER}" ] && ! loom_bin_needs_source_lib_path "${PREBUILT_SERVER}"; then
  HAVE_PREBUILT=1
fi
BUILD_TOOLS_REQ=1
IS_PREBUILT_INSTALL=0
if [ "${HAVE_PREBUILT}" -eq 1 ]; then
  BUILD_TOOLS_REQ=0
  if [ ! -f "${LOOM_ROOT}/Makefile" ]; then
    IS_PREBUILT_INSTALL=1
  fi
fi

echo "=== LoomInfer Doctor (${LOOM_OS} $(uname -m)) ==="
if [ "${IS_PREBUILT_INSTALL}" -eq 1 ]; then
  echo "  Install:    ${LOOM_ROOT}"
else
  echo "  Repo:       ${LOOM_ROOT}"
  echo "  Build Dir:  ${LOOM_BUILD_ABS}"
fi
[ -n "${LOOM_BIN_DIR:-}" ] && echo "  Bin Dir:    ${LOOM_BIN_DIR}"

echo ""
echo "[1] Core Toolchain $([ "${HAVE_PREBUILT}" -eq 1 ] && echo '(optional — prebuilt binaries detected)' || echo '(source build)')"
check_tool "cmake"   "cmake"   "${BUILD_TOOLS_REQ}" "cmake --version"
check_tool "ninja"   "ninja"   0 "ninja --version"
if command -v clang >/dev/null 2>&1; then
  check_tool "c11 cc" "clang" "${BUILD_TOOLS_REQ}" "clang --version"
elif command -v gcc >/dev/null 2>&1; then
  check_tool "c11 cc" "gcc"   "${BUILD_TOOLS_REQ}" "gcc --version"
else
  check_tool "c11 cc" "cc"    "${BUILD_TOOLS_REQ}" "cc --version"
fi
check_tool "cargo"   "cargo"   "${BUILD_TOOLS_REQ}" "cargo --version"
check_tool "rustc"   "rustc"   "${BUILD_TOOLS_REQ}" "rustc --version"
check_tool "python3" "python3" 0 "python3 --version"

echo ""
echo "[2] Hardware & GPU Backend"
if [ "${LOOM_OS}" = "Darwin" ]; then
  chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
  mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  mem_gib="$(( ${mem_bytes:-0} / 1024 / 1024 / 1024 ))"
  printf "  %s %-12s %s (%s GiB Unified Memory, %s cores)\n" "${ok_mark}" "CPU/UMA" "${chip}" "${mem_gib}" "${LOOM_JOBS}"
  if [ -d "/System/Library/Frameworks/Metal.framework" ]; then
    printf "  %s %-12s Metal.framework present (Apple Silicon Metal 4 UMA)\n" "${ok_mark}" "Metal"
  else
    printf "  %s %-12s Metal.framework NOT FOUND\n" "${miss_mark}" "Metal"
    missing=1
  fi
else
  if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
  mem_kb="$(awk '/MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)"
  mem_gib="$(( ${mem_kb:-0} / 1024 / 1024 ))"
  cpu_model="$(awk -F: '/model name/ {gsub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo 2>/dev/null || uname -m)"
  printf "  %s %-12s %s (%s GiB RAM, %s threads)\n" "${ok_mark}" "CPU/RAM" "${cpu_model}" "${mem_gib}" "${LOOM_JOBS}"
  check_tool "nvcc"      "nvcc"      0 "nvcc --version | tail -n1"
  check_tool "cuobjdump" "cuobjdump" 0 "command -v cuobjdump"
  smi_bin=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    smi_bin="nvidia-smi"
  elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
    smi_bin="/usr/lib/wsl/lib/nvidia-smi"
  fi
  if [ -n "${smi_bin}" ]; then
    gpu_line="$("${smi_bin}" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)"
    printf "  %s %-12s %s\n" "${ok_mark}" "NVIDIA GPU" "${gpu_line:-detected}"
  else
    printf "  %s %-12s nvidia-smi not found (CPU-only mode)\n" "${warn_mark}" "NVIDIA GPU"
  fi
  lib_paths="$(loom_discover_lib_paths)"
  has_cublas=0
  IFS=':' read -r -a lib_arr <<< "${lib_paths}"
  for d in "${lib_arr[@]}"; do
    if [ -e "${d}/libcublas.so.12" ] || [ -e "${d}/libcublas.so" ]; then
      has_cublas=1
      break
    fi
  done
  if [ "${has_cublas}" -eq 1 ]; then
    printf "  %s %-12s libcublas discovered in auto LD_LIBRARY_PATH\n" "${ok_mark}" "CUDA libs"
  elif command -v nvcc >/dev/null 2>&1; then
    printf "  %s %-12s libcublas.so not found in default paths (install CUDA toolkit or nvidia-cublas-cu12)\n" "${warn_mark}" "CUDA libs"
  fi
fi

echo ""
echo "[3] Prebuilt / Build Artifacts"
lib_ext="so"
[ "${LOOM_OS}" = "Darwin" ] && lib_ext="dylib"
if [ -n "${PREBUILT_SERVER}" ]; then
  if srv_ver="$(
    if loom_bin_needs_source_lib_path "${PREBUILT_SERVER}"; then
      loom_export_lib_path
    fi
    "${PREBUILT_SERVER}" --version 2>/dev/null
  )" && [ -n "${srv_ver}" ]; then
    printf "  %s %-12s %s (%s)\n" "${ok_mark}" "loom-server" "${PREBUILT_SERVER}" "${srv_ver}"
  else
    printf "  %s %-12s %s (failed --version; check shared/CUDA runtime libs)\n" "${warn_mark}" "loom-server" "${PREBUILT_SERVER}"
  fi
else
  printf "  %s %-12s Not found (run: ./scripts/install.sh or make build)\n" "${warn_mark}" "loom-server"
fi
if [ -n "${PREBUILT_VERIFY}" ]; then
  if ver_ver="$(
    if loom_bin_needs_source_lib_path "${PREBUILT_VERIFY}"; then
      loom_export_lib_path
    fi
    "${PREBUILT_VERIFY}" --version 2>/dev/null
  )" && [ -n "${ver_ver}" ]; then
    printf "  %s %-12s %s (%s)\n" "${ok_mark}" "loom-verify" "${PREBUILT_VERIFY}" "${ver_ver}"
  else
    printf "  %s %-12s %s (failed --version; check shared/CUDA runtime libs)\n" "${warn_mark}" "loom-verify" "${PREBUILT_VERIFY}"
  fi
else
  printf "  %s %-12s Not found (run: ./scripts/install.sh or make build-cpp)\n" "${warn_mark}" "loom-verify"
fi
pb_lib=""
if [ "${HAVE_PREBUILT}" -eq 1 ]; then
  pb_bin_dir="$(loom_resolve_bin_dir "${PREBUILT_SERVER}" || true)"
  if [ -n "${pb_bin_dir}" ] && [ -d "${pb_bin_dir}/../lib" ]; then
    pb_lib="$(cd "${pb_bin_dir}/../lib" 2>/dev/null && pwd || true)"
  fi
fi
if [ -n "${pb_lib}" ] && [ -f "${pb_lib}/libloom_runner.${lib_ext}" ]; then
  printf "  %s %-12s %s (relocatable)\n" "${ok_mark}" "C++ runtime" "${pb_lib}/libloom_runner.${lib_ext}"
elif [ -f "${LOOM_BUILD_ABS}/libloom_runner.${lib_ext}" ]; then
  printf "  %s %-12s %s\n" "${ok_mark}" "C++ runtime" "${LOOM_BUILD_ABS}/libloom_runner.${lib_ext}"
else
  printf "  %s %-12s Not built yet (run: make build)\n" "${warn_mark}" "C++ runtime"
fi

echo ""
echo "[4] Detected Local Models"
found_models=0
seen_model_bases=":"
for base in "${LOOM_MODELS_DIR:-}" "${HOME}/models" "${LOOM_ROOT}/models" "${LOOM_ROOT}/../models"; do
  [ -n "${base}" ] && [ -d "${base}" ] || continue
  base_real="$(cd "${base}" 2>/dev/null && pwd -P || true)"
  [ -n "${base_real}" ] || continue
  case "${seen_model_bases}" in
    *":${base_real}:"*) continue ;;
    *) seen_model_bases="${seen_model_bases}${base_real}:" ;;
  esac
  for m in "${base_real}"/*; do
    if [ -d "${m}" ] && [ -f "${m}/config.json" ]; then
      printf "  %s %s\n" "${ok_mark}" "${m}"
      found_models=1
    fi
  done
done
if [ "${found_models}" -eq 0 ]; then
  printf "  %s No Hugging Face model directories found in ~/models (use --dummy for instant smoke test)\n" "${warn_mark}"
fi

echo ""
echo "[5] Quick Next Steps"
if [ "${IS_PREBUILT_INSTALL}" -eq 1 ]; then
  echo "  1) API protocol smoke test:  ./scripts/smoke_api.sh"
  echo "  2) Launch instant dummy API: ./scripts/serve.sh --dummy"
  echo "  3) Serve a local HF model:   ./scripts/serve.sh /path/to/model"
  echo "  4) Benchmark & parity check: ./scripts/bench.sh /path/to/model --verify-spec-exact"
else
  echo "  1) Build everything:         make build"
  echo "  2) API protocol smoke test:  ./scripts/smoke_api.sh"
  echo "  3) Launch instant dummy API: ./scripts/serve.sh --dummy"
  echo "  4) Serve a local HF model:   ./scripts/serve.sh /path/to/model"
  echo "  5) Benchmark & parity check: ./scripts/bench.sh /path/to/model --verify-spec-exact"
fi

if [ "${missing}" -ne 0 ]; then
  echo ""
  echo "[loominfer] Doctor found missing required build tools (see [MISS] above)." >&2
  exit 1
fi
