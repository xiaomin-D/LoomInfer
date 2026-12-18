#!/usr/bin/env bash
# Loom One-Command Reproducible Benchmark & 0-ULP SPEC-EXACT Verifier.
# Works identically on Linux/WSL2 (CUDA SM120) and macOS (Apple Silicon Metal 4).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

usage() {
  cat <<'EOF'
Usage: ./scripts/bench.sh [MODEL_DIR | --dummy] [OPTIONS] [-- EXTRA_LOOM_VERIFY_ARGS...]

Examples:
  ./scripts/bench.sh ~/models/Qwen4-35B-A3B-NVFP4 --quant fp8 --steps 64 --verify-spec-exact
  ./scripts/bench.sh ~/models/DeepSeek-V4.1-Flash --draft-k 5 --steps 64
  ./scripts/bench.sh ~/models/Hy4-flash-NVFP4 --draft-k 5 --steps 64 --verify-spec-exact
  ./scripts/bench.sh --dummy --steps 16

Options:
  -m, --model <DIR>        Hugging Face model directory (or positional arg)
  --dummy                  Run quick synthetic-weights smoke benchmark
  --steps <N>              Tokens to generate (default: 64)
  --draft-k <N>            Speculative draft depth (default: auto/model-max when verifying, else 0 unless specified)
  --dflash2-dir <DIR>      Optional Qwen4 official DFlash2 drafter directory
  --no-warmup              Disable automatic cold-start self-warmup on tiered MoE models
  --quant <bf16|fp8>       Qwen4 dense backbone precision (LOOM_QWEN4_DENSE_QUANT)
  --verify-spec-exact      Verify 100% 0-ULP token-for-token identity (draft_k=0 vs speculative)
  --vram-budget <GiB>      Cap Shuttle L1 VRAM budget (GiB)
  --ram-budget <GiB>       Cap Shuttle L2 Host RAM budget (GiB)
  --l3-cache <DIR>         Persistent L3 cache directory
  --debug-metal            Enable MTL_DEBUG_LAYER=1 on macOS (default: 0 for clean perf)
  --no-auto-build          Fail instead of auto-building if loom-verify is missing
  -h, --help               Show this help message
  -- <args...>             Pass remaining args directly to loom-verify
EOF
}

MODEL_DIR=""
DUMMY=0
STEPS="64"
DRAFT_K=""
DFLASH2_DIR=""
NO_WARMUP=0
QUANT=""
VERIFY_SPEC=0
VRAM_BUDGET=""
RAM_BUDGET=""
L3_CACHE_DIR="${LOOM_L3_CACHE_DIR:-}"
DEBUG_METAL=0
AUTO_BUILD=1
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dummy|--dummy-weights)
      DUMMY=1
      shift
      ;;
    -m|--model|--model-dir)
      MODEL_DIR="${2:?missing value for $1}"
      shift 2
      ;;
    --steps|--gen-steps)
      STEPS="${2:?missing value for $1}"
      shift 2
      ;;
    --draft-k)
      DRAFT_K="${2:?missing value for --draft-k}"
      shift 2
      ;;
    --dflash2-dir)
      DFLASH2_DIR="${2:?missing value for --dflash2-dir}"
      shift 2
      ;;
    --no-warmup)
      NO_WARMUP=1
      shift
      ;;
    --quant)
      QUANT="${2:?missing value for --quant}"
      shift 2
      ;;
    --verify-spec-exact)
      VERIFY_SPEC=1
      shift
      ;;
    --vram-budget)
      VRAM_BUDGET="${2:?missing value for --vram-budget}"
      shift 2
      ;;
    --ram-budget)
      RAM_BUDGET="${2:?missing value for --ram-budget}"
      shift 2
      ;;
    --l3-cache|--l3-cache-dir)
      L3_CACHE_DIR="${2:?missing value for $1}"
      shift 2
      ;;
    --debug-metal)
      DEBUG_METAL=1
      shift
      ;;
    --no-auto-build)
      AUTO_BUILD=0
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -*)
      echo "[loom] Unknown option: $1 (run --help for usage)" >&2
      exit 2
      ;;
    *)
      if [ -z "${MODEL_DIR}" ]; then
        MODEL_DIR="$1"
        shift
      else
        echo "[loom] Unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [ "${DUMMY}" -eq 0 ] && [ -z "${MODEL_DIR}" ]; then
  usage >&2
  exit 2
fi

VERIFY_BIN="$(loom_find_verify_bin || true)"
if [ -z "${VERIFY_BIN}" ] && [ "${AUTO_BUILD}" -eq 1 ] && [ -f "${LOOM_ROOT}/CMakeLists.txt" ]; then
  loom_ensure_built 0
  VERIFY_BIN="$(loom_find_verify_bin || true)"
fi

if [ -z "${VERIFY_BIN}" ] || [ ! -x "${VERIFY_BIN}" ]; then
  echo "[loom] Could not locate loom-verify (checked LOOM_BIN_DIR, bin/, ${LOOM_BUILD_ABS}, PATH)." >&2
  echo "[loom] Install prebuilt binaries via './scripts/install.sh' or build from source via 'make build-cpp'." >&2
  exit 1
fi

loom_unset_proxies
if loom_bin_needs_source_lib_path "${VERIFY_BIN}"; then
  loom_export_lib_path
fi

[ -n "${QUANT}" ] && export LOOM_QWEN4_DENSE_QUANT="${QUANT}"
[ -n "${VRAM_BUDGET}" ] && export LOOM_VRAM_BUDGET_GIB="${VRAM_BUDGET}"
[ -n "${RAM_BUDGET}" ] && export LOOM_RAM_BUDGET_GIB="${RAM_BUDGET}"
if [ -n "${L3_CACHE_DIR}" ]; then
  if [ ! -d "${L3_CACHE_DIR}" ]; then
    mkdir -p "${L3_CACHE_DIR}"
    chmod 0700 "${L3_CACHE_DIR}"
  fi
  export LOOM_L3_CACHE_DIR="${L3_CACHE_DIR}"
fi
if [ "${LOOM_OS}" = "Darwin" ]; then
  export MTL_DEBUG_LAYER="${DEBUG_METAL}"
fi

CMD=("${VERIFY_BIN}" --steps "${STEPS}")
if [ "${DUMMY}" -eq 0 ]; then
  if [ ! -d "${MODEL_DIR}" ]; then
    echo "[loom] Model directory does not exist: ${MODEL_DIR}" >&2
    exit 1
  fi
  MODEL_DIR="$(cd "${MODEL_DIR}" && pwd)"
  if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "[loom] Invalid model directory (missing config.json): ${MODEL_DIR}" >&2
    echo "[loom] Pass a Hugging Face model folder containing config.json, or use '--dummy' for an instant smoke benchmark." >&2
    exit 1
  fi
  loom_prepare_dsv41_model "${MODEL_DIR}" || true
  CMD+=(--model-dir "${MODEL_DIR}" --max-layers 0)
fi
[ -n "${DRAFT_K}" ] && CMD+=(--draft-k "${DRAFT_K}")
[ -n "${DFLASH2_DIR}" ] && CMD+=(--dflash2-dir "${DFLASH2_DIR}")
[ "${NO_WARMUP}" -eq 1 ] && CMD+=(--no-warmup)
[ "${VERIFY_SPEC}" -eq 1 ] && CMD+=(--verify-spec-exact)
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[loom-bench] ${CMD[*]}" >&2
exec "${CMD[@]}"
