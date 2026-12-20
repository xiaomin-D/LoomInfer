#!/usr/bin/env bash
# LoomInfer One-Command API Server Launcher (Linux/WSL2 CUDA & macOS Apple Silicon Metal 4).
# Auto-detects shared library paths, auto-builds if needed, configures model defaults,
# and prints ready-to-use client snippets for OpenAI, Pi, Claude Code (CC), and Codex.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

usage() {
  cat <<'EOF'
Usage: ./scripts/serve.sh [MODEL_DIR | --dummy] [OPTIONS]

Examples:
  ./scripts/serve.sh --dummy
  ./scripts/serve.sh ~/models/Qwen4-35B-A3B-NVFP4 --quant fp8
  ./scripts/serve.sh ~/models/Hy4-flash-NVFP4 --port 8080
  ./scripts/serve.sh ~/models/DeepSeek-V4.1-Flash --port 8080

Options:
  -m, --model <DIR>        Hugging Face model directory (or positional arg)
  --dummy                  Fast <1s synthetic-weights mode (0 disk I/O)
  --host <ADDR>            Bind host (default: 127.0.0.1)
  --port <PORT>            Bind port (default: 8080)
  --idle-timeout-secs <N>  Unload after N idle seconds, reload on inference (0 disables, max 31536000)
  --quant <bf16|fp8>       Qwen4 dense backbone precision
  --draft-k <auto|N>       Speculative draft K (default: auto)
  --dflash2-dir <DIR>      Optional Qwen4 official DFlash2 drafter directory
  --no-warmup              Disable automatic cold-start self-warmup on tiered MoE models
  --served-model-name <N>  Custom model name exposed by /v1/models
  --api-key <KEY>          Require Bearer / x-api-key auth on /v1/*
  --vram-budget <GiB>      Cap Shuttle L1 VRAM budget (GiB)
  --ram-budget <GiB>       Cap Shuttle L2 Host RAM budget (GiB)
  --l3-cache <DIR>         Persistent L3 Radix + hot-expert profile directory
  --config <FILE>          LoomInfer TOML configuration file
  --device <N>             GPU device index
  --build                  Force rebuild before launching
  --no-auto-build          Fail instead of auto-building if binaries are missing
  -h, --help               Show this help message
  -- <args...>             Pass remaining args verbatim to loom-server
EOF
}

MODEL_DIR=""
DUMMY=0
HOST="127.0.0.1"
PORT="8080"
QUANT=""
DRAFT_K="auto"
DFLASH2_DIR=""
NO_WARMUP=0
SERVED_NAME=""
API_KEY="${LOOM_API_KEY:-}"
VRAM_BUDGET=""
RAM_BUDGET=""
L3_CACHE_DIR="${LOOM_L3_CACHE_DIR:-}"
CONFIG_FILE=""
DEVICE_ID=""
FORCE_BUILD=0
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
    --host)
      HOST="${2:?missing value for --host}"
      shift 2
      ;;
    --port)
      PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --idle-timeout-secs)
      case "${2:-}" in
        ''|*[!0-9]*)
          echo "[loominfer] --idle-timeout-secs requires an integer from 0 to 31536000" >&2
          exit 2
          ;;
      esac
      EXTRA_ARGS+=(--idle-timeout-secs "$2")
      shift 2
      ;;
    --quant)
      QUANT="${2:?missing value for --quant}"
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
    --served-model-name)
      SERVED_NAME="${2:?missing value for --served-model-name}"
      shift 2
      ;;
    --api-key)
      API_KEY="${2:?missing value for --api-key}"
      shift 2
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
    --config)
      CONFIG_FILE="${2:?missing value for --config}"
      shift 2
      ;;
    --device)
      DEVICE_ID="${2:?missing value for --device}"
      shift 2
      ;;
    --build)
      FORCE_BUILD=1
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
      echo "[loominfer] Unknown option: $1 (run --help for usage)" >&2
      exit 2
      ;;
    *)
      if [ -z "${MODEL_DIR}" ]; then
        MODEL_DIR="$1"
        shift
      else
        echo "[loominfer] Unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [ "${DUMMY}" -eq 0 ] && [ -z "${MODEL_DIR}" ]; then
  usage >&2
  exit 2
fi

SERVER_BIN=""
if [ "${FORCE_BUILD}" -eq 1 ]; then
  make -C "${LOOM_ROOT}" build
  SERVER_BIN="${LOOM_ROOT}/target/release/loom-server"
else
  SERVER_BIN="$(loom_find_server_bin || true)"
  if [ -z "${SERVER_BIN}" ] && [ "${AUTO_BUILD}" -eq 1 ] && [ -f "${LOOM_ROOT}/CMakeLists.txt" ]; then
    loom_ensure_built 1
    SERVER_BIN="$(loom_find_server_bin || true)"
  fi
fi

if [ -z "${SERVER_BIN}" ] || [ ! -x "${SERVER_BIN}" ]; then
  echo "[loominfer] Could not locate loom-server (checked LOOM_BIN_DIR, bin/, target/release/, PATH)." >&2
  echo "[loominfer] Install prebuilt binaries via './scripts/install.sh' or build from source via 'make build'." >&2
  exit 1
fi

loom_unset_proxies
if loom_bin_needs_source_lib_path "${SERVER_BIN}"; then
  loom_export_lib_path
fi

# Model-family auto-configuration (zero manual flags needed).
MODEL_NAME="${SERVED_NAME:-loom-dummy}"
if [ "${DUMMY}" -eq 0 ]; then
  if [ ! -d "${MODEL_DIR}" ]; then
    echo "[loominfer] Model directory does not exist: ${MODEL_DIR}" >&2
    exit 1
  fi
  MODEL_DIR="$(cd "${MODEL_DIR}" && pwd)"
  if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "[loominfer] Invalid model directory (missing config.json): ${MODEL_DIR}" >&2
    echo "[loominfer] Pass a Hugging Face model folder containing config.json, or use '--dummy' for an instant smoke test." >&2
    exit 1
  fi
  MODEL_NAME="${SERVED_NAME:-$(basename "${MODEL_DIR}")}"

  # DeepSeek-V4.1-Flash: enable default L3 cache under the unified loominfer cache root.
  if loom_prepare_dsv41_model "${MODEL_DIR}"; then
    if [ -z "${L3_CACHE_DIR}" ]; then
      CACHE_ROOT="${LOOM_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/loominfer}"
      L3_CACHE_DIR="${CACHE_ROOT}/shuttle_l3"
      if [ ! -d "${L3_CACHE_DIR}" ]; then
        mkdir -p "${L3_CACHE_DIR}"
        chmod 0700 "${L3_CACHE_DIR}"
      fi
    fi
  fi
fi

if [ -n "${L3_CACHE_DIR}" ]; then
  if [ ! -d "${L3_CACHE_DIR}" ]; then
    mkdir -p "${L3_CACHE_DIR}"
    chmod 0700 "${L3_CACHE_DIR}"
  fi
  export LOOM_L3_CACHE_DIR="${L3_CACHE_DIR}"
fi

# Ensure production Metal speed on macOS unless explicitly overridden.
if [ "${LOOM_OS}" = "Darwin" ] && [ -z "${MTL_DEBUG_LAYER:-}" ]; then
  export MTL_DEBUG_LAYER=0
fi

CMD=("${SERVER_BIN}")
if [ "${DUMMY}" -eq 1 ]; then
  CMD+=(--dummy-weights)
else
  CMD+=("${MODEL_DIR}")
fi
CMD+=(--host "${HOST}" --port "${PORT}" --draft-k "${DRAFT_K}")
[ -n "${QUANT}" ] && CMD+=(--quant "${QUANT}")
[ -n "${DFLASH2_DIR}" ] && CMD+=(--dflash2-dir "${DFLASH2_DIR}")
[ "${NO_WARMUP}" -eq 1 ] && CMD+=(--no-warmup)
[ -n "${SERVED_NAME}" ] && CMD+=(--served-model-name "${SERVED_NAME}")
[ -n "${API_KEY}" ] && CMD+=(--api-key "${API_KEY}")
[ -n "${VRAM_BUDGET}" ] && CMD+=(--vram-budget "${VRAM_BUDGET}")
[ -n "${RAM_BUDGET}" ] && CMD+=(--ram-budget "${RAM_BUDGET}")
[ -n "${CONFIG_FILE}" ] && CMD+=(--config "${CONFIG_FILE}")
[ -n "${DEVICE_ID}" ] && CMD+=(--device "${DEVICE_ID}")

if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

CLIENT_HOST="${HOST}"
if [ "${CLIENT_HOST}" = "0.0.0.0" ] || [ "${CLIENT_HOST}" = "::" ]; then
  CLIENT_HOST="127.0.0.1"
fi
BASE_URL="http://${CLIENT_HOST}:${PORT}"
KEY_HINT="${API_KEY:-loom}"

echo "=================================================================="
echo " LoomInfer API Server (${LOOM_OS} / ${MODEL_NAME})"
echo "   Base URL:     ${BASE_URL}"
echo "   OpenAI / Pi:  OPENAI_BASE_URL=${BASE_URL}/v1 OPENAI_API_KEY=${KEY_HINT}"
echo "   Codex CLI:    base_url=${BASE_URL}/v1  (Responses API: /v1/responses)"
echo "   Claude Code:  ANTHROPIC_BASE_URL=${BASE_URL} ANTHROPIC_API_KEY=${KEY_HINT}"
echo "=================================================================="

exec "${CMD[@]}"
