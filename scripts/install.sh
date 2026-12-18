#!/usr/bin/env bash
# LoomInfer Zero-Build Prebuilt Binary Installer (macOS Apple Silicon & Linux x86_64 CUDA 12 / CPU).
# Requires ZERO CMake, ZERO Rust, ZERO CUDA compiler — just curl/wget + tar + sha256.
#
# Quick install:
#   curl -fsSL https://raw.githubusercontent.com/xiaomin-D/LoomInfer/main/scripts/install.sh | bash
#
# Options:
#   --version <vX.Y.Z>   Install a specific release version (default: latest GitHub release)
#   --prefix <DIR>       Install directory (default: ~/.local/loominfer)
#   --bin-dir <DIR>      Symlink bin directory (default: ~/.local/bin; pass "" to skip symlinks)
#   --cuda               On Linux x86_64, force CUDA 12 package
#   --cpu                On Linux x86_64, force CPU-only package
#   --from-dir <DIR>     Install offline from a local dist/ directory containing tarball + SHA256SUMS.txt
#   --repo <OWNER/REPO>  GitHub repository (default: xiaomin-D/LoomInfer)
#   -h, --help           Show this help message
set -euo pipefail

REPO="${LOOM_REPO:-xiaomin-D/LoomInfer}"
VERSION="${LOOM_VERSION:-}"
PREFIX="${LOOM_INSTALL_DIR:-${HOME}/.local/loominfer}"
BIN_DIR="${LOOM_SYMLINK_DIR:-${HOME}/.local/bin}"
FORCE_CPU=0
FORCE_CUDA=0
FROM_DIR=""

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Installs prebuilt, self-contained LoomInfer binaries (loom-server, loom-verify)
with SHA-256 verification and zero build tools required.

Options:
  --version <vX.Y.Z>   Release tag to install (default: latest GitHub release)
  --prefix <DIR>       Installation prefix (default: ~/.local/loominfer)
  --bin-dir <DIR>      Directory for convenience symlinks (default: ~/.local/bin; empty to skip)
                       Existing commands are left untouched. Upgrades retain <prefix>/loom.toml.
  --cuda               Force CUDA 12 package on Linux x86_64
  --cpu                Force CPU-only package on Linux x86_64
  --from-dir <DIR>     Install offline from local directory with tarball + SHA256SUMS.txt
  --repo <OWNER/REPO>  GitHub repo slug (default: xiaomin-D/LoomInfer)
  -h, --help           Show this help message
EOF
}

require_arg() {
  if [ "$1" -lt 2 ]; then
    echo "[loom-install] ERROR: missing value for $2" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --version)
      require_arg $# "$1"
      VERSION="$2"
      shift 2
      ;;
    --prefix)
      require_arg $# "$1"
      PREFIX="$2"
      shift 2
      ;;
    --bin-dir)
      require_arg $# "$1"
      BIN_DIR="$2"
      shift 2
      ;;
    --cpu)
      FORCE_CPU=1
      shift
      ;;
    --cuda)
      FORCE_CUDA=1
      shift
      ;;
    --from-dir)
      require_arg $# "$1"
      FROM_DIR="$2"
      shift 2
      ;;
    --repo)
      require_arg $# "$1"
      REPO="$2"
      shift 2
      ;;
    *)
      echo "[loom-install] Unknown option: $1 (run --help for usage)" >&2
      exit 2
      ;;
  esac
done

if [ "${FORCE_CPU}" -eq 1 ] && [ "${FORCE_CUDA}" -eq 1 ]; then
  echo "[loom-install] ERROR: --cpu and --cuda are mutually exclusive." >&2
  exit 2
fi

normalize_path() {
  local raw="$1"
  if [ -z "${raw}" ]; then
    printf ''
    return 0
  fi
  case "${raw}" in
    /*) ;;
    *)  raw="$(pwd)/${raw}" ;;
  esac
  # Collapse '.', '..', and repeated slashes lexically without glob expansion so traversal cannot bypass prefix safety checks.
  local -a raw_parts=()
  local -a parts=()
  local seg
  IFS='/' read -r -a raw_parts <<< "${raw}" || true
  for seg in "${raw_parts[@]+"${raw_parts[@]}"}"; do
    case "${seg}" in
      ''|'.') ;;
      '..')
        if [ "${#parts[@]}" -gt 0 ]; then
          unset "parts[$((${#parts[@]} - 1))]"
          parts=("${parts[@]+"${parts[@]}"}")
        fi
        ;;
      *)
        parts+=("${seg}")
        ;;
    esac
  done
  local norm="/"
  if [ "${#parts[@]}" -gt 0 ]; then
    norm=""
    for seg in "${parts[@]}"; do
      norm="${norm}/${seg}"
    done
  fi
  if [ -d "${norm}" ]; then
    (cd "${norm}" && pwd -P)
    return 0
  fi
  local parent base
  parent="$(dirname "${norm}")"
  base="$(basename "${norm}")"
  if [ -d "${parent}" ]; then
    parent="$(cd "${parent}" && pwd -P)"
    if [ "${parent}" = "/" ]; then
      printf '/%s' "${base}"
    else
      printf '%s/%s' "${parent}" "${base}"
    fi
  else
    printf '%s' "${norm}"
  fi
}

PREFIX="$(normalize_path "${PREFIX}")"
if [ -n "${BIN_DIR}" ]; then
  BIN_DIR="$(normalize_path "${BIN_DIR}")"
fi

if [ -z "${PREFIX}" ]; then
  echo "[loom-install] ERROR: --prefix cannot be empty." >&2
  exit 2
fi
HOME_PHYS="$(normalize_path "${HOME}")"
case "${PREFIX}" in
  /|/usr|/usr/local|/opt|/tmp|/private/tmp|/var|/private/var|/etc|/private/etc|/bin|/sbin|"${HOME}"|"${HOME}/.local"|"${HOME_PHYS}"|"${HOME_PHYS}/.local")
    echo "[loom-install] ERROR: Refusing unsafe --prefix '${PREFIX}' (use a dedicated directory such as ~/.local/loominfer)." >&2
    exit 2
    ;;
esac

is_replaceable_existing_target() {
  local target="$1"
  local label="${2:-$1}"
  if [ -L "${target}" ] || { [ -e "${target}" ] && [ ! -d "${target}" ]; }; then
    echo "[loom-install] ERROR: --prefix '${label}' exists and is not a directory." >&2
    return 1
  fi
  if [ ! -d "${target}" ]; then
    echo "[loom-install] ERROR: Expected directory at '${label}'." >&2
    return 1
  fi
  local existing_entries
  if ! existing_entries="$(ls -A "${target}" 2>/dev/null)"; then
    echo "[loom-install] ERROR: Cannot inspect existing directory '${label}' (permission denied)." >&2
    return 1
  fi
  if [ -n "${existing_entries}" ]; then
    if [ ! -f "${target}/bin/loom-server" ] || [ ! -d "${target}/lib" ]; then
      echo "[loom-install] ERROR: Refusing to overwrite non-empty non-LoomInfer directory '${label}'." >&2
      echo "[loom-install]        Pass a dedicated directory (e.g. --prefix \"${label}/loominfer\")." >&2
      return 1
    fi
  fi
  return 0
}

validate_prefix_target() {
  if [ -L "${PREFIX}" ] || [ -e "${PREFIX}" ]; then
    if ! is_replaceable_existing_target "${PREFIX}" "${PREFIX}"; then
      exit 1
    fi
  fi
}
validate_prefix_target

has_nvidia_cuda_env() {
  command -v nvidia-smi >/dev/null 2>&1 \
    || [ -x /usr/lib/wsl/lib/nvidia-smi ] \
    || [ -e /dev/nvidia0 ] \
    || [ -f /usr/local/cuda/lib64/libcudart.so.12 ] \
    || compgen -G "/usr/local/cuda-12.*/lib64/libcudart.so.12" >/dev/null 2>&1
}

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "${OS_RAW}" in
  Darwin)
    case "${ARCH_RAW}" in
      arm64|aarch64) PLATFORM="macos-arm64" ;;
      *)
        echo "[loom-install] Unsupported macOS architecture: ${ARCH_RAW} (Apple Silicon arm64 required)" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "${ARCH_RAW}" in
      x86_64|amd64)
        if [ "${FORCE_CPU}" -eq 1 ]; then
          PLATFORM="linux-x86_64-cpu"
        elif [ "${FORCE_CUDA}" -eq 1 ]; then
          PLATFORM="linux-x86_64-cuda12"
        elif has_nvidia_cuda_env; then
          PLATFORM="linux-x86_64-cuda12"
        elif [ -n "${FROM_DIR}" ] && [ -d "${FROM_DIR}" ] \
          && [ -n "$(find "${FROM_DIR}" -maxdepth 1 -type f -name 'loominfer-*-linux-x86_64-cuda12.tar.gz' 2>/dev/null | head -n1)" ] \
          && [ -z "$(find "${FROM_DIR}" -maxdepth 1 -type f -name 'loominfer-*-linux-x86_64-cpu.tar.gz' 2>/dev/null | head -n1)" ]; then
          PLATFORM="linux-x86_64-cuda12"
        else
          PLATFORM="linux-x86_64-cpu"
          echo "[loom-install] No NVIDIA GPU detected; selecting CPU-only package (pass --cuda to force CUDA 12)."
        fi
        ;;
      *)
        echo "[loom-install] Unsupported Linux architecture: ${ARCH_RAW} (x86_64 required)" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "[loom-install] Unsupported OS: ${OS_RAW} (macOS arm64 and Linux/WSL2 x86_64 are supported)" >&2
    exit 1
    ;;
esac

fetch_file() {
  local url="$1" dst="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 "${url}" -o "${dst}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${dst}" "${url}"
  else
    echo "[loom-install] ERROR: Neither curl nor wget is installed." >&2
    exit 1
  fi
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "[loom-install] ERROR: Neither sha256sum nor shasum is installed." >&2
    exit 1
  fi
}

MV_USE_T=0
case "${OS_RAW}" in
  Linux*)
    MV_VER_STR="$(mv --version 2>/dev/null || true)"
    case "${MV_VER_STR}" in
      *[Gg][Nn][Uu]*) MV_USE_T=1 ;;
    esac
    ;;
esac

STAT_FMT_STYLE=""
probe_stat_style() {
  local out=""
  out="$(stat -c '%d:%i' / 2>/dev/null || true)"
  case "${out}" in
    ''|*[!0-9:]*|*:*:*|:*|*:) ;;
    *:*) STAT_FMT_STYLE="gnu"; return 0 ;;
  esac
  out="$(stat -f '%d:%i' / 2>/dev/null || true)"
  case "${out}" in
    ''|*[!0-9:]*|*:*:*|:*|*:) ;;
    *:*) STAT_FMT_STYLE="bsd"; return 0 ;;
  esac
  if [ -x /usr/bin/stat ]; then
    out="$(/usr/bin/stat -f '%d:%i' / 2>/dev/null || true)"
    case "${out}" in
      ''|*[!0-9:]*|*:*:*|:*|*:) ;;
      *:*) STAT_FMT_STYLE="darwin_usr"; return 0 ;;
    esac
    out="$(/usr/bin/stat -c '%d:%i' / 2>/dev/null || true)"
    case "${out}" in
      ''|*[!0-9:]*|*:*:*|:*|*:) ;;
      *:*) STAT_FMT_STYLE="linux_usr"; return 0 ;;
    esac
  fi
  return 0
}
probe_stat_style

stat_dev_ino() {
  local file="$1"
  shift
  case "${STAT_FMT_STYLE}" in
    gnu) stat "$@" -c '%d:%i' "${file}" ;;
    bsd) stat "$@" -f '%d:%i' "${file}" ;;
    darwin_usr) /usr/bin/stat "$@" -f '%d:%i' "${file}" ;;
    linux_usr) /usr/bin/stat "$@" -c '%d:%i' "${file}" ;;
    *) return 1 ;;
  esac
}

mv_no_nest() {
  if [ "${MV_USE_T}" -eq 1 ]; then
    mv -T "$1" "$2"
  else
    mv "$1" "$2"
  fi
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/loom_install_XXXXXX")"
LOCK_DIR=""
IN_LOCK_ACQUIRE=0
SIGNAL_EXIT_CODE=0
STAGE_DIR=""
STAGE_DEV_INO=""
BACKUP_DIR=""
BACKUP_RECOVERY_PATH=""
OLD_DEV_INO=""
INSTALL_SWAPPED=0
BACKUP_PRESERVED=0

restore_or_preserve_backup() {
  if [ "${INSTALL_SWAPPED}" -ne 0 ] || [ -z "${BACKUP_DIR}" ]; then
    return 0
  fi
  if [ -e "${BACKUP_DIR}/old" ] || [ -L "${BACKUP_DIR}/old" ]; then
    BACKUP_RECOVERY_PATH="${BACKUP_DIR}/old"
    if [ ! -e "${PREFIX}" ] && [ ! -L "${PREFIX}" ] && mv_no_nest "${BACKUP_DIR}/old" "${PREFIX}" >/dev/null 2>&1; then
      if [ ! -e "${BACKUP_DIR}/old" ] && [ ! -L "${BACKUP_DIR}/old" ] && { [ -e "${PREFIX}" ] || [ -L "${PREFIX}" ]; }; then
        if [ -n "${OLD_DEV_INO}" ]; then
          if [ "$(stat_dev_ino "${PREFIX}" 2>/dev/null || true)" = "${OLD_DEV_INO}" ]; then
            rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
            BACKUP_DIR=""
            BACKUP_RECOVERY_PATH=""
            return 0
          fi
        elif [ ! -e "${PREFIX}/old" ] && [ ! -L "${PREFIX}/old" ]; then
          rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
          BACKUP_DIR=""
          BACKUP_RECOVERY_PATH=""
          return 0
        fi
      fi
      # Detect BSD mv nesting into a concurrently recreated ${PREFIX}/old and rescue it back to ${BACKUP_DIR}/old.
      if [ ! -e "${BACKUP_DIR}/old" ] && [ ! -L "${BACKUP_DIR}/old" ] && { [ -e "${PREFIX}/old" ] || [ -L "${PREFIX}/old" ]; }; then
        if [ -z "${OLD_DEV_INO}" ] || [ "$(stat_dev_ino "${PREFIX}/old" 2>/dev/null || true)" = "${OLD_DEV_INO}" ]; then
          mv_no_nest "${PREFIX}/old" "${BACKUP_DIR}/old" >/dev/null 2>&1 || true
        fi
      fi
      # Verify where the preserved backup actually resides so manual recovery guidance is truthful.
      if [ -n "${OLD_DEV_INO}" ]; then
        if [ "$(stat_dev_ino "${BACKUP_DIR}/old" 2>/dev/null || true)" = "${OLD_DEV_INO}" ]; then
          BACKUP_RECOVERY_PATH="${BACKUP_DIR}/old"
        elif [ "$(stat_dev_ino "${BACKUP_DIR}/old/old" 2>/dev/null || true)" = "${OLD_DEV_INO}" ]; then
          BACKUP_RECOVERY_PATH="${BACKUP_DIR}/old/old"
        elif [ "$(stat_dev_ino "${PREFIX}/old" 2>/dev/null || true)" = "${OLD_DEV_INO}" ]; then
          BACKUP_RECOVERY_PATH="${PREFIX}/old"
          rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
        fi
      elif [ -e "${BACKUP_DIR}/old/old" ] || [ -L "${BACKUP_DIR}/old/old" ]; then
        BACKUP_RECOVERY_PATH="${BACKUP_DIR}/old/old"
      elif [ ! -e "${BACKUP_DIR}/old" ] && [ ! -L "${BACKUP_DIR}/old" ] && { [ -e "${PREFIX}/old" ] || [ -L "${PREFIX}/old" ]; }; then
        BACKUP_RECOVERY_PATH="${PREFIX}/old"
        rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
      fi
    fi
    BACKUP_PRESERVED=1
    return 1
  fi
  rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
  BACKUP_DIR=""
  BACKUP_RECOVERY_PATH=""
  return 0
}

cleanup() {
  if [ "${INSTALL_SWAPPED}" -eq 1 ]; then
    if [ -n "${BACKUP_DIR}" ] && [ -e "${BACKUP_DIR}" ]; then
      rm -rf "${BACKUP_DIR}" || true
    fi
  else
    if [ -n "${STAGE_DIR}" ] && [ -n "${STAGE_DEV_INO}" ] \
      && [ ! -e "${STAGE_DIR}/pkg" ] && [ ! -L "${STAGE_DIR}/pkg" ] \
      && { [ -e "${PREFIX}/pkg" ] || [ -L "${PREFIX}/pkg" ]; }; then
      if [ "$(stat_dev_ino "${PREFIX}/pkg" 2>/dev/null || true)" = "${STAGE_DEV_INO}" ]; then
        mv_no_nest "${PREFIX}/pkg" "${STAGE_DIR}/pkg" >/dev/null 2>&1 || true
      fi
    fi
    if [ -n "${BACKUP_DIR}" ] && [ -e "${BACKUP_DIR}" ]; then
      if [ "${BACKUP_PRESERVED}" -eq 1 ]; then
        :
      elif [ -e "${BACKUP_DIR}/old" ] || [ -L "${BACKUP_DIR}/old" ]; then
        if restore_or_preserve_backup; then
          echo "[loom-install] Previous installation restored to ${PREFIX}." >&2
        else
          echo "[loom-install] ERROR: Could not restore previous installation to ${PREFIX}; backup preserved at ${BACKUP_RECOVERY_PATH:-${BACKUP_DIR}/old} (manual recovery required)." >&2
        fi
      else
        rmdir "${BACKUP_DIR}" >/dev/null 2>&1 || true
      fi
    fi
  fi
  if [ -n "${STAGE_DIR}" ] && [ -e "${STAGE_DIR}" ]; then
    rm -rf "${STAGE_DIR}" || true
  fi
  if [ -n "${LOCK_DIR}" ] && [ -d "${LOCK_DIR}" ]; then
    rmdir "${LOCK_DIR}" >/dev/null 2>&1 || true
  fi
  if [ -n "${TMP_DIR}" ] && [ -d "${TMP_DIR}" ]; then
    rm -rf "${TMP_DIR}" || true
  fi
}
on_signal() {
  local sig_rc="$1"
  if [ "${IN_LOCK_ACQUIRE}" -eq 1 ]; then
    SIGNAL_EXIT_CODE="${sig_rc}"
    return 0
  fi
  exit "${sig_rc}"
}
trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

if [ -n "${FROM_DIR}" ]; then
  if [ ! -d "${FROM_DIR}" ]; then
    echo "[loom-install] ERROR: --from-dir does not exist: ${FROM_DIR}" >&2
    exit 1
  fi
  if [ -z "${VERSION}" ]; then
    MATCH="$(find "${FROM_DIR}" -maxdepth 1 -type f -name "loominfer-*-${PLATFORM}.tar.gz" | LC_ALL=C awk -v plat="${PLATFORM}" '
      function cmp_uint(a, b,   na, nb) {
        na = a; sub(/^0+/, "", na); if (na == "") na = "0"
        nb = b; sub(/^0+/, "", nb); if (nb == "") nb = "0"
        if (length(na) != length(nb)) return (length(na) > length(nb)) ? 1 : -1
        if (na == nb) return 0
        return (na > nb) ? 1 : -1
      }
      function parse_ver(path, out,   base, suf, ver, clean, dash, plus, n, p) {
        base = path
        sub(/^.*\//, "", base)
        ver = base
        sub(/^loominfer-/, "", ver)
        suf = "-" plat ".tar.gz"
        if (length(ver) > length(suf) && substr(ver, length(ver) - length(suf) + 1) == suf) {
          ver = substr(ver, 1, length(ver) - length(suf))
        }
        clean = ver
        sub(/^[vV]/, "", clean)
        plus = index(clean, "+")
        if (plus > 0) clean = substr(clean, 1, plus - 1)
        out["pre"] = ""
        out["has_pre"] = 0
        dash = index(clean, "-")
        if (dash > 0) {
          out["pre"] = substr(clean, dash + 1)
          clean = substr(clean, 1, dash - 1)
          out["has_pre"] = 1
        }
        n = split(clean, p, ".")
        if (n >= 1 && n <= 3 && p[1] ~ /^[0-9]+$/ && (n < 2 || p[2] ~ /^[0-9]+$/) && (n < 3 || p[3] ~ /^[0-9]+$/)) {
          out["valid"] = 1
          out["maj"] = p[1]
          out["min"] = (n >= 2) ? p[2] : "0"
          out["pat"] = (n >= 3) ? p[3] : "0"
        } else {
          out["valid"] = 0
          out["maj"] = "0"
          out["min"] = "0"
          out["pat"] = "0"
        }
      }
      function cmp_semver(path_a, path_b,   a, b, c, na, nb, pa, pb, m, i, ia, ib, numa, numb) {
        split("", a)
        split("", b)
        parse_ver(path_a, a)
        parse_ver(path_b, b)
        if (a["valid"] != b["valid"]) return (a["valid"] > b["valid"]) ? 1 : -1
        if (a["valid"] == 1) {
          c = cmp_uint(a["maj"], b["maj"]); if (c != 0) return c
          c = cmp_uint(a["min"], b["min"]); if (c != 0) return c
          c = cmp_uint(a["pat"], b["pat"]); if (c != 0) return c
          if (a["has_pre"] != b["has_pre"]) return (a["has_pre"] < b["has_pre"]) ? 1 : -1
          if (a["has_pre"] == 1) {
            na = split(a["pre"], pa, ".")
            nb = split(b["pre"], pb, ".")
            m = (na < nb) ? na : nb
            for (i = 1; i <= m; i++) {
              ia = pa[i]; ib = pb[i]
              if (ia == ib) continue
              numa = (ia ~ /^[0-9]+$/)
              numb = (ib ~ /^[0-9]+$/)
              if (numa && numb) {
                c = cmp_uint(ia, ib)
                if (c != 0) return c
              } else if (numa != numb) {
                return numa ? -1 : 1
              } else {
                return (ia > ib) ? 1 : -1
              }
            }
            if (na != nb) return (na > nb) ? 1 : -1
          }
        }
        return (path_a > path_b) ? 1 : ((path_a < path_b) ? -1 : 0)
      }
      {
        if (best == "" || cmp_semver($0, best) > 0) best = $0
      }
      END {
        if (best != "") print best
      }
    ' || true)"
    if [ -z "${MATCH}" ]; then
      echo "[loom-install] ERROR: No loominfer-*-${PLATFORM}.tar.gz found in ${FROM_DIR}" >&2
      exit 1
    fi
    TARBALL="$(basename "${MATCH}")"
    VERSION="${TARBALL#loominfer-}"
    VERSION="${VERSION%-"${PLATFORM}".tar.gz}"
  else
    TARBALL="loominfer-${VERSION}-${PLATFORM}.tar.gz"
  fi
  SRC_TAR="${FROM_DIR}/${TARBALL}"
  SRC_SUMS="${FROM_DIR}/SHA256SUMS.txt"
  if [ ! -f "${SRC_TAR}" ]; then
    echo "[loom-install] ERROR: Missing tarball: ${SRC_TAR}" >&2
    exit 1
  fi
  if [ ! -f "${SRC_SUMS}" ]; then
    echo "[loom-install] ERROR: Missing checksum file: ${SRC_SUMS}" >&2
    exit 1
  fi
  cp "${SRC_TAR}" "${TMP_DIR}/${TARBALL}"
  cp "${SRC_SUMS}" "${TMP_DIR}/SHA256SUMS.txt"
else
  if [ -z "${VERSION}" ]; then
    echo "[loom-install] Resolving latest release for ${REPO}..."
    if command -v curl >/dev/null 2>&1; then
      FINAL_URL="$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)"
      case "${FINAL_URL}" in
        */releases/tag/*) VERSION="${FINAL_URL##*/releases/tag/}" ;;
      esac
    fi
    if [ -z "${VERSION}" ]; then
      API_JSON="${TMP_DIR}/latest.json"
      fetch_file "https://api.github.com/repos/${REPO}/releases/latest" "${API_JSON}"
      VERSION="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "${API_JSON}" | head -n1)"
    fi
    if [ -z "${VERSION}" ]; then
      echo "[loom-install] ERROR: Could not resolve latest release tag; pass --version vX.Y.Z" >&2
      exit 1
    fi
  fi
  TARBALL="loominfer-${VERSION}-${PLATFORM}.tar.gz"
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
  echo "[loom-install] Downloading ${TARBALL} (${VERSION})..."
  fetch_file "${BASE_URL}/${TARBALL}" "${TMP_DIR}/${TARBALL}"
  fetch_file "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt"
fi

EXPECTED_SUM="$(awk -v f="${TARBALL}" '{gsub(/\r$/, ""); n=$2; sub(/^(\*|\.\/)/, "", n); if (n == f) {print $1; exit}}' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "${EXPECTED_SUM}" ]; then
  echo "[loom-install] ERROR: No SHA-256 entry for ${TARBALL} in SHA256SUMS.txt" >&2
  exit 1
fi
ACTUAL_SUM="$(sha256_file "${TMP_DIR}/${TARBALL}")"
if [ "${ACTUAL_SUM}" != "${EXPECTED_SUM}" ]; then
  echo "[loom-install] ERROR: SHA-256 verification FAILED for ${TARBALL}!" >&2
  echo "[loom-install]   Expected: ${EXPECTED_SUM}" >&2
  echo "[loom-install]   Actual:   ${ACTUAL_SUM}" >&2
  exit 1
fi
echo "[loom-install] SHA-256 verified OK (${ACTUAL_SUM:0:16}...)"

PKG_NAME="loominfer-${VERSION}-${PLATFORM}"
tar -xzf "${TMP_DIR}/${TARBALL}" -C "${TMP_DIR}"
if [ ! -x "${TMP_DIR}/${PKG_NAME}/bin/loom-server" ]; then
  echo "[loom-install] ERROR: Unexpected archive layout (missing ${PKG_NAME}/bin/loom-server)" >&2
  exit 1
fi

PREFIX="${PREFIX%/}"
if [ -z "${PREFIX}" ] || [ "${PREFIX}" = "/" ]; then
  echo "[loom-install] ERROR: Refusing unsafe --prefix: '${PREFIX:-/}'" >&2
  exit 1
fi
PREFIX_PARENT="$(dirname "${PREFIX}")"
PREFIX_BASE="$(basename "${PREFIX}")"
mkdir -p "${PREFIX_PARENT}"

# Serialize same-prefix installations via an atomic sibling lockdir, stage on the target
# filesystem before touching any existing installation, and verify destination inode/layout
# after swap and rollback so concurrent target recreation cannot nest pkg/old silently.
CANDIDATE_LOCK="${PREFIX_PARENT}/.${PREFIX_BASE}.loom-install.lock"
LOCK_ACQUIRED=0
IN_LOCK_ACQUIRE=1
if [ "${SIGNAL_EXIT_CODE}" -eq 0 ] && mkdir "${CANDIDATE_LOCK}" 2>/dev/null; then
  LOCK_DIR="${CANDIDATE_LOCK}"
  LOCK_ACQUIRED=1
fi
IN_LOCK_ACQUIRE=0
if [ "${SIGNAL_EXIT_CODE}" -ne 0 ]; then
  exit "${SIGNAL_EXIT_CODE}"
fi
if [ "${LOCK_ACQUIRED}" -ne 1 ]; then
  if [ -e "${CANDIDATE_LOCK}" ] || [ -L "${CANDIDATE_LOCK}" ]; then
    echo "[loom-install] ERROR: Another Loom installation is in progress for ${PREFIX} (lock exists: ${CANDIDATE_LOCK})." >&2
    exit 1
  else
    echo "[loom-install] ERROR: Cannot create install lock in ${PREFIX_PARENT} (check directory permissions)." >&2
    exit 1
  fi
fi
validate_prefix_target

STAGE_DIR="$(mktemp -d "${PREFIX_PARENT}/.${PREFIX_BASE}.stage.XXXXXX")"
mv "${TMP_DIR}/${PKG_NAME}" "${STAGE_DIR}/pkg"
STAGE_DEV_INO="$(stat_dev_ino "${STAGE_DIR}/pkg" 2>/dev/null || true)"

# Re-check ${PREFIX} after staging finishes (closes the cross-filesystem staging window).
validate_prefix_target

CONFIG_TARGET_ID=""
if [ -L "${PREFIX}/loom.toml" ]; then
  CONFIG_TARGET_ID="$(stat_dev_ino "${PREFIX}/loom.toml" -L 2>/dev/null || true)"
fi

if [ -e "${PREFIX}" ] || [ -L "${PREFIX}" ]; then
  BACKUP_DIR="$(mktemp -d "${PREFIX_PARENT}/.${PREFIX_BASE}.backup.XXXXXX")"
  OLD_DEV_INO="$(stat_dev_ino "${PREFIX}" 2>/dev/null || true)"
  mv_no_nest "${PREFIX}" "${BACKUP_DIR}/old"
  OLD_DEV_INO="$(stat_dev_ino "${BACKUP_DIR}/old" 2>/dev/null || true)"
  # Verify the isolated backup itself before replacing or deleting it so even a sub-millisecond
  # race between validate_prefix_target and mv_no_nest can never discard unexpected user content.
  if ! is_replaceable_existing_target "${BACKUP_DIR}/old" "${PREFIX}"; then
    if restore_or_preserve_backup; then
      echo "[loom-install] ERROR: Unexpected non-Loom content appeared at ${PREFIX} before swap; original target restored intact." >&2
    else
      echo "[loom-install] ERROR: Unexpected non-Loom content moved from ${PREFIX} could not be restored; preserved intact at ${BACKUP_RECOVERY_PATH:-${BACKUP_DIR}/old} (manual recovery required)." >&2
    fi
    exit 1
  fi
fi

# Carry the user's configuration into the staged package. Keep the original
# in the backup until the swap succeeds so cleanup can roll back any failure.
if [ -n "${BACKUP_DIR}" ]; then
  old_config="${BACKUP_DIR}/old/loom.toml"
  new_config="${STAGE_DIR}/pkg/loom.toml"
  if [ -L "${old_config}" ]; then
    # The old prefix is now absent. Probe the link at the same directory depth
    # as the final install so relative paths still resolve against the same parent.
    probe="${STAGE_DIR}/loom.toml"
    if [ -z "${CONFIG_TARGET_ID}" ] || ! cp -pP "${old_config}" "${probe}" \
      || [ ! -f "${probe}" ] || [ "$(stat_dev_ino "${probe}" -L 2>/dev/null || true)" != "${CONFIG_TARGET_ID}" ]; then
      echo "[loom-install] ERROR: Cannot preserve linked loom.toml. Point it to a file outside ${PREFIX} and retry." >&2
      exit 1
    fi
  fi
  if [ -e "${old_config}" ] || [ -L "${old_config}" ]; then
    if { [ ! -f "${old_config}" ] && [ ! -L "${old_config}" ]; } \
      || [ -e "${new_config}" ] || [ -L "${new_config}" ] \
      || ! cp -pP "${old_config}" "${new_config}"; then
      echo "[loom-install] ERROR: Cannot preserve ${PREFIX}/loom.toml. Aborting upgrade." >&2
      exit 1
    fi
  fi
fi

SWAP_OK=0
if [ ! -e "${PREFIX}" ] && [ ! -L "${PREFIX}" ]; then
  if mv_no_nest "${STAGE_DIR}/pkg" "${PREFIX}"; then
    if [ ! -e "${STAGE_DIR}/pkg" ] && [ ! -L "${STAGE_DIR}/pkg" ] \
      && [ ! -e "${PREFIX}/pkg" ] && [ ! -L "${PREFIX}/pkg" ] \
      && [ -x "${PREFIX}/bin/loom-server" ] \
      && { [ -z "${STAGE_DEV_INO}" ] || [ "$(stat_dev_ino "${PREFIX}" 2>/dev/null || true)" = "${STAGE_DEV_INO}" ]; }; then
      SWAP_OK=1
    elif [ ! -e "${STAGE_DIR}/pkg" ] && [ ! -L "${STAGE_DIR}/pkg" ] \
      && { [ -e "${PREFIX}/pkg" ] || [ -L "${PREFIX}/pkg" ]; } \
      && { [ -z "${STAGE_DEV_INO}" ] || [ "$(stat_dev_ino "${PREFIX}/pkg" 2>/dev/null || true)" = "${STAGE_DEV_INO}" ]; }; then
      # Rescue nested BSD mv payload out of concurrently recreated ${PREFIX}.
      mv_no_nest "${PREFIX}/pkg" "${STAGE_DIR}/pkg" >/dev/null 2>&1 || true
    fi
  fi
fi

if [ "${SWAP_OK}" -ne 1 ]; then
  if [ -n "${BACKUP_DIR}" ] && { [ -e "${BACKUP_DIR}/old" ] || [ -L "${BACKUP_DIR}/old" ]; }; then
    if restore_or_preserve_backup; then
      echo "[loom-install] ERROR: Failed to install staged package into ${PREFIX}; previous installation restored." >&2
    else
      echo "[loom-install] ERROR: Failed to install staged package into ${PREFIX} and could not restore previous installation; backup preserved at ${BACKUP_RECOVERY_PATH:-${BACKUP_DIR}/old} (manual recovery required)." >&2
    fi
  else
    echo "[loom-install] ERROR: Failed to install staged package into ${PREFIX} (destination occupied or move failed)." >&2
  fi
  exit 1
fi
INSTALL_SWAPPED=1
if [ -n "${BACKUP_DIR}" ] && [ -e "${BACKUP_DIR}" ]; then
  rm -rf "${BACKUP_DIR}"
  BACKUP_DIR=""
fi
rm -rf "${STAGE_DIR}"
STAGE_DIR=""

CREATED_SYMLINKS=0
if [ -n "${BIN_DIR}" ]; then
  mkdir -p "${BIN_DIR}"
  BIN_DIR_PHYS="$(cd "${BIN_DIR}" && pwd -P)"
  PREFIX_BIN_PHYS="$(cd "${PREFIX}/bin" && pwd -P)"
  if [ "${BIN_DIR_PHYS}" != "${PREFIX_BIN_PHYS}" ]; then
    CREATED_SYMLINKS=1
    for command_name in loom-server loom-verify; do
      target="${PREFIX}/bin/${command_name}"
      link="${BIN_DIR}/${command_name}"
      if [ -L "${link}" ] && [ "${link}" -ef "${target}" ]; then
        continue
      fi
      if [ -e "${link}" ] || [ -L "${link}" ] || ! ln -s "${target}" "${link}"; then
        echo "[loom-install] WARNING: Skipped ${link}. Run ${target} directly or choose another --bin-dir." >&2
        CREATED_SYMLINKS=0
      fi
    done
  fi
fi

echo ""
echo "=================================================================="
echo " LoomInfer ${VERSION} (${PLATFORM}) installed to ${PREFIX}"
echo "=================================================================="
echo "  Server:  ${PREFIX}/bin/loom-server"
echo "  Verify:  ${PREFIX}/bin/loom-verify"
echo "  Config:  ${PREFIX}/loom.toml.example"
if [ "${CREATED_SYMLINKS}" -eq 1 ]; then
  echo "  Links:   ${BIN_DIR}/loom-server, ${BIN_DIR}/loom-verify"
  case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *) echo "  PATH:    export PATH=\"${BIN_DIR}:\${PATH}\"" ;;
  esac
elif [ -n "${BIN_DIR}" ]; then
  case ":${PATH}:" in
    *":${PREFIX}/bin:"*) ;;
    *) echo "  PATH:    export PATH=\"${PREFIX}/bin:\${PATH}\"" ;;
  esac
fi
if [ "${PLATFORM}" = "linux-x86_64-cuda12" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 && [ ! -x /usr/lib/wsl/lib/nvidia-smi ]; then
    echo "  Note:    nvidia-smi not detected; ensure NVIDIA Driver + CUDA 12 runtime libs are installed."
  fi
fi
echo ""
echo "Quick Start (zero build tools, zero LD_LIBRARY_PATH / DYLD_LIBRARY_PATH):"
echo "  ${PREFIX}/bin/loom-server --dummy-weights --port 8080"
echo "  ${PREFIX}/bin/loom-server /path/to/model --port 8080"
echo "  ${PREFIX}/bin/loom-verify --model-dir /path/to/model --steps 32 --verify-spec-exact"
