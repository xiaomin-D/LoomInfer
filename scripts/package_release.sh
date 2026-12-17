#!/usr/bin/env bash
# Build & package a self-contained, relocatable LoomInfer binary release tarball.
#
# Output:
#   dist/loominfer-<ver>-macos-arm64.tar.gz          (macOS Apple Silicon Metal 4)
#   dist/loominfer-<ver>-linux-x86_64-cuda12.tar.gz  (Linux / WSL2 NVIDIA CUDA 12)
#   dist/loominfer-<ver>-linux-x86_64-cpu.tar.gz     (Linux x86_64 CPU-only)
#   dist/SHA256SUMS.txt
#
# Users can extract the tarball to ANY directory and run `./bin/loom-server <model>`
# with ZERO DYLD_LIBRARY_PATH / LD_LIBRARY_PATH and ZERO CMake / Rust / CUDA build tools.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

usage() {
  cat <<'EOF'
Usage: ./scripts/package_release.sh [OPTIONS]

Options:
  --version <vX.Y.Z>      Release version tag (default: v<Cargo.toml version>)
  --output-dir <DIR>      Output directory for tarball & SHA256SUMS.txt (default: dist/)
  --build-dir <DIR>       CMake build directory (default: dedicated build_release* dir)
  --variant <NAME>        Override platform variant (e.g. macos-arm64, linux-x86_64-cuda12)
  --cpu                   Build CPU-only Linux package (-DLOOM_ENABLE_CUDA=OFF)
  --native-cpu            Enable host-specific -march=native / AVX-512 (default: portable x86_64)
  --no-build              Package existing build artifacts without running CMake/Cargo
  --skip-self-test        Skip running --version on staged binaries
  --allow-missing-cuda-driver  Allow libcuda.so.1 missing in ldd (GPU-less CI runners only)
  -h, --help              Show this help message
EOF
}

VERSION=""
OUT_DIR="${LOOM_ROOT}/dist"
BUILD_DIR_ARG=""
VARIANT_OVERRIDE=""
FORCE_CPU=0
NATIVE_CPU=0
DO_BUILD=1
SELF_TEST=1
ALLOW_MISSING_CUDA_DRV=0

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --version)
      VERSION="${2:?missing value for --version}"
      shift 2
      ;;
    --output-dir)
      OUT_DIR="${2:?missing value for --output-dir}"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR_ARG="${2:?missing value for --build-dir}"
      shift 2
      ;;
    --variant)
      VARIANT_OVERRIDE="${2:?missing value for --variant}"
      shift 2
      ;;
    --cpu)
      FORCE_CPU=1
      shift
      ;;
    --native-cpu)
      NATIVE_CPU=1
      shift
      ;;
    --no-build)
      DO_BUILD=0
      shift
      ;;
    --skip-self-test)
      SELF_TEST=0
      shift
      ;;
    --allow-missing-cuda-driver)
      ALLOW_MISSING_CUDA_DRV=1
      shift
      ;;
    *)
      echo "[package] Unknown option: $1 (run --help for usage)" >&2
      exit 2
      ;;
  esac
done

if [ "${LOOM_OS}" = "Darwin" ] && [ "${FORCE_CPU}" -eq 1 ]; then
  echo "[package] ERROR: --cpu is only supported on Linux (macOS builds use Apple Silicon Metal)." >&2
  exit 2
fi

MACOS_DEPLOY_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

if [ -n "${BUILD_DIR_ARG}" ]; then
  case "${BUILD_DIR_ARG}" in
    /*) BUILD_ABS="${BUILD_DIR_ARG}" ;;
    *)  BUILD_ABS="${LOOM_ROOT}/${BUILD_DIR_ARG}" ;;
  esac
elif [ "${LOOM_OS}" = "Darwin" ]; then
  if [ "${DO_BUILD}" -eq 0 ] && [ ! -f "${LOOM_ROOT}/build_release_mac/libloom_runner.dylib" ]; then
    BUILD_ABS="${LOOM_BUILD_ABS}"
  else
    BUILD_ABS="${LOOM_ROOT}/build_release_mac"
  fi
elif [ "${FORCE_CPU}" -eq 1 ]; then
  BUILD_ABS="${LOOM_ROOT}/build_release_cpu"
elif [ "${NATIVE_CPU}" -eq 1 ]; then
  BUILD_ABS="${LOOM_ROOT}/build_release_native"
else
  if [ "${DO_BUILD}" -eq 0 ] && [ ! -f "${LOOM_ROOT}/build_release/libloom_runner.so" ]; then
    BUILD_ABS="${LOOM_BUILD_ABS}"
  else
    BUILD_ABS="${LOOM_ROOT}/build_release"
  fi
fi

RAW_VER="$(awk -F'"' '/^version[[:space:]]*=/ {print $2; exit}' "${LOOM_ROOT}/Cargo.toml")"
CMAKE_VER="$(awk '/project\([^)]*VERSION[[:space:]]+[0-9]/ {for (i=1;i<=NF;i++) if ($i=="VERSION") {print $(i+1); exit}}' "${LOOM_ROOT}/CMakeLists.txt")"
if [ -z "${VERSION}" ]; then
  if [ -z "${RAW_VER}" ]; then
    echo "[package] Could not detect version from Cargo.toml; pass --version vX.Y.Z" >&2
    exit 1
  fi
  VERSION="v${RAW_VER}"
fi

# For release semver tags (vX.Y.Z without dev/test prerelease suffix), verify package version
# matches both Cargo.toml and CMakeLists.txt so stale --no-build binaries cannot ship mislabeled.
STRICT_RELEASE_VER=0
if [[ "${VERSION}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
  STRICT_RELEASE_VER=1
  EXPECTED_VER="${BASH_REMATCH[1]}"
  if [ -n "${RAW_VER}" ] && [ "${RAW_VER}" != "${EXPECTED_VER}" ]; then
    echo "[package] ERROR: --version ${VERSION} does not match Cargo.toml version ${RAW_VER}" >&2
    exit 1
  fi
  if [ -n "${CMAKE_VER}" ] && [ "${CMAKE_VER}" != "${EXPECTED_VER}" ]; then
    echo "[package] ERROR: --version ${VERSION} does not match CMakeLists.txt version ${CMAKE_VER}" >&2
    exit 1
  fi
fi

for req_file in \
  "${LOOM_ROOT}/loom.toml.example" \
  "${LOOM_ROOT}/README.md" \
  "${LOOM_ROOT}/LICENSE" \
  "${LOOM_ROOT}/docs/ARCHITECTURE.md" \
  "${LOOM_ROOT}/docs/BENCHMARKS.md" \
  "${LOOM_ROOT}/docs/CLI_AND_API.md" \
  "${LOOM_ROOT}/docs/PRECISION.md" \
  "${LOOM_ROOT}/docs/TUNING.md" \
  "${LOOM_ROOT}/docs/ROADMAP.md" \
  "${LOOM_ROOT}/assets/loom-benchmarks.svg" \
  "${LOOM_ROOT}/scripts/_env.sh" \
  "${LOOM_ROOT}/scripts/serve.sh" \
  "${LOOM_ROOT}/scripts/bench.sh" \
  "${LOOM_ROOT}/scripts/doctor.sh" \
  "${LOOM_ROOT}/scripts/smoke_api.sh"; do
  if [ ! -f "${req_file}" ]; then
    echo "[package] ERROR: Required release file missing: ${req_file}" >&2
    exit 1
  fi
done

LIB_EXT="so"
[ "${LOOM_OS}" = "Darwin" ] && LIB_EXT="dylib"

PKG_CARGO_TARGET="${LOOM_ROOT}/target/pkg"
SERVER_SRC_BIN="${LOOM_ROOT}/target/release/loom-server"

if [ "${DO_BUILD}" -eq 1 ]; then
  echo "[package] Building C++/GPU runtime in ${BUILD_ABS}..."
  if [ "${LOOM_OS}" != "Darwin" ] && ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
  CMAKE_FLAGS=(-DCMAKE_BUILD_TYPE=Release)
  if [ "${LOOM_OS}" = "Darwin" ]; then
    CMAKE_FLAGS+=(-DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOS_DEPLOY_TARGET}")
  fi
  if [ ! -f "${BUILD_ABS}/CMakeCache.txt" ] && command -v ninja >/dev/null 2>&1; then
    CMAKE_FLAGS+=(-G Ninja)
  fi
  if [ "${LOOM_OS}" != "Darwin" ]; then
    if [ "${FORCE_CPU}" -eq 1 ]; then
      CMAKE_FLAGS+=(-DLOOM_ENABLE_CUDA=OFF)
    elif command -v nvcc >/dev/null 2>&1; then
      CMAKE_FLAGS+=(-DLOOM_ENABLE_CUDA=ON)
    else
      CMAKE_FLAGS+=(-DLOOM_ENABLE_CUDA=OFF)
    fi
    if [ "${NATIVE_CPU}" -eq 1 ]; then
      CMAKE_FLAGS+=(-DLOOM_NATIVE_CPU=ON -DLOOM_ENABLE_AVX512_RUNTIME_DISPATCH=ON)
    else
      CMAKE_FLAGS+=(-DLOOM_NATIVE_CPU=OFF -DLOOM_ENABLE_AVX512_RUNTIME_DISPATCH=ON)
    fi
  fi
  cmake -S "${LOOM_ROOT}" -B "${BUILD_ABS}" "${CMAKE_FLAGS[@]}"
  cmake --build "${BUILD_ABS}" -j "${LOOM_JOBS}"

  RELEASE_RPATH_MODE="1"
  if [ "${LOOM_OS}" != "Darwin" ]; then
    cuda_dyn="$(readelf -d "${BUILD_ABS}/libloom_cuda_ops.so" 2>/dev/null || true)"
    if grep -qE 'libcudart\.so|libcuda\.so' <<< "${cuda_dyn}"; then
      RELEASE_RPATH_MODE="cuda"
    else
      RELEASE_RPATH_MODE="cpu"
    fi
  fi

  echo "[package] Building relocatable pure-Rust loom-server (LOOM_RELEASE_RPATH=${RELEASE_RPATH_MODE})..."
  MACOSX_DEPLOYMENT_TARGET="${MACOS_DEPLOY_TARGET}" \
  LOOM_BUILD_DIR="${BUILD_ABS}" \
  LOOM_ENGINE_LIB_DIR="${BUILD_ABS}" \
  LOOM_RELEASE_RPATH="${RELEASE_RPATH_MODE}" \
  CARGO_TARGET_DIR="${PKG_CARGO_TARGET}" \
  RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-D warnings" \
    cargo build --release --bin loom-server --manifest-path "${LOOM_ROOT}/Cargo.toml"
  SERVER_SRC_BIN="${PKG_CARGO_TARGET}/release/loom-server"
elif [ -x "${PKG_CARGO_TARGET}/release/loom-server" ]; then
  SERVER_SRC_BIN="${PKG_CARGO_TARGET}/release/loom-server"
fi

VERIFY_SRC_BIN="${BUILD_ABS}/loom-verify"
for f in \
  "${SERVER_SRC_BIN}" \
  "${VERIFY_SRC_BIN}" \
  "${BUILD_ABS}/libloom_runner.${LIB_EXT}" \
  "${BUILD_ABS}/libloom_cuda_ops.${LIB_EXT}" \
  "${BUILD_ABS}/libloom_cpu_ops.${LIB_EXT}"; do
  if [ ! -f "${f}" ]; then
    echo "[package] ERROR: Missing build artifact: ${f}" >&2
    exit 1
  fi
done

ARCH="$(uname -m)"
case "${ARCH}" in
  aarch64|arm64) ARCH_NORM="arm64" ;;
  x86_64|amd64)  ARCH_NORM="x86_64" ;;
  *)             ARCH_NORM="${ARCH}" ;;
esac

if [ -n "${VARIANT_OVERRIDE}" ]; then
  PLATFORM="${VARIANT_OVERRIDE}"
elif [ "${LOOM_OS}" = "Darwin" ]; then
  PLATFORM="macos-${ARCH_NORM}"
else
  cuda_dyn="$(readelf -d "${BUILD_ABS}/libloom_cuda_ops.so" 2>/dev/null || true)"
  if grep -qE 'libcudart\.so|libcuda\.so' <<< "${cuda_dyn}"; then
    PLATFORM="linux-${ARCH_NORM}-cuda12"
  else
    PLATFORM="linux-${ARCH_NORM}-cpu"
  fi
fi

PKG_NAME="loominfer-${VERSION}-${PLATFORM}"
TARBALL="${PKG_NAME}.tar.gz"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/loom_stage_XXXXXX")"
trap 'rm -rf "${STAGE_ROOT}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

PKG_DIR="${STAGE_ROOT}/${PKG_NAME}"
mkdir -p "${PKG_DIR}/bin" "${PKG_DIR}/lib" "${PKG_DIR}/scripts"
chmod 755 "${PKG_DIR}" "${PKG_DIR}/bin" "${PKG_DIR}/lib" "${PKG_DIR}/scripts"

cp "${SERVER_SRC_BIN}" "${PKG_DIR}/bin/loom-server"
cp "${VERIFY_SRC_BIN}" "${PKG_DIR}/bin/loom-verify"
chmod 755 "${PKG_DIR}/bin/loom-server" "${PKG_DIR}/bin/loom-verify"

cp "${BUILD_ABS}/libloom_runner.${LIB_EXT}" "${PKG_DIR}/lib/libloom_runner.${LIB_EXT}"
cp "${BUILD_ABS}/libloom_cuda_ops.${LIB_EXT}" "${PKG_DIR}/lib/libloom_cuda_ops.${LIB_EXT}"
cp "${BUILD_ABS}/libloom_cpu_ops.${LIB_EXT}" "${PKG_DIR}/lib/libloom_cpu_ops.${LIB_EXT}"
chmod 755 "${PKG_DIR}/lib/"*".${LIB_EXT}"

for script_name in \
  _env.sh \
  serve.sh \
  bench.sh \
  doctor.sh \
  smoke_api.sh; do
  cp "${LOOM_ROOT}/scripts/${script_name}" "${PKG_DIR}/scripts/${script_name}"
  chmod 755 "${PKG_DIR}/scripts/${script_name}"
done
cp "${LOOM_ROOT}/loom.toml.example" "${PKG_DIR}/loom.toml.example"
cp "${LOOM_ROOT}/README.md" "${PKG_DIR}/README.md"
cp "${LOOM_ROOT}/LICENSE" "${PKG_DIR}/LICENSE"
for opt_root_doc in README_zh.md CONTRIBUTING.md AGENTS.md; do
  if [ -f "${LOOM_ROOT}/${opt_root_doc}" ]; then
    cp "${LOOM_ROOT}/${opt_root_doc}" "${PKG_DIR}/${opt_root_doc}"
    chmod 644 "${PKG_DIR}/${opt_root_doc}"
  fi
done

# Explicit public docs allowlist (never glob docs/ and never bundle private docs or internal guides).
mkdir -p "${PKG_DIR}/docs"
chmod 755 "${PKG_DIR}/docs"
for pub_doc in \
  ARCHITECTURE.md \
  BENCHMARKS.md \
  CLI_AND_API.md \
  PRECISION.md \
  TUNING.md \
  ROADMAP.md; do
  cp "${LOOM_ROOT}/docs/${pub_doc}" "${PKG_DIR}/docs/${pub_doc}"
  chmod 644 "${PKG_DIR}/docs/${pub_doc}"
done
for opt_pub_doc in \
  README.md \
  REQUEST_FLOW.md \
  FIRST_REQUEST.md \
  PROJECT_OVERVIEW.md; do
  if [ -f "${LOOM_ROOT}/docs/${opt_pub_doc}" ]; then
    cp "${LOOM_ROOT}/docs/${opt_pub_doc}" "${PKG_DIR}/docs/${opt_pub_doc}"
    chmod 644 "${PKG_DIR}/docs/${opt_pub_doc}"
  fi
done

# Explicit visual assets allowlist (never glob assets/ and never bundle private or unapproved files).
mkdir -p "${PKG_DIR}/assets"
chmod 755 "${PKG_DIR}/assets"
cp "${LOOM_ROOT}/assets/loom-benchmarks.svg" "${PKG_DIR}/assets/loom-benchmarks.svg"
chmod 644 "${PKG_DIR}/assets/loom-benchmarks.svg"
for opt_asset in \
  loom-benchmarks-dark.svg \
  loom-shuttle.svg \
  loom-shuttle-dark.svg \
  loom-hero.svg \
  loom-hero-dark.svg \
  loom-logo.svg \
  loom-cover.png \
  loom-architecture.svg \
  loom-request-flow.svg; do
  if [ -f "${LOOM_ROOT}/assets/${opt_asset}" ]; then
    cp "${LOOM_ROOT}/assets/${opt_asset}" "${PKG_DIR}/assets/${opt_asset}"
    chmod 644 "${PKG_DIR}/assets/${opt_asset}"
  fi
done

# Fail fast if any macOS metadata / AppleDouble file ever slipped into the staging tree.
forbidden_staged="$(find "${PKG_DIR}" \( -name '._*' -o -name '.DS_Store' \) -print)"
if [ -n "${forbidden_staged}" ]; then
  echo "[package] ERROR: Forbidden file(s) present in staging directory:" >&2
  printf '%s\n' "${forbidden_staged}" >&2
  exit 1
fi

# Verify ALL relative markdown/HTML/reference-style links (including docs/*.md and assets/*)
# across all staged top-level *.md (README.md, README_zh.md, CONTRIBUTING.md, ...) and docs/*.md
# resolve to existing files inside the tarball (ignoring fenced code blocks, inline code, and external URLs).
if ! command -v python3 >/dev/null 2>&1; then
  echo "[package] ERROR: python3 is required to verify staged documentation and asset links." >&2
  exit 1
fi
python3 - "${PKG_DIR}" <<'PY'
import pathlib
import re
import sys
import urllib.parse

pkg_root = pathlib.Path(sys.argv[1]).resolve()
md_files = sorted(p for p in pkg_root.glob("*.md") if p.is_file())
docs_dir = pkg_root / "docs"
if docs_dir.is_dir():
    md_files.extend(sorted(p for p in docs_dir.glob("*.md") if p.is_file()))


def strip_fenced_code_blocks(text: str) -> str:
    out = []
    fence_char = None
    fence_len = 0
    for line in text.splitlines():
        m = re.match(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$", line)
        if m:
            run = m.group(1)
            rest = m.group(2)
            if fence_char is None:
                # CommonMark: info string for backtick fences cannot contain backticks.
                if run[0] == "~" or "`" not in rest:
                    fence_char = run[0]
                    fence_len = len(run)
                    out.append("")
                    continue
            elif run[0] == fence_char and len(run) >= fence_len and rest.strip() == "":
                fence_char = None
                fence_len = 0
                out.append("")
                continue
        if fence_char is None:
            out.append(line)
        else:
            out.append("")
    return "\n".join(out)


def strip_inline_code_and_html_code(text: str) -> str:
    # Strip CommonMark backtick inline code spans first (matching exact backtick run lengths)
    # so literal `<code>` tags inside backticks cannot swallow text before a later `</code>`.
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            run = text[i:j]
            k = text.find(run, j)
            while k != -1:
                before_ok = (k == 0 or text[k - 1] != "`")
                after_ok = (k + len(run) == n or text[k + len(run)] != "`")
                if before_ok and after_ok:
                    break
                k = text.find(run, k + 1)
            if k != -1:
                i = k + len(run)
                continue
            out.append(run)
            i = j
        else:
            out.append(text[i])
            i += 1
    stripped = "".join(out)
    # Then strip HTML <pre>...</pre> and <code>...</code> blocks.
    return re.sub(r"<(pre|code)\b[^>]*>.*?</\1>", "", stripped, flags=re.IGNORECASE | re.DOTALL)


def extract_markdown_targets(text: str):
    # Scan every `](...)` destination (handles nested `[![alt](img)](doc)` cleanly).
    targets = []
    i = 0
    n = len(text)
    while i < n - 1:
        if text[i] == "]" and text[i + 1] == "(":
            # Skip escaped `\](`.
            bs = 0
            p = i - 1
            while p >= 0 and text[p] == "\\":
                bs += 1
                p -= 1
            if bs % 2 == 1:
                i += 2
                continue
            j = i + 2
            while j < n and text[j] in " \t":
                j += 1
            if j >= n:
                break
            if text[j] == "<":
                end = text.find(">", j + 1)
                if end != -1:
                    targets.append(text[j + 1 : end])
                    i = end + 1
                    continue
            depth = 1
            start = j
            while j < n and depth > 0:
                ch = text[j]
                if ch == "\n":
                    break
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth == 0:
                raw = text[start:j].strip()
                if raw:
                    dest = raw.split()[0]
                    targets.append(dest)
                i = j + 1
                continue
        i += 1
    return targets


def extract_html_targets(text: str):
    targets = []
    for m in re.finditer(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text, re.IGNORECASE):
        val = m.group(1) if m.group(1) is not None else m.group(2)
        if val is not None:
            targets.append(val.strip())
    for m in re.finditer(r"""\bsrcset\s*=\s*(?:"([^"]*)"|'([^']*)')""", text, re.IGNORECASE):
        val = m.group(1) if m.group(1) is not None else m.group(2)
        if val is not None:
            for item in val.split(","):
                cand = item.strip().split()[0] if item.strip() else ""
                if cand:
                    targets.append(cand)
    return targets


def extract_ref_link_targets(text: str):
    # Parse Markdown reference-style link definitions outside code fences, e.g.:
    #   [fig]: assets/diagram.svg "Optional title"
    #   [doc]: <docs/ARCH.md#sec>
    targets = []
    for line in text.splitlines():
        m = re.match(r"^[ \t]*\[[^\]\n]+\]:[ \t]*(?:<([^>\n]+)>|([^\s]+))", line)
        if m:
            val = m.group(1) if m.group(1) is not None else m.group(2)
            if val:
                targets.append(val.strip())
    return targets


scheme_re = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
errors = []
checked = 0

for md_file in md_files:
    rel_src = md_file.relative_to(pkg_root).as_posix()
    raw_text = md_file.read_text(encoding="utf-8")
    no_fences = strip_fenced_code_blocks(raw_text)
    cleaned = strip_inline_code_and_html_code(no_fences)
    raw_targets = (
        extract_markdown_targets(cleaned)
        + extract_html_targets(cleaned)
        + extract_ref_link_targets(cleaned)
    )
    for raw in raw_targets:
        if not raw or raw.startswith("#") or raw.startswith("//") or scheme_re.match(raw):
            continue
        path_part = raw.split("#", 1)[0].split("?", 1)[0].strip()
        if not path_part:
            continue
        path_part = urllib.parse.unquote(path_part)
        if path_part.startswith("/"):
            errors.append(f"{rel_src}: absolute link '{raw}' is not relocatable inside release tarball")
            continue
        resolved = (md_file.parent / path_part).resolve()
        try:
            resolved.relative_to(pkg_root)
        except ValueError:
            errors.append(f"{rel_src}: relative link '{raw}' escapes release package root")
            continue
        checked += 1
        if not resolved.is_file():
            errors.append(
                f"{rel_src}: relative link '{raw}' -> '{resolved.relative_to(pkg_root).as_posix()}' is missing from staged package"
            )

if errors:
    print("[package] ERROR: Broken documentation/asset link(s) detected in staged package:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print(f"[package] Verified {checked} relative doc/asset link(s) across {len(md_files)} staged markdown file(s).")
PY

echo "[package] Patching & auditing dynamic library paths for ${PLATFORM}..."
if [ "${LOOM_OS}" = "Darwin" ]; then
  strip_macos_rpaths() {
    local target="$1"
    local rps
    rps="$(otool -l "${target}" | awk '/cmd LC_RPATH/{f=2;next} f&&/^[[:space:]]*path /{sub(/^[[:space:]]*path[[:space:]]+/, ""); sub(/ \(offset [0-9]+\)$/, ""); print; f=0} f{f--}')"
    while IFS= read -r rp; do
      [ -n "${rp}" ] || continue
      install_name_tool -delete_rpath "${rp}" "${target}"
    done <<< "${rps}"
  }

  for lib in libloom_cuda_ops.dylib libloom_cpu_ops.dylib; do
    strip_macos_rpaths "${PKG_DIR}/lib/${lib}"
    install_name_tool -id "@rpath/${lib}" "${PKG_DIR}/lib/${lib}"
  done

  strip_macos_rpaths "${PKG_DIR}/lib/libloom_runner.dylib"
  install_name_tool -id "@rpath/libloom_runner.dylib" "${PKG_DIR}/lib/libloom_runner.dylib"
  install_name_tool -change "@rpath/libloom_cuda_ops.dylib" "@loader_path/libloom_cuda_ops.dylib" "${PKG_DIR}/lib/libloom_runner.dylib"
  install_name_tool -change "@rpath/libloom_cpu_ops.dylib" "@loader_path/libloom_cpu_ops.dylib" "${PKG_DIR}/lib/libloom_runner.dylib"
  install_name_tool -add_rpath "@loader_path" "${PKG_DIR}/lib/libloom_runner.dylib"

  for bin in "${PKG_DIR}/bin/loom-server" "${PKG_DIR}/bin/loom-verify"; do
    strip_macos_rpaths "${bin}"
    install_name_tool -change "@rpath/libloom_runner.dylib" "@loader_path/../lib/libloom_runner.dylib" "${bin}"
    install_name_tool -add_rpath "@loader_path/../lib" "${bin}"
  done

  echo "[package] Applying ad-hoc code signatures..."
  for f in \
    "${PKG_DIR}/lib/libloom_cuda_ops.dylib" \
    "${PKG_DIR}/lib/libloom_cpu_ops.dylib" \
    "${PKG_DIR}/lib/libloom_runner.dylib" \
    "${PKG_DIR}/bin/loom-server" \
    "${PKG_DIR}/bin/loom-verify"; do
    codesign --force --sign - "${f}"
    codesign --verify --strict "${f}"
  done

  # Strict Mach-O relocatability & deployment-target audit (zero personal/build paths, exact @loader_path links, portable minos).
  for f in \
    "${PKG_DIR}/lib/libloom_cuda_ops.dylib" \
    "${PKG_DIR}/lib/libloom_cpu_ops.dylib" \
    "${PKG_DIR}/lib/libloom_runner.dylib" \
    "${PKG_DIR}/bin/loom-server" \
    "${PKG_DIR}/bin/loom-verify"; do
    deps_and_rpaths="$(otool -L "${f}"; otool -l "${f}" | awk '/cmd LC_RPATH/{f=2;next} f&&/^[[:space:]]*path /{sub(/^[[:space:]]*path[[:space:]]+/, ""); sub(/ \(offset [0-9]+\)$/, ""); print; f=0} f{f--}')"
    if grep -qE '(/Users/|/home/|/opt/homebrew/|build_mac|build_release)' <<< "${deps_and_rpaths}"; then
      echo "[package] ERROR: Non-relocatable path detected in ${f}:" >&2
      printf '%s\n' "${deps_and_rpaths}" >&2
      exit 1
    fi
    minos_ver="$(otool -l "${f}" | awk '/cmd LC_BUILD_VERSION/{f=4;next} f&&/^[[:space:]]*minos /{print $2; exit} f{f--}')"
    if [ -z "${minos_ver}" ]; then
      echo "[package] ERROR: Could not read LC_BUILD_VERSION minos from ${f}!" >&2
      exit 1
    fi
    if ! awk -v actual="${minos_ver}" -v target="${MACOS_DEPLOY_TARGET}" '
      BEGIN {
        n1 = split(actual, a, "."); n2 = split(target, t, ".");
        a_maj = a[1]+0; a_min = (n1 >= 2 ? a[2]+0 : 0);
        t_maj = t[1]+0; t_min = (n2 >= 2 ? t[2]+0 : 0);
        exit (a_maj > t_maj || (a_maj == t_maj && a_min > t_min)) ? 1 : 0;
      }'; then
      echo "[package] ERROR: ${f} requires macOS ${minos_ver} (> target ${MACOS_DEPLOY_TARGET})!" >&2
      echo "[package]        Re-run without --no-build (or configure with -DCMAKE_OSX_DEPLOYMENT_TARGET=${MACOS_DEPLOY_TARGET})." >&2
      exit 1
    fi
  done
  for bin in "${PKG_DIR}/bin/loom-server" "${PKG_DIR}/bin/loom-verify"; do
    bin_otool="$(otool -L "${bin}")"
    if ! grep -q '@loader_path/../lib/libloom_runner.dylib' <<< "${bin_otool}"; then
      echo "[package] ERROR: ${bin} does not reference @loader_path/../lib/libloom_runner.dylib" >&2
      otool -L "${bin}" >&2
      exit 1
    fi
  done
else
  if command -v patchelf >/dev/null 2>&1; then
    if [[ "${PLATFORM}" == *cuda* ]]; then
      CUDA_RPATH='/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib'
      patchelf --set-rpath "\$ORIGIN/../lib:${CUDA_RPATH}" "${PKG_DIR}/bin/loom-server"
      patchelf --set-rpath "\$ORIGIN/../lib:${CUDA_RPATH}" "${PKG_DIR}/bin/loom-verify"
      patchelf --set-rpath "\$ORIGIN:${CUDA_RPATH}" "${PKG_DIR}/lib/libloom_cuda_ops.so"
    else
      patchelf --set-rpath '$ORIGIN/../lib' "${PKG_DIR}/bin/loom-server"
      patchelf --set-rpath '$ORIGIN/../lib' "${PKG_DIR}/bin/loom-verify"
      patchelf --set-rpath '$ORIGIN' "${PKG_DIR}/lib/libloom_cuda_ops.so"
    fi
    patchelf --set-rpath '$ORIGIN' "${PKG_DIR}/lib/libloom_cpu_ops.so"
    patchelf --set-rpath '$ORIGIN' "${PKG_DIR}/lib/libloom_runner.so"
  fi

  # Strict x86_64 CPU ISA portability audit across ALL packaged binaries (prevent accidental AVX-512 SIGILL on non-AVX512 CPUs
  # while confirming runtime CPUID-dispatched AVX-512-BF16 kernels are cleanly isolated inside libloom_cpu_ops.so).
  if [ "${NATIVE_CPU}" -eq 0 ] && [ "${ARCH_NORM}" = "x86_64" ] && command -v objdump >/dev/null 2>&1; then
    cpu_audit_out="$(objdump -d "${PKG_DIR}/lib/libloom_cpu_ops.so" | awk '
      /^[0-9a-fA-F]+ <[^>]+>:/ {
        cur_sym = $0
        in_avx512 = (index(cur_sym, "loom_cpu_avx512") > 0)
        next
      }
      {
        has_zmm = (index($0, "%zmm") > 0)
        has_ymm = (index($0, "%ymm") > 0)
        has_bf16 = (index($0, "vdpbf16ps") > 0)
        if (in_avx512) {
          if (has_zmm) avx_zmm++
          if (has_bf16) avx_bf16++
        } else if (has_zmm || has_ymm || has_bf16) {
          leaked++
          if (leaked <= 5) {
            printf("LEAK %s | %s\n", cur_sym, $0)
          }
        }
      }
      END {
        printf("SUMMARY leaked=%d avx_zmm=%d avx_bf16=%d\n", leaked + 0, avx_zmm + 0, avx_bf16 + 0)
      }
    ')"
    cpu_summary="$(printf '%s\n' "${cpu_audit_out}" | grep '^SUMMARY ' || true)"
    cpu_leaked="$(printf '%s\n' "${cpu_summary}" | awk '{for(i=1;i<=NF;i++) if($i~/^leaked=/) {sub(/^leaked=/,"",$i); print $i}}')"
    cpu_avx_zmm="$(printf '%s\n' "${cpu_summary}" | awk '{for(i=1;i<=NF;i++) if($i~/^avx_zmm=/) {sub(/^avx_zmm=/,"",$i); print $i}}')"
    cpu_avx_bf16="$(printf '%s\n' "${cpu_summary}" | awk '{for(i=1;i<=NF;i++) if($i~/^avx_bf16=/) {sub(/^avx_bf16=/,"",$i); print $i}}')"
    if [ "${cpu_leaked:-1}" -gt 0 ]; then
      echo "[package] ERROR: libloom_cpu_ops.so leaked AVX/AVX-512 instructions outside runtime-gated loom_cpu_avx512::* (${cpu_summary})!" >&2
      printf '%s\n' "${cpu_audit_out}" | grep '^LEAK ' >&2 || true
      exit 1
    fi
    if [ "${cpu_avx_zmm:-0}" -le 0 ] || [ "${cpu_avx_bf16:-0}" -le 0 ]; then
      echo "[package] ERROR: libloom_cpu_ops.so is missing runtime-dispatched AVX-512-BF16 kernels (${cpu_summary})!" >&2
      echo "[package]        Ensure -DLOOM_ENABLE_AVX512_RUNTIME_DISPATCH=ON and a compiler supporting -mavx512bf16." >&2
      exit 1
    fi
    echo "[package] Verified libloom_cpu_ops.so runtime AVX-512 isolation: ${cpu_summary}"

    for elf_bin in \
      "${PKG_DIR}/lib/libloom_cuda_ops.so" \
      "${PKG_DIR}/lib/libloom_runner.so" \
      "${PKG_DIR}/bin/loom-verify" \
      "${PKG_DIR}/bin/loom-server"; do
      disasm="$(objdump -d "${elf_bin}")"
      zmm_cnt="$(printf '%s\n' "${disasm}" | grep -c '%zmm' || true)"
      bf16_cnt="$(printf '%s\n' "${disasm}" | grep -c 'vdpbf16ps' || true)"
      if [ "${zmm_cnt}" -gt 0 ] || [ "${bf16_cnt}" -gt 0 ]; then
        echo "[package] ERROR: $(basename "${elf_bin}") contains non-portable AVX-512 instructions (%zmm=${zmm_cnt}, vdpbf16ps=${bf16_cnt})!" >&2
        echo "[package]        Public x86_64 release tarballs must keep AVX-512 isolated inside runtime-gated libloom_cpu_ops.so." >&2
        echo "[package]        Re-run without --no-build (or pass --native-cpu for a host-local build)." >&2
        exit 1
      fi
    done
  fi

  # Strict ELF relocatability audit (zero personal/build paths, exact $ORIGIN links).
  for f in \
    "${PKG_DIR}/bin/loom-server" \
    "${PKG_DIR}/bin/loom-verify" \
    "${PKG_DIR}/lib/libloom_runner.so" \
    "${PKG_DIR}/lib/libloom_cuda_ops.so" \
    "${PKG_DIR}/lib/libloom_cpu_ops.so"; do
    rpath_line="$(readelf -d "${f}" | grep -E 'RPATH|RUNPATH' || true)"
    if grep -qE '(/home/|/Users/|/opt/homebrew/|build_release|build_cpu|build_mac|/build/)' <<< "${rpath_line}"; then
      echo "[package] ERROR: Build-tree path leaked in ${f} RPATH/RUNPATH:" >&2
      printf '%s\n' "${rpath_line}" >&2
      echo "[package]        Re-run without --no-build (or install patchelf)." >&2
      exit 1
    fi
  done
  for bin in "${PKG_DIR}/bin/loom-server" "${PKG_DIR}/bin/loom-verify"; do
    bin_rpath="$(readelf -d "${bin}" | grep -E 'RPATH|RUNPATH' || true)"
    if ! grep -q '\$ORIGIN/../lib' <<< "${bin_rpath}"; then
      echo "[package] ERROR: ${bin} missing \$ORIGIN/../lib in RPATH/RUNPATH" >&2
      readelf -d "${bin}" | grep -E 'RPATH|RUNPATH' >&2 || true
      exit 1
    fi
    ldd_out="$(env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH ldd "${bin}")"
    missing_libs="$(printf '%s\n' "${ldd_out}" | grep 'not found' || true)"
    if [ "${ALLOW_MISSING_CUDA_DRV}" -eq 1 ]; then
      missing_libs="$(printf '%s\n' "${missing_libs}" | grep -v 'libcuda\.so\.1' || true)"
    fi
    if [ -n "${missing_libs}" ]; then
      echo "[package] ERROR: Unresolved shared library in ${bin} (with LD_LIBRARY_PATH unset):" >&2
      printf '%s\n' "${ldd_out}" >&2
      exit 1
    fi
    for dep in libloom_runner.so libloom_cuda_ops.so libloom_cpu_ops.so; do
      resolved_dep="$(printf '%s\n' "${ldd_out}" | awk -v d="${dep}" '$1 == d && $2 == "=>" {print $3; exit}')"
      resolved_canon="$(readlink -f "${resolved_dep}" 2>/dev/null || echo "${resolved_dep}")"
      expected_canon="$(readlink -f "${PKG_DIR}/lib/${dep}" 2>/dev/null || echo "${PKG_DIR}/lib/${dep}")"
      if [ "${resolved_canon}" != "${expected_canon}" ]; then
        echo "[package] ERROR: ${bin} resolved ${dep} to '${resolved_dep}' (expected '${expected_canon}'):" >&2
        printf '%s\n' "${ldd_out}" >&2
        exit 1
      fi
    done
  done
fi

if [ "${SELF_TEST}" -eq 1 ]; then
  echo "[package] Self-testing staged binaries & scripts with zero library-path env vars..."
  SRV_VER_OUT="$(env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR "${PKG_DIR}/bin/loom-server" --version)"
  VFY_VER_OUT="$(env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR "${PKG_DIR}/bin/loom-verify" --version)"
  printf '%s\n%s\n' "${SRV_VER_OUT}" "${VFY_VER_OUT}"
  if [ "${STRICT_RELEASE_VER}" -eq 1 ]; then
    if [ "${SRV_VER_OUT}" != "loom-server ${EXPECTED_VER}" ]; then
      echo "[package] ERROR: staged loom-server reported '${SRV_VER_OUT}' (expected 'loom-server ${EXPECTED_VER}')" >&2
      exit 1
    fi
    if [ "${VFY_VER_OUT}" != "loom-verify ${EXPECTED_VER}" ]; then
      echo "[package] ERROR: staged loom-verify reported '${VFY_VER_OUT}' (expected 'loom-verify ${EXPECTED_VER}')" >&2
      exit 1
    fi
  fi
  (
    cd "${PKG_DIR}"
    env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR -u LOOM_ROOT -u LOOM_BIN_DIR ./scripts/bench.sh --help >/dev/null
    env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR -u LOOM_ROOT -u LOOM_BIN_DIR ./scripts/serve.sh --help >/dev/null
    env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR -u LOOM_ROOT -u LOOM_BIN_DIR ./scripts/smoke_api.sh --help >/dev/null
    env -u DYLD_LIBRARY_PATH -u LD_LIBRARY_PATH -u LOOM_BUILD_DIR -u LOOM_ROOT -u LOOM_BIN_DIR ./scripts/doctor.sh >/dev/null
  )
fi

mkdir -p "${OUT_DIR}"
tar_ver="$(tar --version 2>&1 || true)"
if grep -qi 'bsdtar' <<< "${tar_ver}"; then
  COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --uname root --gname root -czf "${OUT_DIR}/${TARBALL}" -C "${STAGE_ROOT}" "${PKG_NAME}"
else
  tar --owner=0 --group=0 -czf "${OUT_DIR}/${TARBALL}" -C "${STAGE_ROOT}" "${PKG_NAME}"
fi

# Update SHA256SUMS.txt cleanly (preserve other platform entries in dist/ if present).
sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

SUM="$(sha256_file "${OUT_DIR}/${TARBALL}")"
SUM_FILE="${OUT_DIR}/SHA256SUMS.txt"
TMP_SUM="$(mktemp "${TMPDIR:-/tmp}/loom_sums_XXXXXX")"
if [ -f "${SUM_FILE}" ]; then
  awk -v t="${TARBALL}" '$2 != t' "${SUM_FILE}" > "${TMP_SUM}" || true
fi
printf '%s  %s\n' "${SUM}" "${TARBALL}" >> "${TMP_SUM}"
LC_ALL=C sort -k2,2 "${TMP_SUM}" > "${SUM_FILE}"
rm -f "${TMP_SUM}"

SIZE_HUMAN="$(du -h "${OUT_DIR}/${TARBALL}" | awk '{print $1}')"
echo ""
echo "[package] SUCCESS: ${OUT_DIR}/${TARBALL} (${SIZE_HUMAN})"
echo "[package] SHA-256: ${SUM}"
echo "[package] Updated: ${SUM_FILE}"
