#!/usr/bin/env python3
"""
Loom Static Performance & Architecture CI Linter (`scripts/perf_lint.py`).

Checks:
  1. Pure-C11 compile firewall on public headers (`runtime/include/loom.h`, `kernels/include/*.h`).
  2. Platform firewall: zero OS `#ifdef` & zero CUDA/CUTLASS/Metal headers in `runtime/` (outside `pal_*`).
  3. CUDA Graph capture safety (no `&&`-short-circuited `loom_cuda_graph_end_capture`).
  4. Zero hot-path `cudaDeviceSynchronize` inside `runtime/models/` and `kernels/csrc/`.
  5. Zero production `.unwrap()` / `.expect()` in Rust server (`server/{api,ffi,scheduler}/src`).
  6. Legacy path regression guard: forbid removed `engine/(core|include|kernels)` paths in active
     source, build, script, workflow, and product doc files (cleanly exempting migration mapping
     tables and historical logs).
  7. Tuning & env hygiene guard: enforce raw `getenv("LOOM_` count <= 10 across `runtime/`,
     `kernels/`, `server/`, and verify every `TuningConfig` registry entry is documented in
     `docs/TUNING.md`.
  8. Optional `--cubin-audit <libloom_cuda_ops.so>`: global deny-by-default 0-byte STACK & LOCAL
     audit across ALL custom Loom kernels (narrowly allowlisting third-party CUTLASS <=16B STACK)
     plus SM120 uninitialized 64-bit UR pair SASS check.
  9. Optional `--self-test`: run negative/positive unit self-tests for the lint guards.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile


def check_c11_firewall(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    loom_h = root / "runtime" / "include" / "loom.h"
    kernel_inc = root / "kernels" / "include"
    if not loom_h.is_file():
        return [f"[C11Firewall] Missing public ABI header: {loom_h}"]
    kernel_headers = sorted(kernel_inc.glob("*.h")) if kernel_inc.is_dir() else []
    if not kernel_headers:
        return [f"[C11Firewall] Missing kernel ABI headers under: {kernel_inc}"]
    headers = [loom_h] + kernel_headers
    forbidden = [
        (re.compile(r"#\s*include\s*<cuda"), "CUDA header leak"),
        (re.compile(r"#\s*include\s*<Metal"), "Metal header leak"),
        (re.compile(r"\bnamespace\s+\w+"), "C++ namespace in C11 header"),
        (re.compile(r"\bstd::"), "C++ std:: in C11 header"),
    ]
    for path in headers:
        text = path.read_text(encoding="utf-8", errors="replace")
        # Strip block and line comments before scanning
        clean = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        clean = re.sub(r"//.*", "", clean)
        for lineno, line in enumerate(clean.splitlines(), 1):
            for pat, reason in forbidden:
                if pat.search(line):
                    errors.append(f"[C11Firewall] {path.relative_to(root)}:{lineno}: {reason}: {line.strip()}")
    return errors


def check_cuda_graph_safety(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    bad_pat = re.compile(r"&&\s*loom_cuda_graph_end_capture\s*\(")
    models_dir = root / "runtime" / "models"
    if not models_dir.is_dir():
        return [f"[GraphSafety] Missing models directory: {models_dir}"]
    for path in sorted(models_dir.rglob("*.cpp")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if bad_pat.search(line):
                errors.append(
                    f"[GraphSafety] {path.relative_to(root)}:{lineno}: short-circuited graph_end_capture: {line.strip()}"
                )
    return errors


def check_no_hot_sync(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    pat = re.compile(r"\bcudaDeviceSynchronize\s*\(")
    for folder in [
        root / "runtime" / "models",
        root / "kernels" / "csrc" / "qwen4",
        root / "kernels" / "csrc" / "moe",
        root / "kernels" / "csrc" / "dsv41",
        root / "kernels" / "csrc" / "attention",
        root / "kernels" / "csrc" / "gemm",
    ]:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix not in {".cpp", ".hpp", ".cu", ".cuh"}:
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for lineno, line in enumerate(lines, 1):
                if pat.search(line) and not line.lstrip().startswith("//") and not line.lstrip().startswith("*"):
                    next_line = lines[lineno] if lineno < len(lines) else ""
                    if "cudaFree" in next_line:
                        continue  # Safe cold scratch reallocation guard before cudaFree
                    errors.append(f"[HotSync] {path.relative_to(root)}:{lineno}: {line.strip()}")
    return errors


def check_platform_firewall(root: pathlib.Path) -> list[str]:
    """Enforce zero #ifdef __APPLE__/__linux__/_WIN32 & zero CUDA/CUTLASS/Metal headers in runtime/ (outside pal_*)."""
    errors: list[str] = []
    macro_pat = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif)\b.*(__APPLE__|__linux__|_WIN32)")
    hdr_pat = re.compile(r'^\s*#\s*include\s*[<"](cuda|cutlass|cute/|cublas|flashinfer|Metal|Foundation/)')
    runtime_dir = root / "runtime"
    if not runtime_dir.is_dir():
        return [f"[PlatformFirewall] Missing runtime directory: {runtime_dir}"]
    for path in sorted(runtime_dir.rglob("*")):
        if path.suffix not in {".cpp", ".hpp", ".h"}:
            continue
        if path.name.startswith("pal_"):
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if macro_pat.search(line):
                errors.append(f"[PlatformFirewall] {path.relative_to(root)}:{lineno}: OS macro in runtime/: {line.strip()}")
            if hdr_pat.search(line):
                errors.append(f"[PlatformFirewall] {path.relative_to(root)}:{lineno}: GPU SDK header in runtime/: {line.strip()}")
    return errors


def check_rust_no_unwrap(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    pat = re.compile(r"\.(unwrap|expect)\s*\(")
    for crate in ["api", "ffi", "scheduler"]:
        src_dir = root / "server" / crate / "src"
        if not src_dir.exists():
            continue
        for path in sorted(src_dir.rglob("*.rs")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            in_test_mod = False
            seen_open_brace = False
            brace_depth = 0
            for lineno, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("#[cfg(test)]"):
                    in_test_mod = True
                    seen_open_brace = False
                    brace_depth = 0
                    continue
                if in_test_mod:
                    opens = line.count("{")
                    closes = line.count("}")
                    if opens > 0:
                        seen_open_brace = True
                    brace_depth += opens - closes
                    if seen_open_brace and brace_depth <= 0:
                        in_test_mod = False
                    continue
                if stripped.startswith("//"):
                    continue
                if pat.search(line):
                    errors.append(f"[RustPanic] {path.relative_to(root)}:{lineno}: {stripped}")
    return errors


def check_cubin_spills(lib_path: pathlib.Path) -> tuple[list[str], int, int, int]:
    """Global deny-by-default cubin spill audit:
      - LOCAL == 0 on EVERY kernel in libloom_cuda_ops.so (including third-party CUTLASS).
      - STACK == 0 on EVERY custom Loom kernel (100% zero-spill invariant).
      - Narrow allowlist ONLY for third-party CUTLASS device_kernel templates (STACK <= 16).
    """
    errors: list[str] = []
    if not lib_path.exists():
        return [f"[CubinAudit] Library not found: {lib_path}"], 0, 0, 0
    try:
        proc = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", str(lib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return [f"[CubinAudit] Failed to invoke cuobjdump: {exc}"], 0, 0, 0
    if proc.returncode != 0:
        return [f"[CubinAudit] cuobjdump failed (rc={proc.returncode}): {proc.stderr.strip()}"], 0, 0, 0
    cur_func = None
    parsed_kernels = 0
    cutlass_total = 0
    cutlass_allowlisted = 0
    stack_pat = re.compile(r"\bSTACK:(\d+)")
    local_pat = re.compile(r"\bLOCAL:(\d+)")
    # Narrow third-party CUTLASS template prefix allowlist (at most 16B ABI stack frame).
    cutlass_prefixes = (
        "_ZN7cutlass13device_kernelI",
        "cutlass::device_kernel<",
    )
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("Function "):
            cur_func = s[len("Function "):].rstrip(":").strip()
            continue
        if cur_func is not None and ("REG:" in s or "STACK:" in s or "LOCAL:" in s):
            parsed_kernels += 1
            m_stk = stack_pat.search(s)
            m_loc = local_pat.search(s)
            stk = int(m_stk.group(1)) if m_stk else 0
            loc = int(m_loc.group(1)) if m_loc else 0
            is_cutlass = cur_func.startswith(cutlass_prefixes)
            if is_cutlass:
                cutlass_total += 1
            if loc > 0:
                errors.append(f"[CubinLocalSpill] {cur_func}: LOCAL={loc} ({s})")
            if stk > 0:
                if is_cutlass and stk <= 16:
                    cutlass_allowlisted += 1
                else:
                    tag = "CubinCutlassStackSpill" if is_cutlass else "CubinStackSpill"
                    errors.append(f"[{tag}] {cur_func}: STACK={stk} ({s})")
            cur_func = None
    if parsed_kernels == 0:
        errors.append(f"[CubinAudit] Parsed 0 kernels from cuobjdump output of {lib_path}!")
    return errors, parsed_kernels, cutlass_total, cutlass_allowlisted


def check_cubin_uninit_ur(lib_path: pathlib.Path) -> list[str]:
    """Detect SM120 ptxas miscompilation where a 32-bit write (e.g. ULEA UR_even) is followed by a
    64-bit UR pair read (IADD.64 / UIADD3.64 / MOV.64 / [UR_even.64]) with UR_odd never written."""
    errors: list[str] = []
    if not lib_path.exists():
        return errors
    proc = subprocess.run(
        ["cuobjdump", "--dump-sass", str(lib_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        return errors
    for fn in re.split(r"(?=Function : )", proc.stdout):
        m = re.match(r"Function : (\S+)", fn)
        if not m:
            continue
        name = m.group(1)
        written_ur: set[int] = set()
        bad: list[tuple[int, str]] = []
        for ln in fn.splitlines():
            im = re.match(r"\s*/\*[0-9a-fA-F]+\*/\s+(.*?)\s*;", ln)
            if not im:
                continue
            ins_np = re.sub(r"^@!?U?P\d+\s+", "", im.group(1).strip())
            parts = re.split(r"[\s,]+", ins_np)
            if not parts:
                continue
            op = parts[0]
            if ".64" in op:
                for tok in parts[2:]:
                    um = re.match(r"^UR(\d+)(?:\.reuse)?$", tok)
                    if um:
                        r = int(um.group(1))
                        if (r % 2 == 0) and (r < 62) and (r in written_ur) and ((r + 1) not in written_ur):
                            bad.append((r, ins_np))
            for dm in re.finditer(r"\[UR(\d+)\.64\]", ins_np):
                r = int(dm.group(1))
                if (r % 2 == 0) and (r < 62) and (r in written_ur) and ((r + 1) not in written_ur):
                    bad.append((r, ins_np))
            if len(parts) >= 2:
                wm = re.match(r"^UR(\d+)$", parts[1])
                if wm:
                    d = int(wm.group(1))
                    written_ur.add(d)
                    if (".64" in op or ".WIDE" in op or ".128" in op) and (d % 2 == 0):
                        written_ur.add(d + 1)
                        if ".128" in op:
                            written_ur.add(d + 2)
                            written_ur.add(d + 3)
        for r, ins_np in dict.fromkeys(bad):
            errors.append(f"[CubinUninitUR] {name}: UR{r}:UR{r+1} (UR{r+1} never written) in `{ins_np}`")
    return errors


def check_no_legacy_paths(root: pathlib.Path) -> list[str]:
    """Forbid removed legacy engine/(core|include|kernels) paths in active source/build/script files.

    Cleanly exempts historical logs (docs/development/, CHANGELOG, BUG_AUDIT_LOG, REFACTOR_PLAN),
    third-party vendored trees, markdown migration mapping tables, and explicit opt-out comments.
    """
    errors: list[str] = []
    # Construct pattern dynamically so this check never self-matches.
    legacy_pat = re.compile(r"(?<![A-Za-z0-9_])engine" + r"/(core|include|kernels)(?![A-Za-z0-9_])")
    # Explicit legacy->new markdown migration table row ONLY: MUST contain BOTH a legacy
    # `engine/(core|include|kernels)...` cell AND a new `runtime/...` or `kernels/...` cell!
    mapping_row_pat = re.compile(
        r"^\s*\|[^|]*`engine" + r"/(core|include|kernels)[^`]*`[^|]*\|[^|]*`(?:runtime|kernels)(?:/[^`]*)?`[^|]*\|"
    )

    exempt_rel_prefixes = (
        "docs/development/",
        "kernels/third_party/",
        "third_party/",
        "target/",
        "dist/",
        ".git/",
    )
    exempt_basenames = {
        "REFACTOR_PLAN.md",
        "CHANGELOG.md",
        "BUG_AUDIT_LOG.md",
        "perf_lint.py",
    }
    scan_exts = {
        ".c", ".h", ".cpp", ".hpp", ".cc", ".hh", ".cu", ".cuh", ".mm", ".metal",
        ".rs", ".toml", ".cmake", ".in", ".py", ".sh", ".yml", ".yaml", ".md", ".txt",
    }
    root_files = [
        "CMakeLists.txt",
        "Makefile",
        "Cargo.toml",
        ".gitignore",
        "loom.toml.example",
        "README.md",
        "README_zh.md",
        "CONTRIBUTING.md",
    ]
    scan_dirs = [
        ".github/workflows",
        "runtime",
        "kernels",
        "server",
        "tests",
        "scripts",
        "docs",
    ]

    candidates: list[pathlib.Path] = []
    for name in root_files:
        p = root / name
        if p.is_file():
            candidates.append(p)
    for rel_dir in scan_dirs:
        d = root / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            rel_path = p.relative_to(root)
            rel = rel_path.as_posix()
            dir_parts = rel_path.parts[:-1]
            if any(rel.startswith(pref) for pref in exempt_rel_prefixes):
                continue
            if any(part in {"third_party", "__pycache__", ".git", "target", "dist"} or part.startswith("build") for part in dir_parts):
                continue
            if p.name in exempt_basenames:
                continue
            if p.suffix.lower() not in scan_exts and p.name not in {"CMakeLists.txt", "Makefile"}:
                continue
            candidates.append(p)

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "legacy-path-ok" in line:
                continue
            if path.suffix.lower() == ".md" and mapping_row_pat.match(line):
                continue
            if legacy_pat.search(line):
                errors.append(
                    f"[LegacyPath] {rel}:{lineno}: removed legacy layout path referenced: {line.strip()}"
                )
    return errors


def check_tuning_env_hygiene(root: pathlib.Path, max_raw_getenv: int = 10) -> list[str]:
    """Enforce centralized LOOM_* env hygiene and docs/TUNING.md parity with TuningConfig::registry().

    1. Count raw `getenv("LOOM_` call sites across runtime/, kernels/, server/ (must be <= max_raw_getenv).
    2. Parse all `{"LOOM_...", TuningCategory::...}` entries in runtime/runtime/tuning_config.cpp
       and verify zero duplicates and 100% documentation coverage in docs/TUNING.md.
    """
    errors: list[str] = []
    raw_pat = re.compile(r'\bgetenv\s*\(\s*"LOOM_')
    src_exts = {".c", ".h", ".cpp", ".hpp", ".cc", ".hh", ".cu", ".cuh", ".mm", ".rs"}
    raw_hits: list[str] = []
    for rel_dir in ("runtime", "kernels", "server"):
        d = root / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in src_exts:
                continue
            rel_parts = p.relative_to(root).parts[:-1]
            if any(part in {"third_party", "target", "dist", ".git"} or part.startswith("build") for part in rel_parts):
                continue
            for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if raw_pat.search(line):
                    raw_hits.append(f"{p.relative_to(root).as_posix()}:{lineno}")
    if len(raw_hits) > max_raw_getenv:
        sample = ", ".join(raw_hits[:12])
        errors.append(
            f"[TuningHygiene] Found {len(raw_hits)} raw getenv(\"LOOM_*\" calls across runtime/kernels/server "
            f"(limit <= {max_raw_getenv}): {sample}"
        )

    reg_path = root / "runtime" / "runtime" / "tuning_config.cpp"
    doc_path = root / "docs" / "TUNING.md"
    if not reg_path.is_file():
        errors.append(f"[TuningHygiene] Missing TuningConfig registry source: {reg_path.relative_to(root).as_posix()}")
        return errors
    if not doc_path.is_file():
        errors.append(f"[TuningHygiene] Missing tuning documentation: {doc_path.relative_to(root).as_posix()}")
        return errors

    reg_text = reg_path.read_text(encoding="utf-8", errors="replace")
    reg_pairs = re.findall(
        r'\{\s*"(LOOM_[A-Z0-9_]+)"\s*,\s*TuningCategory::(kStable|kExperimental|kDebug)\b',
        reg_text,
    )
    if not reg_pairs:
        errors.append("[TuningHygiene] Parsed 0 TuningConfig registry entries from runtime/runtime/tuning_config.cpp")
        return errors

    reg_cat: dict[str, str] = {}
    dups: list[str] = []
    for name, cat in reg_pairs:
        if name in reg_cat:
            dups.append(name)
        reg_cat[name] = cat
    if dups:
        errors.append(f"[TuningHygiene] Duplicate TuningConfig registry entries: {', '.join(sorted(set(dups)))}")

    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
    tier_map = {"1": "kStable", "2": "kExperimental", "3": "kDebug"}
    doc_cat: dict[str, str] = {}
    doc_dups: list[str] = []
    cur_tier: str | None = None
    tier_hdr_pat = re.compile(r'^##\s+Tier\s+([123])\b')
    any_h2_pat = re.compile(r'^##\s+')
    row_var_pat = re.compile(r'^\|\s*`(LOOM_[A-Z0-9_]+)`\s*\|')
    for line in doc_text.splitlines():
        m_tier = tier_hdr_pat.match(line)
        if m_tier:
            cur_tier = tier_map[m_tier.group(1)]
            continue
        if any_h2_pat.match(line):
            cur_tier = None
            continue
        if cur_tier is not None:
            m_row = row_var_pat.match(line)
            if m_row:
                vname = m_row.group(1)
                if vname in doc_cat:
                    doc_dups.append(vname)
                doc_cat[vname] = cur_tier

    if doc_dups:
        errors.append(f"[TuningHygiene] Duplicate entries in docs/TUNING.md tier tables: {', '.join(sorted(set(doc_dups)))}")

    missing_docs = [name for name in sorted(reg_cat) if name not in doc_cat]
    if missing_docs:
        errors.append(
            f"[TuningHygiene] {len(missing_docs)} TuningConfig registry var(s) missing from docs/TUNING.md tier tables: "
            + ", ".join(missing_docs[:12])
        )
    stale_docs = [name for name in sorted(doc_cat) if name not in reg_cat]
    if stale_docs:
        errors.append(
            f"[TuningHygiene] {len(stale_docs)} stale var(s) in docs/TUNING.md not present in TuningConfig::registry(): "
            + ", ".join(stale_docs[:12])
        )
    cat_mismatches = [
        f"{name} (code={reg_cat[name]}, doc={doc_cat[name]})"
        for name in sorted(set(reg_cat) & set(doc_cat))
        if reg_cat[name] != doc_cat[name]
    ]
    if cat_mismatches:
        errors.append(
            f"[TuningHygiene] {len(cat_mismatches)} tier mismatch(es) between TuningConfig::registry() and docs/TUNING.md: "
            + ", ".join(cat_mismatches[:8])
        )
    return errors


def run_self_test() -> int:
    """Negative and positive self-tests proving check_no_legacy_paths catches regressions."""
    legacy_core = "engine" + "/core/c_api.cpp"
    legacy_inc = "engine" + "/include/loom.h"
    legacy_kern = "engine" + "/kernels/CMakeLists.txt"

    with tempfile.TemporaryDirectory(prefix="loom_perf_lint_selftest_") as td:
        tmp = pathlib.Path(td)
        (tmp / "runtime" / "include").mkdir(parents=True)
        (tmp / "kernels" / "include").mkdir(parents=True)
        (tmp / "scripts").mkdir(parents=True)
        (tmp / "docs" / "development").mkdir(parents=True)

        # 1. Clean tree with exempted historical log + migration table row must PASS.
        (tmp / "CMakeLists.txt").write_text("add_subdirectory(kernels)\n", encoding="utf-8")
        (tmp / "runtime" / "c_api.cpp").write_text('#include "loom.h"\n', encoding="utf-8")
        (tmp / "docs" / "development" / "history.md").write_text(
            f"Historical log: moved {legacy_core} -> runtime/c_api.cpp\n", encoding="utf-8"
        )
        (tmp / "docs" / "MIGRATION.md").write_text(
            f"| `{legacy_core}` | `runtime/c_api.cpp` | migration table |\n", encoding="utf-8"
        )
        errs_clean = check_no_legacy_paths(tmp)
        if errs_clean:
            print(f"[perf_lint --self-test] FAIL: clean/exempt tree had unexpected errors: {errs_clean}", file=sys.stderr)
            return 1

        # 2. Negative tests: reintroducing legacy paths in active CMake/C++/script MUST be caught!
        (tmp / "CMakeLists.txt").write_text(f"set(SRC {legacy_core})\n", encoding="utf-8")
        errs_cmake = check_no_legacy_paths(tmp)
        if not any("CMakeLists.txt:1:" in e for e in errs_cmake):
            print(f"[perf_lint --self-test] FAIL: did not catch reintroduced {legacy_core} in CMakeLists.txt", file=sys.stderr)
            return 1
        (tmp / "CMakeLists.txt").write_text("add_subdirectory(kernels)\n", encoding="utf-8")

        (tmp / "runtime" / "c_api.cpp").write_text(f'// stale ref: {legacy_inc}\n', encoding="utf-8")
        errs_src = check_no_legacy_paths(tmp)
        if not any("runtime/c_api.cpp:1:" in e for e in errs_src):
            print(f"[perf_lint --self-test] FAIL: did not catch reintroduced {legacy_inc} in runtime/c_api.cpp", file=sys.stderr)
            return 1
        (tmp / "runtime" / "c_api.cpp").write_text('#include "loom.h"\n', encoding="utf-8")

        (tmp / "scripts" / "build.sh").write_text(f"cmake -S {legacy_kern}\n", encoding="utf-8")
        errs_sh = check_no_legacy_paths(tmp)
        if not any("scripts/build.sh:1:" in e for e in errs_sh):
            print(f"[perf_lint --self-test] FAIL: did not catch reintroduced {legacy_kern} in scripts/build.sh", file=sys.stderr)
            return 1
        (tmp / "scripts" / "build.sh").write_text("cmake -S kernels\n", encoding="utf-8")

        # 3. Paired markdown table test: a plain active doc table referencing a legacy path WITHOUT
        #    a corresponding new `runtime/` or `kernels/` migration cell MUST be caught!
        (tmp / "docs" / "ACTIVE_API.md").write_text(
            f"| Component | Header |\n| --- | --- |\n| Runtime API | `{legacy_inc}` |\n",
            encoding="utf-8",
        )
        errs_doc_tbl = check_no_legacy_paths(tmp)
        if not any("docs/ACTIVE_API.md:3:" in e for e in errs_doc_tbl):
            print(
                f"[perf_lint --self-test] FAIL: plain doc table with {legacy_inc} (no target cell) was falsely exempted!",
                file=sys.stderr,
            )
            return 1

        # 4. TuningConfig & raw getenv("LOOM_*") hygiene self-tests (positive + 4 negatives).
        (tmp / "runtime" / "runtime").mkdir(parents=True)
        (tmp / "runtime" / "runtime" / "tuning_config.cpp").write_text(
            'constexpr TuningVarMeta kReg[] = {\n'
            '  {"LOOM_ALPHA", TuningCategory::kStable, "1", "", "engine", "alpha"},\n'
            '  {"LOOM_BETA", TuningCategory::kDebug, "0", "", "debug", "beta"},\n'
            '};\n',
            encoding="utf-8",
        )
        valid_tuning_doc = (
            "# Tuning\n"
            "## Tier 1: Stable\n| `LOOM_ALPHA` | `engine` |\n"
            "## Tier 3: Debug\n| `LOOM_BETA` | `debug` |\n"
        )
        (tmp / "docs" / "TUNING.md").write_text(valid_tuning_doc, encoding="utf-8")
        errs_tune_ok = check_tuning_env_hygiene(tmp, max_raw_getenv=2)
        if errs_tune_ok:
            print(f"[perf_lint --self-test] FAIL: clean tuning tree had errors: {errs_tune_ok}", file=sys.stderr)
            return 1

        # Missing doc entry MUST be caught.
        (tmp / "docs" / "TUNING.md").write_text("# Tuning\n## Tier 1: Stable\n| `LOOM_ALPHA` |\n", encoding="utf-8")
        errs_tune_doc = check_tuning_env_hygiene(tmp, max_raw_getenv=2)
        if not any("LOOM_BETA" in e for e in errs_tune_doc):
            print("[perf_lint --self-test] FAIL: did not catch undocumented TuningConfig var LOOM_BETA", file=sys.stderr)
            return 1

        # Stale doc entry not in registry MUST be caught.
        (tmp / "docs" / "TUNING.md").write_text(
            valid_tuning_doc + "## Tier 2: Experimental\n| `LOOM_STALE_GHOST` |\n",
            encoding="utf-8",
        )
        errs_tune_stale = check_tuning_env_hygiene(tmp, max_raw_getenv=2)
        if not any("LOOM_STALE_GHOST" in e for e in errs_tune_stale):
            print("[perf_lint --self-test] FAIL: did not catch stale docs/TUNING.md var LOOM_STALE_GHOST", file=sys.stderr)
            return 1

        # Wrong tier/category between code and docs MUST be caught.
        (tmp / "docs" / "TUNING.md").write_text(
            "# Tuning\n## Tier 2: Experimental\n| `LOOM_ALPHA` |\n## Tier 3: Debug\n| `LOOM_BETA` |\n",
            encoding="utf-8",
        )
        errs_tune_cat = check_tuning_env_hygiene(tmp, max_raw_getenv=2)
        if not any("tier mismatch" in e and "LOOM_ALPHA" in e for e in errs_tune_cat):
            print(f"[perf_lint --self-test] FAIL: did not catch tier mismatch for LOOM_ALPHA: {errs_tune_cat}", file=sys.stderr)
            return 1
        (tmp / "docs" / "TUNING.md").write_text(valid_tuning_doc, encoding="utf-8")

        # Raw getenv("LOOM_*") count > limit MUST be caught.
        (tmp / "runtime" / "spam.cpp").write_text(
            'auto a = std::getenv("LOOM_A");\n'
            'auto b = std::getenv("LOOM_B");\n'
            'auto c = std::getenv("LOOM_C");\n',
            encoding="utf-8",
        )
        errs_tune_env = check_tuning_env_hygiene(tmp, max_raw_getenv=2)
        if not any("Found 3 raw getenv" in e for e in errs_tune_env):
            print(f"[perf_lint --self-test] FAIL: did not catch raw getenv spam: {errs_tune_env}", file=sys.stderr)
            return 1

    print(
        "[perf_lint --self-test] PASS (caught reintroduced legacy paths across CMake/runtime/scripts/doc-table; "
        "exempted history & explicit old->new migration table; verified TuningConfig doc-drift & raw-getenv guards)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Loom static perf & architecture CI linter")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    ap.add_argument("--cubin-audit", type=pathlib.Path, default=None)
    ap.add_argument("--self-test", action="store_true", help="Run negative/positive self-tests for lint guards")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    errors: list[str] = []
    errors.extend(check_c11_firewall(args.root))
    errors.extend(check_platform_firewall(args.root))
    errors.extend(check_cuda_graph_safety(args.root))
    errors.extend(check_no_hot_sync(args.root))
    errors.extend(check_rust_no_unwrap(args.root))
    errors.extend(check_no_legacy_paths(args.root))
    errors.extend(check_tuning_env_hygiene(args.root))
    cubin_msg = ""
    if args.cubin_audit is not None:
        cubin_errs, total_k, cutlass_tot, cutlass_stk = check_cubin_spills(args.cubin_audit)
        errors.extend(cubin_errs)
        errors.extend(check_cubin_uninit_ur(args.cubin_audit))
        custom_k = total_k - cutlass_tot
        cubin_msg = f", cubin-audit 0/{custom_k} custom spills, 0 uninit-UR ({cutlass_tot} CUTLASS: {cutlass_stk}<=16B)"

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        print(f"[perf_lint] FAILED with {len(errors)} issue(s).", file=sys.stderr)
        return 1

    print(
        "[perf_lint] ALL CHECKS PASSED (C11 & platform firewall, CUDA Graph safety, "
        f"zero hot sync, zero Rust unwrap, zero legacy paths, tuning/env hygiene{cubin_msg})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
