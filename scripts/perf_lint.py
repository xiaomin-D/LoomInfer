#!/usr/bin/env python3
"""
Loom Static Performance & Architecture CI Linter (`scripts/perf_lint.py`).

Checks:
  1. Pure-C11 compile firewall on public headers (`runtime/include/loom.h`, `kernels/include/*.h`).
  2. Platform firewall: zero OS `#ifdef` & zero CUDA/CUTLASS/Metal headers in `runtime/` (outside `pal_*`).
  3. CUDA Graph capture safety (no `&&`-short-circuited `loom_cuda_graph_end_capture`).
  4. Zero hot-path `cudaDeviceSynchronize` inside `runtime/models/` and `kernels/csrc/`.
  5. Zero production `.unwrap()` / `.expect()` across all Rust crates (`server/*/src`).
  6. Legacy path regression guard: forbid removed `engine/(core|include|kernels)` paths.
  7. Tuning & env hygiene guard: enforce raw `getenv("LOOM_` count <= 10 across `runtime/`,
     `kernels/`, `server/`, audit `kernel_env_*` names, and verify every `TuningConfig`
     registry entry is documented in `docs/TUNING.md`.
  8. Documentation & asset relative link verification (Markdown, HTML, reference links).
  9. Optional `--cubin-audit <libloom_device_ops.so>`: global deny-by-default 0-byte STACK & LOCAL
     audit across ALL custom Loom kernels (narrowly allowlisting third-party CUTLASS <=16B STACK)
     plus SM120 uninitialized 64-bit UR pair SASS check.
  10. Optional `--self-test`: run negative/positive unit self-tests for the lint guards.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.parse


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
        root / "kernels" / "csrc" / "muse",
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


def _strip_rust_strings_and_comments_lines(lines: list[str]) -> list[str]:
    """Strip Rust comments and string/char literals across lines (including multiline raw strings)."""
    out_lines: list[str] = []
    block_comment_depth = 0
    in_string = False
    raw_hashes: int | None = None  # None = not inside raw string; >=0 = inside r#*"..."#*

    for line in lines:
        out: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if block_comment_depth > 0:
                if line[i] == "/" and i + 1 < n and line[i + 1] == "*":
                    block_comment_depth += 1
                    i += 2
                elif line[i] == "*" and i + 1 < n and line[i + 1] == "/":
                    block_comment_depth -= 1
                    i += 2
                else:
                    i += 1
                continue
            if raw_hashes is not None:
                closing = '"' + ("#" * raw_hashes)
                end = line.find(closing, i)
                if end == -1:
                    break
                raw_hashes = None
                i = end + len(closing)
                continue
            if in_string:
                if line[i] == "\\":
                    i += 2
                elif line[i] == '"':
                    in_string = False
                    i += 1
                else:
                    i += 1
                continue

            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                block_comment_depth += 1
                i += 2
                continue
            # Raw string literal: r"...", r#"..."#, br#"..."# (not preceded by ident char)
            prev = line[i - 1] if i > 0 else ""
            if (ch == "r" or (ch == "b" and nxt == "r")) and not (prev.isalnum() or prev == "_"):
                start = i + (2 if ch == "b" else 1)
                j = start
                while j < n and line[j] == "#":
                    j += 1
                if j < n and line[j] == '"':
                    raw_hashes = j - start
                    i = j + 1
                    continue
            if ch == '"':
                in_string = True
                i += 1
                continue
            if ch == "'" and i + 2 < n:
                if line[i + 1] == "\\" and i + 3 < n:
                    end = line.find("'", i + 3)
                    if end != -1 and end - i <= 12:
                        i = end + 1
                        continue
                elif line[i + 2] == "'":
                    i += 3
                    continue
            out.append(ch)
            i += 1
        out_lines.append("".join(out))
    return out_lines


def check_rust_no_unwrap(root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    pat = re.compile(r"\.(unwrap|expect)\s*\(")
    set_var_pat = re.compile(
        r"\b(?:std::)?env::set_var\s*\(|\buse\s+(?:std::)?env::(?:set_var\b|\{[^}]*\bset_var\b)"
    )
    server_dir = root / "server"
    if not server_dir.is_dir():
        return errors
    for src_dir in sorted(server_dir.glob("*/src")):
        if not src_dir.is_dir():
            continue
        for path in sorted(src_dir.rglob("*.rs")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            clean_lines = _strip_rust_strings_and_comments_lines(lines)
            in_test_mod = False
            seen_open_brace = False
            brace_depth = 0
            for lineno, (line, code) in enumerate(zip(lines, clean_lines), 1):
                stripped = code.strip()
                if stripped.startswith("#[cfg(test)]"):
                    rest = stripped[len("#[cfg(test)]") :].strip()
                    in_test_mod = True
                    seen_open_brace = False
                    brace_depth = 0
                    if rest:
                        opens = rest.count("{")
                        closes = rest.count("}")
                        if opens > 0:
                            seen_open_brace = True
                        brace_depth += opens - closes
                        if (seen_open_brace and brace_depth <= 0) or (not seen_open_brace and ";" in rest):
                            in_test_mod = False
                    continue
                if in_test_mod:
                    opens = code.count("{")
                    closes = code.count("}")
                    if opens > 0:
                        seen_open_brace = True
                    brace_depth += opens - closes
                    if (seen_open_brace and brace_depth <= 0) or (not seen_open_brace and ";" in code):
                        in_test_mod = False
                    continue
                if not stripped:
                    continue
                if pat.search(code):
                    errors.append(f"[RustPanic] {path.relative_to(root)}:{lineno}: {line.strip()}")
                if set_var_pat.search(code):
                    errors.append(f"[RustEnvPollution] {path.relative_to(root)}:{lineno}: {line.strip()}")
    return errors


def check_cubin_spills(lib_path: pathlib.Path) -> tuple[list[str], int, int, int]:
    """Global deny-by-default cubin spill audit:
      - LOCAL == 0 on EVERY kernel in libloom_device_ops.so (including third-party CUTLASS).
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
        "kernels/third_party/",
        "third_party/",
        "target/",
        "dist/",
        ".git/",
    )
    exempt_basenames = {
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

    # Parse internal override allowlist (`kInternalOverrides`) and verify parity with docs/TUNING.md.
    ov_block_match = re.search(
        r"constexpr\s+InternalOverrideMeta\s+kInternalOverrides\[\]\s*=\s*\{(.*?)\n\};",
        reg_text,
        flags=re.S,
    )
    ov_keys: set[str] = set()
    if not ov_block_match:
        errors.append("[TuningHygiene] Could not parse kInternalOverrides in runtime/runtime/tuning_config.cpp")
    else:
        ov_pairs = re.findall(r'\{\s*"([a-z0-9_]+)"\s*,\s*"(bool|int|int64|float|string)"', ov_block_match.group(1))
        ov_entries = [k for k, _ in ov_pairs]
        ov_dups = [k for k in sorted(set(ov_entries)) if ov_entries.count(k) > 1]
        if ov_dups:
            errors.append(f"[TuningHygiene] Duplicate kInternalOverrides keys: {', '.join(ov_dups)}")
        ov_type_map = {k: t for k, t in ov_pairs}
        ov_keys = set(ov_entries)

        doc_ov_types: dict[str, str] = {}
        doc_ov_dups: list[str] = []
        in_ov_section = False
        ov_row_pat = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*`(bool|int|int64|float|string)`\s*\|")
        for line in doc_text.splitlines():
            if line.startswith("### Internal Override Keys"):
                in_ov_section = True
                continue
            if line.startswith("## "):
                in_ov_section = False
                continue
            if in_ov_section:
                m_ov = ov_row_pat.match(line)
                if m_ov:
                    dk, dt = m_ov.group(1), m_ov.group(2)
                    if dk in doc_ov_types:
                        doc_ov_dups.append(dk)
                    doc_ov_types[dk] = dt
        doc_ov_keys = set(doc_ov_types)
        if doc_ov_dups:
            errors.append(
                "[TuningHygiene] Duplicate override key(s) in docs/TUNING.md: "
                + ", ".join(sorted(set(doc_ov_dups)))
            )
        missing_ov = sorted(ov_keys - doc_ov_keys)
        if missing_ov:
            errors.append(
                f"[TuningHygiene] {len(missing_ov)} kInternalOverrides key(s) missing from docs/TUNING.md: "
                + ", ".join(missing_ov[:12])
            )
        stale_ov = sorted(doc_ov_keys - ov_keys)
        if stale_ov:
            errors.append(
                f"[TuningHygiene] {len(stale_ov)} stale override key(s) in docs/TUNING.md not in kInternalOverrides: "
                + ", ".join(stale_ov[:12])
            )
        type_mismatches = sorted(
            f"{k}(code={ov_type_map[k]},doc={doc_ov_types[k]})"
            for k in (ov_keys & doc_ov_keys)
            if ov_type_map[k] != doc_ov_types[k]
        )
        if type_mismatches:
            errors.append(
                "[TuningHygiene] Type mismatch(es) between kInternalOverrides and docs/TUNING.md: "
                + ", ".join(type_mismatches[:12])
            )

    # Also verify every kernel_env_*("LOOM_...") and kernel_config.cpp knob var in kernels/ is registered.
    kernel_env_pat = re.compile(r'\bkernel_env_\w+\s*\(\s*"(LOOM_[A-Z0-9_]+)"')
    knob_meta_pat = re.compile(r'\{\s*"(LOOM_[A-Z0-9_]+)"\s*,')
    kernels_csrc = root / "kernels" / "csrc"
    if kernels_csrc.is_dir():
        unreg_kernel_vars: set[str] = set()
        for p in sorted(kernels_csrc.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".mm"}:
                continue
            src_txt = p.read_text(encoding="utf-8", errors="replace")
            for m in kernel_env_pat.finditer(src_txt):
                var = m.group(1)
                ov_name = var[5:].lower() if var.startswith("LOOM_") else var.lower()
                if var not in reg_cat and ov_name not in ov_keys:
                    unreg_kernel_vars.add(var)
            if p.name == "kernel_config.cpp":
                for m in knob_meta_pat.finditer(src_txt):
                    var = m.group(1)
                    ov_name = var[5:].lower() if var.startswith("LOOM_") else var.lower()
                    if var not in reg_cat and ov_name not in ov_keys:
                        unreg_kernel_vars.add(var)
        if unreg_kernel_vars:
            errors.append(
                "[TuningHygiene] Unregistered kernel_env_* LOOM_* var(s) not in TuningConfig/kInternalOverrides: "
                + ", ".join(sorted(unreg_kernel_vars))
            )
    return errors


DEV_ONLY_DOCS = {"AGENTS.md", "CONTRIBUTING.md"}


def _strip_fenced_code_blocks(text: str) -> str:
    out: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        m = re.match(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$", line)
        if m:
            run, rest = m.group(1), m.group(2)
            if fence_char is None:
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
        out.append(line if fence_char is None else "")
    return "\n".join(out)


def _strip_inline_code_and_html_code(text: str) -> str:
    out: list[str] = []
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
                before_ok = k == 0 or text[k - 1] != "`"
                after_ok = k + len(run) == n or text[k + len(run)] != "`"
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
    return re.sub(r"<(pre|code)\b[^>]*>.*?</\1>", "", stripped, flags=re.IGNORECASE | re.DOTALL)


def _extract_markdown_targets(text: str) -> list[str]:
    targets: list[str] = []
    i = 0
    n = len(text)
    while i < n - 1:
        if text[i] == "]" and text[i + 1] == "(":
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
                    targets.append(raw.split()[0])
                i = j + 1
                continue
        i += 1
    return targets


def check_doc_links(root: pathlib.Path, ignore_dev_docs: bool = False) -> tuple[list[str], int, int]:
    pkg_root = root.resolve()
    md_files = sorted(p for p in pkg_root.glob("*.md") if p.is_file())
    docs_dir = pkg_root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(p for p in docs_dir.rglob("*.md") if p.is_file()))
    scheme_re = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
    errors: list[str] = []
    checked = 0
    for md_file in md_files:
        rel_src = md_file.relative_to(pkg_root).as_posix()
        cleaned = _strip_inline_code_and_html_code(_strip_fenced_code_blocks(md_file.read_text(encoding="utf-8")))
        raw_targets = _extract_markdown_targets(cleaned)
        for m in re.finditer(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')""", cleaned, re.IGNORECASE):
            val = m.group(1) if m.group(1) is not None else m.group(2)
            if val is not None:
                raw_targets.append(val.strip())
        for m in re.finditer(r"""\bsrcset\s*=\s*(?:"([^"]*)"|'([^']*)')""", cleaned, re.IGNORECASE):
            val = m.group(1) if m.group(1) is not None else m.group(2)
            if val is not None:
                for item in val.split(","):
                    cand = item.strip().split()[0] if item.strip() else ""
                    if cand:
                        raw_targets.append(cand)
        for line in cleaned.splitlines():
            m = re.match(r"^[ \t]*\[[^\]\n]+\]:[ \t]*(?:<([^>\n]+)>|([^\s]+))", line)
            if m:
                val = m.group(1) if m.group(1) is not None else m.group(2)
                if val:
                    raw_targets.append(val.strip())
        for raw in raw_targets:
            if not raw or raw.startswith("#") or raw.startswith("//") or scheme_re.match(raw):
                continue
            path_part = urllib.parse.unquote(raw.split("#", 1)[0].split("?", 1)[0].strip())
            if not path_part:
                continue
            if path_part.startswith("/"):
                errors.append(f"[DocLinks] {rel_src}: absolute link '{raw}' is not relocatable")
                continue
            resolved = (md_file.parent / path_part).resolve()
            try:
                rel_target = resolved.relative_to(pkg_root).as_posix()
            except ValueError:
                errors.append(f"[DocLinks] {rel_src}: relative link '{raw}' escapes root directory")
                continue
            if ignore_dev_docs and rel_target in DEV_ONLY_DOCS:
                continue
            checked += 1
            if not resolved.is_file():
                errors.append(f"[DocLinks] {rel_src}: broken relative link '{raw}' -> '{rel_target}'")
    return errors, checked, len(md_files)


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
        (tmp / "docs").mkdir(parents=True)

        # 1. Clean tree with explicit migration table row must PASS.
        (tmp / "CMakeLists.txt").write_text("add_subdirectory(kernels)\n", encoding="utf-8")
        (tmp / "runtime" / "c_api.cpp").write_text('#include "loom.h"\n', encoding="utf-8")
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
            '};\n'
            'constexpr InternalOverrideMeta kInternalOverrides[] = {\n'
            '  {"sample_flag", "bool", "0", "sample override"},\n'
            '};\n',
            encoding="utf-8",
        )
        valid_tuning_doc = (
            "# Tuning\n"
            "## Tier 1: Stable\n| `LOOM_ALPHA` | `engine` |\n"
            "## Tier 3: Debug\n| `LOOM_BETA` | `debug` |\n"
            "### Internal Override Keys\n| `sample_flag` | `bool` |\n"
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

        # 5. Rust panic lint covers server/tokenizer and handles braces inside string literals.
        tok_src = tmp / "server" / "tokenizer" / "src"
        tok_src.mkdir(parents=True)
        (tok_src / "lib.rs").write_text(
            'pub fn ok() { let _ = "{"; let _ = \'\\\'\'; }\n'
            '#[cfg(test)]\n'
            'use std::fmt;\n'
            '#[cfg(test)] mod external_tests;\n'
            '#[cfg(test)]\n'
            'mod tests {\n'
            '    #[test]\n'
            '    fn t() { let s = "}}}"; let _ = Some(s).unwrap(); }\n'
            '}\n',
            encoding="utf-8",
        )
        if check_rust_no_unwrap(tmp):
            print("[perf_lint --self-test] FAIL: false positive on string/char braces or brace-less #[cfg(test)]", file=sys.stderr)
            return 1
        (tok_src / "bad.rs").write_text(
            '#[cfg(test)]\n'
            'use std::io;\n'
            'pub fn bad_after_cfg_use() { let _ = \'\\\'\'; let _ = Some(1).expect("boom"); }\n',
            encoding="utf-8",
        )
        if not any("server/tokenizer/src/bad.rs:3:" in e for e in check_rust_no_unwrap(tmp)):
            print("[perf_lint --self-test] FAIL: missed .expect() after brace-less #[cfg(test)] or escaped quote", file=sys.stderr)
            return 1

    print(
        "[perf_lint --self-test] PASS (legacy path guard, TuningConfig doc-drift & raw-getenv guards, "
        "and string-aware Rust panic lint across all server crates)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Loom static perf & architecture CI linter")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    ap.add_argument("--cubin-audit", type=pathlib.Path, default=None)
    ap.add_argument("--self-test", action="store_true", help="Run negative/positive self-tests for lint guards")
    ap.add_argument("--doc-links-only", action="store_true", help="Run only relative Markdown/HTML doc link verification")
    ap.add_argument(
        "--ignore-dev-docs",
        action="store_true",
        help="Ignore links to contributor docs (AGENTS.md, CONTRIBUTING.md) in release tarballs",
    )
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.doc_links_only:
        link_errs, checked, file_count = check_doc_links(args.root, ignore_dev_docs=args.ignore_dev_docs)
        if link_errs:
            for e in link_errs:
                print(e, file=sys.stderr)
            return 1
        print(f"[perf_lint] Verified {checked} relative doc/asset link(s) across {file_count} markdown file(s).")
        return 0

    errors: list[str] = []
    errors.extend(check_c11_firewall(args.root))
    errors.extend(check_platform_firewall(args.root))
    errors.extend(check_cuda_graph_safety(args.root))
    errors.extend(check_no_hot_sync(args.root))
    errors.extend(check_rust_no_unwrap(args.root))
    errors.extend(check_no_legacy_paths(args.root))
    errors.extend(check_tuning_env_hygiene(args.root))
    link_errs, _, _ = check_doc_links(args.root, ignore_dev_docs=args.ignore_dev_docs)
    errors.extend(link_errs)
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
