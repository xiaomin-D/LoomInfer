#!/usr/bin/env python3
"""Permanent regression suite for Qwen4 low-VRAM on-demand embedding speculative verify.

Locks the exact regression trigger:
  LOOM_VRAM_BUDGET_GIB=12
  LOOM_QWEN4_V2_POOLS=1
  LOOM_QWEN4_EMBED_IN_RAM=0
across both CUDA Graph ON (LOOM_QWEN4_CUDA_GRAPH=1) and OFF (LOOM_QWEN4_CUDA_GRAPH=0),
scrubs both DFlash2 disable aliases (LOOM_DISABLE_DFLASH2 and LOOM_QWEN4_DISABLE_DFLASH2),
and asserts BOTH activation markers ([V2Pools] and [ShuttleEmbed]), the [Loom:perf]
drafter/graph mode, and Tier 1/Tier 2 0-ULP parity so the test can never pass silently
without exercising the target path.

Usage:
  # Validator self-tests (always runs in CI / make test-scripts without weights):
  python3 tests/test_qwen4_low_vram_spec.py

  # Live real-weight GPU regression:
  LOOM_TEST_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-NVFP4 \
    LOOM_TEST_VERIFY_BIN=/path/to/build/loom-verify \
    python3 tests/test_qwen4_low_vram_spec.py
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

REQUIRED_V2_POOLS_MARKER = "[Loom][Qwen4][V2Pools] Fixed-Address Pools Active ("
REQUIRED_SHUTTLE_EMBED_MARKER = (
    "[Loom][Qwen4][ShuttleEmbed] On-demand F_NOCACHE embed_tokens active ("
)

PERF_LINE_RE = re.compile(
    r"\[Loom:perf\] model=Qwen4-35B-A3B\b[^\n]*\bdrafter=([A-Za-z0-9_]+)(?:\(k=(\d+)\))?"
    r"[^\n]*\bgraph=([01])\b"
)
TIER1_PASS_RE = re.compile(
    r"\[Tier 1 — Token-Level SPEC-EXACT\] PASS: (\d+)/(\d+) tokens identical "
    r"\(draft_k=0 vs draft_k=(\d+)\)"
)
TIER1_FAIL_RE = re.compile(r"\[Tier 1 — Token-Level SPEC-EXACT\] FAIL\b")
TIER2_RE = re.compile(
    r"\[Tier 2 — Logit/Float Parity\] (\d+) decode tokens \((\d+) logprob entries\) \| "
    r"max_abs_diff=([^\s|]+) \| max_ulp=(\d+) \| top_id_mismatches=(\d+)"
)

# Each decode token checks the sampled token logprob plus top-20 logprobs = 21 entries.
ENTRIES_PER_DECODE_TOKEN = 21

LOCKED_LOW_VRAM_ENV = {
    "LOOM_VRAM_BUDGET_GIB": "12",
    "LOOM_QWEN4_V2_POOLS": "1",
    "LOOM_QWEN4_EMBED_IN_RAM": "0",
}

DFLASH2_DISABLE_ALIASES = (
    "LOOM_DISABLE_DFLASH2",
    "LOOM_QWEN4_DISABLE_DFLASH2",
)

DEFAULT_CASES = (
    {
        "name": "dflash2_graph_on",
        "draft_k": 7,
        "expected_drafter": "DFlash2",
        "gen_steps": 16,
        "seed": 0,
        "cuda_graph": 1,
        "disable_dflash2": False,
    },
    {
        "name": "dflash2_graph_off",
        "draft_k": 7,
        "expected_drafter": "DFlash2",
        "gen_steps": 16,
        "seed": 0,
        "cuda_graph": 0,
        "disable_dflash2": False,
    },
    {
        "name": "mtp_graph_off",
        "draft_k": 5,
        "expected_drafter": "MTP",
        "gen_steps": 16,
        "seed": 0,
        "cuda_graph": 0,
        "disable_dflash2": True,
    },
)


def build_case_env(
    base_env: dict[str, str],
    *,
    cuda_graph: int,
    disable_dflash2: bool,
    lib_dir: Path | None = None,
) -> dict[str, str]:
    """Construct an isolated env with the low-VRAM V2Pools + ShuttleEmbed trigger locked."""
    env = dict(base_env)
    env.update(LOCKED_LOW_VRAM_ENV)
    graph_str = "1" if int(cuda_graph) else "0"
    env["LOOM_QWEN4_CUDA_GRAPH"] = graph_str
    env["LOOM_CUDA_GRAPH"] = graph_str
    for alias in DFLASH2_DISABLE_ALIASES:
        env.pop(alias, None)
    if disable_dflash2:
        env["LOOM_DISABLE_DFLASH2"] = "1"
    if lib_dir is not None:
        lib_var = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        prev = env.get(lib_var, "")
        env[lib_var] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    return env


def validate_low_vram_verify_output(
    output: str,
    *,
    expected_steps: int,
    expected_draft_k: int,
    expected_drafter: str,
    expected_graph: int,
    max_allowed_ulp: int = 0,
) -> dict[str, int | str]:
    """Validate activation logs, [Loom:perf] drafter/graph mode, and Tier 1/2 0-ULP parity."""
    errors: list[str] = []

    if REQUIRED_V2_POOLS_MARKER not in output:
        errors.append(
            f"missing V2Pools activation log ({REQUIRED_V2_POOLS_MARKER!r}): "
            "low-VRAM V2Pools path was not triggered"
        )
    if REQUIRED_SHUTTLE_EMBED_MARKER not in output:
        errors.append(
            f"missing ShuttleEmbed activation log ({REQUIRED_SHUTTLE_EMBED_MARKER!r}): "
            "on-demand L3 embedding path was not triggered"
        )

    perf = PERF_LINE_RE.search(output)
    if perf is None:
        errors.append("missing [Loom:perf] Qwen4 drafter/graph summary line")
        perf_drafter = ""
        perf_graph = -1
    else:
        perf_drafter = perf.group(1)
        perf_graph = int(perf.group(3))
        if perf_drafter != expected_drafter:
            errors.append(
                f"[Loom:perf] drafter mismatch: got {perf_drafter!r}, expected {expected_drafter!r}"
            )
        if perf_graph != int(expected_graph):
            errors.append(
                f"[Loom:perf] graph mismatch: got graph={perf_graph}, expected graph={int(expected_graph)}"
            )

    if TIER1_FAIL_RE.search(output):
        errors.append("Tier 1 SPEC-EXACT reported FAIL")

    t1 = TIER1_PASS_RE.search(output)
    if t1 is None:
        errors.append("missing Tier 1 SPEC-EXACT PASS summary line")
        matched_ok = matched_total = matched_k = -1
    else:
        matched_ok, matched_total, matched_k = (int(t1.group(1)), int(t1.group(2)), int(t1.group(3)))
        if matched_ok != expected_steps or matched_total != expected_steps:
            errors.append(
                f"Tier 1 token count mismatch: got {matched_ok}/{matched_total}, "
                f"expected {expected_steps}/{expected_steps}"
            )
        if matched_k != expected_draft_k:
            errors.append(
                f"Tier 1 draft_k mismatch: got draft_k={matched_k}, expected draft_k={expected_draft_k}"
            )

    # First generated token comes from prefill; Tier 2 checks the remaining (gen_steps - 1) decode tokens.
    expected_decode_tokens = max(expected_steps - 1, 0)
    expected_min_entries = expected_decode_tokens * ENTRIES_PER_DECODE_TOKEN

    t2 = TIER2_RE.search(output)
    if t2 is None:
        errors.append("missing Tier 2 Logit/Float Parity summary line")
        t2_tokens = t2_entries = t2_ulp = t2_top_mis = -1
        t2_abs = ""
    else:
        t2_tokens = int(t2.group(1))
        t2_entries = int(t2.group(2))
        t2_abs = t2.group(3)
        t2_ulp = int(t2.group(4))
        t2_top_mis = int(t2.group(5))
        if t2_tokens != expected_decode_tokens:
            errors.append(
                f"Tier 2 decode token count mismatch: got {t2_tokens}, expected {expected_decode_tokens}"
            )
        if t2_entries < expected_min_entries:
            errors.append(
                f"Tier 2 partial logprob coverage: got {t2_entries} entries, "
                f"expected >= {expected_min_entries} ({expected_decode_tokens} x {ENTRIES_PER_DECODE_TOKEN})"
            )
        if t2_ulp > max_allowed_ulp:
            errors.append(f"Tier 2 max_ulp={t2_ulp} exceeds limit {max_allowed_ulp}")
        if t2_top_mis != 0:
            errors.append(f"Tier 2 top_id_mismatches={t2_top_mis} (expected 0)")

    if errors:
        raise AssertionError("; ".join(errors))

    return {
        "drafter": perf_drafter,
        "graph": perf_graph,
        "tier1_tokens": matched_ok,
        "draft_k": matched_k,
        "tier2_tokens": t2_tokens,
        "tier2_entries": t2_entries,
        "max_abs_diff": t2_abs,
        "max_ulp": t2_ulp,
        "top_id_mismatches": t2_top_mis,
    }


def select_cases(requested_raw: str) -> list[dict[str, object]]:
    """Resolve LOOM_TEST_QWEN4_CASES and fail fast on any unknown or empty case name."""
    stripped = requested_raw.strip()
    if not stripped:
        return [dict(c) for c in DEFAULT_CASES]

    tokens = [part.strip() for part in stripped.split(",")]
    if any(not tok for tok in tokens):
        raise AssertionError(
            f"Invalid empty entry in LOOM_TEST_QWEN4_CASES={requested_raw!r}"
        )

    known = {str(c["name"]): dict(c) for c in DEFAULT_CASES}
    unknown = [tok for tok in tokens if tok not in known]
    if unknown:
        raise AssertionError(
            f"Unknown LOOM_TEST_QWEN4_CASES entries: {unknown!r} "
            f"(valid: {sorted(known)!r})"
        )

    seen: set[str] = set()
    selected: list[dict[str, object]] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            selected.append(known[tok])
    return selected


def resolve_verify_bin(repo_root: Path) -> Path:
    explicit = os.environ.get("LOOM_TEST_VERIFY_BIN", "").strip()
    if explicit:
        cand = Path(explicit).expanduser().resolve()
        if not (cand.is_file() and os.access(cand, os.X_OK)):
            raise AssertionError(f"LOOM_TEST_VERIFY_BIN is not an executable file: {cand}")
        return cand

    for rel in ("build/loom-verify", "build_mac/loom-verify"):
        cand = (repo_root / rel).resolve()
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise AssertionError(
        f"loom-verify binary not found under {repo_root}/build or {repo_root}/build_mac "
        "(set LOOM_TEST_VERIFY_BIN to override)"
    )


class TestQwen4LowVramSpecRegression(unittest.TestCase):
    SAMPLE_DFLASH2_GRAPH_ON_LOG = "\n".join(
        [
            "[Loom][Qwen4][V2Pools] Fixed-Address Pools Active (+1.20 GiB VRAM, +2.00 GiB L2 Host): RecurrentPool=18 slots",
            "[Loom][Qwen4][ShuttleEmbed] On-demand F_NOCACHE embed_tokens active (freed 0.52 GiB -> L2 expert pool, 8 MiB host cache)",
            "[Loom:perf] model=Qwen4-35B-A3B backend=CUDA(SM12.0) dense=bf16 hc=bf16 lm_head=bf16 kv=fp8 drafter=DFlash2(k=7) graph=1 vram=11.34GiB host_pin=16.88GiB prefix_budget=256MiB max_ctx=1048576",
            "[loom-verify][P1] [Tier 1 — Token-Level SPEC-EXACT] PASS: 16/16 tokens identical (draft_k=0 vs draft_k=7)",
            "[loom-verify][P1] [Tier 2 — Logit/Float Parity] 15 decode tokens (315 logprob entries) | max_abs_diff=0 | max_ulp=0 | top_id_mismatches=0",
        ]
    )

    SAMPLE_MTP_GRAPH_OFF_LOG = "\n".join(
        [
            "[Loom][Qwen4][DFlash2] Disabled via LOOM_DISABLE_DFLASH2",
            "[Loom][Qwen4][V2Pools] Fixed-Address Pools Active (+1.20 GiB VRAM, +2.00 GiB L2 Host): RecurrentPool=18 slots",
            "[Loom][Qwen4][ShuttleEmbed] On-demand F_NOCACHE embed_tokens active (freed 0.52 GiB -> L2 expert pool, 8 MiB host cache)",
            "[Loom:perf] model=Qwen4-35B-A3B backend=CUDA(SM12.0) dense=bf16 hc=bf16 lm_head=bf16 kv=fp8 drafter=MTP(k=7) graph=0 vram=11.32GiB host_pin=16.88GiB prefix_budget=256MiB max_ctx=1048576",
            "[loom-verify][P1] [Tier 1 — Token-Level SPEC-EXACT] PASS: 16/16 tokens identical (draft_k=0 vs draft_k=5)",
            "[loom-verify][P1] [Tier 2 — Logit/Float Parity] 15 decode tokens (315 logprob entries) | max_abs_diff=0 | max_ulp=0 | top_id_mismatches=0",
        ]
    )

    def test_validator_replays_real_dflash2_and_mtp_logs(self) -> None:
        df = validate_low_vram_verify_output(
            self.SAMPLE_DFLASH2_GRAPH_ON_LOG,
            expected_steps=16,
            expected_draft_k=7,
            expected_drafter="DFlash2",
            expected_graph=1,
        )
        self.assertEqual(df["drafter"], "DFlash2")
        self.assertEqual(df["graph"], 1)
        self.assertEqual(df["tier1_tokens"], 16)
        self.assertEqual(df["tier2_tokens"], 15)
        self.assertEqual(df["tier2_entries"], 315)
        self.assertEqual(df["max_ulp"], 0)

        mtp = validate_low_vram_verify_output(
            self.SAMPLE_MTP_GRAPH_OFF_LOG,
            expected_steps=16,
            expected_draft_k=5,
            expected_drafter="MTP",
            expected_graph=0,
        )
        self.assertEqual(mtp["drafter"], "MTP")
        self.assertEqual(mtp["graph"], 0)
        self.assertEqual(mtp["draft_k"], 5)
        self.assertEqual(mtp["tier2_tokens"], 15)
        self.assertEqual(mtp["tier2_entries"], 315)

    def test_validator_rejects_missing_activation_logs(self) -> None:
        no_v2 = "\n".join(
            line
            for line in self.SAMPLE_DFLASH2_GRAPH_ON_LOG.splitlines()
            if REQUIRED_V2_POOLS_MARKER not in line
        )
        with self.assertRaisesRegex(AssertionError, "missing V2Pools activation log"):
            validate_low_vram_verify_output(
                no_v2,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        no_embed = "\n".join(
            line
            for line in self.SAMPLE_DFLASH2_GRAPH_ON_LOG.splitlines()
            if REQUIRED_SHUTTLE_EMBED_MARKER not in line
        )
        with self.assertRaisesRegex(AssertionError, "missing ShuttleEmbed activation log"):
            validate_low_vram_verify_output(
                no_embed,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

    def test_validator_rejects_wrong_drafter_or_graph_mode(self) -> None:
        # MTP running when DFlash2 was expected (e.g. leaked LOOM_QWEN4_DISABLE_DFLASH2=1).
        mtp_with_k7 = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace("drafter=DFlash2(k=7)", "drafter=MTP(k=7)")
        with self.assertRaisesRegex(AssertionError, "drafter mismatch"):
            validate_low_vram_verify_output(
                mtp_with_k7,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        # Graph OFF when Graph ON was expected.
        wrong_graph = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace("graph=1", "graph=0")
        with self.assertRaisesRegex(AssertionError, "graph mismatch"):
            validate_low_vram_verify_output(
                wrong_graph,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        # Missing [Loom:perf] line entirely.
        no_perf = "\n".join(
            line for line in self.SAMPLE_DFLASH2_GRAPH_ON_LOG.splitlines() if "[Loom:perf]" not in line
        )
        with self.assertRaisesRegex(AssertionError, "missing \\[Loom:perf\\]"):
            validate_low_vram_verify_output(
                no_perf,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

    def test_validator_rejects_partial_entries_nonzero_ulp_and_tier1_fail(self) -> None:
        partial_entries = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace(
            "(315 logprob entries)", "(105 logprob entries)"
        )
        with self.assertRaisesRegex(AssertionError, "partial logprob coverage"):
            validate_low_vram_verify_output(
                partial_entries,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        wrong_decode_count = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace(
            "15 decode tokens", "16 decode tokens"
        )
        with self.assertRaisesRegex(AssertionError, "Tier 2 decode token count mismatch"):
            validate_low_vram_verify_output(
                wrong_decode_count,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        bad_ulp = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace("max_ulp=0", "max_ulp=1")
        with self.assertRaisesRegex(AssertionError, "max_ulp=1"):
            validate_low_vram_verify_output(
                bad_ulp,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

        bad_t1 = self.SAMPLE_DFLASH2_GRAPH_ON_LOG.replace(
            "PASS: 16/16 tokens identical (draft_k=0 vs draft_k=7)",
            "FAIL at token 2: ref(draft_k=0)=254 != spec(draft_k=7)=100",
        )
        with self.assertRaisesRegex(AssertionError, "Tier 1 SPEC-EXACT reported FAIL"):
            validate_low_vram_verify_output(
                bad_t1,
                expected_steps=16,
                expected_draft_k=7,
                expected_drafter="DFlash2",
                expected_graph=1,
            )

    def test_locked_env_overrides_caller_values_and_scrubs_aliases(self) -> None:
        dirty = {
            "LOOM_VRAM_BUDGET_GIB": "32",
            "LOOM_QWEN4_V2_POOLS": "0",
            "LOOM_QWEN4_EMBED_IN_RAM": "1",
            "LOOM_DISABLE_DFLASH2": "1",
            "LOOM_QWEN4_DISABLE_DFLASH2": "1",
            "LOOM_CUDA_GRAPH": "0",
            "LOOM_QWEN4_CUDA_GRAPH": "0",
        }
        env_on = build_case_env(dirty, cuda_graph=1, disable_dflash2=False)
        self.assertEqual(env_on["LOOM_VRAM_BUDGET_GIB"], "12")
        self.assertEqual(env_on["LOOM_QWEN4_V2_POOLS"], "1")
        self.assertEqual(env_on["LOOM_QWEN4_EMBED_IN_RAM"], "0")
        self.assertEqual(env_on["LOOM_QWEN4_CUDA_GRAPH"], "1")
        self.assertEqual(env_on["LOOM_CUDA_GRAPH"], "1")
        self.assertNotIn("LOOM_DISABLE_DFLASH2", env_on)
        self.assertNotIn("LOOM_QWEN4_DISABLE_DFLASH2", env_on)

        env_off = build_case_env(dirty, cuda_graph=0, disable_dflash2=True)
        self.assertEqual(env_off["LOOM_QWEN4_CUDA_GRAPH"], "0")
        self.assertEqual(env_off["LOOM_CUDA_GRAPH"], "0")
        self.assertEqual(env_off["LOOM_DISABLE_DFLASH2"], "1")
        self.assertNotIn("LOOM_QWEN4_DISABLE_DFLASH2", env_off)

    def test_select_cases_rejects_unknown_names_in_mixed_selection(self) -> None:
        all_cases = select_cases("")
        self.assertEqual([c["name"] for c in all_cases], [c["name"] for c in DEFAULT_CASES])

        subset = select_cases("dflash2_graph_on, mtp_graph_off")
        self.assertEqual([c["name"] for c in subset], ["dflash2_graph_on", "mtp_graph_off"])

        with self.assertRaisesRegex(AssertionError, "mtp_graph_of"):
            select_cases("dflash2_graph_on,mtp_graph_of")

        with self.assertRaisesRegex(AssertionError, "Unknown LOOM_TEST_QWEN4_CASES"):
            select_cases("does_not_exist")

        with self.assertRaisesRegex(AssertionError, "Invalid empty entry"):
            select_cases("dflash2_graph_on,")

    def test_live_qwen4_low_vram_matrix(self) -> None:
        model_raw = os.environ.get("LOOM_TEST_QWEN4_MODEL", "").strip()
        if not model_raw:
            print(
                "[test_qwen4_low_vram_spec] validator-only check PASSED "
                "(set LOOM_TEST_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-NVFP4 for live GPU regression)",
                file=sys.stderr,
            )
            return

        model_dir = Path(model_raw).expanduser().resolve()
        self.assertTrue(model_dir.is_dir(), f"LOOM_TEST_QWEN4_MODEL directory not found: {model_dir}")

        repo_root = Path(__file__).resolve().parents[1]
        verify_bin = resolve_verify_bin(repo_root)

        cases = select_cases(os.environ.get("LOOM_TEST_QWEN4_CASES", ""))

        for case in cases:
            with self.subTest(case=case["name"]):
                env = build_case_env(
                    os.environ,
                    cuda_graph=int(case["cuda_graph"]),
                    disable_dflash2=bool(case["disable_dflash2"]),
                    lib_dir=verify_bin.parent,
                )
                cmd = [
                    str(verify_bin),
                    "--model-dir",
                    str(model_dir),
                    "--seed",
                    str(case["seed"]),
                    "--gen-steps",
                    str(case["gen_steps"]),
                    "--draft-k",
                    str(case["draft_k"]),
                    "--verify-spec-exact",
                    "--check-logits",
                ]
                dflash2_raw = os.environ.get("LOOM_TEST_DFLASH2_DIR", "").strip()
                if dflash2_raw and not case["disable_dflash2"]:
                    dflash2_dir = Path(dflash2_raw).expanduser().resolve()
                    self.assertTrue(
                        dflash2_dir.is_dir(),
                        f"LOOM_TEST_DFLASH2_DIR directory not found: {dflash2_dir}",
                    )
                    cmd.extend(["--dflash2-dir", str(dflash2_dir)])
                proc = subprocess.run(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=300,
                )
                combined = proc.stdout or ""
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{case['name']} exited {proc.returncode}:\n{combined[-4000:]}",
                )
                stats = validate_low_vram_verify_output(
                    combined,
                    expected_steps=int(case["gen_steps"]),
                    expected_draft_k=int(case["draft_k"]),
                    expected_drafter=str(case["expected_drafter"]),
                    expected_graph=int(case["cuda_graph"]),
                    max_allowed_ulp=0,
                )
                print(
                    f"[test_qwen4_low_vram_spec] PASS {case['name']}: "
                    f"V2Pools+ShuttleEmbed active | drafter={stats['drafter']} graph={stats['graph']} | "
                    f"Tier1={stats['tier1_tokens']}/{case['gen_steps']} draft_k={stats['draft_k']} | "
                    f"Tier2={stats['tier2_tokens']}tok/{stats['tier2_entries']}entries "
                    f"max_abs_diff={stats['max_abs_diff']} max_ulp={stats['max_ulp']}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
