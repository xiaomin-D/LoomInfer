#!/usr/bin/env python3
"""Offline regression suite for scripts/install.sh.

Portable across macOS (/bin/bash 3.2, BSD mv/stat) and Linux (GNU bash 5.x,
GNU mv -T / stat -c). Uses zero external dependencies beyond Python 3 stdlib.
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import re
import shutil
import stat as stat_mod
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = Path(
    os.environ.get("LOOM_TEST_INSTALL_SH", str(REPO_ROOT / "scripts" / "install.sh"))
)

REAL_MV = shutil.which("mv") or "/bin/mv"
REAL_MKDIR = shutil.which("mkdir") or "/bin/mkdir"
REAL_STAT = shutil.which("stat") or "/usr/bin/stat"


def detect_expected_platforms() -> list[str]:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return ["macos-arm64"]
    if sys_name == "Linux":
        return ["linux-x86_64-cpu", "linux-x86_64-cuda12"]
    raise RuntimeError(f"Unsupported test OS: {sys_name}")


def detect_package_prefix() -> str:
    text = INSTALL_SH.read_text(encoding="utf-8")
    m = re.search(r'TARBALL="([a-z0-9_-]+)-\$\{VERSION\}-\$\{PLATFORM\}\.tar\.gz"', text)
    return m.group(1) if m else "loom"


def build_offline_dist(dist_dir: Path, version: str) -> None:
    """Create synthetic offline release tarballs + SHA256SUMS.txt in dist_dir."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    pkg_prefix = detect_package_prefix()
    sums_lines: list[str] = []
    for plat in detect_expected_platforms():
        pkg_name = f"{pkg_prefix}-{version}-{plat}"
        tar_name = f"{pkg_name}.tar.gz"
        tar_path = dist_dir / tar_name

        with tarfile.open(tar_path, "w:gz") as tf:
            def add_exec(rel_path: str, body: str) -> None:
                data = body.encode("utf-8")
                ti = tarfile.TarInfo(name=f"{pkg_name}/{rel_path}")
                ti.size = len(data)
                ti.mode = 0o755
                tf.addfile(ti, io.BytesIO(data))

            def add_file(rel_path: str, body: str) -> None:
                data = body.encode("utf-8")
                ti = tarfile.TarInfo(name=f"{pkg_name}/{rel_path}")
                ti.size = len(data)
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(data))

            add_exec("bin/loom-server", f"#!/bin/sh\necho '{version}'\n")
            add_exec("bin/loom-verify", f"#!/bin/sh\necho '{version}'\n")
            add_file("lib/libloom_runner.stub", f"loom-lib-{version}\n")
            add_file("loom.toml.example", f"# loom {version}\n")

        digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
        sums_lines.append(f"{digest}  {tar_name}")

    (dist_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sums_lines) + "\n", encoding="utf-8"
    )


def create_existing_loom_install(prefix: Path, version: str = "v0.1.0") -> None:
    """Populate a valid existing Loom installation at prefix."""
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    for name in ("loom-server", "loom-verify"):
        p = prefix / "bin" / name
        p.write_text(f"#!/bin/sh\necho '{version}'\n", encoding="utf-8")
        p.chmod(0o755)
    (prefix / "lib" / "libloom_runner.stub").write_text(
        f"loom-lib-{version}\n", encoding="utf-8"
    )


def read_installed_version(prefix: Path) -> str:
    server = prefix / "bin" / "loom-server"
    out = subprocess.check_output([str(server)], text=True).strip()
    return out


def extract_recovery_path(stderr: str) -> Path:
    """Extract the exact manual recovery path printed by install.sh."""
    m = re.search(
        r"preserved(?: intact)? at (.+?) \(manual recovery required\)", stderr
    )
    if not m:
        raise AssertionError(f"Could not find recovery path in stderr:\n{stderr}")
    return Path(m.group(1).strip())


def list_sibling_artifacts(prefix: Path) -> list[str]:
    parent = prefix.parent
    base = prefix.name
    if not parent.is_dir():
        return []
    prefixes = (
        f".{base}.stage.",
        f".{base}.backup.",
        f".{base}.loom-install.lock",
    )
    return sorted(
        entry.name
        for entry in parent.iterdir()
        if any(entry.name.startswith(p) for p in prefixes)
    )


MV_WRAPPER_SCRIPT = f"""#!{sys.executable}
import os
import shutil
import signal
import sys
from pathlib import Path

REAL_MV = {REAL_MV!r}
MODE = os.environ.get("LOOM_TEST_MV_MODE", "")
PREFIX = os.environ.get("LOOM_TEST_PREFIX", "")
EXTRA_TARGET = os.environ.get("LOOM_TEST_EXTRA_TARGET", "")

args = sys.argv[1:]
if "--version" in args:
    os.execv(REAL_MV, [REAL_MV] + args)

pos = [a for a in args if not a.startswith("-")]
src = pos[-2] if len(pos) >= 2 else ""
dst = pos[-1] if len(pos) >= 2 else ""

def is_stage_move(s: str, d: str) -> bool:
    return ".stage." in d and d.endswith("/pkg") and not s.endswith("/pkg")

def is_backup_move(s: str, d: str) -> bool:
    return s == PREFIX and ".backup." in d and d.endswith("/old")

def is_swap_move(s: str, d: str) -> bool:
    return ".stage." in s and s.endswith("/pkg") and d == PREFIX

def is_rollback_move(s: str, d: str) -> bool:
    return ".backup." in s and s.endswith("/old") and d == PREFIX

def run_real_mv() -> int:
    import subprocess
    return subprocess.call([REAL_MV] + args)

if MODE == "stage_new" and is_stage_move(src, dst):
    rc = run_real_mv()
    p = Path(PREFIX)
    p.mkdir(parents=True, exist_ok=True)
    (p / "marker.txt").write_text("keep-stage-new", encoding="utf-8")
    sys.exit(rc)

if MODE == "stage_empty" and is_stage_move(src, dst):
    rc = run_real_mv()
    p = Path(PREFIX)
    (p / "marker.txt").write_text("keep-stage-empty", encoding="utf-8")
    sys.exit(rc)

if MODE == "backup_race_restore" and is_backup_move(src, dst):
    p = Path(PREFIX)
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    (p / "marker.txt").write_text("keep-race-restore", encoding="utf-8")
    sys.exit(run_real_mv())

if MODE == "backup_race_occupied" and is_backup_move(src, dst):
    p = Path(PREFIX)
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    (p / "marker.txt").write_text("keep-race-orig", encoding="utf-8")
    rc = run_real_mv()
    p.mkdir(parents=True)
    (p / "marker.txt").write_text("keep-race-occupant", encoding="utf-8")
    sys.exit(rc)

if MODE == "backup_race_symlink" and is_backup_move(src, dst):
    p = Path(PREFIX)
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)
    os.symlink(EXTRA_TARGET, PREFIX)
    sys.exit(run_real_mv())

if MODE == "int_backup" and is_backup_move(src, dst):
    rc = run_real_mv()
    os.kill(os.getppid(), signal.SIGINT)
    sys.exit(rc)

if MODE == "term_backup" and is_backup_move(src, dst):
    rc = run_real_mv()
    os.kill(os.getppid(), signal.SIGTERM)
    sys.exit(rc)

if MODE == "term_rollback_fail":
    if is_backup_move(src, dst):
        rc = run_real_mv()
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(rc)
    if is_rollback_move(src, dst):
        sys.exit(1)

if MODE == "term_after_move" and is_swap_move(src, dst):
    rc = run_real_mv()
    os.kill(os.getppid(), signal.SIGTERM)
    sys.exit(rc)

if MODE == "occupied_dir" and is_swap_move(src, dst):
    p = Path(PREFIX)
    p.mkdir(parents=True, exist_ok=True)
    (p / "marker.txt").write_text("occupied-dir", encoding="utf-8")
    sys.exit(run_real_mv())

if MODE == "occupied_file" and is_swap_move(src, dst):
    Path(PREFIX).write_text("occupied-file", encoding="utf-8")
    sys.exit(run_real_mv())

if MODE == "occupied_rollback":
    if is_swap_move(src, dst):
        sys.exit(1)
    if is_rollback_move(src, dst):
        p = Path(PREFIX)
        p.mkdir(parents=True, exist_ok=True)
        (p / "marker.txt").write_text("occupied-rollback", encoding="utf-8")
        sys.exit(run_real_mv())

if MODE == "rollback_fail":
    if is_swap_move(src, dst) or is_rollback_move(src, dst):
        sys.exit(1)

os.execv(REAL_MV, [REAL_MV] + args)
"""

MKDIR_WRAPPER_SCRIPT = f"""#!{sys.executable}
import os
import signal
import subprocess
import sys

REAL_MKDIR = {REAL_MKDIR!r}
MODE = os.environ.get("LOOM_TEST_MKDIR_MODE", "")
LOCK_PATH = os.environ.get("LOOM_TEST_LOCK_PATH", "")

args = sys.argv[1:]
if LOCK_PATH and LOCK_PATH in args:
    rc = subprocess.call([REAL_MKDIR] + args)
    if MODE == "term_lock" and rc == 0:
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(0)
    if MODE == "term_lock_other_held":
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(rc)
    sys.exit(rc)

os.execv(REAL_MKDIR, [REAL_MKDIR] + args)
"""

SHADOWED_STAT_SCRIPT = f"""#!{sys.executable}
import os
import platform
import sys

# Simulate an opposite-platform `stat` shadowing PATH (e.g., Homebrew GNU
# coreutils `stat` on macOS or BSD `stat` on Linux): accept only the non-native
# flag and reject the native one, forcing install.sh's probe_stat_style() to
# adapt cleanly.
args = sys.argv[1:]
non_native_flag = "-c" if platform.system() == "Darwin" else "-f"
if len(args) == 3 and args[0] == non_native_flag and args[1] == "%d:%i":
    try:
        st = os.lstat(args[2])
        print(f"{{st.st_dev}}:{{st.st_ino}}")
        sys.exit(0)
    except OSError:
        sys.exit(1)
sys.stderr.write("shadowed stat: unsupported option\\n")
sys.exit(1)
"""


class TestInstallScript(unittest.TestCase):
    def setUp(self) -> None:
        raw_tmp = tempfile.mkdtemp(prefix="loom_test_install_")
        self.tmp = Path(os.path.realpath(raw_tmp))
        self.dist_v2 = self.tmp / "dist_v2"
        build_offline_dist(self.dist_v2, "v0.2.0")
        self.bin_dir = self.tmp / "bin"
        self.fake_home = self.tmp / "home"
        self.fake_home.mkdir()
        self.wrap_dir = self.tmp / "wrappers"
        self.wrap_dir.mkdir()

    def tearDown(self) -> None:
        # Ensure any read-only directories created by tests are writable before cleanup.
        for root, dirs, _ in os.walk(self.tmp):
            for d in dirs:
                p = Path(root) / d
                if not p.is_symlink():
                    try:
                        p.chmod(0o755)
                    except OSError:
                        pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _install_wrapper(self, name: str, script: str) -> None:
        p = self.wrap_dir / name
        p.write_text(script, encoding="utf-8")
        p.chmod(0o755)

    def _run_install(
        self,
        prefix: Path | str,
        *,
        dist_dir: Path | None = None,
        bin_dir: Path | str | None = None,
        mv_mode: str = "",
        mkdir_mode: str = "",
        lock_path: Path | None = None,
        extra_target: Path | None = None,
        shadow_stat: bool = False,
        extra_args: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["HOME"] = str(self.fake_home)
        env["TMPDIR"] = str(self.tmp)
        for k in (
            "LOOM_VERSION",
            "LOOM_INSTALL_DIR",
            "LOOM_SYMLINK_DIR",
            "LOOM_REPO",
        ):
            env.pop(k, None)

        use_wrap = False
        if mv_mode:
            self._install_wrapper("mv", MV_WRAPPER_SCRIPT)
            env["LOOM_TEST_MV_MODE"] = mv_mode
            env["LOOM_TEST_PREFIX"] = str(prefix).rstrip("/")
            if extra_target is not None:
                env["LOOM_TEST_EXTRA_TARGET"] = str(extra_target)
            use_wrap = True
        if mkdir_mode:
            self._install_wrapper("mkdir", MKDIR_WRAPPER_SCRIPT)
            env["LOOM_TEST_MKDIR_MODE"] = mkdir_mode
            if lock_path is not None:
                env["LOOM_TEST_LOCK_PATH"] = str(lock_path)
            use_wrap = True
        if shadow_stat:
            self._install_wrapper("stat", SHADOWED_STAT_SCRIPT)
            use_wrap = True

        if use_wrap:
            env["PATH"] = f"{self.wrap_dir}:{env.get('PATH', '/usr/bin:/bin')}"

        cmd = [
            "/bin/bash" if Path("/bin/bash").exists() else "bash",
            str(INSTALL_SH),
            "--from-dir",
            str(dist_dir or self.dist_v2),
            "--prefix",
            str(prefix),
            "--bin-dir",
            str(self.bin_dir if bin_dir is None else bin_dir),
        ]
        if extra_args:
            cmd.extend(extra_args)

        return subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    # 1. stage_new: non-Loom directory created at absent prefix during staging
    def test_01_stage_new(self) -> None:
        prefix = self.tmp / "prefix_stage_new"
        res = self._run_install(prefix, mv_mode="stage_new")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "keep-stage-new")
        self.assertFalse((prefix / "bin" / "loom-server").exists())
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 2. stage_empty: empty prefix populated with non-Loom file during staging
    def test_02_stage_empty(self) -> None:
        prefix = self.tmp / "prefix_stage_empty"
        prefix.mkdir()
        res = self._run_install(prefix, mv_mode="stage_empty")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "keep-stage-empty")
        self.assertFalse((prefix / "bin" / "loom-server").exists())
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 3. stage_ok: fresh install + upgrade with spaces and trailing slash
    def test_03_stage_ok(self) -> None:
        dist_v1 = self.tmp / "dist_v1"
        build_offline_dist(dist_v1, "v0.1.0")
        prefix = self.tmp / "my loom prefix"
        res1 = self._run_install(f"{prefix}/", dist_dir=dist_v1)
        self.assertEqual(res1.returncode, 0, res1.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

        res2 = self._run_install(f"{prefix}/", dist_dir=self.dist_v2)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")
        self.assertEqual(
            subprocess.check_output([str(self.bin_dir / "loom-server")], text=True).strip(),
            "v0.2.0",
        )
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 4. backup_race_restore: sub-ms race replaces prefix with non-Loom before backup mv
    def test_04_backup_race_restore(self) -> None:
        prefix = self.tmp / "prefix_backup_race_restore"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="backup_race_restore")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("original target restored intact", res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "keep-race-restore")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 5. backup_race_occupied: sub-ms race + prefix re-occupied before restore
    def test_05_backup_race_occupied(self) -> None:
        prefix = self.tmp / "prefix_backup_race_occupied"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="backup_race_occupied")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "keep-race-occupant")
        rec = extract_recovery_path(res.stderr)
        self.assertEqual((rec / "marker.txt").read_text(), "keep-race-orig")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 6. backup_race_symlink: sub-ms race turns prefix into symlink before backup mv
    def test_06_backup_race_symlink(self) -> None:
        prefix = self.tmp / "prefix_backup_race_symlink"
        prefix.mkdir()
        ext_target = self.tmp / "external_symlink_target"
        ext_target.mkdir()
        (ext_target / "marker.txt").write_text("symlink-target", encoding="utf-8")
        res = self._run_install(
            prefix, mv_mode="backup_race_symlink", extra_target=ext_target
        )
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertTrue(prefix.is_symlink())
        self.assertEqual(os.readlink(prefix), str(ext_target))
        self.assertEqual((ext_target / "marker.txt").read_text(), "symlink-target")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 7. term_lock + immediate retry: SIGTERM inside lock acquire cleans own lock
    def test_07_term_lock_and_retry(self) -> None:
        prefix = self.tmp / "prefix_term_lock"
        create_existing_loom_install(prefix, "v0.1.0")
        lock_path = prefix.parent / f".{prefix.name}.loom-install.lock"
        res = self._run_install(
            prefix, mkdir_mode="term_lock", lock_path=lock_path
        )
        self.assertEqual(res.returncode, 143, res.stderr)
        self.assertFalse(lock_path.exists(), "Own lockdir was leaked after SIGTERM")
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

        retry = self._run_install(prefix)
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 8. term_lock_other_held: SIGTERM on contended lock never removes other's lock
    def test_08_term_lock_other_held(self) -> None:
        prefix = self.tmp / "prefix_term_lock_other"
        create_existing_loom_install(prefix, "v0.1.0")
        lock_path = prefix.parent / f".{prefix.name}.loom-install.lock"
        lock_path.mkdir()
        res = self._run_install(
            prefix, mkdir_mode="term_lock_other_held", lock_path=lock_path
        )
        self.assertEqual(res.returncode, 143, res.stderr)
        self.assertTrue(lock_path.is_dir(), "Removed lockdir owned by another process")
        self.assertEqual(read_installed_version(prefix), "v0.1.0")

    # 9. int_backup: SIGINT right after backup restores previous install
    def test_09_int_backup(self) -> None:
        prefix = self.tmp / "prefix_int_backup"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="int_backup")
        self.assertEqual(res.returncode, 130, res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 10. term_backup: SIGTERM right after backup restores previous install
    def test_10_term_backup(self) -> None:
        prefix = self.tmp / "prefix_term_backup"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="term_backup")
        self.assertEqual(res.returncode, 143, res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 11. term_rollback_fail: SIGTERM after backup + rollback mv fails preserves backup
    def test_11_term_rollback_fail(self) -> None:
        prefix = self.tmp / "prefix_term_rollback_fail"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="term_rollback_fail")
        self.assertEqual(res.returncode, 143, res.stderr)
        self.assertNotIn("Previous installation restored", res.stderr)
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 12. term_after_move: SIGTERM right after swap mv keeps usable new version
    #     and preserves old backup cleanly with honest recovery guidance.
    def test_12_term_after_move(self) -> None:
        prefix = self.tmp / "prefix_term_after_move"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="term_after_move")
        self.assertEqual(res.returncode, 143, res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")
        self.assertFalse((prefix / "pkg").exists())
        self.assertFalse((prefix / "old").exists())
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(rec.name, "old")
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 13. occupied_dir: foreign dir created before swap mv (tests BSD nesting rescue & GNU mv -T)
    def test_13_occupied_dir(self) -> None:
        prefix = self.tmp / "prefix_occupied_dir"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="occupied_dir")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "occupied-dir")
        self.assertFalse((prefix / "pkg").exists(), "Nested pkg left inside occupied prefix")
        self.assertFalse((prefix / "old").exists(), "Nested old left inside occupied prefix")
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 14. occupied_file: regular file created at prefix before swap mv
    def test_14_occupied_file(self) -> None:
        prefix = self.tmp / "prefix_occupied_file"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="occupied_file")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertTrue(prefix.is_file())
        self.assertEqual(prefix.read_text(), "occupied-file")
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 15. occupied_rollback: swap fails + prefix recreated before rollback mv
    def test_15_occupied_rollback(self) -> None:
        prefix = self.tmp / "prefix_occupied_rollback"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="occupied_rollback")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertNotIn("previous installation restored", res.stderr)
        self.assertEqual((prefix / "marker.txt").read_text(), "occupied-rollback")
        self.assertFalse((prefix / "old").exists(), "Nested old left inside occupied prefix")
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 16. rollback_fail: swap mv fails AND rollback mv fails persistently
    def test_16_rollback_fail(self) -> None:
        prefix = self.tmp / "prefix_rollback_fail"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, mv_mode="rollback_fail")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertNotIn("previous installation restored", res.stderr)
        rec = extract_recovery_path(res.stderr)
        self.assertEqual(read_installed_version(rec), "v0.1.0")
        leftovers = list_sibling_artifacts(prefix)
        self.assertEqual(len(leftovers), 1, leftovers)
        self.assertTrue(leftovers[0].startswith(f".{prefix.name}.backup."), leftovers)
        self.assertEqual(rec.parent.name, leftovers[0])

    # 17. control: clean upgrade v0.1.0 -> v0.2.0
    def test_17_control(self) -> None:
        prefix = self.tmp / "prefix_control"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")
        self.assertTrue((self.bin_dir / "loom-server").is_symlink())
        self.assertTrue((self.bin_dir / "loom-verify").is_symlink())
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 18. dangling_symlink: --prefix is a dangling symlink
    def test_18_dangling_symlink(self) -> None:
        prefix = self.tmp / "prefix_dangling_symlink"
        missing_target = str(self.tmp / "does_not_exist_target")
        os.symlink(missing_target, prefix)
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("exists and is not a directory", res.stderr)
        self.assertTrue(prefix.is_symlink())
        self.assertEqual(os.readlink(prefix), missing_target)
        self.assertEqual(list_sibling_artifacts(prefix), [])

    # 19. readonly_parent: read-only parent reports permission error, not lock contention
    def test_19_readonly_parent(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("chmod 0555 does not restrict root")
        parent = self.tmp / "ro_parent"
        parent.mkdir()
        parent.chmod(stat_mod.S_IRUSR | stat_mod.S_IXUSR | stat_mod.S_IRGRP | stat_mod.S_IXGRP)
        prefix = parent / "loom"
        try:
            res = self._run_install(prefix)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("Cannot create install lock", res.stderr)
            self.assertNotIn("Another Loom installation is in progress", res.stderr)
            self.assertEqual(list_sibling_artifacts(prefix), [])
        finally:
            parent.chmod(0o755)

    # 20. shadowed_stat_upgrade: shadowed GNU/foreign stat in PATH during upgrade
    def test_20_shadowed_stat_upgrade(self) -> None:
        prefix = self.tmp / "prefix_shadowed_stat"
        create_existing_loom_install(prefix, "v0.1.0")
        res = self._run_install(prefix, shadow_stat=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])


    def test_upgrade_and_reinstall_keep_local_config(self) -> None:
        prefix = self.tmp / "custom prefix"
        create_existing_loom_install(prefix, "v0.1.0")
        config = prefix / "loom.toml"
        content = b"[engine]\ndevice_id = 1\n"
        config.write_bytes(content)
        config.chmod(0o600)
        for _ in range(2):
            res = self._run_install(prefix)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(read_installed_version(prefix), "v0.2.0")
            self.assertEqual(config.read_bytes(), content)
            self.assertEqual(stat_mod.S_IMODE(config.stat().st_mode), 0o600)
            for name in ("loom-server", "loom-verify"):
                self.assertTrue((self.bin_dir / name).samefile(prefix / "bin" / name))
            self.assertEqual(list_sibling_artifacts(prefix), [])

    def test_upgrade_keeps_relative_config_link(self) -> None:
        prefix = self.tmp / "linked"
        create_existing_loom_install(prefix)
        config = prefix / "loom.toml"
        config.symlink_to("../user.toml")
        (self.tmp / "user.toml").write_text("# local\n")
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(os.readlink(config), "../user.toml")
        self.assertEqual(config.read_text(), "# local\n")

    def test_config_link_in_prefix_restores_original(self) -> None:
        for mode in ("relative", "absolute", "external_chain"):
            with self.subTest(mode=mode):
                prefix = self.tmp / mode
                create_existing_loom_install(prefix)
                target = prefix / "configs" / "daily.toml"
                target.parent.mkdir()
                target.write_text("# keep this configuration\n")
                link = prefix / "loom.toml"
                if mode == "external_chain":
                    (self.tmp / "redirect").symlink_to(target)
                    link.symlink_to("../redirect")
                else:
                    link.symlink_to(target if mode == "absolute" else target.relative_to(prefix))
                original = os.readlink(link)
                res = self._run_install(prefix)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("loom.toml", res.stderr)
                self.assertEqual(read_installed_version(prefix), "v0.1.0")
                self.assertEqual(os.readlink(link), original)
                self.assertEqual(link.read_text(), "# keep this configuration\n")
                self.assertEqual(list_sibling_artifacts(prefix), [])

    def test_absolute_external_config_link_survives(self) -> None:
        prefix = self.tmp / "external"
        create_existing_loom_install(prefix)
        external = self.tmp / "my file.toml"
        external.write_text("# external\n")
        config = prefix / "loom.toml"
        config.symlink_to(external)
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(os.readlink(config), str(external))
        self.assertEqual(config.read_text(), "# external\n")
        self.assertEqual(read_installed_version(prefix), "v0.2.0")

    def test_broken_config_link_aborts_without_removing_original(self) -> None:
        prefix = self.tmp / "broken"
        create_existing_loom_install(prefix)
        config = prefix / "loom.toml"
        config.symlink_to("../missing.toml")
        res = self._run_install(prefix)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("loom.toml", res.stderr)
        self.assertEqual(os.readlink(config), "../missing.toml")
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    def test_config_conflict_restores_previous_install(self) -> None:
        prefix = self.tmp / "conflict"
        create_existing_loom_install(prefix)
        config = prefix / "loom.toml"
        config.mkdir()
        (config / "note").write_text("keep me")
        res = self._run_install(prefix)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("loom.toml", res.stderr)
        self.assertEqual(read_installed_version(prefix), "v0.1.0")
        self.assertEqual((config / "note").read_text(), "keep me")
        self.assertEqual(list_sibling_artifacts(prefix), [])

    def test_bin_dir_keeps_existing_command_and_dangling_link(self) -> None:
        prefix = self.tmp / "install"
        self.bin_dir.mkdir()
        server = self.bin_dir / "loom-server"
        verify = self.bin_dir / "loom-verify"
        server.write_text("my existing command")
        verify.symlink_to("../other/verify")
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse(server.is_symlink())
        self.assertEqual(server.read_text(), "my existing command")
        self.assertEqual(os.readlink(verify), "../other/verify")
        self.assertIn(str(server), res.stderr)
        self.assertIn(str(verify), res.stderr)
        self.assertNotIn("Links:", res.stdout)
        self.assertEqual(read_installed_version(prefix), "v0.2.0")

    def test_bin_dir_skips_occupied_directory_and_links_free_name(self) -> None:
        prefix = self.tmp / "install"
        occupied = self.bin_dir / "loom-server"
        occupied.mkdir(parents=True)
        res = self._run_install(prefix)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(str(occupied), res.stderr)
        self.assertEqual(list(occupied.iterdir()), [])
        self.assertTrue((self.bin_dir / "loom-verify").samefile(prefix / "bin/loom-verify"))

    def test_from_dir_picks_highest_semver_over_lexicographic(self) -> None:
        cases = [
            (("v0.9.0", "v0.10.0-rc.1", "v0.10.0"), "v0.10.0"),
            (("v0.1.0-rc.9", "v0.1.0-rc.10"), "v0.1.0-rc.10"),
            (("v0.1.0-rc.10", "v0.1.0"), "v0.1.0"),
            (("v0.1.0-alpha", "v0.1.0-alpha.1", "v0.1.0-alpha.beta", "v0.1.0-beta.2", "v0.1.0-beta.11"), "v0.1.0-beta.11"),
            (("v0.1.0", "v0.1.1"), "v0.1.1"),
        ]
        for idx, (versions, expected) in enumerate(cases):
            multi_dist = self.tmp / f"multi_dist_{idx}"
            multi_dist.mkdir(parents=True, exist_ok=True)
            combined_sums: list[str] = []
            for ver in versions:
                stage = self.tmp / f"stage_{idx}_{ver}"
                build_offline_dist(stage, ver)
                for item in stage.iterdir():
                    if item.name == "SHA256SUMS.txt":
                        combined_sums.append(item.read_text(encoding="utf-8").strip())
                    else:
                        shutil.copy2(item, multi_dist / item.name)
            (multi_dist / "SHA256SUMS.txt").write_text("\n".join(combined_sums) + "\n", encoding="utf-8")

            prefix = self.tmp / f"semver_install_{idx}"
            env = {k: v for k, v in os.environ.items() if not k.startswith("LOOM_")}
            res = subprocess.run(
                [
                    "/bin/bash",
                    str(INSTALL_SH),
                    "--from-dir",
                    str(multi_dist),
                    "--prefix",
                    str(prefix),
                    "--bin-dir",
                    "",
                ],
                env=env,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(res.returncode, 0, f"{versions}: {res.stderr}")
            self.assertEqual(read_installed_version(prefix), expected, f"versions={versions}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
