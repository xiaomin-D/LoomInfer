#!/usr/bin/env python3
"""Verify README.md and README_zh.md default Quickstart commands run in an API-only layout."""
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request


class TestReadmeQuickstart(unittest.TestCase):
    def test_readme_quickstart_api_only_launch(self):
        explicit_pkg = "LOOM_TEST_PKG_DIR" in os.environ
        repo_root = Path(os.environ.get("LOOM_TEST_PKG_DIR", Path(__file__).resolve().parents[1])).resolve()
        readmes = [repo_root / "README.md"]
        if (repo_root / "README_zh.md").is_file():
            readmes.append(repo_root / "README_zh.md")

        allowed_quickstart_flags = {"--dummy-weights", "--port", "--host"}
        parsed_dummy_args = {}
        for doc in readmes:
            text = doc.read_text(encoding="utf-8")
            server_cmds = []
            in_fence = False
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if line.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence and line.startswith("./bin/loom-server "):
                    server_cmds.append(shlex.split(line))
            self.assertTrue(server_cmds, f"{doc.name}: missing ./bin/loom-server Quickstart command")
            for argv in server_cmds:
                flags = [tok for tok in argv[1:] if tok.startswith("-")]
                unexpected = [f for f in flags if f not in allowed_quickstart_flags]
                self.assertEqual(
                    unexpected, [],
                    f"{doc.name}: default Quickstart command must stay API-only (unexpected flags {unexpected} in {argv})",
                )
            dummy_cmds = [argv for argv in server_cmds if "--dummy-weights" in argv]
            self.assertTrue(dummy_cmds, f"{doc.name}: missing ./bin/loom-server --dummy-weights Quickstart command")
            parsed_dummy_args[doc.name] = dummy_cmds[0][1:]

        # Locate an executable loom-server (packaged bin/ or dev target/release/) for live API-only launch.
        server_bin = None
        lib_dir = None
        if explicit_pkg:
            cand = (repo_root / "bin/loom-server").resolve()
            if not (cand.is_file() and os.access(cand, os.X_OK)):
                self.fail(f"LOOM_TEST_PKG_DIR={repo_root} is missing executable bin/loom-server ({cand})")
            server_bin = cand
        else:
            for cand in (repo_root / "bin/loom-server", repo_root / "target/release/loom-server"):
                if cand.is_file() and os.access(cand, os.X_OK):
                    server_bin = cand.resolve()
                    break
            if server_bin is not None and server_bin.parent.name != "bin":
                bdir = (repo_root / ("build_mac" if sys.platform == "darwin" else "build")).resolve()
                if bdir.is_dir():
                    lib_dir = bdir

        if server_bin is None:
            print(
                f"[test_readme_quickstart] static-only check PASSED ({repo_root}); "
                "no built loom-server binary found for live API-only launch",
                file=sys.stderr,
            )
            return

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for doc_name, base_args in parsed_dummy_args.items():
            with self.subTest(readme=doc_name), tempfile.TemporaryDirectory(prefix="loom-api-only-") as tmp:
                api_only_dir = Path(tmp)
                env = os.environ.copy()
                for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
                    env.pop(k, None)
                if lib_dir is not None:
                    lib_var = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
                    env[lib_var] = f"{lib_dir}:{env[lib_var]}" if env.get(lib_var) else str(lib_dir)

                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]

                args = list(base_args)
                if "--port" in args:
                    args[args.index("--port") + 1] = str(port)
                else:
                    args.extend(["--port", str(port)])

                with subprocess.Popen(
                    [str(server_bin), *args],
                    cwd=str(api_only_dir), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as proc:
                    try:
                        deadline = time.monotonic() + 15.0
                        health = None
                        while time.monotonic() < deadline:
                            if proc.poll() is not None:
                                out, err = proc.communicate(timeout=5)
                                self.fail(f"{doc_name} Quickstart exited early rc={proc.returncode}:\n{out}\n{err}")
                            try:
                                with opener.open(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                                    if resp.status == 200:
                                        health = json.loads(resp.read().decode())
                                        break
                            except Exception:
                                time.sleep(0.05)
                        self.assertIsNotNone(health, f"{doc_name}: /health did not become ready")
                        self.assertEqual(health.get("status"), "ok")
                        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as resp:
                            self.assertEqual(resp.status, 200)
                            models = json.loads(resp.read().decode())
                            self.assertTrue(any(m.get("id") for m in models.get("data", [])))
                        with opener.open(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
                            self.assertEqual(resp.status, 200)
                            svc = json.loads(resp.read().decode())
                            self.assertIsInstance(svc, dict)
                    finally:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
