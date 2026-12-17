#!/usr/bin/env python3
"""Offline failure fixtures for the self-contained HTTP/SSE smoke script."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = Path(os.environ.get("LOOM_TEST_SMOKE_SH", Path(__file__).resolve().parents[1] / "scripts/smoke_api.sh"))
EMBEDDED = SCRIPT.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
FUNCTIONS = ast.Module(body=[node for node in ast.parse(EMBEDDED).body if isinstance(node, ast.FunctionDef)], type_ignores=[])
NS = {"json": json}
exec(compile(FUNCTIONS, str(SCRIPT), "exec", optimize=0), NS)
HEADERS = {"Content-Type": "text/event-stream; charset=utf-8"}


def chunks(kind):
    payload = {"text": "hi"} if kind == "text_completion" else {"delta": {"content": "hi"}}
    return [
        {"object": kind, "choices": [{"index": 0, **payload, "finish_reason": None}]},
        {"object": kind, "choices": [{"index": 0, **({"text": ""} if kind == "text_completion" else {"delta": {}}), "finish_reason": "length"}]},
        {"object": kind, "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "completion_tokens_details": {"reasoning_tokens": 0}}},
    ]


def stream(items):
    return "".join("data: " + json.dumps(item) + "\n\n" for item in items) + "data: [DONE]\n\n"


class TestSSEValidation(unittest.TestCase):
    def test_valid_streams(self):
        for kind in ("text_completion", "chat.completion.chunk"):
            with self.subTest(kind=kind):
                events, parsed = NS["check_openai_sse"](": heartbeat\r\n\r\n" + stream(chunks(kind)).replace("\n", "\r\n"), HEADERS, kind)
                self.assertEqual(len(events), 4)
                self.assertEqual(parsed, chunks(kind))

    def test_failed_streams(self):
        for kind in ("text_completion", "chat.completion.chunk"):
            good = chunks(kind)
            mutations = {}
            mutations["only_done"] = (stream([]), HEADERS)
            mutations["error_then_done"] = (stream([{"error": {"message": "inference failed"}}]), HEADERS)
            mutations["error_after_output"] = (stream(good[:1] + [{"error": {"message": "inference failed"}}] + good[1:]), HEADERS)
            mutations["named_error"] = ("event: error\n" + stream(good), HEADERS)
            mutations["error_on_done"] = (stream(good).replace("data: [DONE]", "event: error\ndata: [DONE]"), HEADERS)
            mutations["missing_finish"] = (stream(good[:1] + good[2:]), HEADERS)
            mutations["missing_usage"] = (stream(good[:2]), HEADERS)
            mutations["missing_done"] = (stream(good).replace("data: [DONE]\n\n", ""), HEADERS)
            mutations["early_done"] = ("data: [DONE]\n\n" + stream(good), HEADERS)
            mutations["bad_json"] = ("data: {\n\n" + stream(good), HEADERS)
            mutations["wrong_content_type"] = (stream(good), {"Content-Type": "application/json"})
            mutations["missing_content_type"] = (stream(good), {})
            mutations["choice_after_finish"] = (stream(good[:2] + good[:1] + good[2:]), HEADERS)
            mutations["duplicate_usage"] = (stream(good + good[2:]), HEADERS)
            mutations["json_array"] = (stream([[]] + good), HEADERS)
            for name, key, value in (("zero_tokens", "completion_tokens", 0), ("boolean_tokens", "completion_tokens", True), ("wrong_total", "total_tokens", 99)):
                bad = copy.deepcopy(good)
                bad[2]["usage"][key] = value
                mutations[name] = (stream(bad), HEADERS)
            for name, field, value in (("wrong_object", "object", "error"), ("missing_choices", "choices", None)):
                bad = copy.deepcopy(good)
                bad[0][field] = value
                mutations[name] = (stream(bad), HEADERS)
            bad = copy.deepcopy(good)
            bad[1]["choices"][0]["finish_reason"] = "error"
            mutations["invalid_finish"] = (stream(bad), HEADERS)
            bad = copy.deepcopy(good)
            del bad[0]["choices"][0]["text" if kind == "text_completion" else "delta"]
            mutations["missing_payload"] = (stream(bad), HEADERS)
            for index in (False, 0.0):
                bad = copy.deepcopy(good)
                bad[0]["choices"][0]["index"] = index
                mutations[f"non_integer_index_{index}"] = (stream(bad), HEADERS)
            for name, (raw, headers) in mutations.items():
                with self.subTest(kind=kind, fault=name), self.assertRaises((AssertionError, ValueError)):
                    NS["check_openai_sse"](raw, headers, kind)

    def test_shell_rejects_failed_completion(self):
        # Exercise the actual shell entry point too: an error stream must never
        # print PASS 3/8 even when HTTP succeeded and the last event is DONE.
        error = {"error": {"message": "inference failed"}}
        chat = chunks("chat.completion.chunk")
        cases = [
            ("/v1/completions", stream([]), 3),
            ("/v1/completions", stream([error]), 3),
            ("/v1/chat/completions", stream([error] + chat), 4),
            ("/v1/chat/completions", stream(chat[:1] + chat[2:]), 4),
        ]
        for endpoint, payload, failed_check in cases:
            with self.subTest(endpoint=endpoint, payload=payload):
                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, *_args):
                        pass

                    def reply(self, code, body, content_type="application/json"):
                        self.send_response(code)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Access-Control-Allow-Headers", "authorization,x-api-key,x-app,anthropic-version,anthropic-beta,anthropic-dangerous-direct-browser-access,x-codex-turn-metadata")
                        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
                        self.end_headers()
                        self.wfile.write(body.encode())

                    def do_GET(self):
                        body = {"status": "ok", "model": "fixture", "endpoints": []}
                        if self.path == "/v1/models":
                            body = {"object": "list", "data": [{"id": "fixture"}]}
                        self.reply(200, json.dumps(body))

                    def do_OPTIONS(self):
                        self.reply(204, "")

                    def do_POST(self):
                        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                        request = json.loads(body) if body else {}
                        if self.path == "/":
                            self.reply(405, "{}")
                        elif self.path == "/v1/completions":
                            self.reply(200, payload if endpoint == self.path else stream(chunks("text_completion")), "text/event-stream")
                        elif self.path == "/v1/chat/completions":
                            if request.get("messages") == []:
                                self.reply(400, json.dumps({"error": {"param": "messages", "type": "invalid_request_error", "message": "empty"}}))
                            elif request.get("stream"):
                                self.reply(200, payload, "text/event-stream")
                            else:
                                self.reply(200, json.dumps({"object": "chat.completion", "choices": [{"message": {"role": "assistant"}}], "usage": {"total_tokens": 4}}))
                        else:
                            self.reply(500, "{}")

                with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
                    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
                    thread.start()
                    try:
                        for level in ("0", "1", "2"):
                            with self.subTest(optimize=level):
                                result = subprocess.run(
                                    ["bash", str(SCRIPT), "--url", f"http://127.0.0.1:{server.server_port}"],
                                    env=dict(os.environ, PYTHONOPTIMIZE=level),
                                    capture_output=True, text=True, timeout=15)
                                self.assertNotEqual(result.returncode, 0)
                                self.assertIn(f"[PASS] {failed_check - 1}/8", result.stdout)
                                self.assertNotIn(f"[PASS] {failed_check}/8", result.stdout)
                                self.assertIn("in check_openai_sse", result.stderr)
                                self.assertIn("AssertionError:", result.stderr)
                    finally:
                        server.shutdown()
                        thread.join()


if __name__ == "__main__":
    unittest.main()
