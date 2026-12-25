#!/usr/bin/env python3
"""Standalone live regression test for an isolated server with a short idle timeout (1–5 s).

    python3 tests/test_idle_unload.py --url http://127.0.0.1:8080

Use dummy weights or Qwen4 with --draft-k 0. Allow for a full cold load of
real weights after idle (default HTTP timeout 300 seconds, see --timeout).
This script never starts or stops a server. Run without other inference clients.
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def read_stream(response):
    check(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    text, finish, usage, done = [], None, None, False
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line or line.startswith(":"):
            continue
        check(not done and line.startswith("data:"), f"unexpected SSE frame: {line[:100]}")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        chunk = json.loads(data)
        check(chunk.get("object") == "text_completion" and usage is None, "invalid SSE chunk")
        if chunk.get("usage") is not None:
            check(finish and not chunk["choices"], "usage before finish")
            usage = chunk["usage"]
        else:
            check(finish is None, "extra choice after finish")
            choice, = chunk["choices"]
            text.append(choice["text"])
            finish = choice.get("finish_reason")
    check(done and usage and finish, "missing finish, usage or [DONE]")
    return "".join(text), finish, usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Server origin, without /v1")
    parser.add_argument("--timeout", type=int, default=300, help="Cold-load timeout in seconds")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    def request(path, body=None, expect=200):
        req = urllib.request.Request(args.url.rstrip("/") + path)
        if body is not None:
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps(body).encode()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            response = opener.open(req, timeout=args.timeout)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            check(response.code == expect, f"{path} expected {expect}, got {response.code}")
            return read_stream(response) if body and body.get("stream") else json.load(response)

    def check_residency(info):
        check("residency" not in info, "residency fields must be flattened")
        check(info.get("model_state") in
              ("ready", "loading", "unloading", "unloaded", "load_failed"), info)
        for key in ("idle_timeout_secs", "load_count", "last_load_ms"):
            check(type(info.get(key)) is int and info[key] >= 0, info)
        check(info.get("restart_required") is False, info)

    def health():
        info = request("/health")
        check_residency(info)
        check(info["status"] == "ok" and info["load_count"] >= 1, info)
        return info

    initial = health()
    idle = initial["idle_timeout_secs"]
    check(idle > 0, "enable idle unloading first")
    print(f"model={initial['model']} dummy={initial['dummy_weights']} idle={idle}s", flush=True)

    def complete(stream):
        body = dict(model=initial["model"], prompt="Hello", max_tokens=4,
                    temperature=0, seed=42, stream=stream)
        if stream:
            body["stream_options"] = {"include_usage": True}
            text, finish, usage = request("/v1/completions", body)
        else:
            result = request("/v1/completions", body)
            choice, = result["choices"]
            text, finish, usage = choice["text"], choice["finish_reason"], result["usage"]
        prompt, generated = usage["prompt_tokens"], usage["completion_tokens"]
        check(finish in ("stop", "length") and isinstance(text, str), "invalid completion")
        check(prompt > 0 and 0 < generated <= 4 and usage["total_tokens"] == prompt + generated, usage)
        return text, finish, prompt, generated

    baseline = complete(False)
    warm = health()
    count = warm["load_count"]
    check(warm["model_state"] == "ready", warm)
    start = time.monotonic()
    while True:
        models = request("/v1/models")
        check(any(m["id"] == initial["model"] for m in models["data"]), "missing model")
        info = health()
        check(info["load_count"] == count, info)
        if info["model_state"] == "unloaded":
            break
        check(info["model_state"] in ("ready", "unloading"), info)
        check(time.monotonic() - start < idle + 30, f"did not unload: {info}")
        time.sleep(0.25)

    print(f"unloaded after {time.monotonic() - start:.2f}s, load_count={count}", flush=True)
    for _ in range(3):
        framework = request("/system")["framework"]
        check_residency(framework)
        check(framework["model_state"] == "unloaded" and framework["load_count"] == count, framework)
        shuttle = framework["shuttle"]
        # These zeros describe the unloaded residency snapshot, not all driver/process memory.
        check(shuttle["vram_used_bytes"] == 0 and shuttle["host_pinned_bytes"] == 0, shuttle)
        request("/metrics")
        request("/v1/models")
        request("/v1/chat/completions", {"messages": []}, expect=400)
        time.sleep(0.2)
        info = health()
        check(info["model_state"] == "unloaded" and info["load_count"] == count, info)

    barrier = threading.Barrier(2, timeout=10)

    def wake(stream):
        barrier.wait()
        return complete(stream)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for output in pool.map(wake, [False, True]):
            check(output == baseline, "completion or token counts changed after reload")
    final = health()
    check(final["model_state"] == "ready" and final["load_count"] == count + 1, final)
    print(f"PASS: concurrent JSON + SSE woke the model once, load_count={count + 1}")


if __name__ == "__main__":
    main()
