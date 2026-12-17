#!/usr/bin/env bash
# Loom One-Command API Protocol Compliance Smoke Test.
# Verifies OpenAI / Pi (/v1/chat/completions JSON + SSE, /v1/completions, /v1/models),
# Codex (/v1/responses + GET/DELETE + previous_response_id + SSE sequence numbers),
# Claude Code (/v1/messages + /v1/messages/count_tokens + thinking + SSE lifecycle),
# CORS preflight, /metrics, and /system telemetry.
#
# By default, boots an ephemeral `loom-server --dummy-weights` on a free port and tears it down.
# Pass `--url http://HOST:PORT` to test an already-running live server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

usage() {
  cat <<'EOF'
Usage: ./scripts/smoke_api.sh [OPTIONS]

Options:
  --url <BASE_URL>   Test an already-running loom-server (e.g. http://127.0.0.1:8080)
  --api-key <KEY>    Optional API key to send (or auto-set on ephemeral server)
  --no-auto-build    Fail instead of auto-building loom-server if missing
  -h, --help         Show this help message
EOF
}

TARGET_URL=""
API_KEY=""
AUTO_BUILD=1

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --url)
      TARGET_URL="${2:?missing value for --url}"
      shift 2
      ;;
    --api-key)
      API_KEY="${2:?missing value for --api-key}"
      shift 2
      ;;
    --no-auto-build)
      AUTO_BUILD=0
      shift
      ;;
    *)
      echo "[loom-smoke] Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v python3 >/dev/null 2>&1; then
  echo "[loom-smoke] python3 is required to run API compliance checks." >&2
  exit 1
fi

loom_unset_proxies

SERVER_PID=""
SERVER_LOG=""
CLEANUP_DONE=0
cleanup() {
  if [ "${CLEANUP_DONE}" -eq 1 ]; then
    return
  fi
  CLEANUP_DONE=1
  if [ -n "${SERVER_PID}" ]; then
    if kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      kill "${SERVER_PID}" >/dev/null 2>&1 || true
      for _ in $(seq 1 20); do
        if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
          break
        fi
        sleep 0.1
      done
      if kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
        kill -9 "${SERVER_PID}" >/dev/null 2>&1 || true
      fi
    fi
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
    SERVER_PID=""
  fi
  if [ -n "${SERVER_LOG}" ] && [ -f "${SERVER_LOG}" ]; then
    rm -f "${SERVER_LOG}"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ -z "${TARGET_URL}" ]; then
  SERVER_BIN="$(loom_find_server_bin || true)"
  if [ -z "${SERVER_BIN}" ] && [ "${AUTO_BUILD}" -eq 1 ] && [ -f "${LOOM_ROOT}/CMakeLists.txt" ]; then
    loom_ensure_built 1
    SERVER_BIN="$(loom_find_server_bin || true)"
  fi
  if [ -z "${SERVER_BIN}" ] || [ ! -x "${SERVER_BIN}" ]; then
    echo "[loom-smoke] Could not locate loom-server (checked LOOM_BIN_DIR, bin/, target/release/, PATH)." >&2
    echo "[loom-smoke] Install prebuilt binaries via './scripts/install.sh' or build from source via 'make build'." >&2
    exit 1
  fi
  if loom_bin_needs_source_lib_path "${SERVER_BIN}"; then
    loom_export_lib_path
  fi

  PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  TARGET_URL="http://127.0.0.1:${PORT}"
  SERVER_LOG="$(mktemp "${TMPDIR:-/tmp}/loom-smoke-XXXXXX")"
  CMD=("${SERVER_BIN}" --dummy-weights --host 127.0.0.1 --port "${PORT}")
  [ -n "${API_KEY}" ] && CMD+=(--api-key "${API_KEY}")
  "${CMD[@]}" >"${SERVER_LOG}" 2>&1 &
  SERVER_PID="$!"

  ready=0
  for _ in $(seq 1 60); do
    if python3 -c 'import sys, urllib.request; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); op.open(sys.argv[1], timeout=1).read()' "${TARGET_URL}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
      echo "[loom-smoke] Ephemeral loom-server exited early:" >&2
      cat "${SERVER_LOG}" >&2
      exit 1
    fi
    sleep 0.25
  done
  if [ "${ready}" -ne 1 ]; then
    echo "[loom-smoke] Timed out waiting for ${TARGET_URL}/health:" >&2
    cat "${SERVER_LOG}" >&2
    exit 1
  fi
fi

# Protocol assertions must run even when the caller exports PYTHONOPTIMIZE.
PYTHONOPTIMIZE=0 python3 - "${TARGET_URL}" "${API_KEY}" <<'PY'
import json
import sys
import urllib.error
import urllib.request

if not __debug__:
    sys.exit("API validation requires Python assertions")

base = sys.argv[1].rstrip("/")
api_key = sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def req(method, path, body=None, extra_headers=None, expect_status=200):
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    else:
        data = None
    if api_key and not (extra_headers and "x-api-key" in {k.lower() for k in extra_headers}):
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    r = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with opener.open(r, timeout=60) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            assert resp.status == expect_status, f"{method} {path}: expected {expect_status}, got {resp.status}: {raw[:200]}"
            return resp.status, dict(resp.headers), raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        assert e.code == expect_status, f"{method} {path}: expected {expect_status}, got {e.code}: {raw[:200]}"
        return e.code, dict(e.headers), raw

def parse_sse(raw):
    events = []
    cur_ev = None
    cur_data = []
    for line in raw.splitlines():
        if line.startswith(":"):
            continue
        if line == "":
            if cur_data:
                events.append((cur_ev, "\n".join(cur_data)))
            cur_ev = None
            cur_data = []
        elif line.startswith("event:"):
            cur_ev = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].lstrip())
    if cur_data:
        events.append((cur_ev, "\n".join(cur_data)))
    return events

def check_openai_sse(raw, headers, object_type):
    content_type = {k.lower(): v for k, v in headers.items()}.get("content-type", "")
    assert content_type.split(";", 1)[0].strip().lower() == "text/event-stream", "expected SSE Content-Type"
    events = parse_sse(raw)
    assert events and events[-1][1] == "[DONE]", "SSE missing final [DONE]"
    assert events[-1][0] != "error", "SSE returned an error event"
    chunks = []
    finished = False
    usage = None
    for event, data in events[:-1]:
        assert event != "error", "SSE returned an error event"
        assert data != "[DONE]", "SSE returned an early [DONE]"
        chunk = json.loads(data)
        assert isinstance(chunk, dict) and "error" not in chunk, "SSE returned an error or invalid object"
        assert chunk.get("object") == object_type, "unexpected SSE object type"
        choices = chunk.get("choices")
        assert isinstance(choices, list), "SSE missing choices array"
        assert usage is None, "SSE returned data after usage"
        for choice in choices:
            assert isinstance(choice, dict) and type(choice.get("index")) is int and choice["index"] == 0, "unexpected SSE choice"
            assert not finished, "SSE returned a choice after finish_reason"
            reason = choice.get("finish_reason")
            assert reason in (None, "stop", "length", "tool_calls", "function_call", "content_filter"), "invalid finish_reason"
            if object_type == "text_completion":
                assert isinstance(choice.get("text"), str), "completion chunk missing text"
            else:
                assert isinstance(choice.get("delta"), dict), "chat chunk missing delta"
            finished = reason is not None
        if chunk.get("usage") is not None:
            assert finished and not choices, "usage must follow the finished choice"
            usage = chunk["usage"]
            assert isinstance(usage, dict), "invalid SSE usage"
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                assert type(usage.get(key)) is int and usage[key] > 0, "missing or empty token usage"
            assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "inconsistent token usage"
        chunks.append(chunk)
    assert finished, "SSE missing finish_reason"
    assert usage is not None, "SSE missing requested usage chunk"
    return events, chunks

# 1. Root (/), Method Guard (POST / -> 405), Health & Models
_, root_hdrs, root_raw = req("GET", "/")
root_info = json.loads(root_raw)
assert root_info.get("status") == "ok" and isinstance(root_info.get("endpoints"), list), root_info
root_mode = "Service JSON"
req("POST", "/", expect_status=405)
_, _, h_raw = req("GET", "/health")
health = json.loads(h_raw)
assert health.get("status") == "ok", health
model_id = health.get("model") or "loom-dummy"
_, _, m_raw = req("GET", "/v1/models")
models = json.loads(m_raw)
assert models.get("object") == "list" and len(models.get("data", [])) >= 1, models
print(f"[PASS] 1/8 GET / ({root_mode}), POST / (405), /health & /v1/models (model={model_id})")

# 2. CORS preflight (Claude Code / Codex / Browser SDK headers & DELETE method)
_, cors_hdrs, _ = req("OPTIONS", "/v1/messages", expect_status=204)
hdrs_lc = {k.lower(): v for k, v in cors_hdrs.items()}
allow_h = hdrs_lc.get("access-control-allow-headers", "").lower()
allow_m = hdrs_lc.get("access-control-allow-methods", "").upper()
for needed in ("authorization", "x-api-key", "x-app", "anthropic-version", "anthropic-beta", "anthropic-dangerous-direct-browser-access", "x-codex-turn-metadata"):
    assert needed in allow_h, f"missing CORS header {needed} in {allow_h}"
for m in ("GET", "POST", "DELETE", "OPTIONS"):
    assert m in allow_m, f"missing CORS method {m} in {allow_m}"
print("[PASS] 2/8 OPTIONS CORS preflight (OpenAI + Anthropic + Claude Code + Codex headers & DELETE)")

# 3. OpenAI /v1/completions (SSE + [DONE])
_, comp_headers, comp_raw = req("POST", "/v1/completions", {
    "model": model_id,
    "prompt": "Hello",
    "max_tokens": 4,
    "temperature": 0.0,
    "stream": True,
    "stream_options": {"include_usage": True},
})
comp_ev, _ = check_openai_sse(comp_raw, comp_headers, "text_completion")
print(f"[PASS] 3/8 POST /v1/completions SSE ({len(comp_ev)} frames)")

# 4. Pi / OpenAI /v1/chat/completions (non-streaming JSON + SSE with developer role, reasoning, allowed_tools, include_usage)
_, _, chat_json_raw = req("POST", "/v1/chat/completions", {
    "model": model_id,
    "messages": [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Say hi."},
    ],
    "max_completion_tokens": 4,
    "temperature": 0.0,
    "stream": False,
})
chat_json = json.loads(chat_json_raw)
assert chat_json.get("object") == "chat.completion", chat_json
assert chat_json.get("choices") and chat_json["choices"][0].get("message", {}).get("role") == "assistant", chat_json
assert chat_json.get("usage", {}).get("total_tokens", 0) > 0, chat_json

_, chat_headers, chat_raw = req("POST", "/v1/chat/completions", {
    "model": model_id,
    "messages": [
        {"role": "developer", "content": "You are a concise coding agent."},
        {"role": "user", "content": [{"type": "text", "text": "Say hi."}]},
    ],
    "reasoning": {"effort": "low"},
    "tools": [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }],
    "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "read_file"}]},
    "max_completion_tokens": 4,
    "temperature": 0.0,
    "stream": True,
    "stream_options": {"include_usage": True},
})
chat_ev, chat_chunks = check_openai_sse(chat_raw, chat_headers, "chat.completion.chunk")
usage_objs = [chunk for chunk in chat_chunks if chunk.get("usage")]
assert usage_objs, "chat SSE missing final usage chunk for stream_options.include_usage"
assert "completion_tokens_details" in usage_objs[-1]["usage"], f"missing completion_tokens_details: {usage_objs[-1]['usage']}"
_, _, bad_raw = req("POST", "/v1/chat/completions", {"messages": []}, expect_status=400)
bad_err = json.loads(bad_raw).get("error", {})
assert "param" in bad_err and "type" in bad_err and "message" in bad_err, f"non-compliant OpenAI error shape: {bad_raw}"
print(f"[PASS] 4/8 POST /v1/chat/completions Pi/OpenAI JSON + SSE ({len(chat_ev)} frames, usage + error shape OK)")

# 5. Codex /v1/responses (SSE lifecycle, monotonic sequence_number, store, GET, previous_response_id, DELETE)
_, _, resp_sse = req("POST", "/v1/responses", {
    "model": model_id,
    "instructions": "Be brief.",
    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Ping"}]}],
    "reasoning": {"effort": "low", "summary": "auto"},
    "store": True,
    "max_output_tokens": 4,
    "temperature": 0.0,
    "stream": True,
})
r_ev = parse_sse(resp_sse)
ev_names = [e for e, _ in r_ev]
assert ev_names[0] == "response.created" and "response.in_progress" in ev_names, ev_names
assert ev_names[-1] in ("response.completed", "response.incomplete"), ev_names
seqs = [json.loads(d)["sequence_number"] for _, d in r_ev]
assert seqs == list(range(len(seqs))), f"non-monotonic sequence_number: {seqs}"
for ev_name, d in r_ev:
    if ev_name in ("response.content_part.added", "response.content_part.done"):
        assert json.loads(d).get("part", {}).get("type") != "reasoning_text", f"invalid reasoning content_part: {d}"
created_resp = json.loads(r_ev[0][1])["response"]
assert isinstance(created_resp.get("tools"), list), f"missing tools array on Response envelope: {created_resp}"
resp_id = created_resp["id"]

_, _, get_raw = req("GET", f"/v1/responses/{resp_id}")
got = json.loads(get_raw)
assert got.get("id") == resp_id and got.get("object") == "response", got

_, _, chain_raw = req("POST", "/v1/responses", {
    "model": model_id,
    "previous_response_id": resp_id,
    "input": "Follow-up",
    "max_output_tokens": 4,
    "temperature": 0.0,
    "stream": False,
})
chained = json.loads(chain_raw)
assert chained.get("previous_response_id") == resp_id, chained

_, _, del_raw = req("DELETE", f"/v1/responses/{resp_id}")
assert json.loads(del_raw).get("deleted") is True, del_raw
req("GET", f"/v1/responses/{resp_id}", expect_status=404)
print(f"[PASS] 5/8 POST/GET/DELETE /v1/responses Codex SSE + previous_response_id ({len(r_ev)} events)")

# 6. Claude Code /v1/messages & /v1/messages/count_tokens
cc_headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "prompt-caching-2024-07-31"}
if api_key:
    cc_headers["x-api-key"] = api_key
_, _, ct_raw = req("POST", "/v1/messages/count_tokens", {
    "model": "claude-sonnet-4-20250514",
    "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "Count these tokens."}]}],
}, extra_headers=cc_headers)
assert json.loads(ct_raw).get("input_tokens", 0) > 0, ct_raw

_, _, msg_sse = req("POST", "/v1/messages?beta=true", {
    "model": "claude-sonnet-4-20250514",
    "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
    "thinking": {"type": "enabled", "budget_tokens": 1024},
    "tools": [{
        "name": "bash",
        "description": "Run shell command",
        "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    }],
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 4,
    "temperature": 0.0,
    "stream": True,
}, extra_headers=cc_headers)
m_ev = parse_sse(msg_sse)
m_names = [e for e, _ in m_ev]
assert m_names[0] == "message_start" and "message_delta" in m_names and m_names[-1] == "message_stop", m_names
print(f"[PASS] 6/8 POST /v1/messages & /count_tokens Claude Code SSE ({len(m_ev)} events)")

# 7. Telemetry /metrics endpoint (JSON runtime metrics or Prometheus text exposition)
_, metrics_hdrs, metrics_raw = req("GET", "/metrics")
metrics_ct = {k.lower(): v for k, v in metrics_hdrs.items()}.get("content-type", "").lower()
if "application/json" in metrics_ct or metrics_raw.lstrip().startswith("{"):
    m_obj = json.loads(metrics_raw)
    assert isinstance(m_obj, dict) and "vram_total_bytes" in m_obj and "gpu_expert_hit_rate" in m_obj, m_obj
    print(f"[PASS] 7/8 GET /metrics JSON telemetry ({len(m_obj)} fields)")
else:
    assert "# HELP" in metrics_raw or "loom_" in metrics_raw, f"unexpected /metrics body: {metrics_raw[:200]}"
    metric_lines = [ln for ln in metrics_raw.splitlines() if ln and not ln.startswith("#")]
    assert metric_lines, f"empty /metrics series: {metrics_raw[:200]}"
    print(f"[PASS] 7/8 GET /metrics Prometheus exposition ({len(metric_lines)} series)")

# 8. Telemetry /system recent_requests
_, _, sys_raw = req("GET", "/system")
sys_obj = json.loads(sys_raw)
recent = sys_obj.get("framework", {}).get("serving", {}).get("recent_requests", [])
assert len(recent) >= 6, f"expected >= 6 recent_requests in /system, got {len(recent)}"
print(f"[PASS] 8/8 GET /system telemetry ({len(recent)} recent_requests recorded)")
print("\n[loom-smoke] ALL 8/8 API PROTOCOL COMPLIANCE CHECKS PASSED (OpenAI + Pi + Codex + Claude Code + Metrics)!")
PY
