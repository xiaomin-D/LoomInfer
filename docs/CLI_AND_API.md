# CLI, Configuration (`loom.toml`), HTTP API & Coding Agents

[Documentation](README.md) · [Request lifecycle](REQUEST_FLOW.md)

LoomInfer provides an async Rust HTTP/1.1 + SSE server (`loom-server`, built on `axum` and `tokio`) exposing OpenAI-compatible (`Chat Completions`, `Completions`, `Responses`) and Anthropic-compatible (`Messages`) endpoints alongside structured telemetry routes.

---

## 1. `loom-server` CLI Reference

```bash
loom-server [MODEL_DIR] [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `[MODEL_DIR]` / `-m` / `--model` / `--model-dir` | *(required unless `--dummy-weights`)* | Path to supported safetensors checkpoint directory (`config.json` + `tokenizer.json`) |
| `--dummy-weights` | `false` | Fast `<1s` synthetic-weights mode (`0` disk I/O) for API testing |
| `--config <FILE>` | *(none)* | Load TOML configuration file (strict precedence: **`CLI > Env > TOML > Auto`**) |
| `--device <N>` | `0` (`LOOM_CUDA_DEVICE`) | GPU device index to run on |
| `--served-model-name <NAME>` / `--model-id <NAME>` | directory basename | Model ID advertised on `/v1/models` and `/health` |
| `--draft-k <auto\|N>` | `auto` | Speculative draft depth (`auto` = model max; `0` = disable; `0..=16`) |
| `--dflash2-dir <DIR>` | auto sibling `../Qwen4-35B-A3B-Dflash2` | Optional `RadixArk/Qwen4-35B-A3B-Dflash2` drafter directory (`LOOM_DFLASH2_DIR`); automatically falls back to built-in Qwen4 `MTP` when absent |
| `--idle-timeout-secs <N>` | `0` (disabled) | Unload the engine after N idle seconds (1–31536000). The next inference request reloads it. |
| `--no-warmup` | `false` | Disable automatic cold-start multi-domain prefill self-warmup on tiered MoE models (`LOOM_AUTO_WARMUP=0`; default `512` tokens, clamped `128..1024`) |
| `--quant <bf16\|fp8>` | model native | Qwen4 dense backbone precision (`LOOM_QWEN4_DENSE_QUANT`) |
| `--vram-budget <GiB>` | auto-calibrated | Cap ShuttlePaging L1 VRAM budget (`LOOM_VRAM_BUDGET_GIB`) |
| `--ram-budget <GiB>` | auto-calibrated | Cap ShuttlePaging L2 Host RAM budget (`LOOM_RAM_BUDGET_GIB`) |
| `--cpu-cores <N>` | `0` (auto) | Physical CPU cores for MoE SpinPool |
| `--pinned-budget-gib <N>` | `0` (auto) | Host pinned RAM cap in GiB |
| `--max-layers <N>` | `0` (all) | Truncate model layers (debug only) |
| `--chunk-size <N>` / `--prefill-chunk-size <N>` | `16384` | Max pure-prefill chunk size in tokens |
| `--max-connections <N>` | `256` | Max concurrent open TCP / in-flight HTTP connections (excess sockets shed with `503`) |
| `--host <ADDR>` / `--port <PORT>` | `127.0.0.1:8080` | HTTP bind host and port |
| `--api-key <KEY>` | `LOOM_API_KEY` | Optional constant-time Bearer / `x-api-key` authentication on `/v1/*`, `/benchinfo`, `/metrics`, `/system`, and `/hardware` (checked before `100 Continue` and before reading body; `/` and `/health` remain open for probes) |
| `--cors-allow-origin <ORIGINS>` | *(off by default)* (`LOOM_CORS_ALLOW_ORIGIN`) | Explicit comma-separated (or repeatable) browser CORS `Origin` allowlist (e.g. `http://localhost:5173`). Disabled by default so arbitrary web pages cannot call a local server. |
| `--allowed-hosts <HOSTS>` | loopback + `--host` (`LOOM_ALLOWED_HOSTS`) | Extra comma-separated hostnames allowed in the HTTP `Host` header (anti-DNS-rebinding; unexpected `Host` returns `403 Forbidden`) |
| `--log-format <text\|json>` | `text` | Structured log output format via `tracing-subscriber` |
| `--override <KEY=VAL>` | *(repeatable)* | Pass a validated internal runtime/kernel override directly through `LoomEngineConfig.overrides[]` (highest precedence, zero process-env mutation) |
| `-V`, `--version` / `-h`, `--help` | — | Print version or help message |

### Keep the HTTP server running between sessions

To release model memory after five idle minutes, start the server with the following option on Linux, WSL2 or macOS.

```bash
loom-server ~/models/Qwen4-35B-A3B-NVFP4 --idle-timeout-secs 300
```

The server loads the checkpoint once at startup. The timer starts when the scheduler has no active or queued work and has released all sequences. Generation can run longer than the timeout. When the timer expires, the engine releases model weights, in-memory KV caches and scratch buffers. It keeps no extra copy of the weights on disk. The HTTP listener, tokenizer and stored Responses objects retain their normal lifetime. Driver contexts, OS file caches and some process memory can remain allocated.

The first inference request waits for the model to reload from the original checkpoint. Concurrent arrivals share the same load. Set client and reverse proxy timeouts high enough for a cold start, including the wait for the first SSE headers. Keep the checkpoint, tokenizer and configuration unchanged while serving. A failed reload returns HTTP 503 to waiting clients, including requests queued during the failed load. For transient errors such as missing checkpoint files, a subsequent inference request can retry after the problem is fixed. Incompatible drafter changes on reload (such as a lower `max_draft_k`, a missing drafter, or switching between different active drafter kinds) are retryable failures. Recovering from no drafter at startup or loading the same drafter kind with a higher `max_draft_k` is accepted, while `/system` and `/v1/models` `max_draft_k` and active speculative decoding remain at their startup values until restart (for example, if startup had no drafter, speculative decoding stays at `draft_k = 0` until restart). If core model capabilities or effective settings differ from startup, the failure is terminal: `restart_required` becomes `true` and all subsequent inference requests fail immediately with a restart-required error, without attempting another load. Restart the server to accept the changed model or configuration.

Read `GET /health` or the `framework` object in `GET /system` to inspect `model_state` (`ready`, `unloading`, `unloaded`, `loading`, `load_failed`), `idle_timeout_secs`, `load_count` (successful loads including startup) and `last_load_ms`, plus `restart_required` (normally `false`). These residency fields are flattened at the top level of `/health` and within `/system.framework`. Polling, listing models and counting tokens do not wake the model. Engine-specific counters reset across unloads. Scheduler totals span the process lifetime.

`/health` is a public readiness endpoint with these exact semantics:

| Worker / model condition | HTTP status | JSON `status` |
| :--- | :--- | :--- |
| Live worker, `ready`, `unloading`, `unloaded`, or `loading` | 200 | `ok` |
| Live worker, `load_failed`, `restart_required: false` (transient) | 200 | `degraded` |
| Live worker, `load_failed`, `restart_required: true` (terminal) | 503 | `degraded` |
| Worker thread exited | 503 | `unhealthy` (with an `error` message) |

An unloaded or loading model remains ready to accept requests that wait for a cold load. A failed reload stays degraded until a later inference request successfully reloads it; health polling never retries a load. Transient failures return HTTP 200 so readiness-based routing continues forwarding inference requests that can retry the load after the fault clears, and liveness probes do not restart a recoverable instance. Only a terminal failure (`restart_required: true`) or an exited worker returns HTTP 503. `/system` remains HTTP 200 while the worker is alive, including `load_failed`, so diagnostics remain available.

Graceful shutdown waits for any in-flight cold reload to finish before exiting; the HTTP drain timeout does not bound that wait. A queued shutdown is checked before starting a reload and again after it completes, before admitting inference requests. Pending requests are rejected or closed during shutdown.

The standalone live regression test requires an isolated server with a short idle timeout (for example, `loom-server --dummy-weights --idle-timeout-secs 2`). Run `python3 tests/test_idle_unload.py --url http://127.0.0.1:8080` to check unloading, diagnostic snapshots and concurrent JSON/SSE reloads. The script does not start or stop the server. An unloaded `vram_used_bytes == 0` describes the server's residency snapshot, not a measurement of all driver or process allocations.

### Benchmark metadata

`GET /benchinfo` returns [Inferometer benchinfo 1.1](https://github.com/inferometer/inferometer/blob/v0.3.2/docs/BENCHINFO.md)
with the engine version, detected backend, per-request context limit, scheduler slot
limit and default speculative decoding settings. DFly2 and DFlash2 share one ABI
identifier. Requests with decoding constraints can use fewer draft tokens.
The slot limit describes scheduling capacity, not a guarantee of simultaneous throughput.
The endpoint uses the same authentication as `/system`. It returns `503` if the
worker has stopped, uses dummy weights or has a model state other than `ready`.
All responses carry `Cache-Control: no-store`, including authentication errors.
Probing never loads a model or returns filesystem paths or launch arguments.

### Environment Variables

- `LOOM_CACHE_DIR=<DIR>`: Override persistent user cache root (default `$XDG_CACHE_HOME/loominfer` or `~/.cache/loominfer`; stores `0600` Engram v2 maps under `engram/` and hotset profiles under `hotset/` without touching `<model_dir>`, and skips persistence cleanly rather than falling back to `/tmp` when unset).
- `LOOM_DFLASH2_DIR=<DIR>`: Explicit path to `Qwen4-35B-A3B-Dflash2` drafter directory (set `LOOM_QWEN4_DFLASH2=0` to force built-in `MTP`).
- `LOOM_OVERRIDES=<K=V,...>`: Comma-separated validated internal algorithm/kernel overrides (see [Tuning & Configuration](TUNING.md)).
- `LOOM_AUTO_WARMUP=1|0`: Enable/disable cold-start multi-domain prefill self-warmup on tiered MoE models (default `1`; override probe length via `LOOM_WARMUP_TOKENS=128..1024`, default `512`).
- `LOOM_L3_CACHE_DIR=<DIR>`: Persistent directory for L3 Radix prefix cache.
- `LOOM_API_KEY=<KEY>`: Default API key when `--api-key` is omitted.
- `LOOM_CORS_ALLOW_ORIGIN=<ORIGINS>`: Default comma-separated CORS `Origin` allowlist when `--cors-allow-origin` is omitted (default: off).
- `LOOM_ALLOWED_HOSTS=<HOSTS>`: Default comma-separated extra allowed `Host` header values when `--allowed-hosts` is omitted.
- `LOOM_QWEN4_KV_FP8=1|0`: Toggle Group-32 FP8 QSA KV cache on Qwen4 (default `1`).

For the full stable configuration reference, see [Tuning & Configuration](TUNING.md).

### Local Security Defaults

`loom-server` enables local loopback hardening by default while remaining directly usable by CLI tools (`curl`, OpenAI SDK, Claude Code, Codex CLI, Pi):

- **Default-off CORS**: `Access-Control-Allow-Origin` is **not** emitted unless `--cors-allow-origin` / `LOOM_CORS_ALLOW_ORIGIN` explicitly matches the request `Origin`; unauthorized browser `OPTIONS` preflights return `403 Forbidden`.
- **Anti-DNS-Rebinding `Host` Validation**: HTTP/1.1 requests must include a `Host` header matching `localhost`, `127.0.0.1`, `[::1]`, `--host`, or `--allowed-hosts` (`403 Forbidden` otherwise).
- **Anti-CSRF `Content-Type` Enforcement**: `POST` JSON API routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`) require `Content-Type: application/json` (`415 Unsupported Media Type` otherwise).
- **Unenumerable Response IDs**: `/v1/responses` generates 128-bit cryptographic random hex IDs (`resp_<32hex>`).
- **Pre-Body Auth & Resource Bounds**: When `--api-key` is set, authentication runs before `100 Continue` and before reading request bodies on `/v1/*`, `/benchinfo`, `/metrics`, `/system`, and `/hardware` (`/` and `/health` remain open for probes). `/health` reports `503 Service Unavailable` only if the engine worker is down or `restart_required` is `true`; transient `load_failed` returns HTTP 200 with `"status": "degraded"` so probes permit recovery; stop sequences are capped at `<= 16` items (`<= 128` bytes each); omitted `max_tokens` clamps to remaining context capacity (`finish_reason: "length"`).

---

## 2. `loom.toml` Schema

See [`loom.toml.example`](../loom.toml.example) for a complete template verified against `runtime/runtime/loom_config.cpp`:

```toml
[engine]
device_id = 0
cpu_compute_cores = 0       # 0 = auto-detect physical cores
pinned_budget_gib = 0       # 0 = Shuttle auto
max_layers = 0              # 0 = all layers
prefix_cache_gib = 4.0

[shuttle]
vram_budget_gib = 24.0      # optional L1 cap
ram_budget_gib = 64.0       # optional L2 cap
l3_cache_dir = "/path/to/loom_l3_cache"
hotset_profile_path = "/path/to/shuttle_experts.prof"
lazy_exclusive = true
auto_warmup = true          # cold-start 512–1024t multi-domain self-warmup

[qwen4]
dense_quant = "bf16"        # "bf16" or "fp8"
dflash2_dir = "/path/to/Qwen4-35B-A3B-Dflash2"
dflash2 = true              # true = auto-discover sibling Dflash2, else fallback to native MTP
mtp = true
kv_fp8 = true

[dsv41]
dspark = true
tier_spec = true
l1_lookahead = 0

[hy4]
dfly2 = true
lowbit_kv = true
vision = true
```

---

## 3. HTTP Endpoints

| Endpoint | Method(s) | Auth (`--api-key`) | Purpose |
| :--- | :---: | :---: | :--- |
| `/` | `GET`, `HEAD` | Public | Service info JSON (`{"name":"LoomInfer","version":...,"status":"ok","endpoints":[...]}`) |
| `/health` | `GET` | Public | Readiness probe & model capabilities (see residency semantics above) |
| `/v1/models`, `/v1/models/{id}` | `GET` | Required | OpenAI-compatible model listing & ID lookup (`404` on unknown ID) |
| `/v1/chat/completions` | `POST` | Required | OpenAI-compatible Chat Completions (SSE, `developer` role, inline base64 images, reasoning, parallel tools, `allowed_tools`, `logprobs`, `response_format` JSON Schema) |
| `/v1/completions` | `POST` | Required | OpenAI-compatible Legacy Completions (SSE + `logprobs`) |
| `/v1/responses`, `/v1/responses/{id}` | `POST`, `GET`, `DELETE` | Required | OpenAI-compatible Responses API (`previous_response_id`, `store`, inline `input_image`, reasoning summaries, custom tools, monotonic SSE `sequence_number`, `text.format` JSON Schema) |
| `/v1/messages` | `POST` | Required | Anthropic-compatible Messages API (`x-api-key`, `anthropic-version`, inline `image` blocks, `thinking`, `tool_use` / `tool_result`, prompt caching `cache_read_input_tokens`) |
| `/v1/messages/count_tokens` | `POST` | Required | Anthropic-compatible exact token counting (including image token expansion) |
| `/benchinfo` | `GET` | Required | Benchmark metadata. Returns `503` unless a live worker has real weights in the `ready` state. |
| `/metrics` | `GET` | Required | Engine & hardware metrics (JSON default, or Prometheus via `?format=prometheus` / `Accept: text/plain`) |
| `/system`, `/v1/system` | `GET` | Required | Live runtime telemetry, Shuttle hit rates, rolling histories & recent requests |
| `/hardware`, `/v1/hardware` | `GET` | Required | Host CPU, RAM, GPU/Metal hardware telemetry |

> **Single-model server note**: `GET /v1/models/{id}` validates the model ID and returns `404` if it does not match the served model name. Generation endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) route directly to the single loaded model regardless of the requested `model` string.

### Multimodal Image Inputs (`Qwen4-35B-A3B` on CUDA & Metal 4; `Hy4` / `Hy4.1-Flash` on CUDA)

When serving a vision-capable model — **`Qwen4-35B-A3B-NVFP4` / `Qwen4-35B-A3B-FP8`** on **both NVIDIA CUDA SM120 and Apple Silicon Metal 4** (enabled by default via `LOOM_QWEN4_VISION=1`), or **`Hy4.1-Flash-INT4` / `Hy4-Flash-NVFP4`** on **NVIDIA CUDA** (enabled by default via `LOOM_HY4_VISION=1`) — user messages accept inline base64 images across all three chat protocols. Unsupported backends automatically continue in text-only mode (image inference remains unavailable); set `LOOM_QWEN4_VISION=0` or `LOOM_HY4_VISION=0` to force text-only mode or suppress the unsupported-vision warning.

- **OpenAI `/v1/chat/completions`**: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "auto"}}` (also accepts string shorthand `"image_url": "data:..."`). Optional `detail` is validated against `"auto" | "low" | "high" | "original"` (unknown values return `400`); resolution follows each model's effective `smart_resize` pixel budget and visual-token geometry (for `Qwen4-35B-A3B`, effective `max_pixels` is capped at `4,194,304`, i.e. `2048×2048` / `<= 4,096` visual tokens; `Hy4` / `Hy4.1-Flash` follow their model-configured pixel budget and add per-row `image_newline` tokens, e.g. `4,160` tokens at `2048×2048`).
- **OpenAI `/v1/responses`**: `{"type": "input_image", "image_url": "data:image/jpeg;base64,...", "detail": "auto"}` (where `image_url` also accepts `{"url": "data:...", "detail": "auto"}`).
- **Anthropic `/v1/messages` & `/v1/messages/count_tokens`**: `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}` (or `source.type = "url"` with a `data:` URL). `/v1/messages/count_tokens` inspects image headers + EXIF orientation only (zero pixel decoding and zero retained-RGB reservation), guarded by an isolated header-inspection concurrency limit (`4` concurrent jobs, returning HTTP `503` if the wait times out).

Supported image formats & limits: **PNG, JPEG, WebP, GIF, BMP** with automatic EXIF orientation handling, up to **16 images per request**, **64 MiB** total HTTP request body cap, **32 MiB** encoded payload per image, **16,384 px** max dimension, **128 MiB** native-pixel decoder allocation limit per image (for example, >16.7 MP 16-bit RGBA PNGs return HTTP `400` even when their converted RGB8 size is below 128 MiB), **128 MiB** decoded RGB8 per request (**256 MiB** global retained RGB8 pool across concurrent requests), and a cumulative quadratic ViT attention work cap of **`2 × 16,384²` patch²** (`sum((grid_h * grid_w)²)` — equivalent to two full 2048×2048 images, or more lower-resolution images). For security (zero SSRF), remote `http(s)://` and local `file://` URLs are rejected with HTTP `400 Bad Request`. Text-only models return HTTP `400` when an image block is supplied.

### Example `curl` Invocations

```bash
# Service info & health
curl --noproxy '*' http://127.0.0.1:8080/
curl --noproxy '*' http://127.0.0.1:8080/health

# OpenAI Chat Completions (streaming SSE + sampling penalties + logprobs)
curl --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Write a Python LRU cache."}],"temperature":0.7,"min_p":0.05,"logprobs":true,"top_logprobs":5,"max_tokens":256,"stream":true}'

# Strict JSON Schema Constrained Decoding
curl --noproxy '*' http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Return Tokyo city and country as JSON."}],"temperature":0.0,"max_tokens":128,"response_format":{"type":"json_schema","json_schema":{"name":"city_info","strict":true,"schema":{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},"required":["city","country"],"additionalProperties":false}}}}'

# OpenAI Responses API
curl --noproxy '*' http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","input":"Explain paged KV caching in 3 bullets.","max_output_tokens":128}'

# Anthropic Messages API
curl --noproxy '*' http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

### Wire Response & Error Formats

Non-streaming OpenAI Chat Completions (`POST /v1/chat/completions`, `stream: false`):

```json
{
  "id": "chatcmpl-1a2b3c4d",
  "object": "chat.completion",
  "created": 1760000000,
  "model": "Qwen4-35B-A3B-NVFP4",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "Hello!" },
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 2,
    "total_tokens": 14,
    "prompt_tokens_details": { "cached_tokens": 0 },
    "completion_tokens_details": { "reasoning_tokens": 0 }
  }
}
```

Streaming OpenAI Chat Completions SSE (`stream: true`):

```text
data: {"id":"chatcmpl-1a2b3c4d","object":"chat.completion.chunk","created":1760000000,"model":"Qwen4-35B-A3B-NVFP4","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-1a2b3c4d","object":"chat.completion.chunk","created":1760000000,"model":"Qwen4-35B-A3B-NVFP4","choices":[{"index":0,"delta":{"content":"Hello!"},"finish_reason":null}]}

data: {"id":"chatcmpl-1a2b3c4d","object":"chat.completion.chunk","created":1760000000,"model":"Qwen4-35B-A3B-NVFP4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

OpenAI error envelope (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`):

```json
{
  "error": {
    "message": "'max_tokens' must be >= 1",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

Anthropic error envelope (`/v1/messages`):

```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "message": "max_tokens is required"
  }
}
```

---

## 4. Coding Agent Setup (Claude Code, Codex CLI, Pi)

Start LoomInfer with any model (or via `./scripts/serve.sh /path/to/model --port 8080`):

```bash
# Claude Code — Anthropic Messages API (/v1/messages + /count_tokens + prompt caching)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=loom claude

# Codex CLI — OpenAI Responses API (/v1/responses + GET/DELETE + previous_response_id)
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom codex

# Pi & OpenAI-compatible SDKs — Chat Completions & Responses API
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=loom pi
```

Run the 8-point HTTP/SSE protocol smoke check against any running server or an ephemeral synthetic server (the smoke script uses `python3` as its test client, while `loom-server` itself has no Python dependency):

```bash
./scripts/smoke_api.sh                       # boots ephemeral dummy server and runs 8/8 checks
./scripts/smoke_api.sh --url http://127.0.0.1:8080
```
