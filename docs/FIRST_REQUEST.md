# Your first API request

This guide uses `curl` and a prebuilt package, with no Python runtime dependency (helper test scripts such as `scripts/smoke_api.sh` require `python3`).
For installation and source builds, start with the [README](../README.md).
Run the commands from the extracted package directory. For a source build, replace
`./bin/loom-server` with `./target/release/loom-server` and use the build environment
described in the [CLI reference](CLI_AND_API.md).

## 1. Check the service without downloading a model

In terminal A:

```bash
./bin/loom-server --dummy-weights --host 127.0.0.1 --port 8080
```

Keep this terminal open. In terminal B:

```bash
curl --fail-with-body http://127.0.0.1:8080/health
curl --fail-with-body http://127.0.0.1:8080/v1/models
```

The health response should contain `"status":"ok"` and `"dummy_weights":true`.
The model list advertises the active model ID (`loom-dummy` in synthetic mode, or the value passed to `--served-model-name`). Synthetic mode checks service plumbing;
its output does not measure model quality, real-weight performance, or GPU correctness.

## 2. Load real weights

Stop terminal A with **Ctrl-C** before starting another service on the same port.
Download a supported checkpoint separately, including its configuration, tokenizer,
index, and all referenced safetensors shards. Then start:

```bash
./bin/loom-server ~/models/Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port 8080
```

By default, the advertised model ID is the directory basename (`Qwen4-35B-A3B-NVFP4`); pass `--served-model-name <NAME>` if you want an alias.

Qwen4 NVFP4 is the starting path for macOS Apple Silicon and Linux / WSL2 CUDA.
Hy4 and DeepSeek require the Linux / WSL2 CUDA path. A CPU-only package is useful for
build and synthetic checks; do not apply GPU throughput figures to it. Check the
[model and hardware table](../README.md#supported-models) before downloading weights.

Wait for loading and any warmup to finish, then repeat the health request.
Confirm `"dummy_weights":false` before evaluating a real model response.
Cold loading and warmup depend on the checkpoint size and storage speed.

## 3. Send a chat request

In terminal B, with the real-weight server running:

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"stream":false}'
```

Expect a JSON response with `choices`; inspect the assistant message for the generated
text. A reasoning model may use a short token budget for reasoning before producing
an answer. For streaming, change `"stream":false` to `"stream":true` and add `-N`
to curl. The response then contains SSE `data:` events and a final `[DONE]` marker.

The example binds to loopback and sends no API key. If you configure `--api-key`,
include the corresponding authorization header on `/v1/*`, `/metrics`, `/system`, and `/hardware` as described in the
[API reference](CLI_AND_API.md).

## If something fails

| Symptom | Next check |
| --- | --- |
| Connection refused | Keep terminal A open; wait for initialization and inspect its startup error. Check that both terminals use the same port. |
| Address already in use | Stop the earlier service or choose another `--port` and update the curl URLs. |
| `404` on `/v1/models/{id}` | Query `GET /v1/models` to see the active model ID (directory basename by default, or `--served-model-name`). Note that `/v1/chat/completions` routes directly to the single loaded model without rejecting mismatched `model` names. |
| Missing configuration, tokenizer, or shard | Check the checkpoint directory and download completeness; a directory name alone is insufficient. |
| Memory allocation fails | Review context size, memory budgets, and other running workloads in the [CLI reference](CLI_AND_API.md). Budget-simulated results are not native low-VRAM or maximum-context guarantees. |
| curl does not recognize `--fail-with-body` | Use `--fail` instead; older curl versions may omit the HTTP error response body. |

Stop the server before running a separate `loom-verify` process so they do not compete
for memory. See [benchmarks](BENCHMARKS.md) for parity checks and performance conditions.

## 中文速读

1. 在终端 A 启动 `--dummy-weights`，终端 B 检查 `/health` 与 `/v1/models`。
   `dummy_weights:true` 仅代表合成权重验活，不能用于判断模型回答质量或真实推理速度。
2. 按 Ctrl-C 停止合成服务，再用完整本地权重目录启动。macOS 从 Qwen4 NVFP4 开始；
   Hy4 与 DeepSeek 使用 Linux / WSL2 CUDA。等待加载完成，确认 `dummy_weights:false`。
3. 默认模型名为目录名（如 `Qwen4-35B-A3B-NVFP4`），也可通过 `--served-model-name` 自定义；服务在前台运行，需另开终端发 `curl` 请求。
4. 流式请求使用 `stream:true` 并给 `curl` 加上 `-N`。运行 `loom-verify` 前先停止服务释放内存。
