//! HTTP/1.1 connection loop, auth check, and OpenAI / Anthropic route & SSE handlers.

use crate::anthropic::{
    anthropic_stop_reason, format_anthropic_message_response, parse_anthropic_messages_request,
    AnthropicSseEmitter, AnthropicUsage,
};
use crate::http::{
    HttpConn, HttpReadError, HttpRequest, HttpRequestHead, PreBodyReject, MAX_BODY_BYTES,
};
use crate::openai::{
    format_chat_completion_response_with_logprobs, format_chat_sse_delta_chunk_with_logprobs,
    format_chat_sse_finish_chunk, format_chat_sse_reasoning_delta_chunk_with_logprobs,
    format_chat_sse_role_chunk, format_chat_sse_tool_call_delta_chunk, format_chat_sse_usage_chunk,
    format_completion_response_with_logprobs, format_completion_sse_chunk_with_logprobs,
    format_completion_sse_usage_chunk, format_health_json, format_metrics_json,
    format_metrics_prometheus, format_models_json, format_single_model_json,
    parse_chat_completion_request, parse_completion_request, unix_timestamp_secs, ChatDelta,
    ChatStreamParser, CompletionPrompt, ParsedSampling,
};
use crate::responses::{
    format_responses_response, parse_responses_request, ResponsesSseEmitter, ResponsesUsage,
    StoredResponse,
};
use crate::telemetry::{format_hardware_json, format_hardware_prometheus, format_system_json};
use crate::worker::{StreamEvent, TokenLogprobInfo, WorkerHandle};
use crate::{
    ConnPermit, ServerContext, BODY_READ_TIMEOUT, NEXT_REQ_ID, SHUTDOWN_REQUESTED,
    SSE_HEARTBEAT_INTERVAL,
};
use loom_ffi::{LoomModelCapabilities, LOOM_PREFIX_BLOCK_TOKENS};
use loom_scheduler::{FinishReason, RequestParams};
use loom_tokenizer::json::JsonValue;
use loom_tokenizer::{
    compute_prefix_block_hashes, ChatMessage, ChatTemplateOptions, CompiledSchema,
    DeepSeekV41ChatTemplate, Hy4ChatTemplate, Qwen4ChatTemplate, ReasoningEffort, Tokenizer,
};
use std::fs::File;
use std::io::Read;
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const NON_STREAM_POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Generate a cryptographically random 128-bit hex response ID (`resp_<32hex>`)
/// from `/dev/urandom` so `/v1/responses/{id}` is strictly unenumerable (zero external crates).
pub(crate) fn generate_random_response_id() -> String {
    let mut bytes = [0u8; 16];
    let got_urandom = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if !got_urandom {
        // Portable fallback if /dev/urandom is unavailable (mixes time, PID, atomic seq, ASLR addr).
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut s0 = (nanos as u64)
            ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
        let mut s1 = ((nanos >> 64) as u64) ^ (&bytes as *const [u8; 16] as usize as u64);
        let mix = |mut x: u64| -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        s0 = mix(s0.wrapping_add(0x9E37_79B9_7F4A_7C15));
        s1 = mix(s1.wrapping_add(0xD1B5_4A32_D192_ED03));
        bytes[..8].copy_from_slice(&s0.to_le_bytes());
        bytes[8..].copy_from_slice(&s1.to_le_bytes());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(5 + 32);
    out.push_str("resp_");
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Extract normalized lowercase hostname without `:port` from an HTTP `Host` header value.
pub(crate) fn extract_host_without_port(raw_host: &str) -> Option<String> {
    let trimmed = raw_host.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#'))
    {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (addr, after) = rest.split_once(']')?;
        if addr.is_empty() {
            return None;
        }
        if !after.is_empty() {
            let port = after.strip_prefix(':')?;
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        return Some(addr.to_ascii_lowercase());
    }
    if let Some((host, port)) = trimmed.split_once(':') {
        if host.is_empty() || port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        return Some(host.to_ascii_lowercase());
    }
    Some(trimmed.to_ascii_lowercase())
}

fn is_host_allowed(head: &HttpRequestHead<'_>, allowed_hosts: &[String]) -> bool {
    if head.header_count("host") > 1 {
        return false;
    }
    let Some(raw_host) = head.header("host") else {
        // HTTP/1.1 strictly requires a valid Host header (RFC 9112 §3.2).
        return head.version == "HTTP/1.0";
    };
    let Some(host) = extract_host_without_port(raw_host) else {
        return false;
    };
    allowed_hosts
        .iter()
        .any(|allowed| allowed == "*" || allowed.eq_ignore_ascii_case(&host))
}

fn resolve_cors_origin(origin: &str, allowlist: &[String]) -> Option<String> {
    let trimmed = origin.trim();
    if trimmed.is_empty() {
        return None;
    }
    let norm_origin = trimmed.trim_end_matches('/');
    for entry in allowlist {
        let norm_entry = entry.trim().trim_end_matches('/');
        if norm_entry == "*" {
            return Some("*".to_string());
        }
        if !norm_entry.is_empty() && norm_entry.eq_ignore_ascii_case(norm_origin) {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn path_requires_api_auth(path: &str) -> bool {
    path.starts_with("/v1/") || path == "/metrics" || path == "/system" || path == "/hardware"
}

fn is_post_json_route(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
        )
}

fn has_json_content_type(head: &HttpRequestHead<'_>) -> bool {
    let Some(ct) = head.header("content-type") else {
        return false;
    };
    let media_type = ct.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

fn check_api_auth_head(head: &HttpRequestHead<'_>, ctx: &ServerContext) -> bool {
    let Some(expected) = ctx.api_key.as_deref() else {
        return true;
    };
    if !path_requires_api_auth(head.path) {
        return true;
    }
    let exp_bytes = expected.as_bytes();
    let bearer_ok = head
        .bearer_token()
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    let xkey_ok = head
        .x_api_key()
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    bearer_ok || xkey_ok
}

/// Pre-body security validation executed strictly BEFORE sending `100 Continue` and BEFORE
/// reading any request body bytes:
///   1. Strict `Host` allowlist check (anti-DNS-rebinding -> `403 Forbidden`).
///   2. Explicit CORS `Origin` check (default-off; unauthorized `OPTIONS` preflight -> `403 Forbidden`).
///   3. Constant-time API-key auth on `/v1/*`, `/metrics`, `/system`, `/hardware` (`401 Unauthorized`).
///   4. Strict `Content-Type: application/json` on POST JSON routes (anti-CSRF -> `415 Unsupported Media Type`).
fn validate_request_head(
    head: &HttpRequestHead<'_>,
    ctx: &ServerContext,
) -> Result<Option<String>, PreBodyReject> {
    if !is_host_allowed(head, &ctx.allowed_hosts) {
        return Err(PreBodyReject {
            status_code: 403,
            reason: "Forbidden",
            err_type: "permission_error",
            message: "disallowed or missing Host header".to_string(),
            path: head.path.to_string(),
            cors_origin: None,
        });
    }

    let cors_origin = match head.header("origin") {
        Some(orig) => {
            let matched = resolve_cors_origin(orig, &ctx.cors_allow_origins);
            if head.method == "OPTIONS" && matched.is_none() {
                return Err(PreBodyReject {
                    status_code: 403,
                    reason: "Forbidden",
                    err_type: "permission_error",
                    message: "CORS origin not allowed (configure --cors-allow-origin)".to_string(),
                    path: head.path.to_string(),
                    cors_origin: None,
                });
            }
            matched
        }
        None => None,
    };

    if head.method == "OPTIONS" {
        return Ok(cors_origin);
    }

    if !check_api_auth_head(head, ctx) {
        return Err(PreBodyReject {
            status_code: 401,
            reason: "Unauthorized",
            err_type: "authentication_error",
            message: "invalid or missing API key (Authorization: Bearer or x-api-key)".to_string(),
            path: head.path.to_string(),
            cors_origin,
        });
    }

    if is_post_json_route(head.method, head.path) && !has_json_content_type(head) {
        return Err(PreBodyReject {
            status_code: 415,
            reason: "Unsupported Media Type",
            err_type: "invalid_request_error",
            message: "Content-Type must be application/json".to_string(),
            path: head.path.to_string(),
            cors_origin,
        });
    }

    Ok(cors_origin)
}

/// RAII cancellation guard ensuring every submitted sequence is cancelled on early return or error.
struct CancelGuard<'a> {
    worker: &'a WorkerHandle,
    seq_id: u64,
    armed: bool,
}

impl<'a> CancelGuard<'a> {
    fn new(worker: &'a WorkerHandle, seq_id: u64) -> Self {
        Self {
            worker,
            seq_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.worker.cancel(self.seq_id);
        }
    }
}

/// Constant-time byte slice equality check resistant to timing side channels
/// (always loops strictly `expected.len()` times regardless of attacker input length).
pub(crate) fn constant_time_eq(provided: &[u8], expected: &[u8]) -> bool {
    let mut diff: u8 = if provided.len() == expected.len() {
        0
    } else {
        1
    };
    for (i, &eb) in expected.iter().enumerate() {
        let pb = provided.get(i).copied().unwrap_or(0);
        diff |= std::hint::black_box(pb ^ eb);
    }
    std::hint::black_box(diff) == 0
}

#[allow(dead_code)]
pub(crate) fn check_api_auth(req: &HttpRequest, ctx: &ServerContext) -> bool {
    let Some(expected) = ctx.api_key.as_deref() else {
        return true;
    };
    if !path_requires_api_auth(&req.path) {
        return true;
    }
    let exp_bytes = expected.as_bytes();
    let bearer_ok = req
        .bearer_token()
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    let xkey_ok = req
        .x_api_key()
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    bearer_ok || xkey_ok
}

fn write_api_error(
    conn: &mut HttpConn,
    path: &str,
    status_code: u16,
    reason: &str,
    err_type: &str,
    message: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    if path.starts_with("/v1/messages") {
        conn.write_anthropic_error(status_code, reason, err_type, message, keep_alive)
    } else {
        conn.write_openai_error(status_code, reason, err_type, message, keep_alive)
    }
}

pub(crate) fn handle_connection(stream: TcpStream, ctx: ServerContext, _permit: ConnPermit) {
    let mut conn = HttpConn::new(stream);

    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            return;
        }
        let req = match conn.read_request_interruptible_checked(
            || ctx.limiter.idle_header_timeout(),
            BODY_READ_TIMEOUT,
            &SHUTDOWN_REQUESTED,
            |head| validate_request_head(head, &ctx),
        ) {
            Ok(r) => r,
            Err(HttpReadError::EmptyConnection | HttpReadError::Timeout | HttpReadError::Io) => {
                return;
            }
            Err(HttpReadError::Rejected(rej)) => {
                let _ = write_api_error(
                    &mut conn,
                    &rej.path,
                    rej.status_code,
                    rej.reason,
                    rej.err_type,
                    &rej.message,
                    false,
                );
                return;
            }
            Err(HttpReadError::PayloadTooLarge) => {
                let msg = format!(
                    "request payload exceeds {} MiB limit",
                    MAX_BODY_BYTES / (1024 * 1024)
                );
                let _ = conn.write_openai_error(
                    413,
                    "Payload Too Large",
                    "invalid_request_error",
                    &msg,
                    false,
                );
                return;
            }
            Err(HttpReadError::BadRequest(msg)) => {
                let _ = conn.write_openai_error(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    msg,
                    false,
                );
                return;
            }
        };

        let keep_alive = req.keep_alive
            && !SHUTDOWN_REQUESTED.load(Ordering::Relaxed)
            && ctx.limiter.allow_keep_alive();

        if req.method == "OPTIONS" {
            if conn.write_options_response(keep_alive).is_err() || !keep_alive {
                return;
            }
            continue;
        }

        let continue_conn = dispatch_request(&mut conn, &req, &ctx, keep_alive);
        if !continue_conn {
            return;
        }
    }
}

/// Returns `true` if the connection may remain open for HTTP/1.1 Keep-Alive.
pub(crate) fn dispatch_request(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET" | "HEAD", "/") => {
            let body = concat!(
                r#"{"name":"LoomInfer","version":""#,
                env!("CARGO_PKG_VERSION"),
                r#"","status":"ok","endpoints":["/health","/v1/models","/v1/completions","/v1/chat/completions","/v1/responses","/v1/messages","/v1/messages/count_tokens","/metrics","/system","/v1/system","/hardware","/v1/hardware"]}"#
            );
            let res = if req.method == "HEAD" {
                conn.write_head_response(200, "OK", "application/json", body.len(), keep_alive)
            } else {
                conn.write_json(200, "OK", body, keep_alive)
            };
            res.is_ok() && keep_alive
        }
        ("GET", "/health") => {
            if !ctx.worker.is_alive() {
                let body =
                    r#"{"status":"unhealthy","error":"engine worker thread is not running"}"#;
                return conn
                    .write_json(503, "Service Unavailable", body, keep_alive)
                    .is_ok()
                    && keep_alive;
            }
            let body = format_health_json(
                &ctx.model_id,
                &ctx.worker.capabilities(),
                ctx.worker.is_dummy_weights(),
            );
            conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
        }
        ("GET", "/v1/models") => {
            let body =
                format_models_json(&ctx.model_id, &ctx.worker.capabilities(), ctx.started_at);
            conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            let requested = &p["/v1/models/".len()..];
            if requested == ctx.model_id.as_str() {
                let body = format_single_model_json(
                    &ctx.model_id,
                    &ctx.worker.capabilities(),
                    ctx.started_at,
                );
                conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
            } else {
                let _ = conn.write_openai_error(
                    404,
                    "Not Found",
                    "invalid_request_error",
                    &format!("model not found: {requested}"),
                    keep_alive,
                );
                keep_alive
            }
        }
        ("GET", "/metrics") => match ctx.worker.metrics() {
            Ok((telem, stats)) => {
                let want_prom = req.query.contains("format=prometheus")
                    || req.header("accept").is_some_and(|a| {
                        a.contains("text/plain") && !a.contains("application/json")
                    });
                let ok = if want_prom {
                    let mut body = format_metrics_prometheus(&telem, &stats);
                    let hw = ctx.hardware.sample(Some(&telem));
                    body.push_str(&format_hardware_prometheus(&hw));
                    conn.write_response(
                        200,
                        "OK",
                        "text/plain; version=0.0.4",
                        body.as_bytes(),
                        keep_alive,
                    )
                    .is_ok()
                } else {
                    let body = format_metrics_json(&telem, &stats);
                    conn.write_json(200, "OK", &body, keep_alive).is_ok()
                };
                ok && keep_alive
            }
            Err(msg) => {
                let _ = conn.write_openai_error(
                    503,
                    "Service Unavailable",
                    "server_error",
                    &msg,
                    keep_alive,
                );
                keep_alive
            }
        },
        ("GET", "/system" | "/v1/system") => match ctx.worker.metrics() {
            Ok((telem, stats)) => {
                let caps = ctx.worker.capabilities();
                let draft_k = if ctx.runtime_meta.effective_draft_k > 0 {
                    ctx.runtime_meta.effective_draft_k
                } else {
                    caps.max_draft_k
                };
                let rt = ctx.runtime_stats.snapshot_and_sample(
                    stats.total_tokens_generated,
                    &telem,
                    draft_k,
                );
                let hw = ctx.hardware.sample(Some(&telem));
                let body = format_system_json(
                    &ctx.model_id,
                    &caps,
                    ctx.worker.is_dummy_weights(),
                    ctx.started_at,
                    ctx.limiter.active_count(),
                    ctx.limiter.max_connections(),
                    &ctx.runtime_meta,
                    &telem,
                    &stats,
                    &rt,
                    &hw,
                );
                conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
            }
            Err(msg) => {
                let _ = conn.write_openai_error(
                    503,
                    "Service Unavailable",
                    "server_error",
                    &msg,
                    keep_alive,
                );
                keep_alive
            }
        },
        ("GET", "/hardware" | "/v1/hardware") => {
            let telem = ctx.worker.metrics().ok().map(|(t, _)| t);
            let hw = ctx.hardware.sample(telem.as_ref());
            let body = format_hardware_json(&hw);
            conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
        }
        ("POST", "/v1/completions") => handle_completions(conn, req, ctx, keep_alive),
        ("POST", "/v1/chat/completions") => handle_chat_completions(conn, req, ctx, keep_alive),
        ("POST", "/v1/responses") => handle_responses(conn, req, ctx, keep_alive),
        ("GET", p) if p.starts_with("/v1/responses/") => {
            let id = &p["/v1/responses/".len()..];
            if let Some(entry) = ctx.response_store.get(id) {
                conn.write_json(200, "OK", &entry.response_json, keep_alive)
                    .is_ok()
                    && keep_alive
            } else {
                let _ = conn.write_openai_error(
                    404,
                    "Not Found",
                    "invalid_request_error",
                    &format!("response not found: {id}"),
                    keep_alive,
                );
                keep_alive
            }
        }
        ("DELETE", p) if p.starts_with("/v1/responses/") => {
            let id = &p["/v1/responses/".len()..];
            if ctx.response_store.remove(id) {
                let body = format!(
                    r#"{{"id":{},"object":"response","deleted":true}}"#,
                    loom_tokenizer::json::json_escape(id)
                );
                conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
            } else {
                let _ = conn.write_openai_error(
                    404,
                    "Not Found",
                    "invalid_request_error",
                    &format!("response not found: {id}"),
                    keep_alive,
                );
                keep_alive
            }
        }
        ("POST", "/v1/messages") => handle_anthropic_messages(conn, req, ctx, keep_alive),
        ("POST", "/v1/messages/count_tokens") => {
            handle_anthropic_count_tokens(conn, req, ctx, keep_alive)
        }
        (
            _,
            "/"
            | "/health"
            | "/v1/models"
            | "/metrics"
            | "/system"
            | "/v1/system"
            | "/hardware"
            | "/v1/hardware"
            | "/v1/completions"
            | "/v1/chat/completions"
            | "/v1/responses"
            | "/v1/messages"
            | "/v1/messages/count_tokens",
        ) => {
            let _ = write_api_error(
                conn,
                &req.path,
                405,
                "Method Not Allowed",
                "invalid_request_error",
                "HTTP method not allowed for this endpoint",
                keep_alive,
            );
            keep_alive
        }
        _ => {
            let _ = write_api_error(
                conn,
                &req.path,
                404,
                "Not Found",
                "not_found_error",
                &format!("unknown endpoint: {}", req.path),
                keep_alive,
            );
            keep_alive
        }
    }
}

fn format_chat_prompt(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[JsonValue],
    reasoning_effort: ReasoningEffort,
) -> String {
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        reasoning_effort,
        preserved_thinking: !tools.is_empty(),
    };
    if tok.is_deepseek_v41() {
        DeepSeekV41ChatTemplate::format_with_tools(messages, tools, &opts)
    } else if tok.is_qwen_chatml() {
        Qwen4ChatTemplate::format_with_tools(messages, tools, &opts)
    } else {
        Hy4ChatTemplate::format_with_tools(messages, tools, &opts)
    }
}

fn validate_prompt_tokens(
    prompt_tokens: &[i32],
    caps: &LoomModelCapabilities,
) -> Result<(), String> {
    if prompt_tokens.is_empty() {
        return Err("prompt tokenized to 0 tokens".to_string());
    }
    if caps.vocab_size > 0 {
        let vocab = caps.vocab_size as i32;
        if let Some(&bad_tok) = prompt_tokens.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(format!(
                "prompt token ID {bad_tok} is out of vocabulary range [0, {})",
                caps.vocab_size
            ));
        }
    }
    if caps.max_context_len > 0 && prompt_tokens.len() >= caps.max_context_len as usize {
        return Err(format!(
            "prompt length ({} tokens) reaches or exceeds model max_context_len ({})",
            prompt_tokens.len(),
            caps.max_context_len
        ));
    }
    Ok(())
}

/// Clamp requested `max_tokens` (including omitted `usize::MAX`) to remaining context capacity
/// (`max_context_len - prompt_len`) so sequences terminate cleanly with `finish_reason: "length"`
/// instead of overflowing KV cache capacity with `LOOM_ERR_INVALID_ARG`.
pub(crate) fn clamp_max_tokens_to_context(
    requested: usize,
    prompt_len: usize,
    max_context_len: u32,
) -> usize {
    if max_context_len == 0 {
        return requested;
    }
    let remaining = (max_context_len as usize).saturating_sub(prompt_len);
    requested.min(remaining)
}

macro_rules! sampling_from {
    ($p:expr) => {
        ParsedSampling {
            temperature: $p.temperature,
            top_p: $p.top_p,
            top_k: $p.top_k,
            seed: $p.seed,
            min_p: $p.min_p,
            repetition_penalty: $p.repetition_penalty,
            frequency_penalty: $p.frequency_penalty,
            presence_penalty: $p.presence_penalty,
        }
    };
}

fn encode_chat_prompt_tokens(
    ctx: &ServerContext,
    messages: &[ChatMessage],
    tools: &[JsonValue],
    reasoning_effort: ReasoningEffort,
) -> Result<Vec<i32>, String> {
    let tok = ctx.worker.tokenizer();
    let formatted = format_chat_prompt(tok, messages, tools, reasoning_effort);
    let tokens = tok.encode_i32(&formatted, false);
    validate_prompt_tokens(&tokens, &ctx.worker.capabilities())?;
    Ok(tokens)
}

fn build_request_params(
    tok: &Tokenizer,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
    max_context_len: u32,
    sampling: ParsedSampling,
    stop_sequences: Vec<String>,
) -> RequestParams {
    let eff_max_tokens =
        clamp_max_tokens_to_context(max_tokens, prompt_tokens.len(), max_context_len);
    let hashable_len = prompt_tokens.len().saturating_sub(1);
    let prefix_hashes =
        compute_prefix_block_hashes(&prompt_tokens[..hashable_len], LOOM_PREFIX_BLOCK_TOKENS);
    let mut params = RequestParams::new(prompt_tokens, eff_max_tokens);
    params.prefix_hashes = prefix_hashes;
    params.keep_as_prefix = true;
    params.temperature = sampling.temperature;
    params.top_p = sampling.top_p;
    params.top_k = sampling.top_k;
    params.seed = sampling.seed;
    params.min_p = sampling.min_p;
    params.repetition_penalty = sampling.repetition_penalty;
    params.frequency_penalty = sampling.frequency_penalty;
    params.presence_penalty = sampling.presence_penalty;
    params.eos_token_ids = tok.stop_token_ids();
    params.stop_sequences = stop_sequences;
    params
}

#[allow(clippy::too_many_arguments)]
fn log_generation(
    ctx: &ServerContext,
    endpoint: &str,
    stream: bool,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    t_start: Instant,
    t_first: Option<Instant>,
    finish_reason: &str,
) {
    let total_s = t_start.elapsed().as_secs_f64();
    let total_ms = total_s * 1000.0;
    let ttft_ms = t_first.map_or(total_ms, |t| {
        t.duration_since(t_start).as_secs_f64() * 1000.0
    });
    let decode_tps = match t_first {
        Some(tf) if completion_tokens > 1 => {
            let dec_s = tf.elapsed().as_secs_f64();
            if dec_s > 0.0 {
                (completion_tokens - 1) as f64 / dec_s
            } else {
                0.0
            }
        }
        _ if total_s > 0.0 => completion_tokens as f64 / total_s,
        _ => 0.0,
    };
    ctx.runtime_stats.record_request(
        endpoint,
        stream,
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
        ttft_ms,
        decode_tps,
        total_ms,
        finish_reason,
    );
    let (telem, sched) = ctx.worker.cached_metrics();
    let caps = ctx.worker.capabilities();
    let draft_k = if ctx.runtime_meta.effective_draft_k > 0 {
        ctx.runtime_meta.effective_draft_k
    } else {
        caps.max_draft_k
    };
    ctx.runtime_stats.record_completion_sample(
        decode_tps,
        sched.total_tokens_generated,
        &telem,
        draft_k,
    );
    eprintln!(
        "[loom-server] POST {endpoint} 200 stream={stream} prompt={prompt_tokens} cached={cached_prompt_tokens} gen={completion_tokens} ttft={ttft_ms:.1}ms decode={decode_tps:.1}tok/s finish={finish_reason}"
    );
}

fn bad_request(conn: &mut HttpConn, path: &str, msg: &str, keep_alive: bool) -> bool {
    let ok = write_api_error(
        conn,
        path,
        400,
        "Bad Request",
        "invalid_request_error",
        msg,
        keep_alive,
    )
    .is_ok();
    ok && keep_alive
}

fn service_unavailable(conn: &mut HttpConn, path: &str, msg: &str, keep_alive: bool) -> bool {
    let err_type = if path.starts_with("/v1/messages") {
        "overloaded_error"
    } else {
        "server_error"
    };
    let ok = write_api_error(
        conn,
        path,
        503,
        "Service Unavailable",
        err_type,
        msg,
        keep_alive,
    )
    .is_ok();
    ok && keep_alive
}

fn internal_error(conn: &mut HttpConn, path: &str, msg: &str, keep_alive: bool) -> bool {
    let err_type = if path.starts_with("/v1/messages") {
        "api_error"
    } else {
        "server_error"
    };
    let ok = write_api_error(
        conn,
        path,
        500,
        "Internal Server Error",
        err_type,
        msg,
        keep_alive,
    )
    .is_ok();
    ok && keep_alive
}

#[derive(Debug)]
struct StreamRunStats {
    finish_reason: FinishReason,
    matched_stop: Option<String>,
    prompt_n: usize,
    cached_n: usize,
    completion_n: usize,
    t_first: Option<Instant>,
}

impl StreamRunStats {
    fn new(prompt_n_init: usize) -> Self {
        Self {
            finish_reason: FinishReason::Stop,
            matched_stop: None,
            prompt_n: prompt_n_init,
            cached_n: 0,
            completion_n: 0,
            t_first: None,
        }
    }
}

/// Drive an SSE worker event loop with periodic heartbeats; returns `Some(stats)` on clean finish
/// or `None` if client disconnected / errored / server shut down. On `StreamEvent::Error`, invokes
/// `on_error` with the partial `StreamRunStats` so callers can record failed streams in telemetry.
#[allow(clippy::too_many_arguments)]
fn drive_sse_events<St, H, S, D, E>(
    events: &std::sync::mpsc::Receiver<StreamEvent>,
    cancel_guard: &mut CancelGuard<'_>,
    prompt_n_init: usize,
    conn: &mut HttpConn,
    state: &mut St,
    mut send_heartbeat: H,
    mut on_started: S,
    mut on_delta: D,
    mut on_error: E,
) -> Option<StreamRunStats>
where
    H: FnMut(&mut HttpConn) -> std::io::Result<()>,
    S: FnMut(&mut St, &mut HttpConn, usize, usize) -> bool,
    D: FnMut(&mut St, &mut HttpConn, &str, Vec<TokenLogprobInfo>, usize, usize) -> bool,
    E: FnMut(&mut St, &mut HttpConn, &str, &StreamRunStats),
{
    let mut st = StreamRunStats::new(prompt_n_init);
    loop {
        let ev = match events.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => {
                if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) || send_heartbeat(conn).is_err() {
                    return None;
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                // Slow-client bounded-channel overflow or worker exit dropped the stream before
                // StreamEvent::Finished: NEVER fabricate FinishReason::Stop!
                cancel_guard.disarm();
                st.finish_reason = FinishReason::Error;
                on_error(
                    state,
                    conn,
                    "stream interrupted (slow client backpressure or worker disconnected)",
                    &st,
                );
                return None;
            }
        };
        match ev {
            StreamEvent::Started {
                prompt_tokens,
                cached_prompt_tokens,
            } => {
                st.prompt_n = prompt_tokens;
                st.cached_n = cached_prompt_tokens;
                if !on_started(state, conn, st.prompt_n, st.cached_n) {
                    return None;
                }
            }
            StreamEvent::Delta { text, logprobs } => {
                if st.t_first.is_none() {
                    st.t_first = Some(Instant::now());
                }
                st.completion_n = st.completion_n.saturating_add(1);
                if !on_delta(state, conn, &text, logprobs, st.prompt_n, st.cached_n) {
                    return None;
                }
            }
            StreamEvent::Finished {
                reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                matched_stop,
            } => {
                cancel_guard.disarm();
                st.finish_reason = reason;
                st.prompt_n = prompt_tokens;
                st.cached_n = cached_prompt_tokens;
                st.completion_n = completion_tokens;
                st.matched_stop = matched_stop;
                break;
            }
            StreamEvent::Error(msg) => {
                cancel_guard.disarm();
                on_error(state, conn, &msg, &st);
                return None;
            }
        }
    }
    Some(st)
}

/// Drain a non-streaming worker event channel, invoking `on_delta` per chunk and periodically
/// probing the client TCP socket so abrupt non-streaming disconnects cancel GPU work promptly!
fn collect_non_stream_events<D>(
    events: std::sync::mpsc::Receiver<StreamEvent>,
    cancel_guard: &mut CancelGuard<'_>,
    prompt_n_init: usize,
    conn: Option<&HttpConn>,
    mut on_delta: D,
) -> Result<StreamRunStats, (String, StreamRunStats)>
where
    D: FnMut(&str, Vec<TokenLogprobInfo>),
{
    let mut st = StreamRunStats::new(prompt_n_init);
    let mut last_conn_check = Instant::now();
    loop {
        let ev = match events.recv_timeout(NON_STREAM_POLL_INTERVAL) {
            Ok(ev) => {
                if last_conn_check.elapsed() >= NON_STREAM_POLL_INTERVAL {
                    last_conn_check = Instant::now();
                    if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                        st.finish_reason = FinishReason::Cancelled;
                        return Err(("server shutting down".to_string(), st));
                    }
                    if conn.is_some_and(HttpConn::is_client_disconnected) {
                        st.finish_reason = FinishReason::Cancelled;
                        return Err(("client disconnected".to_string(), st));
                    }
                }
                ev
            }
            Err(RecvTimeoutError::Timeout) => {
                last_conn_check = Instant::now();
                if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                    st.finish_reason = FinishReason::Cancelled;
                    return Err(("server shutting down".to_string(), st));
                }
                if conn.is_some_and(HttpConn::is_client_disconnected) {
                    st.finish_reason = FinishReason::Cancelled;
                    return Err(("client disconnected".to_string(), st));
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                st.finish_reason = FinishReason::Error;
                return Err(("engine worker disconnected".to_string(), st));
            }
        };
        match ev {
            StreamEvent::Started {
                prompt_tokens,
                cached_prompt_tokens,
            } => {
                st.prompt_n = prompt_tokens;
                st.cached_n = cached_prompt_tokens;
            }
            StreamEvent::Delta { text, logprobs } => {
                if st.t_first.is_none() {
                    st.t_first = Some(Instant::now());
                }
                st.completion_n = st.completion_n.saturating_add(1);
                on_delta(&text, logprobs);
            }
            StreamEvent::Finished {
                reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                matched_stop,
            } => {
                cancel_guard.disarm();
                st.finish_reason = reason;
                st.prompt_n = prompt_tokens;
                st.cached_n = cached_prompt_tokens;
                st.completion_n = completion_tokens;
                st.matched_stop = matched_stop;
                if matches!(reason, FinishReason::Error | FinishReason::Cancelled) {
                    let msg = if reason == FinishReason::Cancelled {
                        "generation cancelled"
                    } else {
                        "generation failed"
                    };
                    return Err((msg.to_string(), st));
                }
                break;
            }
            StreamEvent::Error(msg) => {
                cancel_guard.disarm();
                st.finish_reason = FinishReason::Error;
                return Err((msg, st));
            }
        }
    }
    Ok(st)
}

struct CollectedChatOutput {
    reasoning: String,
    text: String,
    tool_calls: Vec<loom_tokenizer::ToolCall>,
}

impl CollectedChatOutput {
    fn new() -> Self {
        Self {
            reasoning: String::new(),
            text: String::new(),
            tool_calls: Vec::new(),
        }
    }

    fn push_all(&mut self, deltas: Vec<ChatDelta>) {
        for ev in deltas {
            match ev {
                ChatDelta::Reasoning(r) => self.reasoning.push_str(&r),
                ChatDelta::Content(c) => self.text.push_str(&c),
                ChatDelta::ToolCall { call, .. } => self.tool_calls.push(call),
            }
        }
    }
}

fn write_sse_events(conn: &mut HttpConn, events: Vec<(&'static str, String)>) -> bool {
    for (ev_name, data) in events {
        if conn.write_sse_event(ev_name, &data).is_err() {
            return false;
        }
    }
    true
}

fn handle_completions(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    let t_start = Instant::now();
    let body_str = match req.body_str() {
        Ok(s) => s,
        Err(msg) => return bad_request(conn, &req.path, msg, keep_alive),
    };
    let parsed = match parse_completion_request(body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };

    let tok = ctx.worker.tokenizer();
    let mut prompt_tokens = match parsed.prompt {
        CompletionPrompt::Text(ref text) => tok.encode_i32(text, false),
        CompletionPrompt::TokenIds(ref ids) => ids.clone(),
    };
    if parsed.add_bos {
        if let Some(bos) = tok.bos_token_id() {
            let bos_i32 = bos as i32;
            if prompt_tokens.first().copied() != Some(bos_i32) {
                prompt_tokens.insert(0, bos_i32);
            }
        }
    }
    if let Err(msg) = validate_prompt_tokens(&prompt_tokens, &ctx.worker.capabilities()) {
        return bad_request(conn, &req.path, &msg, keep_alive);
    }

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let mut params = build_request_params(
        tok,
        prompt_tokens,
        parsed.max_tokens,
        max_ctx,
        sampling_from!(parsed),
        parsed.stop,
    );
    params.return_logprobs = parsed.return_logprobs;
    params.top_logprobs = parsed.top_logprobs;

    let reply = match ctx.worker.submit(params, true) {
        Ok(r) => r,
        Err(msg) => return service_unavailable(conn, &req.path, &msg, keep_alive),
    };
    let mut cancel_guard = CancelGuard::new(&ctx.worker, reply.seq_id);
    let cmpl_id = format!("cmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp_secs();

    if parsed.stream {
        if conn.begin_sse_response().is_err() {
            return false;
        }
        let mut text_offset = 0usize;
        let Some(st) = drive_sse_events(
            &reply.events,
            &mut cancel_guard,
            prompt_n_init,
            conn,
            &mut (),
            |c| c.write_sse_comment("keep-alive"),
            |_, _, _, _| true,
            |_, c, delta, logprobs, _, _| {
                let lp_opt =
                    (parsed.return_logprobs && !logprobs.is_empty()).then_some(logprobs.as_slice());
                let chunk = format_completion_sse_chunk_with_logprobs(
                    &cmpl_id,
                    created,
                    &parsed.model,
                    delta,
                    lp_opt,
                    text_offset,
                    None,
                );
                text_offset = text_offset.saturating_add(delta.len());
                c.write_sse_data(&chunk).is_ok()
            },
            |_, c, msg, err_st| {
                eprintln!("[loom-server] SSE error on {cmpl_id}: {msg}");
                let _ = c.write_sse_error("server_error", msg);
                let _ = c.write_sse_done();
                log_generation(
                    ctx,
                    "/v1/completions",
                    true,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    "error",
                );
            },
        ) else {
            return false;
        };
        let final_chunk = format_completion_sse_chunk_with_logprobs(
            &cmpl_id,
            created,
            &parsed.model,
            "",
            None,
            text_offset,
            Some(st.finish_reason.as_openai_str()),
        );
        let _ = conn.write_sse_data(&final_chunk);
        if parsed.include_usage {
            let usage = format_completion_sse_usage_chunk(
                &cmpl_id,
                created,
                &parsed.model,
                st.prompt_n,
                st.cached_n,
                st.completion_n,
            );
            let _ = conn.write_sse_data(&usage);
        }
        let _ = conn.write_sse_done();
        log_generation(
            ctx,
            "/v1/completions",
            true,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            st.finish_reason.as_openai_str(),
        );
        false
    } else {
        let mut full_text = String::new();
        let mut all_logprobs: Vec<TokenLogprobInfo> = Vec::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            prompt_n_init,
            Some(conn),
            |delta, lps| {
                full_text.push_str(delta);
                if parsed.return_logprobs {
                    all_logprobs.extend(lps);
                }
            },
        ) {
            Ok(s) => s,
            Err((msg, err_st)) => {
                let reason_str = if err_st.finish_reason == FinishReason::Cancelled {
                    "cancelled"
                } else {
                    "error"
                };
                log_generation(
                    ctx,
                    "/v1/completions",
                    false,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    reason_str,
                );
                if err_st.finish_reason == FinishReason::Cancelled {
                    return false;
                }
                return internal_error(conn, &req.path, &msg, keep_alive);
            }
        };
        let lp_opt = parsed.return_logprobs.then_some(all_logprobs.as_slice());
        let body = format_completion_response_with_logprobs(
            &cmpl_id,
            created,
            &parsed.model,
            &full_text,
            lp_opt,
            st.finish_reason.as_openai_str(),
            st.prompt_n,
            st.cached_n,
            st.completion_n,
        );
        let ok = conn.write_json(200, "OK", &body, keep_alive).is_ok();
        log_generation(
            ctx,
            "/v1/completions",
            false,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            st.finish_reason.as_openai_str(),
        );
        ok && keep_alive
    }
}

fn handle_chat_completions(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    let t_start = Instant::now();
    let body_str = match req.body_str() {
        Ok(s) => s,
        Err(msg) => return bad_request(conn, &req.path, msg, keep_alive),
    };
    let parsed = match parse_chat_completion_request(body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(conn, &req.path, &e.to_string(), keep_alive),
    };

    let tok = ctx.worker.tokenizer();
    let prompt_tokens = match encode_chat_prompt_tokens(
        ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
    ) {
        Ok(t) => t,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let mut params = build_request_params(
        tok,
        prompt_tokens,
        parsed.max_tokens,
        max_ctx,
        sampling_from!(parsed),
        parsed.stop,
    );
    params.return_logprobs = parsed.logprobs;
    params.top_logprobs = parsed.top_logprobs;

    let reply = match ctx.worker.submit_chat_structured(
        params,
        compiled_schema,
        parsed.allow_thinking_prefix,
    ) {
        Ok(r) => r,
        Err(msg) => return service_unavailable(conn, &req.path, &msg, keep_alive),
    };
    let mut cancel_guard = CancelGuard::new(&ctx.worker, reply.seq_id);
    let cmpl_id = format!("chatcmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp_secs();

    if parsed.stream {
        if conn.begin_sse_response().is_err()
            || conn
                .write_sse_data(&format_chat_sse_role_chunk(
                    &cmpl_id,
                    created,
                    &parsed.model,
                ))
                .is_err()
        {
            return false;
        }
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let mut pending_lps: Vec<TokenLogprobInfo> = Vec::new();
        let mut reasoning_accum = String::new();
        let emit_events = |events: Vec<ChatDelta>,
                           pending: &mut Vec<TokenLogprobInfo>,
                           r_acc: &mut String,
                           c: &mut HttpConn|
         -> bool {
            for ev in events {
                let take_lps = |p: &mut Vec<TokenLogprobInfo>| {
                    (parsed.logprobs && !p.is_empty()).then(|| std::mem::take(p))
                };
                let chunk = match ev {
                    ChatDelta::Reasoning(r) => {
                        if parsed.include_usage {
                            r_acc.push_str(&r);
                        }
                        format_chat_sse_reasoning_delta_chunk_with_logprobs(
                            &cmpl_id,
                            created,
                            &parsed.model,
                            &r,
                            take_lps(pending).as_deref(),
                        )
                    }
                    ChatDelta::Content(s) => format_chat_sse_delta_chunk_with_logprobs(
                        &cmpl_id,
                        created,
                        &parsed.model,
                        &s,
                        take_lps(pending).as_deref(),
                    ),
                    ChatDelta::ToolCall { index, call } => format_chat_sse_tool_call_delta_chunk(
                        &cmpl_id,
                        created,
                        &parsed.model,
                        index,
                        &call,
                    ),
                };
                if c.write_sse_data(&chunk).is_err() {
                    return false;
                }
            }
            true
        };

        let Some(st) = drive_sse_events(
            &reply.events,
            &mut cancel_guard,
            prompt_n_init,
            conn,
            &mut (),
            |c| c.write_sse_comment("keep-alive"),
            |_, _, _, _| true,
            |_, c, delta, lps, _, _| {
                if parsed.logprobs {
                    pending_lps.extend(lps);
                }
                emit_events(
                    parser.push(delta),
                    &mut pending_lps,
                    &mut reasoning_accum,
                    c,
                )
            },
            |_, c, msg, err_st| {
                eprintln!("[loom-server] SSE error on {cmpl_id}: {msg}");
                let _ = c.write_sse_error("server_error", msg);
                let _ = c.write_sse_done();
                log_generation(
                    ctx,
                    "/v1/chat/completions",
                    true,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    "error",
                );
            },
        ) else {
            return false;
        };
        if !emit_events(
            parser.finish(),
            &mut pending_lps,
            &mut reasoning_accum,
            conn,
        ) {
            return false;
        }
        if parsed.logprobs && !pending_lps.is_empty() {
            let tail = format_chat_sse_delta_chunk_with_logprobs(
                &cmpl_id,
                created,
                &parsed.model,
                "",
                Some(&pending_lps),
            );
            let _ = conn.write_sse_data(&tail);
        }
        let openai_finish = if parser.has_tool_calls() && st.finish_reason == FinishReason::Stop {
            "tool_calls"
        } else {
            st.finish_reason.as_openai_str()
        };
        let _ = conn.write_sse_data(&format_chat_sse_finish_chunk(
            &cmpl_id,
            created,
            &parsed.model,
            openai_finish,
        ));
        if parsed.include_usage {
            let reasoning_tokens = if reasoning_accum.is_empty() {
                0
            } else {
                tok.encode(&reasoning_accum, false)
                    .len()
                    .min(st.completion_n)
            };
            let _ = conn.write_sse_data(&format_chat_sse_usage_chunk(
                &cmpl_id,
                created,
                &parsed.model,
                st.prompt_n,
                st.cached_n,
                st.completion_n,
                reasoning_tokens,
            ));
        }
        let _ = conn.write_sse_done();
        log_generation(
            ctx,
            "/v1/chat/completions",
            true,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            openai_finish,
        );
        false
    } else {
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let mut out = CollectedChatOutput::new();
        let mut all_logprobs: Vec<TokenLogprobInfo> = Vec::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            prompt_n_init,
            Some(conn),
            |delta, lps| {
                if parsed.logprobs {
                    all_logprobs.extend(lps);
                }
                out.push_all(parser.push(delta));
            },
        ) {
            Ok(s) => s,
            Err((msg, err_st)) => {
                let reason_str = if err_st.finish_reason == FinishReason::Cancelled {
                    "cancelled"
                } else {
                    "error"
                };
                log_generation(
                    ctx,
                    "/v1/chat/completions",
                    false,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    reason_str,
                );
                if err_st.finish_reason == FinishReason::Cancelled {
                    return false;
                }
                return internal_error(conn, &req.path, &msg, keep_alive);
            }
        };
        out.push_all(parser.finish());
        let openai_finish = if !out.tool_calls.is_empty() && st.finish_reason == FinishReason::Stop
        {
            "tool_calls"
        } else {
            st.finish_reason.as_openai_str()
        };
        let lp_opt = parsed.logprobs.then_some(all_logprobs.as_slice());
        let reasoning_tokens = if out.reasoning.is_empty() {
            0
        } else {
            tok.encode(&out.reasoning, false).len().min(st.completion_n)
        };
        let body = format_chat_completion_response_with_logprobs(
            &cmpl_id,
            created,
            &parsed.model,
            &out.reasoning,
            &out.text,
            &out.tool_calls,
            lp_opt,
            openai_finish,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            reasoning_tokens,
        );
        let ok = conn.write_json(200, "OK", &body, keep_alive).is_ok();
        log_generation(
            ctx,
            "/v1/chat/completions",
            false,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            openai_finish,
        );
        ok && keep_alive
    }
}

fn handle_responses(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    let t_start = Instant::now();
    let body_str = match req.body_str() {
        Ok(s) => s,
        Err(msg) => return bad_request(conn, &req.path, msg, keep_alive),
    };
    let mut parsed = match parse_responses_request(body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };
    if let Some(ref prev_id) = parsed.previous_response_id {
        let Some(prev) = ctx.response_store.get(prev_id) else {
            return bad_request(
                conn,
                &req.path,
                &format!("previous_response_id not found: {prev_id}"),
                keep_alive,
            );
        };
        let mut combined = prev.messages;
        let mut new_msgs = parsed.messages;
        if parsed.instructions.is_some()
            && !new_msgs.is_empty()
            && new_msgs[0].role == loom_tokenizer::ChatRole::System
        {
            let new_sys = new_msgs.remove(0);
            if !combined.is_empty() && combined[0].role == loom_tokenizer::ChatRole::System {
                combined[0] = new_sys;
            } else {
                combined.insert(0, new_sys);
            }
        }
        combined.extend(new_msgs);
        parsed.messages = combined;
    }
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(conn, &req.path, &e.to_string(), keep_alive),
    };

    let tok = ctx.worker.tokenizer();
    let prompt_tokens = match encode_chat_prompt_tokens(
        ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
    ) {
        Ok(t) => t,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        prompt_tokens,
        parsed.max_output_tokens,
        max_ctx,
        sampling_from!(parsed),
        parsed.stop.clone(),
    );

    let reply = match ctx.worker.submit_chat_structured(
        params,
        compiled_schema,
        parsed.allow_thinking_prefix,
    ) {
        Ok(r) => r,
        Err(msg) => return service_unavailable(conn, &req.path, &msg, keep_alive),
    };
    let mut cancel_guard = CancelGuard::new(&ctx.worker, reply.seq_id);
    let resp_id = generate_random_response_id();
    let created_at = unix_timestamp_secs();

    if parsed.stream {
        if conn.begin_sse_response().is_err() {
            return false;
        }
        let mut emitter = ResponsesSseEmitter::new(resp_id.clone(), created_at, &parsed);
        if !write_sse_events(conn, emitter.start()) {
            return false;
        }
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let flush_deltas =
            |deltas: Vec<ChatDelta>, em: &mut ResponsesSseEmitter, c: &mut HttpConn| -> bool {
                deltas
                    .into_iter()
                    .all(|d| write_sse_events(c, em.push_delta(d)))
            };
        let Some(st) = drive_sse_events(
            &reply.events,
            &mut cancel_guard,
            prompt_n_init,
            conn,
            &mut emitter,
            |c| c.write_sse_comment("keep-alive"),
            |_, _, _, _| true,
            |em, c, delta, _, _, _| flush_deltas(parser.push(delta), em, c),
            |em, c, msg, err_st| {
                eprintln!("[loom-server] Responses SSE error on {resp_id}: {msg}");
                let (ev_name, data) = em.failed("server_error", msg);
                let _ = c.write_sse_event(ev_name, &data);
                log_generation(
                    ctx,
                    "/v1/responses",
                    true,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    "error",
                );
            },
        ) else {
            return false;
        };
        if !flush_deltas(parser.finish(), &mut emitter, conn) {
            return false;
        }
        let reasoning_tokens = if emitter.reasoning_text().is_empty() {
            0
        } else {
            tok.encode(emitter.reasoning_text(), false)
                .len()
                .min(st.completion_n)
        };
        let usage = ResponsesUsage {
            input_tokens: st.prompt_n,
            cached_input_tokens: st.cached_n,
            output_tokens: st.completion_n,
            reasoning_tokens,
        };
        let _ = write_sse_events(conn, emitter.finish(st.finish_reason, usage));
        if parsed.store {
            let mut stored_msgs = parsed.messages.clone();
            stored_msgs.push(emitter.assistant_message());
            ctx.response_store.insert(StoredResponse {
                id: resp_id.clone(),
                response_json: emitter.final_response_json().to_string(),
                messages: stored_msgs,
            });
        }
        let status_label = match st.finish_reason {
            FinishReason::Length | FinishReason::Cancelled => "incomplete",
            FinishReason::Error => "failed",
            FinishReason::Stop => "completed",
        };
        log_generation(
            ctx,
            "/v1/responses",
            true,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            status_label,
        );
        false
    } else {
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let mut out = CollectedChatOutput::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            prompt_n_init,
            Some(conn),
            |delta, _| {
                out.push_all(parser.push(delta));
            },
        ) {
            Ok(s) => s,
            Err((msg, err_st)) => {
                let reason_str = if err_st.finish_reason == FinishReason::Cancelled {
                    "cancelled"
                } else {
                    "error"
                };
                log_generation(
                    ctx,
                    "/v1/responses",
                    false,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    reason_str,
                );
                if err_st.finish_reason == FinishReason::Cancelled {
                    return false;
                }
                return internal_error(conn, &req.path, &msg, keep_alive);
            }
        };
        out.push_all(parser.finish());
        let reasoning_tokens = if out.reasoning.is_empty() {
            0
        } else {
            tok.encode(&out.reasoning, false).len().min(st.completion_n)
        };
        let usage = ResponsesUsage {
            input_tokens: st.prompt_n,
            cached_input_tokens: st.cached_n,
            output_tokens: st.completion_n,
            reasoning_tokens,
        };
        let body = format_responses_response(
            &resp_id,
            created_at,
            &parsed,
            &out.reasoning,
            &out.text,
            &out.tool_calls,
            st.finish_reason,
            usage,
        );
        if parsed.store {
            let mut stored_msgs = parsed.messages.clone();
            stored_msgs.push(ChatMessage {
                role: loom_tokenizer::ChatRole::Assistant,
                content: out.text.clone(),
                reasoning_content: (!out.reasoning.is_empty()).then(|| out.reasoning.clone()),
                tool_calls: out.tool_calls.clone(),
                tool_call_id: None,
            });
            ctx.response_store.insert(StoredResponse {
                id: resp_id.clone(),
                response_json: body.clone(),
                messages: stored_msgs,
            });
        }
        let ok = conn.write_json(200, "OK", &body, keep_alive).is_ok();
        let status_label = match st.finish_reason {
            FinishReason::Length | FinishReason::Cancelled => "incomplete",
            FinishReason::Error => "failed",
            FinishReason::Stop => "completed",
        };
        log_generation(
            ctx,
            "/v1/responses",
            false,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            status_label,
        );
        ok && keep_alive
    }
}

fn handle_anthropic_count_tokens(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    let body_str = match req.body_str() {
        Ok(s) => s,
        Err(msg) => return bad_request(conn, &req.path, msg, keep_alive),
    };
    let parsed = match parse_anthropic_messages_request(body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };
    let tok = ctx.worker.tokenizer();
    let formatted_prompt = format_chat_prompt(
        tok,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
    );
    let body = format!(
        r#"{{"input_tokens":{}}}"#,
        tok.encode(&formatted_prompt, false).len()
    );
    conn.write_json(200, "OK", &body, keep_alive).is_ok() && keep_alive
}

fn handle_anthropic_messages(
    conn: &mut HttpConn,
    req: &HttpRequest,
    ctx: &ServerContext,
    keep_alive: bool,
) -> bool {
    let t_start = Instant::now();
    let body_str = match req.body_str() {
        Ok(s) => s,
        Err(msg) => return bad_request(conn, &req.path, msg, keep_alive),
    };
    let parsed = match parse_anthropic_messages_request(body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(conn, &req.path, &e.to_string(), keep_alive),
    };

    let tok = ctx.worker.tokenizer();
    let prompt_tokens = match encode_chat_prompt_tokens(
        ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
    ) {
        Ok(t) => t,
        Err(msg) => return bad_request(conn, &req.path, &msg, keep_alive),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        prompt_tokens,
        parsed.max_tokens,
        max_ctx,
        sampling_from!(parsed),
        parsed.stop_sequences,
    );

    let reply = match ctx.worker.submit_chat_structured(
        params,
        compiled_schema,
        parsed.allow_thinking_prefix,
    ) {
        Ok(r) => r,
        Err(msg) => return service_unavailable(conn, &req.path, &msg, keep_alive),
    };
    let mut cancel_guard = CancelGuard::new(&ctx.worker, reply.seq_id);
    let msg_id = format!("msg_{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if parsed.stream {
        if conn.begin_sse_response().is_err() {
            return false;
        }
        let mut emitter = AnthropicSseEmitter::new(msg_id.clone(), parsed.model.clone());
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let ensure_started =
            |em: &mut AnthropicSseEmitter, c: &mut HttpConn, p_n: usize, c_n: usize| -> bool {
                em.is_started()
                    || write_sse_events(c, em.start(AnthropicUsage::from_counts(p_n, c_n, 0, true)))
            };
        let flush_deltas =
            |deltas: Vec<ChatDelta>, em: &mut AnthropicSseEmitter, c: &mut HttpConn| -> bool {
                deltas
                    .into_iter()
                    .all(|d| write_sse_events(c, em.push_delta(d)))
            };

        let Some(st) = drive_sse_events(
            &reply.events,
            &mut cancel_guard,
            prompt_n_init,
            conn,
            &mut emitter,
            |c| c.write_sse_event("ping", r#"{"type":"ping"}"#),
            |em, c, p_n, c_n| ensure_started(em, c, p_n, c_n),
            |em, c, delta, _, p_n, c_n| {
                ensure_started(em, c, p_n, c_n) && flush_deltas(parser.push(delta), em, c)
            },
            |_, c, msg, err_st| {
                eprintln!("[loom-server] Anthropic SSE error on {msg_id}: {msg}");
                let _ = c.write_anthropic_sse_error("api_error", msg);
                log_generation(
                    ctx,
                    "/v1/messages",
                    true,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    "error",
                );
            },
        ) else {
            return false;
        };
        if !ensure_started(&mut emitter, conn, st.prompt_n, st.cached_n)
            || !flush_deltas(parser.finish(), &mut emitter, conn)
        {
            return false;
        }
        let (stop_reason, stop_seq) = anthropic_stop_reason(
            st.finish_reason,
            parser.has_tool_calls(),
            st.matched_stop.as_deref(),
        );
        let final_usage =
            AnthropicUsage::from_counts(st.prompt_n, st.cached_n, st.completion_n, true);
        let _ = write_sse_events(conn, emitter.finish(stop_reason, stop_seq, final_usage));
        log_generation(
            ctx,
            "/v1/messages",
            true,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            stop_reason,
        );
        false
    } else {
        let mut parser = ChatStreamParser::new(parsed.reasoning_effort, &parsed.tools);
        let mut out = CollectedChatOutput::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            prompt_n_init,
            Some(conn),
            |delta, _| {
                out.push_all(parser.push(delta));
            },
        ) {
            Ok(s) => s,
            Err((msg, err_st)) => {
                let reason_str = if err_st.finish_reason == FinishReason::Cancelled {
                    "cancelled"
                } else {
                    "error"
                };
                log_generation(
                    ctx,
                    "/v1/messages",
                    false,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    t_start,
                    err_st.t_first,
                    reason_str,
                );
                if err_st.finish_reason == FinishReason::Cancelled {
                    return false;
                }
                return internal_error(conn, &req.path, &msg, keep_alive);
            }
        };
        out.push_all(parser.finish());
        let (stop_reason, stop_seq) = anthropic_stop_reason(
            st.finish_reason,
            !out.tool_calls.is_empty(),
            st.matched_stop.as_deref(),
        );
        let usage = AnthropicUsage::from_counts(st.prompt_n, st.cached_n, st.completion_n, true);
        let body = format_anthropic_message_response(
            &msg_id,
            &parsed.model,
            &out.reasoning,
            &out.text,
            &out.tool_calls,
            stop_reason,
            stop_seq,
            usage,
        );
        let ok = conn.write_json(200, "OK", &body, keep_alive).is_ok();
        log_generation(
            ctx,
            "/v1/messages",
            false,
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            t_start,
            st.t_first,
            stop_reason,
        );
        ok && keep_alive
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::RuntimeStats;
    use crate::worker::spawn_engine_worker;
    use loom_ffi::EngineInitConfig;
    use loom_tokenizer::Tokenizer;
    use std::net::{TcpListener, TcpStream};
    use std::sync::{mpsc, Arc};

    #[test]
    fn failed_sse_and_non_stream_events_report_partial_stats_and_record_error_in_recent_requests() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server_sock, _) = listener.accept().expect("accept");
        let mut conn = HttpConn::new(server_sock);

        let tok = Arc::new(Tokenizer::dummy());
        let (worker, join) =
            spawn_engine_worker(EngineInitConfig::dummy(2), tok, Some(0), 64).expect("worker");
        let stats = RuntimeStats::new();
        let (tx, rx) = mpsc::channel::<StreamEvent>();
        tx.send(StreamEvent::Started {
            prompt_tokens: 42,
            cached_prompt_tokens: 32,
        })
        .unwrap();
        tx.send(StreamEvent::Delta {
            text: "Hello ".to_string(),
            logprobs: Vec::new(),
        })
        .unwrap();
        tx.send(StreamEvent::Delta {
            text: "world".to_string(),
            logprobs: Vec::new(),
        })
        .unwrap();
        tx.send(StreamEvent::Error("LOOM_ERR_CUDA (-5)".to_string()))
            .unwrap();

        let mut cancel_guard = CancelGuard::new(&worker, 999);
        let mut state = 0usize;
        let mut err_seen = false;
        let res = drive_sse_events(
            &rx,
            &mut cancel_guard,
            42,
            &mut conn,
            &mut state,
            |_| Ok(()),
            |_, _, _, _| true,
            |st, _, _, _, _, _| {
                *st += 1;
                true
            },
            |_, _, msg, err_st| {
                err_seen = true;
                assert_eq!(msg, "LOOM_ERR_CUDA (-5)");
                assert_eq!(err_st.prompt_n, 42);
                assert_eq!(err_st.cached_n, 32);
                assert_eq!(err_st.completion_n, 2);
                assert!(err_st.t_first.is_some());
                stats.record_request(
                    "/v1/chat/completions",
                    true,
                    err_st.prompt_n,
                    err_st.cached_n,
                    err_st.completion_n,
                    12.5,
                    18.0,
                    120.0,
                    "error",
                );
            },
        );
        assert!(res.is_none());
        assert!(err_seen);
        assert_eq!(state, 2);
        drop(client);

        let (telem, _) = worker.metrics().expect("metrics");
        let snap = stats.snapshot_and_sample(2, &telem, 0);
        assert_eq!(snap.recent_requests.len(), 1);
        assert_eq!(snap.recent_requests[0].finish_reason, "error");
        assert_eq!(snap.recent_requests[0].completion_tokens, 2);
        assert_eq!(snap.recent_requests[0].cached_prompt_tokens, 32);

        // Also check collect_non_stream_events preserves partial stats on StreamEvent::Error.
        let (tx2, rx2) = mpsc::channel::<StreamEvent>();
        tx2.send(StreamEvent::Started {
            prompt_tokens: 16,
            cached_prompt_tokens: 8,
        })
        .unwrap();
        tx2.send(StreamEvent::Delta {
            text: "part".to_string(),
            logprobs: Vec::new(),
        })
        .unwrap();
        tx2.send(StreamEvent::Error("boom".to_string())).unwrap();
        let mut cancel_guard2 = CancelGuard::new(&worker, 1000);
        let mut text = String::new();
        let err =
            collect_non_stream_events(rx2, &mut cancel_guard2, 16, None, |d, _| text.push_str(d))
                .expect_err("expected Err");
        assert_eq!(err.0, "boom");
        assert_eq!(err.1.prompt_n, 16);
        assert_eq!(err.1.cached_n, 8);
        assert_eq!(err.1.completion_n, 1);
        assert!(err.1.t_first.is_some());
        assert_eq!(text, "part");

        worker.shutdown();
        let _ = join.join();
    }

    #[test]
    fn non_stream_disconnect_cancels_inflight_job_and_max_tokens_clamps_to_context() {
        // 1. max_tokens clamping prevents context overflow (usize::MAX -> remaining ctx).
        assert_eq!(clamp_max_tokens_to_context(usize::MAX, 100, 128), 28);
        assert_eq!(clamp_max_tokens_to_context(500, 100, 128), 28);
        assert_eq!(clamp_max_tokens_to_context(10, 100, 128), 10);
        assert_eq!(clamp_max_tokens_to_context(usize::MAX, 128, 128), 0);

        // 2. FinishReason::Cancelled & Error never masquerade as "stop" / "end_turn"!
        assert_eq!(FinishReason::Cancelled.as_openai_str(), "error");
        assert_eq!(FinishReason::Error.as_openai_str(), "error");
        assert_eq!(
            anthropic_stop_reason(FinishReason::Error, false, None),
            ("error", None)
        );
        assert_eq!(
            anthropic_stop_reason(FinishReason::Cancelled, true, None),
            ("error", None)
        );

        // 3. Random response IDs are 128-bit hex and non-sequential.
        let id1 = generate_random_response_id();
        let id2 = generate_random_response_id();
        assert_eq!(id1.len(), 37);
        assert_eq!(id2.len(), 37);
        assert_ne!(id1, id2);

        // 4. Abrupt TCP disconnect during non-streaming generation cancels in-flight job promptly!
        let tok = Arc::new(Tokenizer::dummy());
        let (worker, join) =
            spawn_engine_worker(EngineInitConfig::dummy(2), tok, Some(0), 64).expect("spawn");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server_stream, _) = listener.accept().unwrap();
        let conn = HttpConn::new(server_stream);

        let (_tx, rx) = mpsc::channel::<StreamEvent>();
        let mut cancel_guard = CancelGuard::new(&worker, 555);
        // Drop client socket so peer EOF arrives while non-streaming wait is polling!
        drop(client);
        let t0 = Instant::now();
        let res = collect_non_stream_events(rx, &mut cancel_guard, 10, Some(&conn), |_, _| {});
        let elapsed = t0.elapsed();
        assert!(
            matches!(res, Err((ref msg, _)) if msg.contains("disconnected")),
            "expected disconnect Err, got {res:?}"
        );
        assert!(
            cancel_guard.armed,
            "CancelGuard must remain armed so Drop cancels in-flight GPU work"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "disconnect detection must trigger promptly (<2s), took {elapsed:?}"
        );

        drop(cancel_guard);
        worker.shutdown();
        let _ = join.join();
    }

    #[test]
    fn sse_disconnect_never_fabricates_stop_and_active_non_stream_detects_client_drop() {
        // 1. Disconnected SSE channel (slow-client overflow or worker exit) MUST invoke on_error
        //    and return None — NEVER Some(st) with default FinishReason::Stop!
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let _client = TcpStream::connect(addr).unwrap();
            let (server_sock, _) = listener.accept().unwrap();
            let mut conn = HttpConn::new(server_sock);

            let tok = Arc::new(Tokenizer::dummy());
            let (worker, join) =
                spawn_engine_worker(EngineInitConfig::dummy(2), tok, Some(0), 64).expect("worker");
            let (tx, rx) = mpsc::sync_channel::<StreamEvent>(4);
            tx.send(StreamEvent::Started {
                prompt_tokens: 8,
                cached_prompt_tokens: 0,
            })
            .unwrap();
            tx.send(StreamEvent::Delta {
                text: "partial".to_string(),
                logprobs: Vec::new(),
            })
            .unwrap();
            drop(tx); // Dropped BEFORE StreamEvent::Finished (e.g. slow-client channel overflow)!

            let mut cancel_guard = CancelGuard::new(&worker, 701);
            let mut deltas = 0usize;
            let mut err_msg = String::new();
            let res = drive_sse_events(
                &rx,
                &mut cancel_guard,
                8,
                &mut conn,
                &mut deltas,
                |_| Ok(()),
                |_, _, _, _| true,
                |st, _, _, _, _, _| {
                    *st += 1;
                    true
                },
                |_, _, msg, err_st| {
                    err_msg = msg.to_string();
                    assert_eq!(err_st.finish_reason, FinishReason::Error);
                    assert_eq!(err_st.completion_n, 1);
                },
            );
            assert!(
                res.is_none(),
                "dropped SSE channel must return None, never fabricated FinishReason::Stop"
            );
            assert_eq!(deltas, 1);
            assert!(
                err_msg.contains("interrupted"),
                "expected interrupted error callback, got: {err_msg}"
            );
            worker.shutdown();
            let _ = join.join();
        }

        // 2. Non-streaming client disconnect MUST be detected even while deltas arrive every 15ms
        //    (faster than NON_STREAM_POLL_INTERVAL = 200ms, matching high-tok/s GPU decode!).
        {
            let tok = Arc::new(Tokenizer::dummy());
            let (worker, join) =
                spawn_engine_worker(EngineInitConfig::dummy(2), tok, Some(0), 64).expect("worker");
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = TcpStream::connect(addr).unwrap();
            let (server_sock, _) = listener.accept().unwrap();
            let conn = HttpConn::new(server_sock);

            let (tx, rx) = mpsc::sync_channel::<StreamEvent>(64);
            let producer = std::thread::spawn(move || {
                for _ in 0..300 {
                    if tx
                        .send(StreamEvent::Delta {
                            text: "x".to_string(),
                            logprobs: Vec::new(),
                        })
                        .is_err()
                    {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
            });
            drop(client); // Peer disconnects while GPU is streaming rapid tokens!
            let mut cancel_guard = CancelGuard::new(&worker, 702);
            let t0 = Instant::now();
            let res = collect_non_stream_events(rx, &mut cancel_guard, 10, Some(&conn), |_, _| {});
            let elapsed = t0.elapsed();
            assert!(
                matches!(res, Err((ref msg, ref st)) if msg.contains("disconnected") && st.finish_reason == FinishReason::Cancelled),
                "expected Cancelled disconnect Err during active delta stream, got {res:?}"
            );
            assert!(
                cancel_guard.armed,
                "CancelGuard must remain armed to cancel in-flight GPU generation"
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "disconnect during active stream must abort promptly (<2s), took {elapsed:?}"
            );
            drop(cancel_guard);
            let _ = producer.join();
            worker.shutdown();
            let _ = join.join();
        }

        // 3. Config normalization: trailing '/' in --cors-allow-origin and ':port' in --allowed-hosts.
        assert_eq!(
            resolve_cors_origin(
                "http://localhost:5173",
                &["http://localhost:5173/".to_string()]
            ),
            Some("http://localhost:5173".to_string())
        );
        let hosts = crate::build_allowed_hosts(
            "127.0.0.1",
            &["mybox.local:8080".to_string(), "[::1]:9090".to_string()],
        );
        assert!(hosts.iter().any(|h| h == "mybox.local"));
        assert!(hosts.iter().any(|h| h == "::1"));
    }
}
