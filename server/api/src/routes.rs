//! Axum router and OpenAI / Anthropic / Observability HTTP & SSE route handlers.

use crate::http::{
    api_error_response, json_response, require_auth_middleware,
    require_json_content_type_middleware, security_middleware, sse_headers, ServerContext,
    BODY_READ_TIMEOUT, MAX_BODY_BYTES, SSE_HEARTBEAT_INTERVAL,
};
use crate::protocol::anthropic::{
    anthropic_stop_reason, format_anthropic_message_response, parse_anthropic_messages_request,
    AnthropicMessageReply, AnthropicSseEmitter, AnthropicUsage,
};
use crate::protocol::openai::{
    format_chat_completion_response_with_logprobs, format_chat_sse_delta_chunk_with_logprobs,
    format_chat_sse_finish_chunk, format_chat_sse_reasoning_delta_chunk_with_logprobs,
    format_chat_sse_role_chunk, format_chat_sse_tool_call_delta_chunk, format_chat_sse_usage_chunk,
    format_completion_response_with_logprobs, format_completion_sse_chunk_with_logprobs,
    format_completion_sse_usage_chunk, parse_chat_completion_request, parse_completion_request,
    ChatReplyContent, CompletionPrompt, HealthResponse, HealthStatus, ModelInfoResponse,
    ModelsListResponse, OpenAiReplyMeta, OpenAiUsageCounts,
};
use crate::protocol::responses::{
    build_responses_payload, parse_responses_request, ResponsesReplyContent, ResponsesSseEmitter,
    ResponsesUsage, StoredResponse, MAX_SINGLE_RESPONSE_IMAGE_BYTES,
};
use crate::protocol::wire::MaxTokensRequirement;
use crate::protocol::{
    format_anthropic_error_json, format_openai_error_json, generate_random_response_id,
    next_request_seq, unix_timestamp_secs, ProtocolError,
};
use crate::telemetry::{
    build_system_response, format_metrics_prometheus, MetricsResponse, RequestRecord,
    SystemResponseInput,
};
use crate::vision::{
    decode_all_images_with_pool, inspect_all_image_token_counts, new_image_sentinel_prefix,
    remap_image_sentinels, splice_vision_prompt_tokens, splice_vision_token_counts,
    strip_image_sentinels, RawImageInput, VisionError, MAX_IMAGES_PER_REQUEST,
};
use crate::worker::{StreamEvent, TokenLogprobInfo, WorkerError, WorkerHandle};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_core::Stream;
use loom_common::{compute_prefix_block_hashes, SamplingParams, PREFIX_BLOCK_TOKENS};
use loom_ffi::{LoomModelCapabilities, PrefixRetention};
use loom_scheduler::{ByteLease, FinishReason, RequestParams, ScheduledImage};
use loom_tokenizer::{
    ChatDelta, ChatMessage, ChatRole, ChatStreamParser, ChatTemplateOptions, CompiledSchema,
    ReasoningEffort, Tokenizer, ToolCall, ToolDefinition,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::error::Error as StdError;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, watch};

/// Build the complete Axum router with route-scoped auth/CSRF layers, top-level
/// security middleware, and structured JSON error fallbacks.
pub fn build_router(ctx: ServerContext) -> Router {
    let public_routes = Router::new()
        .route("/", get(handle_root))
        .route("/health", get(handle_health));

    let protected_read_routes = Router::new()
        .route("/v1/models", get(handle_models))
        .route("/v1/models/{*id}", get(handle_single_model))
        .route("/benchinfo", get(handle_benchinfo))
        .route("/metrics", get(handle_metrics))
        .route("/system", get(handle_system))
        .route("/v1/system", get(handle_system))
        .route("/hardware", get(handle_hardware))
        .route("/v1/hardware", get(handle_hardware))
        .route(
            "/v1/responses/{id}",
            get(handle_get_response).delete(handle_delete_response),
        )
        .route_layer(middleware::from_fn_with_state(
            ctx.clone(),
            require_auth_middleware,
        ));

    let protected_json_post_routes = Router::new()
        .route("/v1/completions", post(handle_completions))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/responses", post(handle_responses))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route(
            "/v1/messages/count_tokens",
            post(handle_anthropic_count_tokens),
        )
        .route_layer(middleware::from_fn(require_json_content_type_middleware))
        .route_layer(middleware::from_fn_with_state(
            ctx.clone(),
            require_auth_middleware,
        ));

    Router::new()
        .merge(public_routes)
        .merge(protected_read_routes)
        .merge(protected_json_post_routes)
        .fallback(fallback_not_found)
        .method_not_allowed_fallback(fallback_method_not_allowed)
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(
            ctx.clone(),
            security_middleware,
        ))
        .with_state(ctx)
}

async fn fallback_not_found(uri: Uri) -> Response {
    let path = uri.path();
    api_error_response(
        path,
        StatusCode::NOT_FOUND,
        "not_found_error",
        &format!("unknown endpoint: {path}"),
    )
}

async fn fallback_method_not_allowed(uri: Uri) -> Response {
    api_error_response(
        uri.path(),
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "HTTP method not allowed for this endpoint",
    )
}

// Helpers: Body Reading, Cancel Guard, SSE Framing, Prompt Encoding

fn map_submit_error(path: &str, err: WorkerError) -> Response {
    match err {
        WorkerError::InvalidRequest(_) => bad_request(path, &err.to_string()),
        WorkerError::ShutDown
        | WorkerError::ClosedBeforeAccept
        | WorkerError::NotRunning
        | WorkerError::Overloaded
        | WorkerError::ReloadFailed
        | WorkerError::RestartRequired => service_unavailable(path, &err.to_string()),
    }
}

fn vision_error_response(path: &str, err: VisionError) -> Response {
    match err {
        VisionError::Invalid(e) => bad_request(path, &e.to_string()),
        VisionError::Overloaded(msg) => service_unavailable(path, &msg),
        VisionError::Internal(msg) => internal_error(path, &msg),
    }
}

struct CancelGuard {
    worker: WorkerHandle,
    seq_id: u64,
    armed: bool,
}

impl CancelGuard {
    fn new(worker: WorkerHandle, seq_id: u64) -> Self {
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

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.worker.cancel(self.seq_id);
        }
    }
}

struct SseByteStream(mpsc::Receiver<Bytes>);

impl Stream for SseByteStream {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|opt| opt.map(Ok))
    }
}

fn sse_stream_response(rx: mpsc::Receiver<Bytes>) -> Response {
    (
        StatusCode::OK,
        sse_headers(),
        Body::from_stream(SseByteStream(rx)),
    )
        .into_response()
}

fn sse_data_frame(payload: &str) -> Bytes {
    let mut s = String::with_capacity(payload.len() + 8);
    s.push_str("data: ");
    s.push_str(payload);
    s.push_str("\n\n");
    Bytes::from(s)
}

fn sse_event_frame(event: &str, payload: &str) -> Bytes {
    let mut s = String::with_capacity(event.len() + payload.len() + 18);
    s.push_str("event: ");
    s.push_str(event);
    s.push_str("\ndata: ");
    s.push_str(payload);
    s.push_str("\n\n");
    Bytes::from(s)
}

fn sse_comment_frame(comment: &str) -> Bytes {
    Bytes::from(format!(": {comment}\n\n"))
}

fn sse_done_frame() -> Bytes {
    Bytes::from_static(b"data: [DONE]\n\n")
}

/// Wait until shutdown is signalled (`true`) or the watch sender is dropped.
async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() {
        return;
    }
    let _ = shutdown.wait_for(|&v| v).await;
}

fn is_length_limit_error(err: &(dyn StdError + 'static)) -> bool {
    let mut current: Option<&(dyn StdError + 'static)> = Some(err);
    while let Some(e) = current {
        if e.downcast_ref::<http_body_util::LengthLimitError>()
            .is_some()
        {
            return true;
        }
        current = e.source();
    }
    false
}

async fn read_body_utf8(
    body: Body,
    path: &str,
    mut shutdown: watch::Receiver<bool>,
) -> Result<String, Response> {
    let read_fut = axum::body::to_bytes(body, MAX_BODY_BYTES);
    let raw = tokio::select! {
        res = read_fut => match res {
            Ok(b) => b,
            Err(err) => {
                if is_length_limit_error(&err) {
                    return Err(api_error_response(
                        path,
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "invalid_request_error",
                        &format!(
                            "request payload exceeds {} MiB limit",
                            MAX_BODY_BYTES / (1024 * 1024)
                        ),
                    ));
                }
                return Err(api_error_response(
                    path,
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &format!("failed to read request body: {err}"),
                ));
            }
        },
        () = tokio::time::sleep(BODY_READ_TIMEOUT) => {
            return Err(api_error_response(
                path,
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                "request body read timed out",
            ));
        }
        () = wait_for_shutdown(&mut shutdown) => {
            return Err(service_unavailable(path, "server shutting down"));
        }
    };
    String::from_utf8(raw.to_vec()).map_err(|_| {
        api_error_response(
            path,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "request body is not valid UTF-8",
        )
    })
}

fn is_anthropic_path(path: &str) -> bool {
    path.starts_with("/v1/messages")
}

fn bad_request(path: &str, msg: &str) -> Response {
    api_error_response(path, StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn service_unavailable(path: &str, msg: &str) -> Response {
    let err_type = if is_anthropic_path(path) {
        "overloaded_error"
    } else {
        "server_error"
    };
    api_error_response(path, StatusCode::SERVICE_UNAVAILABLE, err_type, msg)
}

fn internal_error(path: &str, msg: &str) -> Response {
    let err_type = if is_anthropic_path(path) {
        "api_error"
    } else {
        "server_error"
    };
    api_error_response(path, StatusCode::INTERNAL_SERVER_ERROR, err_type, msg)
}

fn serialize_json_response<T: Serialize>(path: &str, status: StatusCode, dto: &T) -> Response {
    match serde_json::to_string(dto) {
        Ok(body) => json_response(status, body),
        Err(err) => {
            tracing::error!(path, error = %err, "failed to serialize JSON response");
            internal_error(path, "internal serialization error")
        }
    }
}

fn finish_json_body(path: &str, result: Result<String, serde_json::Error>) -> Response {
    match result {
        Ok(body) => json_response(StatusCode::OK, body),
        Err(err) => {
            tracing::error!(path, error = %err, "failed to serialize JSON response");
            internal_error(path, "internal serialization error")
        }
    }
}

fn format_chat_prompt(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    reasoning_effort: ReasoningEffort,
) -> String {
    let opts = ChatTemplateOptions {
        add_generation_prompt: true,
        reasoning_effort,
        preserved_thinking: !tools.is_empty(),
    };
    tok.dialect().format_with_tools(messages, tools, &opts)
}

fn validate_prompt_tokens(
    prompt_tokens: &[i32],
    caps: &LoomModelCapabilities,
) -> Result<(), ProtocolError> {
    if prompt_tokens.is_empty() {
        return Err(ProtocolError::EmptyPrompt);
    }
    if caps.vocab_size > 0 {
        let vocab = caps.vocab_size as i32;
        if let Some(&bad_tok) = prompt_tokens.iter().find(|&&t| t < 0 || t >= vocab) {
            return Err(ProtocolError::TokenOutOfRange {
                token: bad_tok,
                vocab_size: caps.vocab_size,
            });
        }
    }
    if caps.max_context_len > 0 && prompt_tokens.len() >= caps.max_context_len as usize {
        return Err(ProtocolError::PromptTooLong {
            len: prompt_tokens.len(),
            max_context_len: caps.max_context_len,
        });
    }
    Ok(())
}

/// Clamp requested output tokens to the remaining context window.
pub fn clamp_max_tokens_to_context(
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

/// Run a blocking image job while holding its concurrency permit, optional unified queue lease,
/// and current tracing span inside the blocking closure so dropping the HTTP future never
/// releases capacity before the blocking thread exits.
async fn run_blocking_with_leases<F, T>(
    op_name: &'static str,
    concurrency_permit: tokio::sync::OwnedSemaphorePermit,
    queue_permit: Option<Arc<ByteLease>>,
    work: F,
) -> Result<T, VisionError>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let _concurrency_permit = concurrency_permit;
        let _queue_permit = queue_permit;
        work()
    })
    .await
    .map_err(|e| {
        tracing::error!(op = op_name, error = %e, "blocking image worker failed");
        VisionError::Internal(format!("{op_name} worker failed unexpectedly"))
    })
}

async fn encode_multimodal_chat_prompt(
    ctx: &ServerContext,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    reasoning_effort: ReasoningEffort,
    raw_images: Vec<RawImageInput>,
    sentinel_prefix: &str,
    queue_permit: &Arc<ByteLease>,
) -> Result<(Vec<i32>, Vec<ScheduledImage>), VisionError> {
    let tok = ctx.worker.tokenizer();
    let formatted = format_chat_prompt(tok, messages, tools, reasoning_effort);
    let (tokens, scheduled_images) = if raw_images.is_empty() {
        (tok.encode_i32(&formatted, false), Vec::new())
    } else {
        let vision_cfg = ctx.worker.vision_config();
        if !vision_cfg.is_enabled() {
            return Err(
                ProtocolError::invalid("active model does not support image inputs").into(),
            );
        }
        let decode_permit = ctx.vision_pool.acquire_decode_permit().await?;
        let pool = ctx.vision_pool.clone();
        let decoded = run_blocking_with_leases(
            "image decode",
            decode_permit,
            Some(Arc::clone(queue_permit)),
            move || decode_all_images_with_pool(&raw_images, &vision_cfg, Some(&pool)),
        )
        .await??;
        splice_vision_prompt_tokens(&formatted, tok, decoded, &vision_cfg, sentinel_prefix)?
    };
    validate_prompt_tokens(&tokens, &ctx.worker.capabilities())?;
    Ok((tokens, scheduled_images))
}

async fn count_chat_prompt_tokens_header_only(
    ctx: &ServerContext,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    reasoning_effort: ReasoningEffort,
    raw_images: Vec<RawImageInput>,
    sentinel_prefix: &str,
) -> Result<usize, VisionError> {
    let tok = ctx.worker.tokenizer();
    let formatted = format_chat_prompt(tok, messages, tools, reasoning_effort);
    if raw_images.is_empty() {
        return Ok(tok.encode_i32(&formatted, false).len());
    }
    let vision_cfg = ctx.worker.vision_config();
    if !vision_cfg.is_enabled() {
        return Err(ProtocolError::invalid("active model does not support image inputs").into());
    }
    let inspect_permit = ctx.vision_pool.acquire_header_inspect_permit().await?;
    let token_counts =
        run_blocking_with_leases("image header inspection", inspect_permit, None, move || {
            inspect_all_image_token_counts(&raw_images, &vision_cfg)
        })
        .await??;
    let (tokens, _) =
        splice_vision_token_counts(&formatted, tok, &token_counts, &vision_cfg, sentinel_prefix)?;
    Ok(tokens.len())
}

struct RequestBuildInput {
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
    max_context_len: u32,
    sampling: SamplingParams,
    stop_sequences: Vec<String>,
    images: Vec<ScheduledImage>,
    queue_permit: Arc<ByteLease>,
}

fn build_request_params(tok: &Tokenizer, input: RequestBuildInput) -> RequestParams {
    let eff_max_tokens = clamp_max_tokens_to_context(
        input.max_tokens,
        input.prompt_tokens.len(),
        input.max_context_len,
    );
    let hashable_len = input.prompt_tokens.len().saturating_sub(1);
    let prefix_hashes = if input.images.is_empty() {
        compute_prefix_block_hashes(&input.prompt_tokens[..hashable_len], PREFIX_BLOCK_TOKENS)
    } else {
        Vec::new()
    };
    let mut params = RequestParams::new(input.prompt_tokens, eff_max_tokens);
    params.prefix_hashes = prefix_hashes;
    params.keep_as_prefix = input.images.is_empty();
    params.sampling = input.sampling;
    params.eos_token_ids = tok.stop_token_ids();
    params.stop_sequences = input.stop_sequences;
    params.images = input.images;
    params.queue_permit = Some(input.queue_permit);
    params
}

fn log_generation(
    ctx: &ServerContext,
    endpoint: &str,
    stream: bool,
    st: &StreamRunStats,
    t_start: Instant,
    finish_reason: &str,
) {
    let total_s = t_start.elapsed().as_secs_f64();
    let total_ms = total_s * 1000.0;
    let ttft_ms = st.t_first.map_or(total_ms, |t| {
        t.duration_since(t_start).as_secs_f64() * 1000.0
    });
    let decode_tps = match st.t_first {
        Some(tf) if st.completion_n > 1 => {
            let dec_s = tf.elapsed().as_secs_f64();
            if dec_s > 0.0 {
                (st.completion_n - 1) as f64 / dec_s
            } else {
                0.0
            }
        }
        _ if total_s > 0.0 => st.completion_n as f64 / total_s,
        _ => 0.0,
    };
    ctx.runtime_stats.record_request(RequestRecord {
        timestamp: 0,
        endpoint: endpoint.to_string(),
        stream,
        prompt_tokens: st.prompt_n,
        cached_prompt_tokens: st.cached_n,
        completion_tokens: st.completion_n,
        ttft_ms,
        decode_tps,
        total_ms,
        finish_reason: finish_reason.to_string(),
    });
    let (telem, sched) = ctx.worker.cached_metrics();
    ctx.runtime_stats.record_completion_sample(
        decode_tps,
        sched.total_tokens_generated,
        &telem,
        ctx.runtime_meta.effective_draft_k,
    );
    tracing::info!(
        endpoint,
        stream,
        prompt_tokens = st.prompt_n,
        cached_prompt_tokens = st.cached_n,
        completion_tokens = st.completion_n,
        ttft_ms = format_args!("{ttft_ms:.1}"),
        decode_tps = format_args!("{decode_tps:.1}"),
        finish_reason,
        "generation completed"
    );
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

struct CollectedChatOutput {
    reasoning: String,
    text: String,
    tool_calls: Vec<ToolCall>,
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

const SSE_SEND_TIMEOUT: Duration = Duration::from_secs(30);

async fn send_frame(tx: &mpsc::Sender<Bytes>, frame: Bytes) -> bool {
    tokio::time::timeout(SSE_SEND_TIMEOUT, tx.send(frame))
        .await
        .is_ok_and(|res| res.is_ok())
}

enum NonStreamFailure {
    ShuttingDown(String),
    Failed(String),
}

fn non_stream_failure_response(
    ctx: &ServerContext,
    path: &str,
    failure: NonStreamFailure,
    err_st: &StreamRunStats,
    t_start: Instant,
) -> Response {
    match failure {
        NonStreamFailure::ShuttingDown(msg) => {
            log_generation(ctx, path, false, err_st, t_start, "cancelled");
            service_unavailable(path, &msg)
        }
        NonStreamFailure::Failed(msg) => {
            let reason = if err_st.finish_reason == FinishReason::Cancelled {
                "cancelled"
            } else {
                "error"
            };
            log_generation(ctx, path, false, err_st, t_start, reason);
            internal_error(path, &msg)
        }
    }
}

async fn collect_non_stream_events<D>(
    mut events: mpsc::Receiver<StreamEvent>,
    cancel_guard: &mut CancelGuard,
    mut shutdown: watch::Receiver<bool>,
    prompt_n_init: usize,
    mut on_delta: D,
) -> Result<StreamRunStats, (NonStreamFailure, StreamRunStats)>
where
    D: FnMut(&str, Vec<TokenLogprobInfo>),
{
    let mut st = StreamRunStats::new(prompt_n_init);
    loop {
        let ev = tokio::select! {
            maybe_ev = events.recv() => match maybe_ev {
                Some(ev) => ev,
                None => {
                    st.finish_reason = FinishReason::Error;
                    return Err((
                        NonStreamFailure::Failed("engine worker disconnected".to_string()),
                        st,
                    ));
                }
            },
            () = wait_for_shutdown(&mut shutdown) => {
                st.finish_reason = FinishReason::Cancelled;
                return Err((
                    NonStreamFailure::ShuttingDown("server shutting down".to_string()),
                    st,
                ));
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
                    return Err((NonStreamFailure::Failed(msg.to_string()), st));
                }
                break;
            }
            StreamEvent::Error(msg) => {
                cancel_guard.disarm();
                st.finish_reason = FinishReason::Error;
                return Err((NonStreamFailure::Failed(msg), st));
            }
        }
    }
    Ok(st)
}

// Metadata & Observability Routes

#[derive(Debug, Default, Deserialize)]
struct MetricsQuery {
    #[serde(default)]
    format: Option<String>,
}

#[derive(Serialize)]
struct RootInfoResponse {
    name: &'static str,
    version: &'static str,
    status: &'static str,
    endpoints: &'static [&'static str],
}

#[derive(Serialize)]
struct UnhealthyResponse {
    status: HealthStatus,
    error: &'static str,
}

#[derive(Serialize)]
struct DeleteResponseDto<'a> {
    id: &'a str,
    object: &'static str,
    deleted: bool,
}

#[derive(Serialize)]
struct CountTokensResponse {
    input_tokens: usize,
}

const ROOT_ENDPOINTS: &[&str] = &[
    "/health",
    "/v1/models",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/benchinfo",
    "/metrics",
    "/system",
    "/v1/system",
    "/hardware",
    "/v1/hardware",
];

async fn handle_root() -> Response {
    let dto = RootInfoResponse {
        name: "LoomInfer",
        version: env!("CARGO_PKG_VERSION"),
        status: "ok",
        endpoints: ROOT_ENDPOINTS,
    };
    serialize_json_response("/", StatusCode::OK, &dto)
}

async fn handle_health(State(ctx): State<ServerContext>) -> Response {
    let residency = ctx.worker.residency();
    let status = HealthStatus::from_worker(ctx.worker.is_alive(), residency);
    if matches!(status, HealthStatus::Unhealthy) {
        let dto = UnhealthyResponse {
            status,
            error: "engine worker thread is not running",
        };
        return serialize_json_response("/health", status.http_status(), &dto);
    }
    let caps = ctx.worker.capabilities();
    let dto = HealthResponse {
        residency,
        status,
        model: &ctx.model_id,
        layers: caps.num_layers,
        hidden_size: caps.hidden_size,
        vocab_size: caps.vocab_size,
        max_active_seqs: caps.max_active_seqs,
        max_draft_k: caps.max_draft_k,
        dummy_weights: ctx.worker.is_dummy_weights(),
    };
    serialize_json_response("/health", status.http_status(), &dto)
}

async fn handle_models(State(ctx): State<ServerContext>) -> Response {
    let caps = ctx.worker.capabilities();
    let dto = ModelsListResponse::single(&ctx.model_id, &caps, ctx.started_at);
    serialize_json_response("/v1/models", StatusCode::OK, &dto)
}

async fn handle_single_model(State(ctx): State<ServerContext>, Path(id): Path<String>) -> Response {
    if id == *ctx.model_id {
        let caps = ctx.worker.capabilities();
        let dto = ModelInfoResponse::new(&ctx.model_id, &caps, ctx.started_at);
        serialize_json_response("/v1/models", StatusCode::OK, &dto)
    } else {
        api_error_response(
            "/v1/models",
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("model not found: {id}"),
        )
    }
}

async fn handle_metrics(
    State(ctx): State<ServerContext>,
    headers: HeaderMap,
    Query(query): Query<MetricsQuery>,
) -> Response {
    let (telem, stats) = match ctx.worker.metrics() {
        Ok(m) => m,
        Err(err) => return service_unavailable("/metrics", &err.to_string()),
    };
    let want_prom = query.format.as_deref() == Some("prometheus")
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|a| a.contains("text/plain") && !a.contains("application/json"));
    if want_prom {
        let hw = ctx.hardware.sample(Some(&telem));
        let body = format_metrics_prometheus(&telem, &stats, &hw);
        (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; version=0.0.4"),
            )],
            body,
        )
            .into_response()
    } else {
        let dto = MetricsResponse::from_snapshot(&telem, &stats);
        serialize_json_response("/metrics", StatusCode::OK, &dto)
    }
}

async fn handle_benchinfo(State(ctx): State<ServerContext>) -> Response {
    let snapshot = ctx.worker.snapshot();
    let mut response = if !ctx.worker.is_alive()
        || ctx.worker.is_dummy_weights()
        || snapshot.residency.model_state != crate::worker::ModelState::Ready
    {
        service_unavailable(
            "/benchinfo",
            "benchmark metadata requires a ready model with real weights",
        )
    } else {
        let doc = crate::benchinfo::BenchInfo::new(
            ctx.worker.capabilities(),
            ctx.worker.effective_draft_k(),
            &snapshot.telem,
        );
        serialize_json_response("/benchinfo", StatusCode::OK, &doc)
    };
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn handle_system(State(ctx): State<ServerContext>) -> Response {
    if !ctx.worker.is_alive() {
        return service_unavailable("/system", &WorkerError::NotRunning.to_string());
    }
    let snapshot = ctx.worker.snapshot();
    let (telem, stats) = (snapshot.telem, snapshot.stats);
    let caps = ctx.worker.capabilities();
    let rt = ctx.runtime_stats.snapshot_and_sample(
        stats.total_tokens_generated,
        &telem,
        ctx.runtime_meta.effective_draft_k,
    );
    let hw = ctx.hardware.sample(Some(&telem));
    let dto = build_system_response(SystemResponseInput {
        residency: snapshot.residency,
        model_id: &ctx.model_id,
        caps: &caps,
        dummy_weights: ctx.worker.is_dummy_weights(),
        started_at: ctx.started_at,
        active_conns: ctx.limiter.active_count(),
        max_conns: ctx.limiter.max_connections(),
        meta: &ctx.runtime_meta,
        telem: &telem,
        sched: &stats,
        rt,
        hw,
    });
    serialize_json_response("/system", StatusCode::OK, &dto)
}

async fn handle_hardware(State(ctx): State<ServerContext>) -> Response {
    let telem = ctx.worker.metrics().ok().map(|(t, _)| t);
    let hw = ctx.hardware.sample(telem.as_ref());
    serialize_json_response("/hardware", StatusCode::OK, &hw)
}

// Inference Routes

async fn handle_completions(State(ctx): State<ServerContext>, body: Body) -> Response {
    let t_start = Instant::now();
    let path = "/v1/completions";
    let body_str = match read_body_utf8(body, path, ctx.shutdown_rx.clone()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let parsed = match parse_completion_request(&body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(err) => return bad_request(path, &err.to_string()),
    };

    let queue_permit = match ctx.worker.try_acquire_queue_slot() {
        Ok(p) => p,
        Err(err) => return map_submit_error(path, err),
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
    if let Err(err) = validate_prompt_tokens(&prompt_tokens, &ctx.worker.capabilities()) {
        return bad_request(path, &err.to_string());
    }

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        RequestBuildInput {
            prompt_tokens,
            max_tokens: parsed.max_tokens,
            max_context_len: max_ctx,
            sampling: parsed.sampling,
            stop_sequences: parsed.stop,
            images: Vec::new(),
            queue_permit,
        },
    );

    let reply = match ctx.worker.submit(params, true).await {
        Ok(r) => r,
        Err(err) => return map_submit_error(path, err),
    };
    let mut cancel_guard = CancelGuard::new(ctx.worker.clone(), reply.seq_id);
    let cmpl_id = format!("cmpl-{}", next_request_seq());
    let created = unix_timestamp_secs();

    if parsed.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Bytes>(64);
        let ctx_bg = ctx.clone();
        let mut events = reply.events;
        let mut shutdown = ctx.shutdown_rx.clone();
        tokio::spawn(async move {
            let meta = OpenAiReplyMeta {
                id: &cmpl_id,
                created,
                model: &parsed.model,
            };
            let mut st = StreamRunStats::new(prompt_n_init);
            let mut text_offset = 0usize;
            let mut hb = tokio::time::interval(SSE_HEARTBEAT_INTERVAL);
            hb.tick().await;
            loop {
                tokio::select! {
                    () = sse_tx.closed() => return,
                    () = wait_for_shutdown(&mut shutdown) => {
                        let _ = send_frame(
                            &sse_tx,
                            sse_event_frame("error", &format_openai_error_json("server_error", "server shutting down")),
                        ).await;
                        let _ = send_frame(&sse_tx, sse_done_frame()).await;
                        st.finish_reason = FinishReason::Cancelled;
                        log_generation(&ctx_bg, path, true, &st, t_start, "cancelled");
                        return;
                    }
                    _ = hb.tick() => {
                        if !send_frame(&sse_tx, sse_comment_frame("keep-alive")).await {
                            return;
                        }
                    }
                    maybe_ev = events.recv() => match maybe_ev {
                        Some(StreamEvent::Started { prompt_tokens, cached_prompt_tokens }) => {
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                        }
                        Some(StreamEvent::Delta { text, logprobs }) => {
                            if st.t_first.is_none() {
                                st.t_first = Some(Instant::now());
                            }
                            st.completion_n = st.completion_n.saturating_add(1);
                            let lp_opt = (parsed.sampling.return_logprobs && !logprobs.is_empty())
                                .then_some(logprobs.as_slice());
                            let Some(chunk) = format_completion_sse_chunk_with_logprobs(
                                meta,
                                &text,
                                lp_opt,
                                text_offset,
                                None,
                            ) else {
                                return;
                            };
                            text_offset = text_offset.saturating_add(text.chars().count());
                            if !send_frame(&sse_tx, sse_data_frame(&chunk)).await {
                                return;
                            }
                        }
                        Some(StreamEvent::Finished {
                            reason,
                            prompt_tokens,
                            cached_prompt_tokens,
                            completion_tokens,
                            matched_stop,
                        }) => {
                            cancel_guard.disarm();
                            st.finish_reason = reason;
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                            st.completion_n = completion_tokens;
                            st.matched_stop = matched_stop;
                            break;
                        }
                        Some(StreamEvent::Error(msg)) => {
                            cancel_guard.disarm();
                            tracing::warn!(id = %cmpl_id, error = %msg, "completions SSE error");
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_openai_error_json("server_error", &msg)),
                            ).await;
                            let _ = send_frame(&sse_tx, sse_done_frame()).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                        None => {
                            cancel_guard.disarm();
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_openai_error_json("server_error", "stream interrupted")),
                            ).await;
                            let _ = send_frame(&sse_tx, sse_done_frame()).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                    }
                }
            }
            let Some(openai_finish) = st.finish_reason.as_openai_str() else {
                let (label, msg) = if st.finish_reason == FinishReason::Cancelled {
                    ("cancelled", "generation cancelled")
                } else {
                    ("error", "generation failed")
                };
                let _ = send_frame(
                    &sse_tx,
                    sse_event_frame("error", &format_openai_error_json("server_error", msg)),
                )
                .await;
                let _ = send_frame(&sse_tx, sse_done_frame()).await;
                log_generation(&ctx_bg, path, true, &st, t_start, label);
                return;
            };
            if let Some(final_chunk) = format_completion_sse_chunk_with_logprobs(
                meta,
                "",
                None,
                text_offset,
                Some(openai_finish),
            ) {
                let _ = send_frame(&sse_tx, sse_data_frame(&final_chunk)).await;
            }
            if parsed.include_usage {
                if let Some(usage) = format_completion_sse_usage_chunk(
                    meta,
                    OpenAiUsageCounts {
                        prompt_tokens: st.prompt_n,
                        cached_prompt_tokens: st.cached_n,
                        completion_tokens: st.completion_n,
                        reasoning_tokens: None,
                    },
                ) {
                    let _ = send_frame(&sse_tx, sse_data_frame(&usage)).await;
                }
            }
            let _ = send_frame(&sse_tx, sse_done_frame()).await;
            log_generation(&ctx_bg, path, true, &st, t_start, openai_finish);
        });
        sse_stream_response(sse_rx)
    } else {
        let mut full_text = String::new();
        let mut all_logprobs: Vec<TokenLogprobInfo> = Vec::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            ctx.shutdown_rx.clone(),
            prompt_n_init,
            |delta, lps| {
                full_text.push_str(delta);
                if parsed.sampling.return_logprobs {
                    all_logprobs.extend(lps);
                }
            },
        )
        .await
        {
            Ok(s) => s,
            Err((failure, err_st)) => {
                return non_stream_failure_response(&ctx, path, failure, &err_st, t_start);
            }
        };
        let Some(openai_finish) = st.finish_reason.as_openai_str() else {
            return internal_error(path, "generation failed");
        };
        let lp_opt = parsed
            .sampling
            .return_logprobs
            .then_some(all_logprobs.as_slice());
        let meta = OpenAiReplyMeta {
            id: &cmpl_id,
            created,
            model: &parsed.model,
        };
        let body = format_completion_response_with_logprobs(
            meta,
            &full_text,
            lp_opt,
            openai_finish,
            OpenAiUsageCounts {
                prompt_tokens: st.prompt_n,
                cached_prompt_tokens: st.cached_n,
                completion_tokens: st.completion_n,
                reasoning_tokens: None,
            },
        );
        log_generation(&ctx, path, false, &st, t_start, openai_finish);
        finish_json_body(path, body)
    }
}

fn effective_allow_thinking_prefix(
    tok: &Tokenizer,
    parsed_allow: bool,
    has_schema: bool,
    has_tools: bool,
) -> bool {
    parsed_allow
        || (has_schema
            && has_tools
            && tok
                .dialect()
                .requires_thinking_prefix_for_structured_tools())
}

async fn handle_chat_completions(State(ctx): State<ServerContext>, body: Body) -> Response {
    let t_start = Instant::now();
    let path = "/v1/chat/completions";
    let body_str = match read_body_utf8(body, path, ctx.shutdown_rx.clone()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let parsed = match parse_chat_completion_request(&body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(err) => return bad_request(path, &err.to_string()),
    };
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(path, &e.to_string()),
    };

    let queue_permit = match ctx.worker.try_acquire_queue_slot() {
        Ok(p) => p,
        Err(err) => return map_submit_error(path, err),
    };

    let tok = ctx.worker.tokenizer();
    let (prompt_tokens, scheduled_images) = match encode_multimodal_chat_prompt(
        &ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
        parsed.images,
        &parsed.image_sentinel_prefix,
        &queue_permit,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => return vision_error_response(path, err),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        RequestBuildInput {
            prompt_tokens,
            max_tokens: parsed.max_tokens,
            max_context_len: max_ctx,
            sampling: parsed.sampling,
            stop_sequences: parsed.stop,
            images: scheduled_images,
            queue_permit,
        },
    );

    let dialect_kind = tok.dialect_kind();
    let has_schema = compiled_schema.is_some();
    let allow_thinking_prefix = effective_allow_thinking_prefix(
        tok,
        parsed.allow_thinking_prefix,
        has_schema,
        !parsed.tools.is_empty(),
    );
    let reply = match ctx
        .worker
        .submit_chat_structured(params, compiled_schema, allow_thinking_prefix)
        .await
    {
        Ok(r) => r,
        Err(err) => return map_submit_error(path, err),
    };
    let mut cancel_guard = CancelGuard::new(ctx.worker.clone(), reply.seq_id);
    let cmpl_id = format!("chatcmpl-{}", next_request_seq());
    let created = unix_timestamp_secs();

    if parsed.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Bytes>(64);
        let ctx_bg = ctx.clone();
        let mut events = reply.events;
        let mut shutdown = ctx.shutdown_rx.clone();
        tokio::spawn(async move {
            let meta = OpenAiReplyMeta {
                id: &cmpl_id,
                created,
                model: &parsed.model,
            };
            let Some(role_chunk) = format_chat_sse_role_chunk(meta) else {
                return;
            };
            if !send_frame(&sse_tx, sse_data_frame(&role_chunk)).await {
                return;
            }
            let mut st = StreamRunStats::new(prompt_n_init);
            let mut parser =
                ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                    .with_structured_output(has_schema);
            let mut pending_lps: Vec<TokenLogprobInfo> = Vec::new();
            let mut reasoning_accum = String::new();
            let mut hb = tokio::time::interval(SSE_HEARTBEAT_INTERVAL);
            hb.tick().await;

            let send_deltas = |deltas: Vec<ChatDelta>,
                               pending: &mut Vec<TokenLogprobInfo>,
                               r_acc: &mut String|
             -> Vec<Bytes> {
                let mut frames = Vec::with_capacity(deltas.len());
                for ev in deltas {
                    let take_lps = |p: &mut Vec<TokenLogprobInfo>| {
                        (parsed.sampling.return_logprobs && !p.is_empty())
                            .then(|| std::mem::take(p))
                    };
                    let chunk = match ev {
                        ChatDelta::Reasoning(r) => {
                            if parsed.include_usage {
                                r_acc.push_str(&r);
                            }
                            format_chat_sse_reasoning_delta_chunk_with_logprobs(
                                meta,
                                &r,
                                take_lps(pending).as_deref(),
                            )
                        }
                        ChatDelta::Content(s) => format_chat_sse_delta_chunk_with_logprobs(
                            meta,
                            &s,
                            take_lps(pending).as_deref(),
                        ),
                        ChatDelta::ToolCall { index, call } => {
                            format_chat_sse_tool_call_delta_chunk(meta, index, &call)
                        }
                    };
                    if let Some(c) = chunk {
                        frames.push(sse_data_frame(&c));
                    }
                }
                frames
            };

            loop {
                tokio::select! {
                    () = sse_tx.closed() => return,
                    () = wait_for_shutdown(&mut shutdown) => {
                        let _ = send_frame(
                            &sse_tx,
                            sse_event_frame("error", &format_openai_error_json("server_error", "server shutting down")),
                        ).await;
                        let _ = send_frame(&sse_tx, sse_done_frame()).await;
                        st.finish_reason = FinishReason::Cancelled;
                        log_generation(&ctx_bg, path, true, &st, t_start, "cancelled");
                        return;
                    }
                    _ = hb.tick() => {
                        if !send_frame(&sse_tx, sse_comment_frame("keep-alive")).await {
                            return;
                        }
                    }
                    maybe_ev = events.recv() => match maybe_ev {
                        Some(StreamEvent::Started { prompt_tokens, cached_prompt_tokens }) => {
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                        }
                        Some(StreamEvent::Delta { text, logprobs }) => {
                            if st.t_first.is_none() {
                                st.t_first = Some(Instant::now());
                            }
                            st.completion_n = st.completion_n.saturating_add(1);
                            if parsed.sampling.return_logprobs {
                                pending_lps.extend(logprobs);
                            }
                            let frames = send_deltas(parser.push(&text), &mut pending_lps, &mut reasoning_accum);
                            for f in frames {
                                if !send_frame(&sse_tx, f).await {
                                    return;
                                }
                            }
                        }
                        Some(StreamEvent::Finished {
                            reason,
                            prompt_tokens,
                            cached_prompt_tokens,
                            completion_tokens,
                            matched_stop,
                        }) => {
                            cancel_guard.disarm();
                            st.finish_reason = reason;
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                            st.completion_n = completion_tokens;
                            st.matched_stop = matched_stop;
                            break;
                        }
                        Some(StreamEvent::Error(msg)) => {
                            cancel_guard.disarm();
                            tracing::warn!(id = %cmpl_id, error = %msg, "chat SSE error");
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_openai_error_json("server_error", &msg)),
                            ).await;
                            let _ = send_frame(&sse_tx, sse_done_frame()).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                        None => {
                            cancel_guard.disarm();
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_openai_error_json("server_error", "stream interrupted")),
                            ).await;
                            let _ = send_frame(&sse_tx, sse_done_frame()).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                    }
                }
            }

            if matches!(
                st.finish_reason,
                FinishReason::Cancelled | FinishReason::Error
            ) {
                let (label, msg) = if st.finish_reason == FinishReason::Cancelled {
                    ("cancelled", "generation cancelled")
                } else {
                    ("error", "generation failed")
                };
                let _ = send_frame(
                    &sse_tx,
                    sse_event_frame("error", &format_openai_error_json("server_error", msg)),
                )
                .await;
                let _ = send_frame(&sse_tx, sse_done_frame()).await;
                log_generation(&ctx_bg, path, true, &st, t_start, label);
                return;
            }

            let tail_frames = send_deltas(parser.finish(), &mut pending_lps, &mut reasoning_accum);
            for f in tail_frames {
                if !send_frame(&sse_tx, f).await {
                    return;
                }
            }
            if parsed.sampling.return_logprobs && !pending_lps.is_empty() {
                if let Some(tail) =
                    format_chat_sse_delta_chunk_with_logprobs(meta, "", Some(&pending_lps))
                {
                    let _ = send_frame(&sse_tx, sse_data_frame(&tail)).await;
                }
            }
            let openai_finish = if parser.has_tool_calls() && st.finish_reason == FinishReason::Stop
            {
                "tool_calls"
            } else {
                st.finish_reason.as_openai_str().unwrap_or("stop")
            };
            if let Some(fin) = format_chat_sse_finish_chunk(meta, openai_finish) {
                let _ = send_frame(&sse_tx, sse_data_frame(&fin)).await;
            }
            if parsed.include_usage {
                let reasoning_tokens = if reasoning_accum.is_empty() {
                    0
                } else {
                    ctx_bg
                        .worker
                        .tokenizer()
                        .encode(&reasoning_accum, false)
                        .len()
                        .min(st.completion_n)
                };
                if let Some(usage) = format_chat_sse_usage_chunk(
                    meta,
                    OpenAiUsageCounts {
                        prompt_tokens: st.prompt_n,
                        cached_prompt_tokens: st.cached_n,
                        completion_tokens: st.completion_n,
                        reasoning_tokens: Some(reasoning_tokens),
                    },
                ) {
                    let _ = send_frame(&sse_tx, sse_data_frame(&usage)).await;
                }
            }
            let _ = send_frame(&sse_tx, sse_done_frame()).await;
            log_generation(&ctx_bg, path, true, &st, t_start, openai_finish);
        });
        sse_stream_response(sse_rx)
    } else {
        let mut parser =
            ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                .with_structured_output(has_schema);
        let mut out = CollectedChatOutput::new();
        let mut all_logprobs: Vec<TokenLogprobInfo> = Vec::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            ctx.shutdown_rx.clone(),
            prompt_n_init,
            |delta, lps| {
                if parsed.sampling.return_logprobs {
                    all_logprobs.extend(lps);
                }
                out.push_all(parser.push(delta));
            },
        )
        .await
        {
            Ok(s) => s,
            Err((failure, err_st)) => {
                return non_stream_failure_response(&ctx, path, failure, &err_st, t_start);
            }
        };
        out.push_all(parser.finish());
        let openai_finish = if !out.tool_calls.is_empty() && st.finish_reason == FinishReason::Stop
        {
            "tool_calls"
        } else if let Some(s) = st.finish_reason.as_openai_str() {
            s
        } else {
            return internal_error(path, "generation failed");
        };
        let lp_opt = parsed
            .sampling
            .return_logprobs
            .then_some(all_logprobs.as_slice());
        let reasoning_tokens = if out.reasoning.is_empty() {
            0
        } else {
            tok.encode(&out.reasoning, false).len().min(st.completion_n)
        };
        let body = format_chat_completion_response_with_logprobs(
            OpenAiReplyMeta {
                id: &cmpl_id,
                created,
                model: &parsed.model,
            },
            ChatReplyContent {
                reasoning_content: &out.reasoning,
                content: &out.text,
                tool_calls: &out.tool_calls,
                logprobs: lp_opt,
                finish_reason: openai_finish,
            },
            OpenAiUsageCounts {
                prompt_tokens: st.prompt_n,
                cached_prompt_tokens: st.cached_n,
                completion_tokens: st.completion_n,
                reasoning_tokens: Some(reasoning_tokens),
            },
        );
        log_generation(&ctx, path, false, &st, t_start, openai_finish);
        finish_json_body(path, body)
    }
}

async fn handle_get_response(State(ctx): State<ServerContext>, Path(id): Path<String>) -> Response {
    if let Some(entry) = ctx.response_store.get(&id) {
        serialize_json_response("/v1/responses", StatusCode::OK, &entry.payload)
    } else {
        api_error_response(
            "/v1/responses",
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("response not found: {id}"),
        )
    }
}

async fn handle_delete_response(
    State(ctx): State<ServerContext>,
    Path(id): Path<String>,
) -> Response {
    if ctx.response_store.remove(&id) {
        let dto = DeleteResponseDto {
            id: &id,
            object: "response",
            deleted: true,
        };
        serialize_json_response("/v1/responses", StatusCode::OK, &dto)
    } else {
        api_error_response(
            "/v1/responses",
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("response not found: {id}"),
        )
    }
}

async fn handle_responses(State(ctx): State<ServerContext>, body: Body) -> Response {
    let t_start = Instant::now();
    let path = "/v1/responses";
    let body_str = match read_body_utf8(body, path, ctx.shutdown_rx.clone()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let mut parsed = match parse_responses_request(&body_str, &ctx.model_id) {
        Ok(p) => p,
        Err(err) => return bad_request(path, &err.to_string()),
    };
    if let Some(ref prev_id) = parsed.previous_response_id {
        let Some(prev) = ctx.response_store.get(prev_id) else {
            return bad_request(path, &format!("previous_response_id not found: {prev_id}"));
        };
        if prev.images_omitted {
            return bad_request(
                path,
                "cannot chain previous_response_id across a multimodal turn whose images were not retained in memory",
            );
        }
        // Per the Responses API specification, prior `instructions` are not inherited
        // across turns chained via `previous_response_id`.
        let mut combined = prev.messages;
        if prev.has_instructions_system
            && !combined.is_empty()
            && combined[0].role == ChatRole::System
        {
            combined.remove(0);
        }
        let mut new_msgs = parsed.messages;
        if parsed.has_instructions_system
            && !new_msgs.is_empty()
            && new_msgs[0].role == ChatRole::System
        {
            let new_sys = new_msgs.remove(0);
            combined.insert(0, new_sys);
        }
        if !prev.images.is_empty() || !parsed.images.is_empty() {
            let total_imgs = prev.images.len().saturating_add(parsed.images.len());
            if total_imgs > MAX_IMAGES_PER_REQUEST {
                return bad_request(
                    path,
                    &format!(
                        "chained Responses conversation contains {total_imgs} images, exceeding maximum of {MAX_IMAGES_PER_REQUEST}"
                    ),
                );
            }
            let unified_prefix = new_image_sentinel_prefix();
            if let Err(err) = remap_image_sentinels(
                &mut combined,
                &prev.image_sentinel_prefix,
                &unified_prefix,
                0,
            ) {
                return bad_request(path, &err.to_string());
            }
            if let Err(err) = remap_image_sentinels(
                &mut new_msgs,
                &parsed.image_sentinel_prefix,
                &unified_prefix,
                prev.images.len(),
            ) {
                return bad_request(path, &err.to_string());
            }
            let mut combined_images = prev.images;
            combined_images.extend(parsed.images);
            parsed.images = combined_images;
            parsed.image_sentinel_prefix = unified_prefix;
        }
        combined.extend(new_msgs);
        parsed.messages = combined;
    }
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(path, &e.to_string()),
    };

    let queue_permit = match ctx.worker.try_acquire_queue_slot() {
        Ok(p) => p,
        Err(err) => return map_submit_error(path, err),
    };

    let tok = ctx.worker.tokenizer();
    let raw_images = std::mem::take(&mut parsed.images);
    let (retained_images, retained_images_omitted) = if parsed.store && !raw_images.is_empty() {
        let total_raw_bytes: usize = raw_images.iter().fold(0usize, |acc, img| {
            acc.saturating_add(img.approx_wire_bytes())
        });
        if total_raw_bytes <= MAX_SINGLE_RESPONSE_IMAGE_BYTES {
            (raw_images.clone(), false)
        } else {
            (Vec::new(), true)
        }
    } else {
        (Vec::new(), false)
    };
    let (prompt_tokens, scheduled_images) = match encode_multimodal_chat_prompt(
        &ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
        raw_images,
        &parsed.image_sentinel_prefix,
        &queue_permit,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => return vision_error_response(path, err),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        RequestBuildInput {
            prompt_tokens,
            max_tokens: parsed.max_output_tokens,
            max_context_len: max_ctx,
            sampling: parsed.sampling,
            stop_sequences: parsed.stop.clone(),
            images: scheduled_images,
            queue_permit,
        },
    );

    let dialect_kind = tok.dialect_kind();
    let has_schema = compiled_schema.is_some();
    let allow_thinking_prefix = effective_allow_thinking_prefix(
        tok,
        parsed.allow_thinking_prefix,
        has_schema,
        !parsed.tools.is_empty(),
    );
    let reply = match ctx
        .worker
        .submit_chat_structured(params, compiled_schema, allow_thinking_prefix)
        .await
    {
        Ok(r) => r,
        Err(err) => return map_submit_error(path, err),
    };
    let mut cancel_guard = CancelGuard::new(ctx.worker.clone(), reply.seq_id);
    let resp_id = generate_random_response_id();
    let created_at = unix_timestamp_secs();

    if parsed.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Bytes>(64);
        let ctx_bg = ctx.clone();
        let mut events = reply.events;
        let mut shutdown = ctx.shutdown_rx.clone();
        tokio::spawn(async move {
            let mut emitter = ResponsesSseEmitter::new(resp_id.clone(), created_at, &parsed);
            for (ev_name, data) in emitter.start() {
                if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                    return;
                }
            }
            let mut st = StreamRunStats::new(prompt_n_init);
            let mut parser =
                ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                    .with_structured_output(has_schema);
            let mut hb = tokio::time::interval(SSE_HEARTBEAT_INTERVAL);
            hb.tick().await;

            loop {
                tokio::select! {
                    () = sse_tx.closed() => return,
                    () = wait_for_shutdown(&mut shutdown) => {
                        for (ev_name, data) in emitter.failed("server_error", "server shutting down") {
                            let _ = send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await;
                        }
                        st.finish_reason = FinishReason::Cancelled;
                        log_generation(&ctx_bg, path, true, &st, t_start, "cancelled");
                        return;
                    }
                    _ = hb.tick() => {
                        if !send_frame(&sse_tx, sse_comment_frame("keep-alive")).await {
                            return;
                        }
                    }
                    maybe_ev = events.recv() => match maybe_ev {
                        Some(StreamEvent::Started { prompt_tokens, cached_prompt_tokens }) => {
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                        }
                        Some(StreamEvent::Delta { text, .. }) => {
                            if st.t_first.is_none() {
                                st.t_first = Some(Instant::now());
                            }
                            st.completion_n = st.completion_n.saturating_add(1);
                            for d in parser.push(&text) {
                                for (ev_name, data) in emitter.push_delta(d) {
                                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                                        return;
                                    }
                                }
                            }
                        }
                        Some(StreamEvent::Finished {
                            reason,
                            prompt_tokens,
                            cached_prompt_tokens,
                            completion_tokens,
                            matched_stop,
                        }) => {
                            cancel_guard.disarm();
                            st.finish_reason = reason;
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                            st.completion_n = completion_tokens;
                            st.matched_stop = matched_stop;
                            break;
                        }
                        Some(StreamEvent::Error(msg)) => {
                            cancel_guard.disarm();
                            tracing::warn!(id = %resp_id, error = %msg, "responses SSE error");
                            for (ev_name, data) in emitter.failed("server_error", &msg) {
                                let _ = send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await;
                            }
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                        None => {
                            cancel_guard.disarm();
                            for (ev_name, data) in emitter.failed("server_error", "stream interrupted") {
                                let _ = send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await;
                            }
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                    }
                }
            }

            if !matches!(
                st.finish_reason,
                FinishReason::Error | FinishReason::Cancelled
            ) {
                for d in parser.finish() {
                    for (ev_name, data) in emitter.push_delta(d) {
                        if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                            return;
                        }
                    }
                }
            }
            let reasoning_tokens = if emitter.reasoning_text().is_empty() {
                0
            } else {
                ctx_bg
                    .worker
                    .tokenizer()
                    .encode(emitter.reasoning_text(), false)
                    .len()
                    .min(st.completion_n)
            };
            let usage = ResponsesUsage {
                input_tokens: st.prompt_n,
                cached_input_tokens: st.cached_n,
                output_tokens: st.completion_n,
                reasoning_tokens,
            };
            let finish_events = emitter.finish(st.finish_reason, usage);
            // Insert before sending the terminal SSE frame so an immediate client GET
            // or `previous_response_id` follow-up never races with store insertion.
            if parsed.store && matches!(st.finish_reason, FinishReason::Stop | FinishReason::Length)
            {
                if let Some(payload) = emitter.take_final_payload() {
                    let mut stored_msgs = parsed.messages.clone();
                    let keep_sentinels = !retained_images.is_empty() && !retained_images_omitted;
                    if !keep_sentinels {
                        strip_image_sentinels(&mut stored_msgs, &parsed.image_sentinel_prefix);
                    }
                    stored_msgs.push(emitter.assistant_message());
                    ctx_bg.response_store.insert(StoredResponse {
                        id: resp_id.clone(),
                        payload,
                        messages: stored_msgs,
                        has_instructions_system: parsed.has_instructions_system,
                        images: retained_images,
                        image_sentinel_prefix: if keep_sentinels {
                            parsed.image_sentinel_prefix.clone()
                        } else {
                            String::new()
                        },
                        images_omitted: retained_images_omitted,
                        image_bytes: 0,
                    });
                }
            }
            for (ev_name, data) in finish_events {
                let _ = send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await;
            }
            let status_label = match st.finish_reason {
                FinishReason::Length => "incomplete",
                FinishReason::Cancelled => "cancelled",
                FinishReason::Error => "failed",
                FinishReason::Stop => "completed",
            };
            log_generation(&ctx_bg, path, true, &st, t_start, status_label);
        });
        sse_stream_response(sse_rx)
    } else {
        let mut parser =
            ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                .with_structured_output(has_schema);
        let mut out = CollectedChatOutput::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            ctx.shutdown_rx.clone(),
            prompt_n_init,
            |delta, _| out.push_all(parser.push(delta)),
        )
        .await
        {
            Ok(s) => s,
            Err((failure, err_st)) => {
                return non_stream_failure_response(&ctx, path, failure, &err_st, t_start);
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
        let payload = build_responses_payload(
            &resp_id,
            created_at,
            &parsed,
            ResponsesReplyContent {
                reasoning_content: &out.reasoning,
                content: &out.text,
                tool_calls: &out.tool_calls,
                finish_reason: st.finish_reason,
                usage,
            },
        );
        let resp = serialize_json_response(path, StatusCode::OK, &payload);
        if parsed.store && matches!(st.finish_reason, FinishReason::Stop | FinishReason::Length) {
            let mut stored_msgs = parsed.messages.clone();
            let keep_sentinels = !retained_images.is_empty() && !retained_images_omitted;
            if !keep_sentinels {
                strip_image_sentinels(&mut stored_msgs, &parsed.image_sentinel_prefix);
            }
            stored_msgs.push(ChatMessage {
                role: ChatRole::Assistant,
                content: out.text,
                reasoning_content: (!out.reasoning.is_empty()).then_some(out.reasoning),
                tool_calls: out.tool_calls,
                tool_call_id: None,
            });
            ctx.response_store.insert(StoredResponse {
                id: resp_id,
                payload,
                messages: stored_msgs,
                has_instructions_system: parsed.has_instructions_system,
                images: retained_images,
                image_sentinel_prefix: if keep_sentinels {
                    parsed.image_sentinel_prefix.clone()
                } else {
                    String::new()
                },
                images_omitted: retained_images_omitted,
                image_bytes: 0,
            });
        }
        let status_label = match st.finish_reason {
            FinishReason::Length => "incomplete",
            FinishReason::Cancelled => "cancelled",
            FinishReason::Error => "failed",
            FinishReason::Stop => "completed",
        };
        log_generation(&ctx, path, false, &st, t_start, status_label);
        resp
    }
}

async fn handle_anthropic_count_tokens(State(ctx): State<ServerContext>, body: Body) -> Response {
    let path = "/v1/messages/count_tokens";
    let body_str = match read_body_utf8(body, path, ctx.shutdown_rx.clone()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let parsed = match parse_anthropic_messages_request(
        &body_str,
        &ctx.model_id,
        MaxTokensRequirement::Optional,
    ) {
        Ok(p) => p,
        Err(err) => return bad_request(path, &err.to_string()),
    };
    let input_tokens = match count_chat_prompt_tokens_header_only(
        &ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
        parsed.images,
        &parsed.image_sentinel_prefix,
    )
    .await
    {
        Ok(n) => n,
        Err(err) => return vision_error_response(path, err),
    };
    let dto = CountTokensResponse { input_tokens };
    serialize_json_response(path, StatusCode::OK, &dto)
}

async fn handle_anthropic_messages(State(ctx): State<ServerContext>, body: Body) -> Response {
    let t_start = Instant::now();
    let path = "/v1/messages";
    let body_str = match read_body_utf8(body, path, ctx.shutdown_rx.clone()).await {
        Ok(s) => s,
        Err(resp) => return resp,
    };
    let parsed = match parse_anthropic_messages_request(
        &body_str,
        &ctx.model_id,
        MaxTokensRequirement::Required,
    ) {
        Ok(p) => p,
        Err(err) => return bad_request(path, &err.to_string()),
    };
    let compiled_schema = match CompiledSchema::from_response_format(&parsed.response_format) {
        Ok(s) => s,
        Err(e) => return bad_request(path, &e.to_string()),
    };

    let queue_permit = match ctx.worker.try_acquire_queue_slot() {
        Ok(p) => p,
        Err(err) => return map_submit_error(path, err),
    };

    let tok = ctx.worker.tokenizer();
    let has_images = !parsed.images.is_empty();
    let prefix_retention = if has_images {
        PrefixRetention::Drop
    } else {
        PrefixRetention::Keep
    };
    let (prompt_tokens, scheduled_images) = match encode_multimodal_chat_prompt(
        &ctx,
        &parsed.messages,
        &parsed.tools,
        parsed.reasoning_effort,
        parsed.images,
        &parsed.image_sentinel_prefix,
        &queue_permit,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => return vision_error_response(path, err),
    };

    let prompt_n_init = prompt_tokens.len();
    let max_ctx = ctx.worker.capabilities().max_context_len;
    let params = build_request_params(
        tok,
        RequestBuildInput {
            prompt_tokens,
            max_tokens: parsed.max_tokens,
            max_context_len: max_ctx,
            sampling: parsed.sampling,
            stop_sequences: parsed.stop_sequences,
            images: scheduled_images,
            queue_permit,
        },
    );

    let dialect_kind = tok.dialect_kind();
    let has_schema = compiled_schema.is_some();
    let allow_thinking_prefix = effective_allow_thinking_prefix(
        tok,
        parsed.allow_thinking_prefix,
        has_schema,
        !parsed.tools.is_empty(),
    );
    let reply = match ctx
        .worker
        .submit_chat_structured(params, compiled_schema, allow_thinking_prefix)
        .await
    {
        Ok(r) => r,
        Err(err) => return map_submit_error(path, err),
    };
    let mut cancel_guard = CancelGuard::new(ctx.worker.clone(), reply.seq_id);
    let msg_id = format!("msg_{}", next_request_seq());

    if parsed.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Bytes>(64);
        let ctx_bg = ctx.clone();
        let mut events = reply.events;
        let mut shutdown = ctx.shutdown_rx.clone();
        tokio::spawn(async move {
            let mut emitter = AnthropicSseEmitter::new(msg_id.clone(), parsed.model.clone());
            let mut parser =
                ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                    .with_structured_output(has_schema);
            let mut st = StreamRunStats::new(prompt_n_init);
            let mut hb = tokio::time::interval(SSE_HEARTBEAT_INTERVAL);
            hb.tick().await;

            loop {
                tokio::select! {
                    () = sse_tx.closed() => return,
                    () = wait_for_shutdown(&mut shutdown) => {
                        let _ = send_frame(
                            &sse_tx,
                            sse_event_frame(
                                "error",
                                &format_anthropic_error_json("overloaded_error", "server shutting down"),
                            ),
                        ).await;
                        st.finish_reason = FinishReason::Cancelled;
                        log_generation(&ctx_bg, path, true, &st, t_start, "cancelled");
                        return;
                    }
                    _ = hb.tick() => {
                        let frame = if emitter.is_started() {
                            sse_event_frame("ping", r#"{"type":"ping"}"#)
                        } else {
                            sse_comment_frame("keep-alive")
                        };
                        if !send_frame(&sse_tx, frame).await {
                            return;
                        }
                    }
                    maybe_ev = events.recv() => match maybe_ev {
                        Some(StreamEvent::Started { prompt_tokens, cached_prompt_tokens }) => {
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                            if !emitter.is_started() {
                                let usage = AnthropicUsage::from_counts(
                                    st.prompt_n,
                                    st.cached_n,
                                    0,
                                    prefix_retention,
                                );
                                for (ev_name, data) in emitter.start(usage) {
                                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                                        return;
                                    }
                                }
                            }
                        }
                        Some(StreamEvent::Delta { text, .. }) => {
                            if st.t_first.is_none() {
                                st.t_first = Some(Instant::now());
                            }
                            st.completion_n = st.completion_n.saturating_add(1);
                            if !emitter.is_started() {
                                let usage = AnthropicUsage::from_counts(
                                    st.prompt_n,
                                    st.cached_n,
                                    0,
                                    prefix_retention,
                                );
                                for (ev_name, data) in emitter.start(usage) {
                                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                                        return;
                                    }
                                }
                            }
                            for d in parser.push(&text) {
                                for (ev_name, data) in emitter.push_delta(d) {
                                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                                        return;
                                    }
                                }
                            }
                        }
                        Some(StreamEvent::Finished {
                            reason,
                            prompt_tokens,
                            cached_prompt_tokens,
                            completion_tokens,
                            matched_stop,
                        }) => {
                            cancel_guard.disarm();
                            st.finish_reason = reason;
                            st.prompt_n = prompt_tokens;
                            st.cached_n = cached_prompt_tokens;
                            st.completion_n = completion_tokens;
                            st.matched_stop = matched_stop;
                            break;
                        }
                        Some(StreamEvent::Error(msg)) => {
                            cancel_guard.disarm();
                            tracing::warn!(id = %msg_id, error = %msg, "Anthropic SSE error");
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_anthropic_error_json("api_error", &msg)),
                            ).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                        None => {
                            cancel_guard.disarm();
                            let _ = send_frame(
                                &sse_tx,
                                sse_event_frame("error", &format_anthropic_error_json("api_error", "stream interrupted")),
                            ).await;
                            log_generation(&ctx_bg, path, true, &st, t_start, "error");
                            return;
                        }
                    }
                }
            }

            if matches!(
                st.finish_reason,
                FinishReason::Error | FinishReason::Cancelled
            ) {
                let (label, err_type, msg) = if st.finish_reason == FinishReason::Cancelled {
                    ("cancelled", "overloaded_error", "generation cancelled")
                } else {
                    ("error", "api_error", "generation failed")
                };
                let _ = send_frame(
                    &sse_tx,
                    sse_event_frame("error", &format_anthropic_error_json(err_type, msg)),
                )
                .await;
                log_generation(&ctx_bg, path, true, &st, t_start, label);
                return;
            }
            if !emitter.is_started() {
                let usage =
                    AnthropicUsage::from_counts(st.prompt_n, st.cached_n, 0, prefix_retention);
                for (ev_name, data) in emitter.start(usage) {
                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                        return;
                    }
                }
            }
            for d in parser.finish() {
                for (ev_name, data) in emitter.push_delta(d) {
                    if !send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await {
                        return;
                    }
                }
            }
            let Some((stop_reason, stop_seq)) = anthropic_stop_reason(
                st.finish_reason,
                parser.has_tool_calls(),
                st.matched_stop.as_deref(),
            ) else {
                return;
            };
            let final_usage = AnthropicUsage::from_counts(
                st.prompt_n,
                st.cached_n,
                st.completion_n,
                prefix_retention,
            );
            for (ev_name, data) in emitter.finish(stop_reason, stop_seq, final_usage) {
                let _ = send_frame(&sse_tx, sse_event_frame(ev_name, &data)).await;
            }
            log_generation(&ctx_bg, path, true, &st, t_start, stop_reason);
        });
        sse_stream_response(sse_rx)
    } else {
        let mut parser =
            ChatStreamParser::for_dialect(dialect_kind, parsed.reasoning_effort, &parsed.tools)
                .with_structured_output(has_schema);
        let mut out = CollectedChatOutput::new();
        let st = match collect_non_stream_events(
            reply.events,
            &mut cancel_guard,
            ctx.shutdown_rx.clone(),
            prompt_n_init,
            |delta, _| out.push_all(parser.push(delta)),
        )
        .await
        {
            Ok(s) => s,
            Err((failure, err_st)) => {
                return non_stream_failure_response(&ctx, path, failure, &err_st, t_start);
            }
        };
        out.push_all(parser.finish());
        let Some((stop_reason, stop_seq)) = anthropic_stop_reason(
            st.finish_reason,
            !out.tool_calls.is_empty(),
            st.matched_stop.as_deref(),
        ) else {
            return internal_error(path, "generation failed");
        };
        let usage = AnthropicUsage::from_counts(
            st.prompt_n,
            st.cached_n,
            st.completion_n,
            prefix_retention,
        );
        let body = format_anthropic_message_response(AnthropicMessageReply {
            msg_id: &msg_id,
            model: &parsed.model,
            reasoning_content: &out.reasoning,
            content: &out.text,
            tool_calls: &out.tool_calls,
            stop_reason,
            stop_sequence: stop_seq,
            usage,
        });
        log_generation(&ctx, path, false, &st, t_start, stop_reason);
        finish_json_body(path, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::{build_allowed_hosts, ConnLimiter};
    use crate::protocol::responses::ResponseStore;
    use crate::telemetry::{HardwareProbe, RuntimeStats, ServerRuntimeMeta};
    use crate::worker::{EngineCmd, SubmitReply};
    use axum::http::{Method, Request};
    use http_body_util::BodyExt;
    use std::sync::Arc;
    use tower::ServiceExt;

    fn mock_server_context() -> (
        ServerContext,
        std::sync::mpsc::Receiver<EngineCmd>,
        watch::Sender<bool>,
    ) {
        let (worker, cmd_rx) = WorkerHandle::mock_for_test();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let hardware = HardwareProbe::new(0, "");
        let ctx = ServerContext {
            worker,
            model_id: Arc::from("loom-test"),
            api_key: None,
            cors_allow_origins: Arc::from([]),
            allowed_hosts: Arc::from(build_allowed_hosts("127.0.0.1", &[])),
            limiter: ConnLimiter::new(16),
            started_at: unix_timestamp_secs(),
            runtime_meta: Arc::new(ServerRuntimeMeta::default()),
            runtime_stats: RuntimeStats::new(),
            hardware,
            response_store: ResponseStore::new(),
            vision_pool: crate::vision::VisionAdmissionPool::default(),
            shutdown_rx,
        };
        (ctx, cmd_rx, shutdown_tx)
    }

    fn json_post(path: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn benchinfo_requires_auth_and_rejects_dummy_without_loading() {
        use crate::config::RedactedSecret;
        use crate::worker::{ModelResidency, ModelState};
        let (mut ctx, commands, _shutdown) = mock_server_context();
        ctx.api_key = Some(Arc::new(RedactedSecret::parse("test-only").unwrap()));
        let app = build_router(ctx.clone());
        for state in [ModelState::Ready, ModelState::Unloaded] {
            ctx.worker.set_residency_for_test(ModelResidency {
                model_state: state,
                ..Default::default()
            });
            for (key, status) in [
                ("invalid", StatusCode::UNAUTHORIZED),
                ("test-only", StatusCode::SERVICE_UNAVAILABLE),
            ] {
                let res = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .uri("/benchinfo")
                            .header(header::HOST, "127.0.0.1:8080")
                            .header("x-api-key", key)
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(res.status(), status);
                if status == StatusCode::SERVICE_UNAVAILABLE {
                    assert_eq!(res.headers()[header::CACHE_CONTROL], "no-store");
                }
            }
        }
        assert!(commands.try_recv().is_err());
    }

    #[tokio::test]
    async fn health_and_system_flatten_residency_and_report_readiness() {
        use crate::worker::{ModelResidency, ModelState};
        let (ctx, _commands, _shutdown) = mock_server_context();
        let app = build_router(ctx.clone());
        for (state, restart_required) in [
            (ModelState::Ready, false),
            (ModelState::Unloaded, false),
            (ModelState::Loading, false),
            (ModelState::Unloading, false),
            (ModelState::LoadFailed, false),
            (ModelState::RestartRequired, true),
        ] {
            let residency = ModelResidency {
                model_state: state,
                idle_timeout_secs: 2,
                load_count: 3,
                last_load_ms: 17,
            };
            ctx.worker.set_residency_for_test(residency);
            for path in ["/health", "/system"] {
                let response = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .uri(path)
                            .header(header::HOST, "127.0.0.1:8080")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let failed_health = path == "/health"
                    && matches!(state, ModelState::LoadFailed | ModelState::RestartRequired);
                assert_eq!(
                    response.status(),
                    if path == "/health" && restart_required {
                        StatusCode::SERVICE_UNAVAILABLE
                    } else {
                        StatusCode::OK
                    }
                );
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let fields = if path == "/health" {
                    assert_eq!(
                        json["status"],
                        if failed_health { "degraded" } else { "ok" }
                    );
                    &json
                } else {
                    &json["framework"]
                };
                assert!(fields.get("residency").is_none());
                assert_eq!(fields["restart_required"], restart_required);
                if matches!(state, ModelState::LoadFailed | ModelState::RestartRequired) {
                    assert_eq!(fields["model_state"], "load_failed");
                }
                for (key, value) in serde_json::to_value(residency)
                    .unwrap()
                    .as_object()
                    .unwrap()
                {
                    assert_eq!(&fields[key], value, "{path}: {key}");
                }
            }
        }
        ctx.worker.mark_exited_for_test();
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header(header::HOST, "127.0.0.1:8080")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["status"], "unhealthy");
        assert_eq!(json["error"], "engine worker thread is not running");
        ctx.hardware.shutdown();
    }

    #[tokio::test]
    async fn reload_errors_return_http_503_before_json_or_sse() {
        for error in [WorkerError::ReloadFailed, WorkerError::RestartRequired] {
            let (ctx, commands, _shutdown) = mock_server_context();
            let app = build_router(ctx.clone());
            let expected = error.to_string();
            let responder = std::thread::spawn(move || {
                for _ in 0..2 {
                    let EngineCmd::Submit { reply, .. } = commands.recv().unwrap() else {
                        panic!("expected submit");
                    };
                    let _ = reply.send(Err(error.clone()));
                }
            });
            for stream in [false, true] {
                let body =
                    serde_json::json!({"prompt": "Hello", "max_tokens": 1, "stream": stream});
                let response = app
                    .clone()
                    .oneshot(json_post("/v1/completions", &body.to_string()))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(json["error"]["message"], expected);
            }
            responder.join().unwrap();
            ctx.hardware.shutdown();
        }
    }

    #[test]
    fn clamp_max_tokens_and_random_response_ids() {
        assert_eq!(clamp_max_tokens_to_context(usize::MAX, 100, 128), 28);
        assert_eq!(clamp_max_tokens_to_context(500, 100, 128), 28);
        assert_eq!(clamp_max_tokens_to_context(10, 100, 128), 10);
        assert_eq!(clamp_max_tokens_to_context(usize::MAX, 128, 128), 0);
        assert_eq!(clamp_max_tokens_to_context(64, 100, 0), 64);

        let id1 = generate_random_response_id();
        let id2 = generate_random_response_id();
        assert!(id1.starts_with("resp_") && id1.len() == 37);
        assert!(id2.starts_with("resp_") && id2.len() == 37);
        assert_ne!(id1, id2);
    }

    #[tokio::test]
    async fn non_stream_collect_reports_partial_stats_on_error_disconnect_and_shutdown() {
        let (worker, cmd_rx) = WorkerHandle::mock_for_test();

        // 1. StreamEvent::Error preserves partial stats, disarms CancelGuard, returns Failed.
        let (ev_tx, ev_rx) = mpsc::channel(8);
        ev_tx
            .send(StreamEvent::Started {
                prompt_tokens: 42,
                cached_prompt_tokens: 32,
            })
            .await
            .unwrap();
        ev_tx
            .send(StreamEvent::Delta {
                text: "part".to_string(),
                logprobs: Vec::new(),
            })
            .await
            .unwrap();
        ev_tx
            .send(StreamEvent::Error("LOOM_ERR_CUDA (-5)".to_string()))
            .await
            .unwrap();

        let (_sh_tx, sh_rx) = watch::channel(false);
        let mut guard = CancelGuard::new(worker.clone(), 101);
        let mut text = String::new();
        let err = collect_non_stream_events(ev_rx, &mut guard, sh_rx, 42, |d, _| {
            text.push_str(d);
        })
        .await
        .unwrap_err();
        assert!(!guard.armed);
        assert!(matches!(err.0, NonStreamFailure::Failed(ref m) if m.contains("LOOM_ERR_CUDA")));
        assert_eq!(err.1.finish_reason, FinishReason::Error);
        assert_eq!(err.1.prompt_n, 42);
        assert_eq!(err.1.cached_n, 32);
        assert_eq!(err.1.completion_n, 1);
        assert!(err.1.t_first.is_some());
        assert_eq!(text, "part");

        // 2. Unexpected channel close (`None`) before Finished MUST fail and never fabricate Stop.
        let (ev_tx2, ev_rx2) = mpsc::channel(4);
        ev_tx2
            .send(StreamEvent::Delta {
                text: "half".to_string(),
                logprobs: Vec::new(),
            })
            .await
            .unwrap();
        drop(ev_tx2);
        let (_sh_tx2, sh_rx2) = watch::channel(false);
        let mut guard2 = CancelGuard::new(worker.clone(), 102);
        let err2 = collect_non_stream_events(ev_rx2, &mut guard2, sh_rx2, 10, |_, _| {})
            .await
            .unwrap_err();
        assert!(matches!(err2.0, NonStreamFailure::Failed(ref m) if m.contains("disconnected")));
        assert_eq!(err2.1.finish_reason, FinishReason::Error);
        assert!(guard2.armed);
        drop(guard2);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCmd::Cancel { seq_id: 102 })
        ));

        // 3. Server shutdown returns ShuttingDown while keeping CancelGuard armed to cancel GPU work.
        let (_ev_tx3, ev_rx3) = mpsc::channel(4);
        let (sh_tx3, sh_rx3) = watch::channel(false);
        let mut guard3 = CancelGuard::new(worker, 103);
        sh_tx3.send(true).unwrap();
        let err3 = collect_non_stream_events(ev_rx3, &mut guard3, sh_rx3, 10, |_, _| {})
            .await
            .unwrap_err();
        assert!(matches!(err3.0, NonStreamFailure::ShuttingDown(_)));
        assert_eq!(err3.1.finish_reason, FinishReason::Cancelled);
        assert!(guard3.armed);
        drop(guard3);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCmd::Cancel { seq_id: 103 })
        ));
    }

    #[tokio::test]
    async fn sse_chat_and_anthropic_propagate_error_and_abrupt_close_without_fabricating_stop() {
        let (ctx, cmd_rx, _sh_tx) = mock_server_context();
        let app = build_router(ctx.clone());

        // Spawn mock worker responder that drives two SSE requests:
        // req 1: StreamEvent::Error; req 2: abrupt channel drop (None).
        let responder = std::thread::spawn(move || {
            for seq_id in [1u64, 2u64] {
                let EngineCmd::Submit { reply, .. } = cmd_rx.recv().unwrap() else {
                    panic!("expected Submit");
                };
                let (ev_tx, ev_rx) = mpsc::channel(8);
                let _ = reply.send(Ok(SubmitReply {
                    seq_id,
                    events: ev_rx,
                }));
                let _ = ev_tx.blocking_send(StreamEvent::Started {
                    prompt_tokens: 6,
                    cached_prompt_tokens: 0,
                });
                let _ = ev_tx.blocking_send(StreamEvent::Delta {
                    text: "partial".to_string(),
                    logprobs: Vec::new(),
                });
                if seq_id == 1 {
                    let _ = ev_tx.blocking_send(StreamEvent::Error("gpu fault".to_string()));
                } else {
                    drop(ev_tx);
                }
            }
        });

        let resp1 = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                r#"{"model":"loom-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp1.status(), StatusCode::OK);
        let bytes1 = resp1.into_body().collect().await.unwrap().to_bytes();
        let sse1 = String::from_utf8_lossy(&bytes1);
        assert!(sse1.contains("event: error"), "sse1={sse1}");
        assert!(sse1.contains("gpu fault"), "sse1={sse1}");
        assert!(
            !sse1.contains(r#""finish_reason":"stop""#),
            "must never fabricate stop on error: {sse1}"
        );

        let resp2 = app
            .clone()
            .oneshot(json_post(
                "/v1/messages",
                r#"{"model":"loom-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        let bytes2 = resp2.into_body().collect().await.unwrap().to_bytes();
        let sse2 = String::from_utf8_lossy(&bytes2);
        assert!(sse2.contains("event: error"), "sse2={sse2}");
        assert!(sse2.contains("stream interrupted"), "sse2={sse2}");
        assert!(
            !sse2.contains("event: message_stop"),
            "must never emit message_stop on interrupted stream: {sse2}"
        );

        responder.join().unwrap();
        ctx.hardware.shutdown();
    }

    #[tokio::test]
    async fn sse_client_disconnect_triggers_worker_cancel() {
        let (ctx, cmd_rx, _sh_tx) = mock_server_context();
        let app = build_router(ctx.clone());

        let (hold_tx, hold_rx) = mpsc::channel::<StreamEvent>(8);
        let resp_fut = app.oneshot(json_post(
            "/v1/chat/completions",
            r#"{"model":"loom-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        ));

        let submit_handle = tokio::task::spawn_blocking(move || {
            let EngineCmd::Submit { reply, .. } = cmd_rx.recv().unwrap() else {
                panic!("expected Submit");
            };
            let _ = reply.send(Ok(SubmitReply {
                seq_id: 42,
                events: hold_rx,
            }));
            cmd_rx
        });

        let resp = resp_fut.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let cmd_rx = submit_handle.await.unwrap();

        // Client disconnects abruptly by dropping the response body stream!
        drop(resp);
        let cancelled =
            tokio::task::spawn_blocking(move || cmd_rx.recv_timeout(Duration::from_secs(2)))
                .await
                .unwrap();
        assert!(
            matches!(cancelled, Ok(EngineCmd::Cancel { seq_id: 42 })),
            "expected Cancel(42) on SSE client drop"
        );
        drop(hold_tx);
        ctx.hardware.shutdown();
    }

    #[tokio::test]
    async fn responses_sse_error_does_not_flush_truncated_tool_call_as_output_text() {
        let (ctx, cmd_rx, _sh_tx) = mock_server_context();
        let app = build_router(ctx.clone());

        let responder = std::thread::spawn(move || {
            let EngineCmd::Submit { reply, .. } = cmd_rx.recv().unwrap() else {
                panic!("expected Submit");
            };
            let (ev_tx, ev_rx) = mpsc::channel(8);
            let _ = reply.send(Ok(SubmitReply {
                seq_id: 55,
                events: ev_rx,
            }));
            let _ = ev_tx.blocking_send(StreamEvent::Started {
                prompt_tokens: 10,
                cached_prompt_tokens: 0,
            });
            // Send an incomplete XML tool-call prefix buffered inside ChatStreamParser,
            // then finish with FinishReason::Error (must emit response.failed without
            // flushing the truncated `<tool_call>...` tag as raw output_text).
            let _ = ev_tx.blocking_send(StreamEvent::Delta {
                text: "<tool_call><function=get_weather>".to_string(),
                logprobs: Vec::new(),
            });
            let _ = ev_tx.blocking_send(StreamEvent::Finished {
                reason: FinishReason::Error,
                prompt_tokens: 10,
                cached_prompt_tokens: 0,
                completion_tokens: 4,
                matched_stop: None,
            });
        });

        let resp = app
            .oneshot(json_post(
                "/v1/responses",
                r#"{"model":"loom-test","input":"weather?","tools":[{"type":"function","name":"get_weather"}],"stream":true}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let sse = String::from_utf8_lossy(&bytes);
        assert!(sse.contains("event: response.failed"), "sse={sse}");
        assert!(
            !sse.contains("<tool_call>"),
            "truncated tool-call fragment must not flush as output_text before response.failed: {sse}"
        );

        responder.join().unwrap();
        ctx.hardware.shutdown();
    }

    fn mock_server_context_with_vision(
        vision_cfg: loom_ffi::LoomVisionConfig,
    ) -> (
        ServerContext,
        std::sync::mpsc::Receiver<EngineCmd>,
        watch::Sender<bool>,
    ) {
        let (worker, cmd_rx) = WorkerHandle::mock_for_test_with_vision(vision_cfg);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let hardware = HardwareProbe::new(0, "");
        let ctx = ServerContext {
            worker,
            model_id: Arc::from("loom-test"),
            api_key: None,
            cors_allow_origins: Arc::from([]),
            allowed_hosts: Arc::from(build_allowed_hosts("127.0.0.1", &[])),
            limiter: ConnLimiter::new(16),
            started_at: unix_timestamp_secs(),
            runtime_meta: Arc::new(ServerRuntimeMeta::default()),
            runtime_stats: RuntimeStats::new(),
            hardware,
            response_store: ResponseStore::new(),
            vision_pool: crate::vision::VisionAdmissionPool::default(),
            shutdown_rx,
        };
        (ctx, cmd_rx, shutdown_tx)
    }

    fn sample_png_base64() -> String {
        use image::{ImageBuffer, ImageFormat, Rgb};
        use std::io::Cursor;
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_fn(64, 64, |x, y| Rgb([(x * 4) as u8, (y * 4) as u8, 200]));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        let bytes = buf.into_inner();
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(b2 & 0x3f) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[tokio::test]
    async fn multimodal_image_routes_validate_and_splice_across_all_three_apis() {
        let b64 = sample_png_base64();
        let data_url = format!("data:image/png;base64,{b64}");

        // 1. Vision-disabled engine rejects image requests with HTTP 400.
        let (ctx_disabled, _rx_dis, _sh_dis) = mock_server_context();
        let app_disabled = build_router(ctx_disabled.clone());
        let resp_dis = app_disabled
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{data_url}"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(resp_dis.status(), StatusCode::BAD_REQUEST);
        ctx_disabled.hardware.shutdown();

        // 2. Vision-enabled engine decodes images, splices tokens, disables prefix cache, and
        //    rejects remote HTTP URLs + non-user image blocks.
        let vision_cfg = loom_ffi::LoomVisionConfig {
            struct_size: std::mem::size_of::<loom_ffi::LoomVisionConfig>() as u32,
            enabled: 1,
            patch_size: 16,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            use_image_newline: 1,
            image_start_token_id: 120_118,
            image_end_token_id: 120_119,
            image_token_id: 120_120,
        };
        let (ctx, cmd_rx, _sh_tx) = mock_server_context_with_vision(vision_cfg);
        let app = build_router(ctx.clone());

        // Remote URL rejected with 400
        let resp_ssrf = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                r#"{"model":"loom-test","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/x.png"}}]}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp_ssrf.status(), StatusCode::BAD_REQUEST);

        // System-role image rejected with 400
        let resp_sys = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"system","content":[{{"type":"image_url","image_url":{{"url":"{data_url}"}}}}]}},{{"role":"user","content":"hi"}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(resp_sys.status(), StatusCode::BAD_REQUEST);

        // Anthropic count_tokens includes 1 + 6 + 1 = 8 vision tokens vs text-only prompt
        let count_text = app
            .clone()
            .oneshot(json_post(
                "/v1/messages/count_tokens",
                r#"{"model":"loom-test","messages":[{"role":"user","content":"describe"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(count_text.status(), StatusCode::OK);
        let text_json: serde_json::Value =
            serde_json::from_slice(&count_text.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let count_vis = app
            .clone()
            .oneshot(json_post(
                "/v1/messages/count_tokens",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"text","text":"describe"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(count_vis.status(), StatusCode::OK);
        let vis_json: serde_json::Value =
            serde_json::from_slice(&count_vis.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(
            vis_json["input_tokens"].as_u64().unwrap()
                >= text_json["input_tokens"].as_u64().unwrap() + 8
        );

        // Inspect submitted RequestParams across OpenAI Chat, Responses, and Anthropic Messages
        let responder = std::thread::spawn(move || {
            for seq_id in [10u64, 11u64, 12u64] {
                let EngineCmd::Submit { params, reply, .. } = cmd_rx.recv().unwrap() else {
                    panic!("expected Submit");
                };
                assert_eq!(params.images.len(), 1, "seq {seq_id} missing image");
                assert!(
                    params.prefix_hashes.is_empty(),
                    "vision must disable prefix hashes"
                );
                assert!(
                    !params.keep_as_prefix,
                    "vision must disable prefix retention"
                );
                let img = &params.images[0];
                assert_eq!((img.width, img.height, img.num_tokens), (64, 64, 6));
                let off = img.token_offset as usize;
                assert_eq!(params.prompt_tokens[off - 1], 120_118);
                assert!(params.prompt_tokens[off..off + 6]
                    .iter()
                    .all(|&t| t == 120_120));
                assert_eq!(params.prompt_tokens[off + 6], 120_119);

                let (ev_tx, ev_rx) = mpsc::channel(8);
                let _ = reply.send(Ok(SubmitReply {
                    seq_id,
                    events: ev_rx,
                }));
                let _ = ev_tx.blocking_send(StreamEvent::Started {
                    prompt_tokens: params.prompt_tokens.len(),
                    cached_prompt_tokens: 0,
                });
                let _ = ev_tx.blocking_send(StreamEvent::Delta {
                    text: "ok".to_string(),
                    logprobs: Vec::new(),
                });
                let _ = ev_tx.blocking_send(StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    prompt_tokens: params.prompt_tokens.len(),
                    cached_prompt_tokens: 0,
                    completion_tokens: 1,
                    matched_stop: None,
                });
            }
        });

        let r_chat = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"text","text":"what is this?"}},{{"type":"image_url","image_url":{{"url":"{data_url}"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_chat.status(), StatusCode::OK);

        let r_resp = app
            .clone()
            .oneshot(json_post(
                "/v1/responses",
                &format!(
                    r#"{{"model":"loom-test","input":[{{"role":"user","content":[{{"type":"input_text","text":"what is this?"}},{{"type":"input_image","image_url":"{data_url}"}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_resp.status(), StatusCode::OK);

        let r_anth = app
            .clone()
            .oneshot(json_post(
                "/v1/messages",
                &format!(
                    r#"{{"model":"loom-test","max_tokens":16,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}},{{"type":"text","text":"what is this?"}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_anth.status(), StatusCode::OK);

        responder.join().unwrap();
        assert_eq!(
            ctx.vision_pool.active_rgb_bytes(),
            0,
            "all global RGB byte leases must release after completion"
        );
        ctx.hardware.shutdown();
    }

    #[tokio::test]
    async fn responses_previous_response_id_retains_images_and_rejects_excess_count_or_overload() {
        let b64 = sample_png_base64();
        let data_url = format!("data:image/png;base64,{b64}");
        let vision_cfg = loom_ffi::LoomVisionConfig {
            struct_size: std::mem::size_of::<loom_ffi::LoomVisionConfig>() as u32,
            enabled: 1,
            patch_size: 16,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            use_image_newline: 1,
            image_start_token_id: 120_118,
            image_end_token_id: 120_119,
            image_token_id: 120_120,
        };
        let (ctx, cmd_rx, _sh_tx) = mock_server_context_with_vision(vision_cfg);
        let app = build_router(ctx.clone());

        // 17 images in a single request must be rejected early during wire parsing with 400.
        let seventeen: Vec<String> = (0..17)
            .map(|_| format!(r#"{{"type":"image_url","image_url":{{"url":"{data_url}"}}}}"#))
            .collect();
        let r_17 = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{}]}}]}}"#,
                    seventeen.join(",")
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_17.status(), StatusCode::BAD_REQUEST);

        // Multi-turn Responses chaining:
        //   Turn 1: 1 image + text (store=true)
        //   Turn 2: previous_response_id + text only -> MUST replay Turn 1's image (1 image)!
        //   Turn 3: previous_response_id + 1 new image -> MUST carry BOTH images (2 images)!
        let responder = std::thread::spawn(move || {
            for (seq_id, expected_imgs) in [
                (20u64, 1usize),
                (21u64, 1usize),
                (22u64, 2usize),
                (23u64, 1usize),
            ] {
                let EngineCmd::Submit { params, reply, .. } = cmd_rx.recv().unwrap() else {
                    panic!("expected Submit");
                };
                assert_eq!(
                    params.images.len(),
                    expected_imgs,
                    "turn seq {seq_id} expected {expected_imgs} retained images"
                );
                for (idx, img) in params.images.iter().enumerate() {
                    let off = img.token_offset as usize;
                    let n = img.num_tokens as usize;
                    assert_eq!(params.prompt_tokens[off - 1], 120_118, "img {idx} start");
                    assert!(
                        params.prompt_tokens[off..off + n]
                            .iter()
                            .all(|&t| t == 120_120),
                        "img {idx} pad"
                    );
                    assert_eq!(params.prompt_tokens[off + n], 120_119, "img {idx} end");
                }
                if expected_imgs == 2 {
                    assert!(
                        params.images[1].token_offset
                            > params.images[0].token_offset + params.images[0].num_tokens
                    );
                }
                let (ev_tx, ev_rx) = mpsc::channel(8);
                let _ = reply.send(Ok(SubmitReply {
                    seq_id,
                    events: ev_rx,
                }));
                let _ = ev_tx.blocking_send(StreamEvent::Started {
                    prompt_tokens: params.prompt_tokens.len(),
                    cached_prompt_tokens: 0,
                });
                let _ = ev_tx.blocking_send(StreamEvent::Delta {
                    text: format!("turn-{seq_id}"),
                    logprobs: Vec::new(),
                });
                let _ = ev_tx.blocking_send(StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    prompt_tokens: params.prompt_tokens.len(),
                    cached_prompt_tokens: 0,
                    completion_tokens: 1,
                    matched_stop: None,
                });
            }
        });

        let r1 = app
            .clone()
            .oneshot(json_post(
                "/v1/responses",
                &format!(
                    r#"{{"model":"loom-test","store":true,"input":[{{"role":"user","content":[{{"type":"input_text","text":"turn 1"}},{{"type":"input_image","image_url":"{data_url}"}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let j1: serde_json::Value =
            serde_json::from_slice(&r1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let resp1_id = j1["id"].as_str().unwrap().to_string();

        let r2 = app
            .clone()
            .oneshot(json_post(
                "/v1/responses",
                &format!(
                    r#"{{"model":"loom-test","store":true,"previous_response_id":"{resp1_id}","input":"what color was the shape?"}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let j2: serde_json::Value =
            serde_json::from_slice(&r2.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let resp2_id = j2["id"].as_str().unwrap().to_string();

        let r3 = app
            .clone()
            .oneshot(json_post(
                "/v1/responses",
                &format!(
                    r#"{{"model":"loom-test","store":true,"previous_response_id":"{resp2_id}","input":[{{"role":"user","content":[{{"type":"input_text","text":"compare with this"}},{{"type":"input_image","image_url":"{data_url}","detail":"original"}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);

        // Wire validation: accept `"original"` on `/v1/chat/completions` too!
        let r_orig_detail = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{data_url}","detail":"original"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_orig_detail.status(), StatusCode::OK);

        responder.join().unwrap();
        assert_eq!(ctx.vision_pool.active_rgb_bytes(), 0);

        // Exhausting global vision_pool returns HTTP 503 Service Unavailable on generation routes...
        let mut ctx_tiny = ctx.clone();
        ctx_tiny.vision_pool = crate::vision::VisionAdmissionPool::new(2, 1024);
        let app_tiny = build_router(ctx_tiny);
        let r_503 = app_tiny
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{data_url}"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_503.status(), StatusCode::SERVICE_UNAVAILABLE);

        // ...while header-only /v1/messages/count_tokens STILL succeeds (HTTP 200) without touching
        // the exhausted VisionAdmissionPool RGB/decode budgets (it uses an isolated inspection cap).
        let r_count_ok = app_tiny
            .oneshot(json_post(
                "/v1/messages/count_tokens",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_count_ok.status(), StatusCode::OK);

        // Real concurrency saturation on the dedicated header-inspection semaphore: holding all
        // `MAX_CONCURRENT_HEADER_INSPECTIONS` permits causes /v1/messages/count_tokens to time out
        // with HTTP 503, and releasing one permit allows the next inspection to succeed with 200.
        let mut ctx_sat = ctx.clone();
        let sat_pool = crate::vision::VisionAdmissionPool::default()
            .with_wait_timeout(Duration::from_millis(25));
        let mut held_inspect_permits = Vec::new();
        for _ in 0..crate::vision::MAX_CONCURRENT_HEADER_INSPECTIONS {
            held_inspect_permits.push(sat_pool.acquire_header_inspect_permit().await.unwrap());
        }
        ctx_sat.vision_pool = sat_pool;
        let app_sat = build_router(ctx_sat);
        let count_body = format!(
            r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}}]}}]}}"#
        );
        let r_count_503 = app_sat
            .clone()
            .oneshot(json_post("/v1/messages/count_tokens", &count_body))
            .await
            .unwrap();
        assert_eq!(r_count_503.status(), StatusCode::SERVICE_UNAVAILABLE);
        held_inspect_permits.pop();
        let r_count_recovered = app_sat
            .oneshot(json_post("/v1/messages/count_tokens", &count_body))
            .await
            .unwrap();
        assert_eq!(r_count_recovered.status(), StatusCode::OK);
        drop(held_inspect_permits);

        // Dropping an HTTP future mid-decode MUST keep both `decode_permit` and `queue_permit`
        // held until the blocking closure exits (preventing abandoned decodes from bypassing caps).
        {
            let (worker_cancel, _rx_cancel) =
                WorkerHandle::mock_for_test_with_limits(vision_cfg, 1);
            let pool_cancel = crate::vision::VisionAdmissionPool::new(1, 1024 * 1024);
            let q_lease = worker_cancel.try_acquire_queue_slot().unwrap();
            let d_permit = pool_cancel.acquire_decode_permit().await.unwrap();
            let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

            let task = tokio::spawn(run_blocking_with_leases(
                "image decode",
                d_permit,
                Some(Arc::clone(&q_lease)),
                move || {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                    let _ = done_tx.send(());
                },
            ));
            // Drop handler's copy of `q_lease` and abort the awaiting future once blocking work runs.
            drop(q_lease);
            tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
                .await
                .unwrap();
            task.abort();
            let _ = task.await;

            // Both leases MUST still be held while the detached blocking closure is running!
            assert_eq!(worker_cancel.pending_queue_len(), 1);
            assert_eq!(pool_cancel.available_decode_permits(), 0);

            // Releasing the blocking closure frees `_queue_permit` before `_concurrency_permit`
            // (reverse local drop order), so re-acquiring the decode permit deterministically
            // synchronizes with both leases being released.
            release_tx.send(()).unwrap();
            tokio::task::spawn_blocking(move || done_rx.recv().unwrap())
                .await
                .unwrap();
            let reacquired = pool_cancel.acquire_decode_permit().await.unwrap();
            assert_eq!(worker_cancel.pending_queue_len(), 0);
            drop(reacquired);
            assert_eq!(pool_cancel.available_decode_permits(), 1);
        }

        // Wire validation: reject invalid `detail` values and non-standard `InputImage.url` alias.
        let r_bad_detail = app
            .clone()
            .oneshot(json_post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"model":"loom-test","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{data_url}","detail":"ultra"}}}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_bad_detail.status(), StatusCode::BAD_REQUEST);

        let r_legacy_url = app
            .clone()
            .oneshot(json_post(
                "/v1/responses",
                &format!(
                    r#"{{"model":"loom-test","input":[{{"role":"user","content":[{{"type":"input_image","url":"{data_url}"}}]}}]}}"#
                ),
            ))
            .await
            .unwrap();
        assert_eq!(r_legacy_url.status(), StatusCode::BAD_REQUEST);

        // Unified queue cap rejects overflow upfront with 503 BEFORE decoding images!
        let (worker_q1, _rx_q1) = WorkerHandle::mock_for_test_with_limits(vision_cfg, 1);
        let held_slot = worker_q1.try_acquire_queue_slot().unwrap();
        let mut ctx_qfull = ctx.clone();
        ctx_qfull.worker = worker_q1;
        let app_qfull = build_router(ctx_qfull.clone());
        let r_qfull = app_qfull
            .oneshot(json_post(
                "/v1/chat/completions",
                r#"{"model":"loom-test","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://invalid.example/never-decoded.png"}}]}]}"#,
            ))
            .await
            .unwrap();
        // Fails fast with 503 Overloaded BEFORE even validating/decoding the image URL!
        assert_eq!(r_qfull.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(held_slot);

        ctx.hardware.shutdown();
    }
}
