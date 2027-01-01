//! Axum HTTP state, bounded concurrency limiter, and pre-handler security middleware
//! (anti-DNS-rebinding `Host` allowlist, explicit CORS, constant-time API key auth,
//! anti-CSRF `Content-Type` enforcement, and 64 MiB body ceiling).

use crate::config::RedactedSecret;
use crate::protocol::format_api_error_json;
use crate::protocol::responses::ResponseStore;
use crate::telemetry::{HardwareProbe, RuntimeStats, ServerRuntimeMeta};
use crate::vision::VisionAdmissionPool;
use crate::worker::WorkerHandle;
use axum::body::{Body, BodyDataStream};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Version};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Router;
use bytes::Bytes;
use futures_core::Stream;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use std::future::Future;
use std::io::ErrorKind;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::sync::{watch, Semaphore};

/// 64 MiB request body ceiling — accommodates 1M-token prompts while capping memory.
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Bounded timeout for reading HTTP/1.1 request headers (Slowloris protection).
pub const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
pub const BODY_READ_TIMEOUT: Duration = Duration::from_secs(120);
pub const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const OVERLOAD_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CONCURRENT_SHED_WRITERS: usize = 32;
const OVERLOAD_BODY: &str = r#"{"error":{"type":"server_error","message":"server at maximum concurrent connection capacity"}}"#;

const CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization, x-api-key, x-app, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, OpenAI-Beta, X-Client-Request-Id, X-Session-Affinity, X-Codex-Beta-Features, X-Codex-Window-Id, X-Codex-Turn-Metadata, Session-Id, Thread-Id, Originator, X-Stainless-Lang, X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, X-Stainless-Retry-Count, X-Stainless-Timeout, X-Stainless-Helper-Method, Accept, Cache-Control";
const CORS_ALLOW_METHODS: &str = "GET, HEAD, POST, DELETE, OPTIONS";

#[derive(Clone)]
pub struct ServerContext {
    pub worker: WorkerHandle,
    pub model_id: Arc<str>,
    pub api_key: Option<Arc<RedactedSecret>>,
    pub cors_allow_origins: Arc<[String]>,
    pub allowed_hosts: Arc<[String]>,
    pub limiter: ConnLimiter,
    pub started_at: u64,
    pub runtime_meta: Arc<ServerRuntimeMeta>,
    pub runtime_stats: RuntimeStats,
    pub hardware: HardwareProbe,
    pub response_store: ResponseStore,
    pub vision_pool: VisionAdmissionPool,
    pub shutdown_rx: watch::Receiver<bool>,
}

/// Bounded request concurrency counter with RAII permit release.
#[derive(Clone)]
pub struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
}

pub struct ConnPermit {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ConnLimiter {
    pub fn new(max: usize) -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            max: max.max(1),
        }
    }

    pub fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    pub fn max_connections(&self) -> usize {
        self.max
    }

    pub fn try_acquire(&self) -> Option<ConnPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnPermit {
                        active: Arc::clone(&self.active),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Wraps a streaming response body so `ConnPermit` stays held until the SSE stream ends or drops.
struct PermitBodyStream {
    inner: BodyDataStream,
    _permit: ConnPermit,
}

impl Stream for PermitBodyStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

pub fn build_allowed_hosts(bind_host: &str, extra_hosts: &[String]) -> Vec<String> {
    let mut hosts = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "::1".to_string(),
    ];
    let mut push_norm = |raw: &str| {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            return;
        }
        let h = if trimmed == "*" {
            "*".to_string()
        } else if let Some(rest) = trimmed.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                rest[..end].to_string()
            } else {
                return;
            }
        } else if trimmed.matches(':').count() == 1 {
            if let Some((host_part, port_part)) = trimmed.split_once(':') {
                if !port_part.is_empty() && port_part.bytes().all(|b| b.is_ascii_digit()) {
                    host_part.to_string()
                } else {
                    trimmed
                }
            } else {
                trimmed
            }
        } else {
            trimmed
        };
        if !h.is_empty() && h != "0.0.0.0" && h != "::" && !hosts.contains(&h) {
            hosts.push(h);
        }
    };
    push_norm(bind_host);
    for h in extra_hosts {
        push_norm(h);
    }
    hosts
}

/// Extract normalized lowercase hostname without `:port` from an HTTP `Host` header value.
pub fn extract_host_without_port(raw_host: &str) -> Option<String> {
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

/// Constant-time byte slice equality resistant to timing side channels.
pub fn constant_time_eq(provided: &[u8], expected: &[u8]) -> bool {
    let mut diff: u8 = u8::from(provided.len() != expected.len());
    for (i, &eb) in expected.iter().enumerate() {
        let pb = provided.get(i).copied().unwrap_or(0);
        diff |= std::hint::black_box(pb ^ eb);
    }
    std::hint::black_box(diff) == 0
}

fn is_host_allowed(req: &Request, allowed_hosts: &[String]) -> bool {
    let host_headers: Vec<&HeaderValue> = req.headers().get_all(header::HOST).iter().collect();
    if host_headers.len() > 1 {
        return false;
    }
    let raw_host = match host_headers.first() {
        Some(v) => match v.to_str() {
            Ok(s) => s,
            Err(_) => return false,
        },
        None => {
            if let Some(auth) = req.uri().authority() {
                auth.as_str()
            } else {
                return req.version() == Version::HTTP_10;
            }
        }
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

fn has_json_content_type(headers: &HeaderMap) -> bool {
    let Some(ct) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let media_type = ct.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case("application/json")
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let auth = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    let (scheme, token) = auth.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") {
        let t = token.trim();
        if !t.is_empty() {
            return Some(t);
        }
    }
    None
}

fn x_api_key(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("x-api-key")?
        .to_str()
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn verify_api_key(headers: &HeaderMap, ctx: &ServerContext) -> bool {
    let Some(expected) = ctx.api_key.as_deref() else {
        return true;
    };
    let exp_bytes = expected.as_str().as_bytes();
    let bearer_ok =
        bearer_token(headers).is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    let xkey_ok = x_api_key(headers).is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp_bytes));
    bearer_ok || xkey_ok
}

/// Route-scoped middleware enforcing API key authentication on protected route groups.
pub async fn require_auth_middleware(
    State(ctx): State<ServerContext>,
    req: Request,
    next: Next,
) -> Response {
    if !verify_api_key(req.headers(), &ctx) {
        return api_error_response(
            req.uri().path(),
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid or missing API key (Authorization: Bearer or x-api-key)",
        );
    }
    next.run(req).await
}

/// Route-scoped middleware enforcing `Content-Type: application/json` and
/// fast-path `Content-Length <= MAX_BODY_BYTES` on JSON POST routes.
pub async fn require_json_content_type_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::POST {
        if !has_json_content_type(req.headers()) {
            return api_error_response(
                req.uri().path(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                "Content-Type must be application/json",
            );
        }
        if let Some(cl) = req
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            if cl > MAX_BODY_BYTES as u64 {
                return api_error_response(
                    req.uri().path(),
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "invalid_request_error",
                    &format!(
                        "request payload exceeds {} MiB limit",
                        MAX_BODY_BYTES / (1024 * 1024)
                    ),
                );
            }
        }
    }
    next.run(req).await
}

fn apply_cors_headers(
    headers: &mut HeaderMap,
    cors_origin: Option<&str>,
    include_methods_without_origin: bool,
) {
    if let Some(orig) = cors_origin {
        if let Ok(val) = HeaderValue::from_str(orig) {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
        }
        if orig != "*" {
            headers.append(header::VARY, HeaderValue::from_static("Origin"));
        }
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(CORS_ALLOW_HEADERS),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static(CORS_ALLOW_METHODS),
        );
    } else if include_methods_without_origin {
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(CORS_ALLOW_HEADERS),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static(CORS_ALLOW_METHODS),
        );
    }
}

pub fn json_response(status: StatusCode, body: String) -> Response {
    (
        status,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        body,
    )
        .into_response()
}

pub fn api_error_response(
    path: &str,
    status: StatusCode,
    err_type: &str,
    message: &str,
) -> Response {
    json_response(status, format_api_error_json(path, err_type, message))
}

pub fn sse_headers() -> [(HeaderName, HeaderValue); 3] {
    [
        (
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        ),
        (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        ),
    ]
}

/// Top-level Axum middleware enforcing Host allowlist, CORS, and bounded concurrency
/// (exempting liveness probes and observability routes so monitoring remains responsive under load).
pub async fn security_middleware(
    State(ctx): State<ServerContext>,
    req: Request,
    next: Next,
) -> Response {
    // Authentication and Host checks can reject a probe before its handler runs.
    let is_benchinfo = req.uri().path() == "/benchinfo";
    let mut response = checked_request(ctx, req, next).await;
    if is_benchinfo {
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    response
}

async fn checked_request(ctx: ServerContext, req: Request, next: Next) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let cors_origin = match req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
    {
        Some(orig) => {
            let matched = resolve_cors_origin(orig, &ctx.cors_allow_origins);
            if method == Method::OPTIONS && matched.is_none() {
                return api_error_response(
                    &path,
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "CORS origin not allowed (configure --cors-allow-origin)",
                );
            }
            matched
        }
        None => None,
    };

    if !is_host_allowed(&req, &ctx.allowed_hosts) {
        let mut resp = api_error_response(
            &path,
            StatusCode::FORBIDDEN,
            "permission_error",
            "disallowed or missing Host header",
        );
        apply_cors_headers(resp.headers_mut(), cors_origin.as_deref(), false);
        return resp;
    }

    let is_probe_or_observability = matches!(
        path.as_str(),
        "/" | "/health"
            | "/benchinfo"
            | "/metrics"
            | "/system"
            | "/v1/system"
            | "/hardware"
            | "/v1/hardware"
    );
    let permit = if is_probe_or_observability {
        None
    } else {
        let Some(p) = ctx.limiter.try_acquire() else {
            let err_type = if path.starts_with("/v1/messages") {
                "overloaded_error"
            } else {
                "server_error"
            };
            let mut resp = api_error_response(
                &path,
                StatusCode::SERVICE_UNAVAILABLE,
                err_type,
                "server at maximum concurrent connection capacity",
            );
            apply_cors_headers(resp.headers_mut(), cors_origin.as_deref(), false);
            return resp;
        };
        Some(p)
    };

    if method == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        resp.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain"));
        apply_cors_headers(resp.headers_mut(), cors_origin.as_deref(), true);
        return resp;
    }

    let mut resp = next.run(req).await;
    apply_cors_headers(resp.headers_mut(), cors_origin.as_deref(), false);

    let status = resp.status();
    let is_sse = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));

    tracing::debug!(
        method = %method,
        path = %path,
        status = status.as_u16(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        sse = is_sse,
        "http request handled"
    );

    match (is_sse, permit) {
        (true, Some(permit)) => {
            let (parts, body) = resp.into_parts();
            let guarded = Body::from_stream(PermitBodyStream {
                inner: body.into_data_stream(),
                _permit: permit,
            });
            Response::from_parts(parts, guarded)
        }
        (_, permit) => {
            drop(permit);
            resp
        }
    }
}

fn is_transient_accept_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted | ErrorKind::BrokenPipe
    )
}

async fn wait_for_conn_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    let _ = rx.wait_for(|&v| v).await;
}

/// Serve HTTP/1.1 requests on `listener` with Slowloris header-read timeouts
/// (`HEADER_READ_TIMEOUT`) and an accept-layer TCP connection semaphore capped
/// at `max_connections` (shedding excess sockets with a bounded non-blocking `503`).
pub async fn serve_http1<F>(
    listener: TcpListener,
    app: Router,
    max_connections: usize,
    shutdown: F,
) -> std::io::Result<()>
where
    F: Future<Output = ()> + Send,
{
    serve_http1_with_timeouts(
        listener,
        app,
        max_connections,
        HEADER_READ_TIMEOUT,
        shutdown,
    )
    .await
}

/// Serve HTTP/1.1 requests with an explicit `header_read_timeout` (used by
/// [`serve_http1`] and Slowloris TCP integration tests).
pub async fn serve_http1_with_timeouts<F>(
    listener: TcpListener,
    app: Router,
    max_connections: usize,
    header_read_timeout: Duration,
    shutdown: F,
) -> std::io::Result<()>
where
    F: Future<Output = ()> + Send,
{
    let cap = max_connections.max(1);
    let tcp_sem = Arc::new(Semaphore::new(cap));
    let shed_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_SHED_WRITERS));
    let (conn_shutdown_tx, conn_shutdown_rx) = watch::channel(false);
    tokio::pin!(shutdown);

    loop {
        let stream = tokio::select! {
            biased;
            () = &mut shutdown => break,
            res = listener.accept() => match res {
                Ok((stream, _peer)) => stream,
                Err(err) => {
                    if !is_transient_accept_error(&err) {
                        tracing::warn!(error = %err, "TCP accept error; backing off briefly");
                        tokio::select! {
                            biased;
                            () = &mut shutdown => break,
                            () = tokio::time::sleep(Duration::from_millis(50)) => {}
                        }
                    }
                    continue;
                }
            }
        };

        let _ = stream.set_nodelay(true);
        let Ok(permit) = Arc::clone(&tcp_sem).try_acquire_owned() else {
            if let Ok(shed_permit) = Arc::clone(&shed_sem).try_acquire_owned() {
                tokio::spawn(async move {
                    let _shed_permit = shed_permit;
                    let mut stream = stream;
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                        OVERLOAD_BODY.len(),
                        OVERLOAD_BODY
                    );
                    let _ = tokio::time::timeout(
                        OVERLOAD_WRITE_TIMEOUT,
                        stream.write_all(resp.as_bytes()),
                    )
                    .await;
                    let _ = tokio::time::timeout(OVERLOAD_WRITE_TIMEOUT, stream.shutdown()).await;
                });
            }
            continue;
        };

        let app_clone = app.clone();
        let mut conn_rx = conn_shutdown_rx.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let mut builder = http1::Builder::new();
            builder
                .timer(TokioTimer::new())
                .header_read_timeout(header_read_timeout);
            let io = TokioIo::new(stream);
            let svc = TowerToHyperService::new(app_clone);
            let conn = builder.serve_connection(io, svc);
            tokio::pin!(conn);
            tokio::select! {
                res = conn.as_mut() => {
                    if let Err(err) = res {
                        tracing::debug!(error = %err, "HTTP/1.1 connection ended with error");
                    }
                }
                () = wait_for_conn_shutdown(&mut conn_rx) => {
                    conn.as_mut().graceful_shutdown();
                    if let Err(err) = conn.await {
                        tracing::debug!(error = %err, "HTTP/1.1 connection ended during shutdown");
                    }
                }
            }
        });
    }

    let _ = conn_shutdown_tx.send(true);
    let drain_permits = u32::try_from(cap).unwrap_or(u32::MAX);
    let _ = tcp_sem.acquire_many(drain_permits).await;
    Ok(())
}
