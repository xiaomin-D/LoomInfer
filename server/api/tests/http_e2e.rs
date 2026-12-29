//! End-to-end HTTP integration tests for `loom-server` Axum router, security middleware,
//! strict JSON validation, and OpenAI / Responses / Anthropic / Observability protocols.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use loom_ffi::EngineInitConfig;
use loom_server::config::RedactedSecret;
use loom_server::http::{
    build_allowed_hosts, constant_time_eq, serve_http1, serve_http1_with_timeouts, ConnLimiter,
    ServerContext, MAX_BODY_BYTES,
};
use loom_server::protocol::responses::ResponseStore;
use loom_server::protocol::unix_timestamp_secs;
use loom_server::routes::build_router;
use loom_server::telemetry::{HardwareProbe, RuntimeStats, ServerRuntimeMeta};
use loom_server::vision::VisionAdmissionPool;
use loom_server::worker::spawn_engine_worker;
use loom_tokenizer::Tokenizer;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch, Mutex, MutexGuard};
use tower::ServiceExt;

/// Serialize tests that boot a real C++ `LoomEngine` singleton (only 1 live engine per process).
async fn engine_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().await
}

struct TestServer {
    app: axum::Router,
    worker: loom_server::worker::WorkerHandle,
    hardware: HardwareProbe,
    worker_join: Option<std::thread::JoinHandle<()>>,
    _shutdown_tx: watch::Sender<bool>,
}

impl TestServer {
    fn boot(api_key: Option<&str>, cors_origins: Vec<String>) -> Self {
        Self::boot_with_init(
            EngineInitConfig {
                dummy_weights: true,
                ..EngineInitConfig::default()
            },
            api_key,
            cors_origins,
            16,
        )
    }

    fn boot_with_init(
        init: EngineInitConfig,
        api_key: Option<&str>,
        cors_origins: Vec<String>,
        max_connections: usize,
    ) -> Self {
        let tok = Arc::new(Tokenizer::dummy());
        let (worker, join) =
            spawn_engine_worker(init, tok, Some(0), 2048, 0).expect("spawn worker");
        let hardware = HardwareProbe::new(0, "");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let eff = worker.effective_config();
        let runtime_meta = Arc::new(ServerRuntimeMeta {
            model_dir: String::new(),
            device_id: eff.device_id,
            effective_draft_k: worker.effective_draft_k(),
            draft_mode: "fixed",
            prefill_chunk_size: 2048,
            dense_quant: eff.dense_quant_str(),
            vram_budget_gib: eff.vram_budget_gib_opt(),
            ram_budget_gib: eff.ram_budget_gib_opt(),
            cpu_cores_cfg: eff.cpu_compute_cores,
        });
        let ctx = ServerContext {
            worker: worker.clone(),
            model_id: Arc::from("loom-dummy"),
            api_key: api_key.map(|k| Arc::new(RedactedSecret::parse(k).expect("test key"))),
            cors_allow_origins: Arc::from(cors_origins),
            allowed_hosts: Arc::from(build_allowed_hosts("127.0.0.1", &[])),
            limiter: ConnLimiter::new(max_connections),
            started_at: unix_timestamp_secs(),
            runtime_meta,
            runtime_stats: RuntimeStats::new(),
            hardware: hardware.clone(),
            response_store: ResponseStore::new(),
            vision_pool: VisionAdmissionPool::default(),
            shutdown_rx,
        };
        Self {
            app: build_router(ctx),
            worker,
            hardware,
            worker_join: Some(join),
            _shutdown_tx: shutdown_tx,
        }
    }

    async fn start_tcp(
        &self,
        max_connections: usize,
        header_read_timeout: Option<Duration>,
    ) -> (
        SocketAddr,
        oneshot::Sender<()>,
        tokio::task::JoinHandle<std::io::Result<()>>,
    ) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let app = self.app.clone();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let shutdown = async move {
                let _ = stop_rx.await;
            };
            match header_read_timeout {
                Some(t) => {
                    serve_http1_with_timeouts(listener, app, max_connections, t, shutdown).await
                }
                None => serve_http1(listener, app, max_connections, shutdown).await,
            }
        });
        (addr, stop_tx, handle)
    }

    async fn send(&self, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, String) {
        let resp = self.app.clone().oneshot(req).await.expect("oneshot");
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        (
            status,
            headers,
            String::from_utf8_lossy(&bytes).into_owned(),
        )
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.hardware.shutdown();
        self.worker.shutdown();
        if let Some(h) = self.worker_join.take() {
            let _ = h.join();
        }
    }
}

fn raw_json_post(path: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn typed_json_post<T: Serialize>(path: &str, payload: &T) -> Request<Body> {
    let body = serde_json::to_string(payload).unwrap();
    raw_json_post(path, &body)
}

fn get_req(path: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(path)
        .header(header::HOST, "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap()
}

#[derive(Deserialize)]
struct ErrorInner {
    message: String,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ErrorInner,
}

#[derive(Deserialize)]
struct ChatLogprobsResp {
    content: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
struct ChatChoiceResp {
    logprobs: Option<ChatLogprobsResp>,
}

#[derive(Deserialize)]
struct ChatCompletionResp {
    object: String,
    choices: Vec<ChatChoiceResp>,
}

#[derive(Deserialize)]
struct ResponsesResp {
    id: String,
    #[serde(default)]
    previous_response_id: Option<String>,
}

#[derive(Deserialize)]
struct CountTokensResp {
    input_tokens: u64,
}

#[derive(Deserialize)]
struct MetricsResp {
    vram_total_bytes: u64,
}

#[derive(Deserialize)]
struct SystemServingResp {
    recent_requests: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
struct SystemFrameworkResp {
    serving: SystemServingResp,
}

#[derive(Deserialize)]
struct SystemResp {
    framework: SystemFrameworkResp,
}

#[derive(Deserialize)]
struct HardwareResp {
    os: String,
}

#[derive(Serialize)]
struct ResponsesFollowUpReq<'a> {
    model: &'a str,
    previous_response_id: &'a str,
    input: &'a str,
    max_output_tokens: u64,
    temperature: f32,
    stream: bool,
}

#[tokio::test]
async fn security_middleware_host_cors_auth_csrf_and_methods() {
    let _guard = engine_test_lock().await;
    let srv = TestServer::boot(
        Some("secret-key"),
        vec!["http://localhost:5173".to_string()],
    );

    let bad_host = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::HOST, "evil.example.com")
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = srv.send(bad_host).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    let (st, _, _) = srv.send(get_req("/")).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _, _) = srv.send(get_req("/health")).await;
    assert_eq!(st, StatusCode::OK);

    let post_root = Request::builder()
        .method(Method::POST)
        .uri("/")
        .header(header::HOST, "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap();
    let (st, _, body) = srv.send(post_root).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    let err: ErrorEnvelope = serde_json::from_str(&body).unwrap();
    assert!(!err.error.message.is_empty());

    let (st, _, _) = srv.send(get_req("/v1/models")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _, _) = srv.send(get_req("/metrics")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _, _) = srv.send(get_req("/system")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let auth_models = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::AUTHORIZATION, "Bearer secret-key")
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = srv.send(auth_models).await;
    assert_eq!(st, StatusCode::OK);

    let bad_cors = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::ORIGIN, "http://evil.local")
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = srv.send(bad_cors).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    let ok_cors = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::ORIGIN, "http://localhost:5173")
        .body(Body::empty())
        .unwrap();
    let (st, hdrs, _) = srv.send(ok_cors).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    assert_eq!(
        hdrs.get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:5173")
    );

    let no_ct = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::AUTHORIZATION, "Bearer secret-key")
        .header(header::CONTENT_TYPE, "text/plain")
        .body(Body::from("{}"))
        .unwrap();
    let (st, _, _) = srv.send(no_ct).await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn strict_json_validation_and_all_protocols_e2e() {
    let _guard = engine_test_lock().await;
    let srv = TestServer::boot(None, vec![]);

    for bad_body in [
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1.9}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"stream":"true"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"n":-1}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
    ] {
        let (st, _, _) = srv
            .send(raw_json_post("/v1/chat/completions", bad_body))
            .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 for {bad_body}");
    }

    let (st, _, body) = srv
        .send(raw_json_post(
            "/v1/chat/completions",
            r#"{"model":"loom-dummy","messages":[{"role":"user","content":"Hello"}],"max_tokens":4,"temperature":0.5,"seed":9007199254740995,"logprobs":true,"top_logprobs":2,"stream":false}"#,
        ))
        .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let parsed: ChatCompletionResp = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed.object, "chat.completion");
    let lp = parsed.choices[0]
        .logprobs
        .as_ref()
        .expect("logprobs present");
    assert!(!lp.content.is_empty());

    let (st, _, body) = srv
        .send(raw_json_post(
            "/v1/responses",
            r#"{"model":"loom-dummy","input":"Hello","max_output_tokens":4,"temperature":0.0,"store":true,"stream":false}"#,
        ))
        .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let r1: ResponsesResp = serde_json::from_str(&body).unwrap();
    assert!(r1.id.starts_with("resp_") && r1.id.len() == 37);

    let (st, _, _) = srv.send(get_req(&format!("/v1/responses/{}", r1.id))).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, body2) = srv
        .send(typed_json_post(
            "/v1/responses",
            &ResponsesFollowUpReq {
                model: "loom-dummy",
                previous_response_id: &r1.id,
                input: "Follow up",
                max_output_tokens: 4,
                temperature: 0.0,
                stream: false,
            },
        ))
        .await;
    assert_eq!(st, StatusCode::OK, "body2={body2}");
    let r2: ResponsesResp = serde_json::from_str(&body2).unwrap();
    assert_eq!(r2.previous_response_id.as_deref(), Some(r1.id.as_str()));

    let del_req = Request::builder()
        .method(Method::DELETE)
        .uri(format!("/v1/responses/{}", r1.id))
        .header(header::HOST, "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = srv.send(del_req).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, _) = srv.send(get_req(&format!("/v1/responses/{}", r1.id))).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let (st, _, ct_body) = srv
        .send(raw_json_post(
            "/v1/messages/count_tokens",
            r#"{"model":"loom-dummy","messages":[{"role":"user","content":"Hi"}]}"#,
        ))
        .await;
    assert_eq!(st, StatusCode::OK, "ct={ct_body}");
    let ct: CountTokensResp = serde_json::from_str(&ct_body).unwrap();
    assert!(ct.input_tokens > 0);

    let (st, _, msg_body) = srv
        .send(raw_json_post(
            "/v1/messages",
            r#"{"model":"loom-dummy","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0,"stream":true}"#,
        ))
        .await;
    assert_eq!(st, StatusCode::OK, "msg={msg_body}");
    assert!(msg_body.contains("event: message_start"));
    assert!(msg_body.contains("event: message_stop"));

    let (st, _, m_json) = srv.send(get_req("/metrics")).await;
    assert_eq!(st, StatusCode::OK);
    let mj: MetricsResp = serde_json::from_str(&m_json).unwrap();
    let _ = mj.vram_total_bytes;

    let (st, _, m_prom) = srv.send(get_req("/metrics?format=prometheus")).await;
    assert_eq!(st, StatusCode::OK);
    assert!(m_prom.contains("loom_vram_total_bytes"));

    let (st, _, sys_json) = srv.send(get_req("/system")).await;
    assert_eq!(st, StatusCode::OK);
    let sj: SystemResp = serde_json::from_str(&sys_json).unwrap();
    assert!(sj.framework.serving.recent_requests.len() >= 4);

    let (st, _, hw_json) = srv.send(get_req("/hardware")).await;
    assert_eq!(st, StatusCode::OK);
    let hw: HardwareResp = serde_json::from_str(&hw_json).unwrap();
    assert!(!hw.os.is_empty());
}

async fn read_http_response_until_eof(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut buf)).await;
    String::from_utf8_lossy(&buf).into_owned()
}

async fn read_one_http_response_on_keepalive(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut tmp))
            .await
            .expect("read header timeout")
            .expect("read header");
        assert!(n > 0, "unexpected EOF while reading headers");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let content_len: usize = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut tmp))
            .await
            .expect("read body timeout")
            .expect("read body");
        assert!(n > 0, "unexpected EOF while reading body");
        buf.extend_from_slice(&tmp[..n]);
    }
    String::from_utf8_lossy(&buf[..header_end + content_len]).into_owned()
}

#[test]
fn constant_time_eq_handles_equal_differing_and_mismatched_lengths() {
    assert!(constant_time_eq(b"secret-key", b"secret-key"));
    assert!(constant_time_eq(b"", b""));
    assert!(!constant_time_eq(b"secret-key", b"secret-kez"));
    assert!(!constant_time_eq(b"secret", b"secret-key"));
    assert!(!constant_time_eq(b"secret-key", b"secret"));
}

#[tokio::test]
async fn root_service_info_unknown_routes_hardware_auth_and_dead_worker_health() {
    let _guard = engine_test_lock().await;
    let srv = TestServer::boot(Some("top-secret"), vec![]);

    let (st, _, root_body) = srv.send(get_req("/")).await;
    assert_eq!(st, StatusCode::OK);
    let root_val: serde_json::Value = serde_json::from_str(&root_body).unwrap();
    assert_eq!(root_val["name"], "LoomInfer");
    assert_eq!(root_val["status"], "ok");

    let (st, _, nf_body) = srv.send(get_req("/v1/does-not-exist")).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let err: ErrorEnvelope = serde_json::from_str(&nf_body).unwrap();
    assert!(err.error.message.contains("/v1/does-not-exist"));

    // /hardware and /v1/hardware enforce API key authentication.
    let (st, _, _) = srv.send(get_req("/hardware")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _, _) = srv.send(get_req("/v1/hardware")).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let authed_hw = Request::builder()
        .method(Method::GET)
        .uri("/v1/hardware")
        .header(header::HOST, "127.0.0.1:8080")
        .header("x-api-key", "top-secret")
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = srv.send(authed_hw).await;
    assert_eq!(st, StatusCode::OK);

    // Once the engine worker stops, /health MUST report 503 Service Unavailable.
    srv.worker.shutdown();
    let deadline = Instant::now() + Duration::from_secs(3);
    while srv.worker.is_alive() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (st, _, _) = srv.send(get_req("/health")).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn real_tcp_keepalive_chunked_expect_100_continue_prebody_auth_and_413() {
    let _guard = engine_test_lock().await;
    let srv = TestServer::boot(Some("tcp-secret"), vec![]);
    let (addr, stop_tx, handle) = srv.start_tcp(16, None).await;

    // 1. Keep-alive: send two requests over the SAME TCP socket.
    {
        let mut sock = TcpStream::connect(addr).await.expect("connect");
        let req1 =
            format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: keep-alive\r\n\r\n");
        sock.write_all(req1.as_bytes()).await.unwrap();
        let resp1 = read_one_http_response_on_keepalive(&mut sock).await;
        assert!(resp1.starts_with("HTTP/1.1 200 OK"), "resp1={resp1}");

        // Second request on same socket: chunked POST with auth.
        let json = r#"{"model":"loom-dummy","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":false}"#;
        let chunk_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer tcp-secret\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            json.len(),
            json
        );
        sock.write_all(chunk_req.as_bytes()).await.unwrap();
        let resp2 = read_http_response_until_eof(&mut sock).await;
        assert!(resp2.starts_with("HTTP/1.1 200 OK"), "resp2={resp2}");
        assert!(resp2.contains("chat.completion"), "resp2={resp2}");
    }

    // 2. Real TCP Expect: 100-continue with missing API key MUST reject 401 BEFORE
    //    sending `100 Continue` and without requiring the client to send the body.
    {
        let mut sock = TcpStream::connect(addr).await.expect("connect");
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 1024\r\nConnection: close\r\n\r\n"
        );
        sock.write_all(req.as_bytes()).await.unwrap();
        let resp = read_http_response_until_eof(&mut sock).await;
        assert!(
            !resp.contains("100 Continue"),
            "must NOT send 100 Continue for unauthenticated request: {resp}"
        );
        assert!(resp.starts_with("HTTP/1.1 401"), "resp={resp}");
    }

    // 3. Real TCP payload exceeding 64 MiB MUST return 413 Payload Too Large.
    {
        let mut sock = TcpStream::connect(addr).await.expect("connect");
        let oversized = MAX_BODY_BYTES + 1;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer tcp-secret\r\nContent-Type: application/json\r\nContent-Length: {oversized}\r\nConnection: close\r\n\r\n{{"
        );
        sock.write_all(req.as_bytes()).await.unwrap();
        let resp = read_http_response_until_eof(&mut sock).await;
        assert!(
            resp.starts_with("HTTP/1.1 413"),
            "expected 413, got: {resp}"
        );
    }

    // 4. Real TCP SSE streaming over live HTTP/1.1.
    {
        let mut sock = TcpStream::connect(addr).await.expect("connect");
        let json = r#"{"model":"loom-dummy","messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"stream":true}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer tcp-secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json.len(),
            json
        );
        sock.write_all(req.as_bytes()).await.unwrap();
        let resp = read_http_response_until_eof(&mut sock).await;
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "sse resp={resp}");
        assert!(resp.contains("text/event-stream"), "sse resp={resp}");
        assert!(resp.contains("data: [DONE]"), "sse resp={resp}");
    }

    let _ = stop_tx.send(());
    let _ = tokio::time::timeout(Duration::from_secs(3), handle).await;
}

#[tokio::test]
async fn real_tcp_slowloris_header_timeout_and_accept_connection_cap() {
    let _guard = engine_test_lock().await;
    let srv = TestServer::boot_with_init(
        EngineInitConfig {
            dummy_weights: true,
            ..EngineInitConfig::default()
        },
        None,
        vec![],
        2,
    );
    let (addr, stop_tx, handle) = srv.start_tcp(2, Some(Duration::from_millis(200))).await;

    // 1. Slowloris: open TCP connection and send partial headers without `\r\n\r\n`.
    //    Server must close the socket within header_read_timeout (~200ms).
    {
        let mut slow = TcpStream::connect(addr).await.expect("connect");
        slow.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1")
            .await
            .unwrap();
        let t0 = Instant::now();
        let mut buf = [0u8; 256];
        let n = tokio::time::timeout(Duration::from_secs(2), slow.read(&mut buf))
            .await
            .expect("slowloris connection must be closed promptly")
            .expect("read");
        assert_eq!(n, 0, "expected EOF after header_read_timeout");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "slowloris close took {:?}",
            t0.elapsed()
        );
    }

    // 2. TCP accept semaphore: hold 2 raw half-open sockets (before headers are parsed!).
    //    A 3rd socket must be shed immediately with 503 Service Unavailable.
    {
        let mut h1 = TcpStream::connect(addr).await.expect("connect h1");
        let mut h2 = TcpStream::connect(addr).await.expect("connect h2");
        // Send 1 byte on each so accept() has completed and permits are held.
        h1.write_all(b"G").await.unwrap();
        h2.write_all(b"G").await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;

        let mut third = TcpStream::connect(addr).await.expect("connect third");
        let resp3 = read_http_response_until_eof(&mut third).await;
        assert!(
            resp3.starts_with("HTTP/1.1 503 Service Unavailable"),
            "expected immediate 503 at TCP accept cap, got: {resp3}"
        );
        drop(h1);
        drop(h2);
        tokio::time::sleep(Duration::from_millis(40)).await;

        // After slots free up, a normal request succeeds with 200 OK.
        let mut fourth = TcpStream::connect(addr).await.expect("connect fourth");
        let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        fourth.write_all(req.as_bytes()).await.unwrap();
        let resp4 = read_http_response_until_eof(&mut fourth).await;
        assert!(resp4.starts_with("HTTP/1.1 200 OK"), "resp4={resp4}");
    }

    let _ = stop_tx.send(());
    let _ = tokio::time::timeout(Duration::from_secs(3), handle).await;
}

#[tokio::test]
async fn system_endpoint_reports_effective_toml_config() {
    let _guard = engine_test_lock().await;
    let toml_path = std::env::temp_dir().join(format!(
        "loom_e2e_toml_{}_{}.toml",
        std::process::id(),
        unix_timestamp_secs()
    ));
    std::fs::write(
        &toml_path,
        "[engine]\ncpu_compute_cores = 2\n\n[qwen4]\ndense_quant = \"fp8\"\n",
    )
    .expect("write temp loom.toml");

    let srv = TestServer::boot_with_init(
        EngineInitConfig {
            dummy_weights: true,
            config_toml_path: Some(toml_path.to_string_lossy().into_owned()),
            ..EngineInitConfig::default()
        },
        None,
        vec![],
        16,
    );

    let (st, _, sys_body) = srv.send(get_req("/system")).await;
    assert_eq!(st, StatusCode::OK, "body={sys_body}");
    let val: serde_json::Value = serde_json::from_str(&sys_body).unwrap();
    assert_eq!(val["framework"]["dense_quant"], "fp8");
    assert_eq!(val["framework"]["cpu_cores_cfg"], 2);

    let _ = std::fs::remove_file(&toml_path);
}
