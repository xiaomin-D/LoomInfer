//! `loom-server`: Pure-Rust, zero-dependency HTTP/1.1 + Keep-Alive + SSE Streaming Server
//! supporting OpenAI (`/v1/completions`, `/v1/chat/completions`, `/v1/responses`) and
//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), backed directly by
//! `libloom_runner` (`loom-ffi`), `loom-tokenizer`, and `loom-scheduler`.

mod anthropic;
mod cli;
mod http;
mod openai;
mod responses;
mod routes;
mod telemetry;
mod worker;

use cli::{
    load_tokenizer, parse_cli_args, print_usage, resolve_served_model_id, validate_cli_paths,
};
use http::HttpConn;
use loom_ffi::EngineInitConfig;
use openai::unix_timestamp_secs;
use responses::ResponseStore;
use routes::handle_connection;
use std::env;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use telemetry::{HardwareProbe, RuntimeStats, ServerRuntimeMeta};
use worker::{spawn_engine_worker, WorkerHandle};

pub(crate) static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
pub(crate) static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

const HEADER_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const HEADER_IDLE_TIMEOUT_PRESSURE: Duration = Duration::from_secs(3);
pub(crate) const BODY_READ_TIMEOUT: Duration = Duration::from_secs(600);
pub(crate) const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

#[cfg(unix)]
mod signals {
    use super::SHUTDOWN_REQUESTED;
    use std::os::raw::c_int;
    use std::sync::atomic::Ordering;

    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;
    const SIGPIPE: c_int = 13;
    const SIG_IGN: usize = 1;

    extern "C" {
        fn signal(sig: c_int, handler: usize) -> usize;
    }

    extern "C" fn handle_shutdown_signal(_sig: c_int) {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
    }

    pub fn install() {
        unsafe {
            signal(SIGINT, handle_shutdown_signal as *const () as usize);
            signal(SIGTERM, handle_shutdown_signal as *const () as usize);
            // Ignore SIGPIPE so dropped SSE clients return EPIPE instead of killing the server.
            signal(SIGPIPE, SIG_IGN);
        }
    }
}

#[cfg(windows)]
mod signals {
    use super::SHUTDOWN_REQUESTED;
    use std::sync::atomic::Ordering;

    type HandlerRoutine = extern "system" fn(u32) -> i32;

    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<HandlerRoutine>, add: i32) -> i32;
    }

    extern "system" fn handle_console_ctrl(_ctrl_type: u32) -> i32 {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
        1
    }

    pub fn install() {
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(handle_console_ctrl), 1);
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod signals {
    pub fn install() {}
}

#[derive(Clone)]
pub(crate) struct ServerContext {
    pub(crate) worker: WorkerHandle,
    pub(crate) model_id: Arc<String>,
    pub(crate) api_key: Option<Arc<String>>,
    pub(crate) cors_allow_origins: Arc<Vec<String>>,
    pub(crate) allowed_hosts: Arc<Vec<String>>,
    pub(crate) limiter: ConnLimiter,
    pub(crate) started_at: u64,
    pub(crate) runtime_meta: Arc<ServerRuntimeMeta>,
    pub(crate) runtime_stats: RuntimeStats,
    pub(crate) hardware: HardwareProbe,
    pub(crate) response_store: ResponseStore,
}

pub(crate) fn build_allowed_hosts(bind_host: &str, extra_hosts: &[String]) -> Vec<String> {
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

/// Bounded connection concurrency counter with RAII permit release & Slowloris pressure shedding.
#[derive(Clone)]
pub(crate) struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
}

pub(crate) struct ConnPermit {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            max: max.max(1),
        }
    }

    pub(crate) fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn max_connections(&self) -> usize {
        self.max
    }

    /// Shorten idle Keep-Alive header timeout when active connections exceed 75% of capacity
    /// to prevent Slowloris starvation.
    pub(crate) fn idle_header_timeout(&self) -> Duration {
        let active = self.active_count();
        if active.saturating_mul(4) > self.max.saturating_mul(3) {
            HEADER_IDLE_TIMEOUT_PRESSURE
        } else {
            HEADER_IDLE_TIMEOUT
        }
    }

    /// Shed persistent Keep-Alive connections under severe saturation (>= 90% of `max_conns`).
    pub(crate) fn allow_keep_alive(&self) -> bool {
        let active = self.active_count();
        !(self.max >= 4 && active.saturating_mul(10) >= self.max.saturating_mul(9))
    }

    fn try_acquire(&self) -> Option<ConnPermit> {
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

/// Wake a blocking `TcpListener::accept()` portably across Linux, macOS, and Windows.
fn wakeup_addr_for(bound: SocketAddr) -> SocketAddr {
    match bound {
        SocketAddr::V4(v4) if v4.ip().is_unspecified() => {
            SocketAddr::from(([127, 0, 0, 1], v4.port()))
        }
        SocketAddr::V6(v6) if v6.ip().is_unspecified() => {
            SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], v6.port()))
        }
        other => other,
    }
}

fn spawn_shutdown_waker(
    bound_addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
) -> std::io::Result<thread::JoinHandle<()>> {
    let wake_target = wakeup_addr_for(bound_addr);
    thread::Builder::new()
        .name("loom-shutdown-waker".to_string())
        .spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                    let _ = TcpStream::connect_timeout(&wake_target, Duration::from_millis(200));
                    return;
                }
                thread::sleep(Duration::from_millis(25));
            }
        })
}

fn build_runtime_meta(
    cli: &cli::CliConfig,
    caps: &loom_ffi::LoomModelCapabilities,
    effective: &loom_ffi::LoomEffectiveConfig,
) -> ServerRuntimeMeta {
    let effective_draft_k = match cli.draft_k {
        Some(k) => k.min(caps.max_draft_k),
        None => caps.max_draft_k,
    };
    let draft_mode = if cli.draft_k.is_none() {
        "auto"
    } else {
        "fixed"
    };
    ServerRuntimeMeta {
        model_dir: cli.model_dir.clone(),
        device_id: effective.device_id,
        effective_draft_k,
        draft_mode,
        prefill_chunk_size: cli.prefill_chunk_size,
        dense_quant: effective.dense_quant_str(),
        vram_budget_gib: effective.vram_budget_gib_opt(),
        ram_budget_gib: effective.ram_budget_gib_opt(),
        cpu_cores_cfg: effective.cpu_compute_cores,
    }
}

fn main() {
    signals::install();

    let args: Vec<String> = env::args().collect();
    let cli = match parse_cli_args(&args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("[loom-server] argument error: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    if let Err(msg) = validate_cli_paths(&cli) {
        eprintln!("[loom-server] {msg}");
        process::exit(1);
    }

    let tokenizer = match load_tokenizer(&cli) {
        Ok(t) => Arc::new(t),
        Err(msg) => {
            eprintln!("[loom-server] {msg}");
            process::exit(1);
        }
    };

    // Apply optional CLI engine knobs cleanly before spawning the worker thread (single-threaded here).
    if let Some(ref q) = cli.dense_quant {
        env::set_var("LOOM_QWEN4_DENSE_QUANT", q);
    }
    if let Some(ref d) = cli.dflash2_dir {
        env::set_var("LOOM_DFLASH2_DIR", d);
    }
    if cli.no_warmup {
        env::set_var("LOOM_AUTO_WARMUP", "0");
    }
    if let Some(v) = cli.vram_budget_gib {
        env::set_var("LOOM_VRAM_BUDGET_GIB", format!("{v}"));
    }
    if let Some(r) = cli.ram_budget_gib {
        env::set_var("LOOM_RAM_BUDGET_GIB", format!("{r}"));
    }
    if let Some(dev) = cli.device_id {
        // Explicit CLI --device (including --device 0) strictly overrides Env & TOML!
        env::set_var("LOOM_CUDA_DEVICE", format!("{dev}"));
    }

    let model_id = resolve_served_model_id(&cli);
    let init_cfg = EngineInitConfig {
        hf_model_dir: cli.model_dir.clone(),
        config_toml_path: cli.config_toml_path.clone(),
        max_layers_override: cli.max_layers,
        dummy_weights: cli.dummy_weights,
        enable_trace: false,
        cpu_compute_cores: cli.cpu_cores,
        pinned_budget_bytes: cli.pinned_budget_gib.saturating_mul(1024 * 1024 * 1024),
        device_id: cli.device_id.unwrap_or(0),
    };

    let (worker, worker_join) =
        match spawn_engine_worker(init_cfg, tokenizer, cli.draft_k, cli.prefill_chunk_size) {
            Ok(w) => w,
            Err(err) => {
                eprintln!("[loom-server] failed to initialize LoomEngine: {err}");
                process::exit(1);
            }
        };

    let caps = worker.capabilities();
    let effective_cfg = worker.effective_config();
    let bind_addr = format!("{}:{}", cli.host, cli.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[loom-server] failed to bind {bind_addr}: {err}");
            worker.shutdown();
            let _ = worker_join.join();
            process::exit(1);
        }
    };
    let bound_addr = match listener.local_addr() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("[loom-server] failed to query local_addr: {err}");
            worker.shutdown();
            let _ = worker_join.join();
            process::exit(1);
        }
    };
    let waker_done = Arc::new(AtomicBool::new(false));
    let waker_join = match spawn_shutdown_waker(bound_addr, Arc::clone(&waker_done)) {
        Ok(h) => Some(h),
        Err(err) => {
            eprintln!("[loom-server] warning: failed to spawn shutdown waker: {err}");
            None
        }
    };

    let runtime_meta = Arc::new(build_runtime_meta(&cli, &caps, &effective_cfg));
    let effective_draft_k = runtime_meta.effective_draft_k;
    let draft_mode = runtime_meta.draft_mode;
    let device_id = runtime_meta.device_id;
    let limiter = ConnLimiter::new(cli.max_connections);
    let allowed_hosts = build_allowed_hosts(&cli.host, &cli.allowed_hosts);
    let ctx = ServerContext {
        worker: worker.clone(),
        model_id: Arc::new(model_id.clone()),
        api_key: cli.api_key.clone().map(Arc::new),
        cors_allow_origins: Arc::new(cli.cors_allow_origins.clone()),
        allowed_hosts: Arc::new(allowed_hosts),
        limiter: limiter.clone(),
        started_at: unix_timestamp_secs(),
        runtime_meta,
        runtime_stats: RuntimeStats::new(),
        hardware: HardwareProbe::new(device_id, &cli.model_dir),
        response_store: ResponseStore::new(),
    };
    eprintln!(
        "[loom-server] Ready on http://{bound_addr} (model={model_id}, layers={}, hidden={}, vocab={}, max_active_seqs={}, draft_k={} [{}], max_conns={}, auth={}, dummy={})\n\
         [loom-server] Endpoints: /v1/chat/completions | /v1/completions | /v1/responses | /v1/messages | /v1/models | /health | /metrics | /system | /hardware\n\
         [loom-server] Quick test:\n\
           curl --noproxy '*' http://{bound_addr}/v1/chat/completions -H 'Content-Type: application/json' \\\n\
             -d '{{\"model\":\"{model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}],\"max_tokens\":64}}'",
        caps.num_layers,
        caps.hidden_size,
        caps.vocab_size,
        caps.max_active_seqs,
        effective_draft_k,
        draft_mode,
        cli.max_connections,
        ctx.api_key.is_some(),
        cli.dummy_weights
    );

    // Zero-latency blocking accept loop (0 ms wake penalty; unblocked cleanly by shutdown waker).
    while !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                    break;
                }
                let Some(permit) = limiter.try_acquire() else {
                    let mut c = HttpConn::new(stream);
                    let _ = c.write_openai_error(
                        503,
                        "Service Unavailable",
                        "server_error",
                        "server at maximum concurrent connection capacity",
                        false,
                    );
                    continue;
                };
                let conn_ctx = ctx.clone();
                if thread::Builder::new()
                    .name("loom-http-conn".to_string())
                    .spawn(move || handle_connection(stream, conn_ctx, permit))
                    .is_err()
                {
                    eprintln!("[loom-server] failed to spawn connection handler thread");
                }
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                    break;
                }
                eprintln!("[loom-server] accept error: {err}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }

    eprintln!("[loom-server] Shutdown signal received; draining active HTTP connections...");
    waker_done.store(true, Ordering::Relaxed);
    drop(listener);
    if let Some(join) = waker_join {
        let _ = join.join();
    }
    // Wait up to SHUTDOWN_DRAIN_TIMEOUT (3s) so active HTTP/SSE handlers finish emitting `[DONE]`
    // cleanly before shutting down the engine worker (idle Keep-Alive sockets exit within <=250ms).
    let drain_deadline = Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
    while limiter.active_count() > 0 && Instant::now() < drain_deadline {
        thread::sleep(Duration::from_millis(20));
    }
    let remaining_conns = limiter.active_count();
    if remaining_conns > 0 {
        eprintln!(
            "[loom-server] Drain window elapsed with {remaining_conns} active connection(s); stopping worker..."
        );
    }
    worker.shutdown();
    let _ = worker_join.join();
    let post_deadline = Instant::now() + Duration::from_millis(500);
    while limiter.active_count() > 0 && Instant::now() < post_deadline {
        thread::sleep(Duration::from_millis(10));
    }
    eprintln!("[loom-server] Clean shutdown complete.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::*;
    use loom_tokenizer::json::JsonValue;
    use loom_tokenizer::Tokenizer;
    use std::io::{Read, Write};

    fn send_raw_http(addr: &str, raw_req: &str) -> String {
        let mut conn = TcpStream::connect(addr).expect("connect to test server");
        conn.set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        conn.write_all(raw_req.as_bytes()).unwrap();
        conn.flush().unwrap();
        let mut resp = String::new();
        conn.read_to_string(&mut resp).unwrap();
        resp
    }

    fn spawn_test_server(
        model_id: &str,
        api_key: Option<&str>,
    ) -> (
        String,
        Arc<AtomicBool>,
        thread::JoinHandle<()>,
        WorkerHandle,
        thread::JoinHandle<()>,
    ) {
        spawn_test_server_full(model_id, api_key, Vec::new(), Vec::new())
    }

    fn spawn_test_server_full(
        model_id: &str,
        api_key: Option<&str>,
        cors_allow_origins: Vec<String>,
        extra_allowed_hosts: Vec<String>,
    ) -> (
        String,
        Arc<AtomicBool>,
        thread::JoinHandle<()>,
        WorkerHandle,
        thread::JoinHandle<()>,
    ) {
        let tok = Arc::new(Tokenizer::dummy());
        let (worker, join) = spawn_engine_worker(EngineInitConfig::dummy(2), tok, Some(0), 64)
            .expect("spawn worker");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let bound = listener.local_addr().unwrap();
        let addr = bound.to_string();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let limiter = ConnLimiter::new(32);
        let ctx = ServerContext {
            worker: worker.clone(),
            model_id: Arc::new(model_id.to_string()),
            api_key: api_key.map(|k| Arc::new(k.to_string())),
            cors_allow_origins: Arc::new(cors_allow_origins),
            allowed_hosts: Arc::new(build_allowed_hosts("127.0.0.1", &extra_allowed_hosts)),
            limiter: limiter.clone(),
            started_at: unix_timestamp_secs(),
            runtime_meta: Arc::new(ServerRuntimeMeta::default()),
            runtime_stats: RuntimeStats::new(),
            hardware: HardwareProbe::new(0, ""),
            response_store: ResponseStore::new(),
        };

        let srv_thread = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if stop_srv.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(permit) = limiter.try_acquire() {
                            let c = ctx.clone();
                            thread::spawn(move || handle_connection(stream, c, permit));
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        (addr, stop, srv_thread, worker, join)
    }

    fn stop_test_server(
        addr: &str,
        stop: Arc<AtomicBool>,
        srv_thread: thread::JoinHandle<()>,
        worker: WorkerHandle,
        join: thread::JoinHandle<()>,
    ) {
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(addr);
        let _ = srv_thread.join();
        worker.shutdown();
        let _ = join.join();
    }

    #[test]
    fn http_server_end_to_end_keepalive_chunked_expect_and_sse() {
        let (addr, stop, srv_thread, worker, join) = spawn_test_server("Qwen4-35B-A3B-NVFP4", None);

        // 1. HTTP/1.1 Keep-Alive: 2 sequential requests over ONE TCP connection.
        {
            let mut sock = TcpStream::connect(&addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            sock.write_all(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n\
                  GET /v1/models/Qwen4-35B-A3B-NVFP4 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            sock.flush().unwrap();
            let mut resp = String::new();
            sock.read_to_string(&mut resp).unwrap();
            assert!(
                resp.contains(r#""model":"Qwen4-35B-A3B-NVFP4""#),
                "got: {resp}"
            );
            assert!(
                resp.contains(r#""id":"Qwen4-35B-A3B-NVFP4""#),
                "got: {resp}"
            );
            assert_eq!(
                resp.matches("HTTP/1.1 200 OK").count(),
                2,
                "expected 2 keep-alive responses: {resp}"
            );
        }

        // 2. GET /v1/models list & 404 for unknown model id
        let models = send_raw_http(
            &addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(models.contains(r#""id":"Qwen4-35B-A3B-NVFP4""#));
        let missing = send_raw_http(
            &addr,
            "GET /v1/models/nope HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(missing.starts_with("HTTP/1.1 404 Not Found\r\n"));

        // 3. POST /v1/completions with Expect: 100-continue + chunked body
        let body = r#"{"prompt":"Hello","max_tokens":4,"stream":false}"#;
        let chunked_req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            body.len(),
            body
        );
        let cmpl = send_raw_http(&addr, &chunked_req);
        assert!(
            cmpl.starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n"),
            "got: {cmpl}"
        );
        assert!(cmpl.contains(r#""model":"Qwen4-35B-A3B-NVFP4""#));
        assert!(cmpl.contains(r#""completion_tokens":4"#));

        // 4. POST /v1/completions SSE + include_usage
        let sbody = r#"{"prompt":"Hello","max_tokens":3,"stream":true,"stream_options":{"include_usage":true}}"#;
        let sreq = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sbody.len(),
            sbody
        );
        let sse = send_raw_http(&addr, &sreq);
        assert!(sse.contains("Content-Type: text/event-stream\r\n"));
        assert!(sse.contains(r#""completion_tokens":3"#));
        assert!(sse.contains("data: [DONE]\n\n"));

        // 5. POST /v1/chat/completions SSE
        let cbody = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"stream":true}"#;
        let creq = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            cbody.len(),
            cbody
        );
        let csse = send_raw_http(&addr, &creq);
        assert!(csse.contains(r#""object":"chat.completion.chunk""#));
        assert!(csse.contains(r#""role":"assistant""#));
        assert!(csse.contains("data: [DONE]\n\n"));

        // 6. GET /metrics
        let metrics = send_raw_http(
            &addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(metrics.contains(r#""total_tokens_generated":10"#));

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn http_server_enforces_optional_bearer_api_key() {
        let (addr, stop, srv_thread, worker, join) =
            spawn_test_server("test-model", Some("secret-loom-key"));

        // /health remains open for liveness probes
        let health = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK\r\n"));

        // /v1/models without key -> 401
        let unauth = send_raw_http(
            &addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));

        // /v1/models with Bearer key -> 200
        let auth = send_raw_http(
            &addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-loom-key\r\nConnection: close\r\n\r\n",
        );
        assert!(auth.starts_with("HTTP/1.1 200 OK\r\n"));

        // /metrics without key -> 401; with Bearer key -> 200
        let metrics_unauth = send_raw_http(
            &addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(metrics_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        let metrics_auth = send_raw_http(
            &addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-loom-key\r\nConnection: close\r\n\r\n",
        );
        assert!(metrics_auth.starts_with("HTTP/1.1 200 OK\r\n"));

        // /v1/messages without key -> 401 with Anthropic error envelope
        let msg_body = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2}"#;
        let msg_unauth = send_raw_http(
            &addr,
            &format!(
                "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                msg_body.len(),
                msg_body
            ),
        );
        assert!(msg_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert!(
            msg_unauth.contains(r#""type":"error""#),
            "got: {msg_unauth}"
        );

        // /v1/messages with x-api-key header -> 200
        let msg_auth = send_raw_http(
            &addr,
            &format!(
                "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-loom-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                msg_body.len(),
                msg_body
            ),
        );
        assert!(
            msg_auth.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {msg_auth}"
        );
        assert!(msg_auth.contains(r#""type":"message""#));

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    fn post_json(addr: &str, path: &str, body: &str) -> String {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        send_raw_http(addr, &raw)
    }

    fn extract_http_body(resp: &str) -> &str {
        resp.split_once("\r\n\r\n").map_or("", |(_, b)| b)
    }

    #[test]
    fn http_server_responses_and_anthropic_apis_and_cross_endpoint_prefix_cache() {
        let (addr, stop, srv_thread, worker, join) = spawn_test_server("Hy4-Flash-NVFP4", None);

        // Long shared system prompt (> 64 bytes -> multiple 16-token prefix blocks)
        let shared_sys = "You are a world-class systems coding assistant helping engineer a 1M context inference server in Rust and C++.";

        // 1. Warm the prefix cache via /v1/chat/completions (non-streaming)
        let chat_body1 = format!(
            r#"{{"messages":[{{"role":"system","content":"{shared_sys}"}},{{"role":"user","content":"Turn 1 question about memory layout"}}],"max_completion_tokens":3,"enable_thinking":false}}"#
        );
        let chat_resp1 = post_json(&addr, "/v1/chat/completions", &chat_body1);
        assert!(
            chat_resp1.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {chat_resp1}"
        );
        let chat_json1 = loom_tokenizer::json::parse_json(extract_http_body(&chat_resp1)).unwrap();
        assert_eq!(
            chat_json1
                .get("usage")
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(JsonValue::as_u64),
            Some(0)
        );

        // 2. Second /v1/chat/completions with same system prefix -> real cached_tokens > 0 in SSE usage!
        let chat_body2 = format!(
            r#"{{"messages":[{{"role":"system","content":"{shared_sys}"}},{{"role":"user","content":"Turn 2 follow-up"}}],"max_completion_tokens":3,"enable_thinking":false,"stream":true,"stream_options":{{"include_usage":true}}}}"#
        );
        let chat_sse2 = post_json(&addr, "/v1/chat/completions", &chat_body2);
        assert!(chat_sse2.contains("Content-Type: text/event-stream\r\n"));
        assert!(chat_sse2.contains("data: [DONE]\n\n"));
        let usage_line = chat_sse2
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .find(|d| d.contains("prompt_tokens_details"))
            .expect("SSE usage chunk present");
        let usage_json = loom_tokenizer::json::parse_json(usage_line).unwrap();
        let cached_chat = usage_json
            .get("usage")
            .and_then(|u| u.get("prompt_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap();
        assert!(
            cached_chat >= 16,
            "expected real prefix cache hit >= 16, got {cached_chat}"
        );

        // 3. OpenAI /v1/responses non-streaming hits the SAME cross-endpoint prefix cache!
        // Dummy engine generates tokens 42 ('*'), 43 ('+'), 44 (','), ... so stop=[","] triggers FinishReason::Stop!
        let resp_body1 = format!(
            r#"{{"instructions":"{shared_sys}","input":"Responses API question","max_output_tokens":8,"stop":[","],"enable_thinking":false}}"#
        );
        let resp_nonstream = post_json(&addr, "/v1/responses", &resp_body1);
        assert!(
            resp_nonstream.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {resp_nonstream}"
        );
        let resp_json =
            loom_tokenizer::json::parse_json(extract_http_body(&resp_nonstream)).unwrap();
        assert_eq!(
            resp_json.get("object").and_then(JsonValue::as_str),
            Some("response")
        );
        assert_eq!(
            resp_json.get("status").and_then(JsonValue::as_str),
            Some("completed")
        );
        let resp_cached = resp_json
            .get("usage")
            .and_then(|u| u.get("input_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap();
        assert!(
            resp_cached >= 16,
            "expected cross-endpoint prefix hit on /v1/responses, got {resp_cached}"
        );

        // 4. OpenAI /v1/responses SSE streaming emits exact lifecycle ending in response.completed
        let resp_body_sse = format!(
            r#"{{"instructions":"{shared_sys}","input":"Responses SSE question","max_output_tokens":8,"stop":[","],"enable_thinking":false,"stream":true}}"#
        );
        let resp_sse = post_json(&addr, "/v1/responses", &resp_body_sse);
        assert!(resp_sse.contains("Content-Type: text/event-stream\r\n"));
        assert!(resp_sse.contains("event: response.created\n"));
        assert!(resp_sse.contains("event: response.in_progress\n"));
        assert!(resp_sse.contains("event: response.output_item.added\n"));
        assert!(resp_sse.contains("event: response.content_part.added\n"));
        assert!(resp_sse.contains("event: response.output_text.delta\n"));
        assert!(resp_sse.contains("event: response.output_item.done\n"));
        assert!(resp_sse.contains("event: response.completed\n"));
        assert!(!resp_sse.contains("data: [DONE]"));

        // 5. Anthropic /v1/messages non-streaming + stop_sequences + real cache_read_input_tokens > 0
        let anth_body1 = format!(
            r#"{{"system":[{{"type":"text","text":"{shared_sys}","cache_control":{{"type":"ephemeral"}}}}],"messages":[{{"role":"user","content":"Anthropic non-stream"}}],"max_tokens":8,"stop_sequences":[","],"thinking":{{"type":"disabled"}}}}"#
        );
        let anth_resp1 = post_json(&addr, "/v1/messages", &anth_body1);
        assert!(
            anth_resp1.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {anth_resp1}"
        );
        let anth_json1 = loom_tokenizer::json::parse_json(extract_http_body(&anth_resp1)).unwrap();
        assert_eq!(
            anth_json1.get("type").and_then(JsonValue::as_str),
            Some("message")
        );
        assert_eq!(
            anth_json1.get("stop_reason").and_then(JsonValue::as_str),
            Some("stop_sequence")
        );
        assert_eq!(
            anth_json1.get("stop_sequence").and_then(JsonValue::as_str),
            Some(",")
        );
        let anth_cache_read = anth_json1
            .get("usage")
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap();
        assert!(
            anth_cache_read >= 16,
            "expected cross-endpoint prefix hit on /v1/messages, got {anth_cache_read}"
        );

        // 6. Anthropic /v1/messages SSE streaming emits exact event: + data: frames
        let anth_body_sse = format!(
            r#"{{"system":"{shared_sys}","messages":[{{"role":"user","content":"Anthropic stream"}}],"max_tokens":4,"thinking":{{"type":"disabled"}},"stream":true}}"#
        );
        let anth_sse = post_json(&addr, "/v1/messages", &anth_body_sse);
        assert!(anth_sse.contains("Content-Type: text/event-stream\r\n"));
        assert!(anth_sse.contains("event: message_start\n"));
        assert!(anth_sse.contains("event: content_block_start\n"));
        assert!(anth_sse.contains("event: content_block_delta\n"));
        assert!(anth_sse.contains("event: content_block_stop\n"));
        assert!(anth_sse.contains("event: message_delta\n"));
        assert!(anth_sse.contains("event: message_stop\n"));
        assert!(anth_sse.contains(r#""cache_read_input_tokens":"#));

        // 7. Anthropic /v1/messages/count_tokens
        let ct_resp = post_json(&addr, "/v1/messages/count_tokens", &anth_body1);
        assert!(ct_resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {ct_resp}");
        let ct_json = loom_tokenizer::json::parse_json(extract_http_body(&ct_resp)).unwrap();
        assert!(
            ct_json
                .get("input_tokens")
                .and_then(JsonValue::as_u64)
                .unwrap()
                > 16
        );

        // 8. Malformed JSON and invalid fields return clean 400 without panicking
        let bad_chat = post_json(&addr, "/v1/chat/completions", "{not valid json");
        assert!(bad_chat.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        let bad_resp = post_json(
            &addr,
            "/v1/responses",
            r#"{"input":[],"max_output_tokens":-1}"#,
        );
        assert!(bad_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        let bad_anth = post_json(&addr, "/v1/messages", r#"{"messages":[]}"#);
        assert!(bad_anth.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(bad_anth.contains(r#""type":"error""#));

        // 9. Client disconnect mid-SSE stream cleans up sequence cleanly (no leaked active_requests)
        {
            let body = r#"{"messages":[{"role":"user","content":"Stream then drop"}],"max_tokens":500,"stream":true}"#;
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let mut sock = TcpStream::connect(&addr).unwrap();
            sock.write_all(raw.as_bytes()).unwrap();
            sock.flush().unwrap();
            let mut first_bytes = [0u8; 64];
            let _ = sock.read(&mut first_bytes);
            drop(sock); // abrupt disconnect!
        }
        // Wait briefly for worker loop to drain cancel/release and verify server is clean & responsive.
        let mut clean = false;
        for _ in 0..40 {
            let m = send_raw_http(
                &addr,
                "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            );
            if m.contains(r#""active_requests":0"#) {
                clean = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            clean,
            "expected active_requests to return to 0 after SSE client disconnect"
        );

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn parse_cli_positional_auto_draft_k_and_ergonomic_flags() {
        let mk = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        // Positional model dir defaults to --draft-k auto (None).
        let c1 = parse_cli_args(&mk(&["loom-server", "/models/Qwen4-35B-A3B-NVFP4"])).unwrap();
        assert_eq!(c1.model_dir, "/models/Qwen4-35B-A3B-NVFP4");
        assert_eq!(c1.draft_k, None);
        assert_eq!(c1.dense_quant, None);

        // Short -m alias + explicit --quant + budgets + --draft-k 0 / auto.
        let c2 = parse_cli_args(&mk(&[
            "loom-server",
            "-m",
            "/models/Qwen4-35B-A3B-FP8",
            "--quant",
            "FP8",
            "--vram-budget",
            "24",
            "--ram-budget",
            "64",
            "--draft-k",
            "0",
            "--port",
            "9090",
        ]))
        .unwrap();
        assert_eq!(c2.model_dir, "/models/Qwen4-35B-A3B-FP8");
        assert_eq!(c2.dense_quant.as_deref(), Some("fp8"));
        assert_eq!(c2.vram_budget_gib, Some(24.0));
        assert_eq!(c2.ram_budget_gib, Some(64.0));
        assert_eq!(c2.draft_k, Some(0));
        assert_eq!(c2.port, 9090);

        let c3 = parse_cli_args(&mk(&[
            "loom-server",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--draft-k",
            "auto",
        ]))
        .unwrap();
        assert_eq!(c3.draft_k, None);

        // Validation errors.
        assert!(parse_cli_args(&mk(&["loom-server"])).is_err());
        assert!(parse_cli_args(&mk(&["loom-server", "/m", "--quant", "int4"])).is_err());
        assert!(parse_cli_args(&mk(&["loom-server", "/m", "--vram-budget", "0"])).is_err());
        assert!(parse_cli_args(&mk(&["loom-server", "/m", "--device", "-1"])).is_err());

        // --config & --device flags (including explicit --device 0 vs omitted --device).
        let c4 = parse_cli_args(&mk(&[
            "loom-server",
            "/models/Qwen4-35B-A3B-NVFP4",
            "--config",
            "/etc/loom.toml",
            "--device",
            "1",
        ]))
        .unwrap();
        assert_eq!(c4.config_toml_path.as_deref(), Some("/etc/loom.toml"));
        assert_eq!(c4.device_id, Some(1));

        let c5 = parse_cli_args(&mk(&["loom-server", "--dummy-weights"])).unwrap();
        assert!(c5.dummy_weights);
        assert_eq!(c5.device_id, None);

        let c6 = parse_cli_args(&mk(&["loom-server", "--dummy-weights", "--device", "0"])).unwrap();
        assert!(c6.model_dir.is_empty());
        assert_eq!(c6.device_id, Some(0));
    }

    #[test]
    fn constant_time_eq_and_keepalive_pressure_shedding() {
        assert!(constant_time_eq(
            b"sk-loom-secret-123",
            b"sk-loom-secret-123"
        ));
        assert!(!constant_time_eq(
            b"sk-loom-secret-123",
            b"sk-loom-secret-124"
        ));
        assert!(!constant_time_eq(b"sk-loom-secret", b"sk-loom-secret-123"));
        assert!(!constant_time_eq(b"", b"a"));
        assert!(constant_time_eq(b"", b""));

        // Pressure shedding triggers > 75% (idle timeout 30s -> 3s) and >= 90% (keep-alive off).
        let lim = ConnLimiter::new(10);
        let mut permits = Vec::new();
        for _ in 0..7 {
            permits.push(lim.try_acquire().unwrap());
        }
        assert_eq!(lim.active_count(), 7);
        assert_eq!(lim.idle_header_timeout(), HEADER_IDLE_TIMEOUT);
        assert!(lim.allow_keep_alive());

        // 8/10 = 80% > 75% -> pressure idle timeout (3s), keep-alive still allowed (<90%)
        permits.push(lim.try_acquire().unwrap());
        assert_eq!(lim.idle_header_timeout(), HEADER_IDLE_TIMEOUT_PRESSURE);
        assert!(lim.allow_keep_alive());

        // 9/10 = 90% -> keep-alive shed (Connection: close)
        permits.push(lim.try_acquire().unwrap());
        assert_eq!(lim.idle_header_timeout(), HEADER_IDLE_TIMEOUT_PRESSURE);
        assert!(!lim.allow_keep_alive());

        drop(permits);
        assert_eq!(lim.active_count(), 0);
        assert_eq!(lim.idle_header_timeout(), HEADER_IDLE_TIMEOUT);
        assert!(lim.allow_keep_alive());
    }

    #[test]
    fn root_service_info_json_and_unknown_routes_return_404() {
        let (addr, stop, srv_thread, worker, join) = spawn_test_server("info-test-model", None);

        // 1. GET / returns crisp JSON service info payload; HEAD / returns matching headers with empty body.
        let r_root = send_raw_http(
            &addr,
            "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(r_root.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r_root}");
        assert!(r_root.contains("Content-Type: application/json\r\n"));
        let root_body = extract_http_body(&r_root);
        let root_json = loom_tokenizer::json::parse_json(root_body).expect("valid root JSON");
        assert_eq!(
            root_json.get("name").and_then(JsonValue::as_str),
            Some("LoomInfer")
        );
        assert_eq!(
            root_json.get("version").and_then(JsonValue::as_str),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            root_json.get("status").and_then(JsonValue::as_str),
            Some("ok")
        );
        assert!(root_json
            .get("endpoints")
            .and_then(JsonValue::as_array)
            .is_some_and(|arr| arr.len() >= 10));

        let r_head = send_raw_http(
            &addr,
            "HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(r_head.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r_head}");
        assert!(r_head.contains("Content-Type: application/json\r\n"));
        assert!(
            r_head.ends_with("\r\n\r\n"),
            "HEAD must have empty body: {r_head}"
        );

        // 1b. Non-GET/HEAD method on / MUST return 405 Method Not Allowed.
        let r_post_root = send_raw_http(
            &addr,
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        assert!(
            r_post_root.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "POST / must return 405, got: {r_post_root}"
        );

        // 2. Non-API paths and traversal attempts MUST return 404 Not Found.
        for bad_path in ["/console", "/dashboard", "/../etc/passwd", "/missing.html"] {
            let resp = send_raw_http(
                &addr,
                &format!("GET {bad_path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
            );
            assert!(
                resp.starts_with("HTTP/1.1 404 Not Found\r\n"),
                "expected 404 for {bad_path}, got: {resp}"
            );
        }

        // 3. API endpoints work seamlessly on the exact same port.
        let r_models = send_raw_http(
            &addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(r_models.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(r_models.contains("info-test-model"));

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn live_http_structured_json_schema_and_logprobs_streaming_and_non_streaming() {
        let (addr, stop, srv_thread, worker, join) = spawn_test_server("sprint6-test-model", None);

        let post_json = |path: &str, body: &str| -> String {
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            send_raw_http(&addr, &req)
        };

        // 1. /v1/chat/completions non-streaming with json_schema + logprobs + top_logprobs=4
        let chat_body = r#"{
            "model": "sprint6-test-model",
            "messages": [{"role": "user", "content": "Return JSON"}],
            "max_tokens": 64,
            "logprobs": true,
            "top_logprobs": 4,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "ok": {"type": "boolean"},
                            "code": {"type": "integer"}
                        },
                        "required": ["ok", "code"],
                        "additionalProperties": false
                    }
                }
            }
        }"#;
        let resp1 = post_json("/v1/chat/completions", chat_body);
        assert!(resp1.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp1}");
        let body1 = resp1.split("\r\n\r\n").nth(1).unwrap_or("");
        let j1 = loom_tokenizer::json::parse_json(body1).expect("valid chat response JSON");
        let ch0 = j1
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .expect("choices[0]");
        let content_str = ch0
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .expect("message.content");
        let content_json = loom_tokenizer::json::parse_json(content_str)
            .expect("structured content must be valid JSON");
        assert!(content_json
            .get("ok")
            .and_then(JsonValue::as_bool)
            .is_some());
        assert!(content_json
            .get("code")
            .and_then(JsonValue::as_i64)
            .is_some());
        let lp_content = ch0
            .get("logprobs")
            .and_then(|l| l.get("content"))
            .and_then(JsonValue::as_array)
            .expect("choices[0].logprobs.content");
        assert!(!lp_content.is_empty(), "logprobs.content must be non-empty");
        assert_eq!(
            lp_content[0]
                .get("top_logprobs")
                .and_then(JsonValue::as_array)
                .map(|a| a.len()),
            Some(4)
        );

        // 2. /v1/chat/completions streaming SSE with logprobs=true, top_logprobs=3
        let sse_body = r#"{
            "model": "sprint6-test-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
            "stream": true,
            "logprobs": true,
            "top_logprobs": 3,
            "reasoning_effort": "no_think"
        }"#;
        let resp2 = post_json("/v1/chat/completions", sse_body);
        assert!(resp2.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp2}");
        assert!(
            resp2.contains(r#""logprobs":{"content":["#),
            "SSE chunks must include logprobs: {resp2}"
        );
        assert!(resp2.contains("data: [DONE]"));

        // 3. /v1/completions non-streaming with logprobs=3
        let cmpl_body =
            r#"{"model":"sprint6-test-model","prompt":"Hello","max_tokens":4,"logprobs":3}"#;
        let resp3 = post_json("/v1/completions", cmpl_body);
        assert!(resp3.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp3}");
        let body3 = resp3.split("\r\n\r\n").nth(1).unwrap_or("");
        let j3 = loom_tokenizer::json::parse_json(body3).expect("valid completion response JSON");
        let clp = j3
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("logprobs"))
            .expect("choices[0].logprobs");
        assert!(clp
            .get("tokens")
            .and_then(JsonValue::as_array)
            .is_some_and(|a| !a.is_empty()));
        assert!(clp
            .get("token_logprobs")
            .and_then(JsonValue::as_array)
            .is_some_and(|a| !a.is_empty()));

        // 4. /v1/responses with text.format json_schema -> 100% valid schema JSON!
        let r_body = r#"{
            "model": "sprint6-test-model",
            "input": "Return JSON",
            "max_output_tokens": 64,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "ping",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }"#;
        let resp4 = post_json("/v1/responses", r_body);
        assert!(resp4.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp4}");
        let body4 = resp4.split("\r\n\r\n").nth(1).unwrap_or("");
        let j4 = loom_tokenizer::json::parse_json(body4).expect("valid responses JSON");
        let out_txt = j4
            .get("output")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|it| it.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .expect("responses output text");
        let out_json =
            loom_tokenizer::json::parse_json(out_txt).expect("responses structured JSON");
        assert!(out_json.get("ok").and_then(JsonValue::as_bool).is_some());

        // 5. Invalid schema returns HTTP 400 cleanly!
        let bad_schema = r#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"unknown_type"}}}}"#;
        let resp5 = post_json("/v1/chat/completions", bad_schema);
        assert!(
            resp5.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "got: {resp5}"
        );

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn http_server_exposes_system_hardware_and_recent_requests_telemetry() {
        let (addr, stop, srv_thread, worker, join) =
            spawn_test_server("Qwen4-35B-A3B-NVFP4", Some("obs-key"));

        // 1. Run one completion to populate recent_requests telemetry.
        let cbody = r#"{"prompt":"Hello","max_tokens":4,"stream":false}"#;
        let creq = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer obs-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            cbody.len(),
            cbody
        );
        let cresp = send_raw_http(&addr, &creq);
        assert!(cresp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {cresp}");

        // 2. GET /system enforces API key when configured (protects nvidia-smi / telemetry probe).
        let sys_unauth = send_raw_http(
            &addr,
            "GET /system HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            sys_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
            "got: {sys_unauth}"
        );
        let sys_resp = send_raw_http(
            &addr,
            "GET /system HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer obs-key\r\nConnection: close\r\n\r\n",
        );
        assert!(
            sys_resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {sys_resp}"
        );
        let sys_body = sys_resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let sys_json = loom_tokenizer::json::parse_json(sys_body).expect("valid /system JSON");
        assert_eq!(
            sys_json
                .get("framework")
                .and_then(|f| f.get("model"))
                .and_then(JsonValue::as_str),
            Some("Qwen4-35B-A3B-NVFP4")
        );
        let recent = sys_json
            .get("framework")
            .and_then(|f| f.get("serving"))
            .and_then(|s| s.get("recent_requests"))
            .and_then(JsonValue::as_array)
            .expect("recent_requests array");
        assert_eq!(recent.len(), 1);
        assert_eq!(
            recent[0].get("endpoint").and_then(JsonValue::as_str),
            Some("/v1/completions")
        );
        assert!(
            sys_json
                .get("hardware")
                .and_then(|h| h.get("cpu"))
                .and_then(|c| c.get("logical_cores"))
                .and_then(JsonValue::as_i64)
                .unwrap_or(0)
                >= 1
        );

        // 3. GET /v1/system enforces API key when configured.
        let v1_unauth = send_raw_http(
            &addr,
            "GET /v1/system HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(v1_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        let v1_auth = send_raw_http(
            &addr,
            "GET /v1/system HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer obs-key\r\nConnection: close\r\n\r\n",
        );
        assert!(v1_auth.starts_with("HTTP/1.1 200 OK\r\n"));

        // 4. GET /hardware enforces API key when configured and returns valid hardware JSON.
        let hw_unauth = send_raw_http(
            &addr,
            "GET /hardware HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            hw_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
            "got: {hw_unauth}"
        );
        let hw_resp = send_raw_http(
            &addr,
            "GET /hardware HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer obs-key\r\nConnection: close\r\n\r\n",
        );
        assert!(hw_resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {hw_resp}");
        let hw_body = hw_resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let hw_json = loom_tokenizer::json::parse_json(hw_body).expect("valid /hardware JSON");
        assert!(hw_json
            .get("hostname")
            .and_then(JsonValue::as_str)
            .is_some());

        // 5. GET /metrics?format=prometheus enforces API key and includes hardware gauges.
        let prom_unauth = send_raw_http(
            &addr,
            "GET /metrics?format=prometheus HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            prom_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
            "got: {prom_unauth}"
        );
        let prom = send_raw_http(
            &addr,
            "GET /metrics?format=prometheus HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer obs-key\r\nConnection: close\r\n\r\n",
        );
        assert!(prom.starts_with("HTTP/1.1 200 OK\r\n"), "got: {prom}");
        assert!(prom.contains("loom_cpu_utilization_pct"));
        assert!(prom.contains("loom_process_rss_bytes"));

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn cli_rejects_oversized_memory_budgets() {
        for bad in [
            vec![
                "loom-server",
                "--dummy-weights",
                "--pinned-budget-gib",
                "17179869184",
            ],
            vec![
                "loom-server",
                "--dummy-weights",
                "--vram-budget",
                "17179869184",
            ],
            vec!["loom-server", "--dummy-weights", "--ram-budget", "1e20"],
        ] {
            let args: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(
                parse_cli_args(&args).is_err(),
                "expected oversized memory budget CLI args to fail: {args:?}"
            );
        }
    }

    #[test]
    fn http_server_system_reports_effective_toml_config() {
        let tmp_toml = env::temp_dir().join(format!(
            "loom_test_system_toml_{}_{}.toml",
            process::id(),
            unix_timestamp_secs()
        ));
        std::fs::write(
            &tmp_toml,
            "[engine]\ncpu_compute_cores = 2\nmax_layers = 2\n\
             [shuttle]\nvram_budget_gib = 12\nram_budget_gib = 20\n\
             [qwen4]\ndense_quant = \"bf16\"\n",
        )
        .expect("write temp loom.toml");

        let cli = parse_cli_args(&[
            "loom-server".to_string(),
            "--dummy-weights".to_string(),
            "--config".to_string(),
            tmp_toml.to_string_lossy().into_owned(),
        ])
        .expect("parse CLI with --config");
        assert_eq!(cli.cpu_cores, 0);
        assert_eq!(cli.vram_budget_gib, None);
        assert_eq!(cli.ram_budget_gib, None);
        assert_eq!(cli.dense_quant, None);

        let tok = Arc::new(Tokenizer::dummy());
        let init_cfg = EngineInitConfig {
            hf_model_dir: cli.model_dir.clone(),
            config_toml_path: cli.config_toml_path.clone(),
            max_layers_override: cli.max_layers,
            dummy_weights: true,
            enable_trace: false,
            cpu_compute_cores: cli.cpu_cores,
            pinned_budget_bytes: 0,
            device_id: cli.device_id.unwrap_or(0),
        };
        let (worker, join) =
            spawn_engine_worker(init_cfg, tok, cli.draft_k, cli.prefill_chunk_size)
                .expect("spawn worker with TOML");
        let caps = worker.capabilities();
        let eff = worker.effective_config();
        let meta = Arc::new(build_runtime_meta(&cli, &caps, &eff));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let limiter = ConnLimiter::new(16);
        let ctx = ServerContext {
            worker: worker.clone(),
            model_id: Arc::new("loom-toml-test".to_string()),
            api_key: None,
            cors_allow_origins: Arc::new(Vec::new()),
            allowed_hosts: Arc::new(build_allowed_hosts("127.0.0.1", &[])),
            limiter: limiter.clone(),
            started_at: unix_timestamp_secs(),
            runtime_meta: Arc::clone(&meta),
            runtime_stats: RuntimeStats::new(),
            hardware: HardwareProbe::new(meta.device_id, ""),
            response_store: ResponseStore::new(),
        };
        let srv_thread = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                if let Ok((stream, _)) = listener.accept() {
                    if stop_srv.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(permit) = limiter.try_acquire() {
                        let c = ctx.clone();
                        thread::spawn(move || handle_connection(stream, c, permit));
                    }
                } else {
                    break;
                }
            }
        });

        let sys_resp = send_raw_http(
            &addr,
            "GET /system HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            sys_resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {sys_resp}"
        );
        let sys_body = sys_resp.split("\r\n\r\n").nth(1).unwrap_or("");
        let sys_json = loom_tokenizer::json::parse_json(sys_body).expect("valid /system JSON");
        let fw = sys_json.get("framework").expect("framework object");
        assert_eq!(
            fw.get("cpu_cores_cfg").and_then(JsonValue::as_u64),
            Some(2),
            "/system must report TOML cpu_compute_cores=2, body={sys_body}"
        );
        assert_eq!(
            fw.get("vram_budget_gib").and_then(JsonValue::as_f64),
            Some(12.0),
            "/system must report TOML vram_budget_gib=12.0, body={sys_body}"
        );
        assert_eq!(
            fw.get("ram_budget_gib").and_then(JsonValue::as_f64),
            Some(20.0),
            "/system must report TOML ram_budget_gib=20.0, body={sys_body}"
        );
        assert_eq!(
            fw.get("dense_quant").and_then(JsonValue::as_str),
            Some("bf16"),
            "/system must report TOML dense_quant=bf16, body={sys_body}"
        );

        let mut eff_dev2 = eff;
        eff_dev2.device_id = 2;
        let meta_dev2 = build_runtime_meta(&cli, &caps, &eff_dev2);
        assert_eq!(meta_dev2.device_id, 2);

        stop_test_server(&addr, stop, srv_thread, worker, join);
        let _ = std::fs::remove_file(&tmp_toml);
    }

    #[test]
    fn http_server_pi_codex_claude_code_protocol_compliance_end_to_end() {
        let (addr, stop, srv_thread, worker, join) =
            spawn_test_server("DeepSeek-V4.1-Flash", Some("sk-loom-test"));

        // 1. CORS preflight advertises OpenAI/Anthropic/Stainless/Pi headers.
        let cors = send_raw_http(
            &addr,
            "OPTIONS /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            cors.starts_with("HTTP/1.1 204 No Content\r\n"),
            "got: {cors}"
        );
        assert!(cors.contains("anthropic-dangerous-direct-browser-access"));
        assert!(cors.contains("X-Stainless-Lang"));
        assert!(cors.contains("OpenAI-Beta"));

        // 2. Pi / OpenAI /v1/chat/completions: developer role + reasoning object + allowed_tools + include_usage.
        let pi_body = r#"{
            "model": "DeepSeek-V4.1-Flash",
            "messages": [
                {"role": "developer", "content": "Be concise."},
                {"role": "user", "content": "Hi"}
            ],
            "reasoning": {"effort": "low"},
            "tools": [
                {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
            ],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "read"}]},
            "max_completion_tokens": 3,
            "stream": true,
            "stream_options": {"include_usage": true}
        }"#;
        let pi_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            pi_body.len(),
            pi_body
        );
        let pi_resp = send_raw_http(&addr, &pi_req);
        assert!(pi_resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {pi_resp}");
        assert!(pi_resp.contains(r#""object":"chat.completion.chunk""#));
        assert!(pi_resp.contains(r#""prompt_tokens_details""#));
        assert!(pi_resp.contains("data: [DONE]\n\n"));

        // 3. Codex /v1/responses: store=true -> GET /v1/responses/{id} -> previous_response_id chain -> DELETE.
        let codex_body1 = r#"{
            "model": "DeepSeek-V4.1-Flash",
            "instructions": "You are Codex.",
            "input": "First turn",
            "reasoning": {"effort": "high", "summary": "auto"},
            "tools": [{"type": "custom", "name": "apply_patch", "description": "Apply patch"}],
            "tool_choice": {"type": "custom", "name": "apply_patch"},
            "max_output_tokens": 3,
            "store": true,
            "metadata": {"session": "codex-1"},
            "stream": false
        }"#;
        let codex_req1 = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            codex_body1.len(),
            codex_body1
        );
        let codex_resp1 = send_raw_http(&addr, &codex_req1);
        assert!(
            codex_resp1.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {codex_resp1}"
        );
        let body1 = codex_resp1.split("\r\n\r\n").nth(1).unwrap_or("");
        let j1 = loom_tokenizer::json::parse_json(body1).expect("valid responses JSON");
        let resp1_id = j1
            .get("id")
            .and_then(JsonValue::as_str)
            .expect("resp id")
            .to_string();
        assert_eq!(
            j1.get("object").and_then(JsonValue::as_str),
            Some("response")
        );
        assert_eq!(j1.get("store").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            j1.get("truncation").and_then(JsonValue::as_str),
            Some("disabled")
        );
        assert_eq!(
            j1.get("metadata")
                .and_then(|m| m.get("session"))
                .and_then(JsonValue::as_str),
            Some("codex-1")
        );
        assert_eq!(
            j1.get("reasoning")
                .and_then(|r| r.get("summary"))
                .and_then(JsonValue::as_str),
            Some("auto")
        );

        // GET /v1/responses/{id} retrieves stored response
        let get_resp = send_raw_http(
            &addr,
            &format!("GET /v1/responses/{resp1_id} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nConnection: close\r\n\r\n"),
        );
        assert!(
            get_resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {get_resp}"
        );
        assert!(get_resp.contains(&resp1_id));

        // Follow-up turn chaining via previous_response_id with store=false + SSE
        let codex_body2 = format!(
            r#"{{"model":"DeepSeek-V4.1-Flash","previous_response_id":"{resp1_id}","input":"Second turn","max_output_tokens":3,"store":false,"stream":true}}"#
        );
        let codex_req2 = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            codex_body2.len(),
            codex_body2
        );
        let codex_resp2 = send_raw_http(&addr, &codex_req2);
        assert!(
            codex_resp2.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {codex_resp2}"
        );
        assert!(codex_resp2.contains("event: response.created\n"));
        assert!(codex_resp2.contains("event: response.in_progress\n"));
        assert!(codex_resp2.contains(&format!(r#""previous_response_id":"{resp1_id}""#)));
        assert!(
            codex_resp2.contains("event: response.completed\n")
                || codex_resp2.contains("event: response.incomplete\n")
        );

        // DELETE /v1/responses/{id} removes it, subsequent GET returns 404, unknown previous_response_id returns 400
        let del_resp = send_raw_http(
            &addr,
            &format!("DELETE /v1/responses/{resp1_id} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nConnection: close\r\n\r\n"),
        );
        assert!(
            del_resp.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {del_resp}"
        );
        assert!(del_resp.contains(r#""deleted":true"#));
        let get_after_del = send_raw_http(
            &addr,
            &format!("GET /v1/responses/{resp1_id} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nConnection: close\r\n\r\n"),
        );
        assert!(get_after_del.starts_with("HTTP/1.1 404 Not Found\r\n"));

        let bad_prev_body = format!(r#"{{"previous_response_id":"{resp1_id}","input":"stale"}}"#);
        let bad_prev_req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-loom-test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_prev_body.len(),
            bad_prev_body
        );
        let bad_prev_resp = send_raw_http(&addr, &bad_prev_req);
        assert!(bad_prev_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

        // 4. Claude Code /v1/messages & /v1/messages/count_tokens: x-api-key, anthropic-version,
        //    system blocks with cache_control, thinking enabled, tool_use/tool_result with is_error=true, SSE.
        let cc_body = r#"{
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 3,
            "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "tools": [
                {"name": "Bash", "description": "Run command", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}},
                {"type": "web_search_20250305"}
            ],
            "messages": [
                {"role": "user", "content": "Run tests"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Let me run cargo test"},
                    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": "exit code 1"}
                ]}
            ],
            "stream": true
        }"#;
        let cc_count_req = format!(
            "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-loom-test\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            cc_body.len(),
            cc_body
        );
        let cc_count = send_raw_http(&addr, &cc_count_req);
        assert!(
            cc_count.starts_with("HTTP/1.1 200 OK\r\n"),
            "got: {cc_count}"
        );
        assert!(cc_count.contains(r#""input_tokens":"#));

        let cc_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-loom-test\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            cc_body.len(),
            cc_body
        );
        let cc_sse = send_raw_http(&addr, &cc_req);
        assert!(cc_sse.starts_with("HTTP/1.1 200 OK\r\n"), "got: {cc_sse}");
        assert!(cc_sse.contains("event: message_start\n"));
        assert!(cc_sse.contains("event: message_delta\n"));
        assert!(cc_sse.contains("event: message_stop\n"));
        assert!(cc_sse.contains("cache_read_input_tokens"));

        // Anthropic error format check (missing API key returns {"type":"error","error":{"type":"authentication_error",...}})
        let cc_unauth = send_raw_http(
            &addr,
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(cc_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert!(cc_unauth.contains(r#""type":"error""#));
        assert!(cc_unauth.contains(r#""authentication_error""#));

        stop_test_server(&addr, stop, srv_thread, worker, join);
    }

    #[test]
    fn r32_local_security_cors_host_content_type_prebody_auth_random_id_and_health() {
        // 1. Default-off CORS + Host anti-DNS-rebinding + Content-Type anti-CSRF + Pre-body auth + /health liveness.
        let (addr, stop, srv_thread, worker, join) = spawn_test_server_full(
            "Qwen4-35B-A3B-NVFP4",
            Some("sec-key"),
            Vec::new(),
            vec!["mybox.local".to_string()],
        );

        // 1a. Default-off CORS: normal response has NO Access-Control-Allow-Origin header!
        let h_resp = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
        );
        assert!(h_resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {h_resp}");
        assert!(
            !h_resp
                .to_ascii_lowercase()
                .contains("access-control-allow-origin"),
            "default-off CORS must NOT emit Access-Control-Allow-Origin: {h_resp}"
        );

        // 1b. Unauthorized CORS preflight (OPTIONS with Origin) rejected with 403 Forbidden!
        let bad_preflight = send_raw_http(
            &addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
        );
        assert!(
            bad_preflight.starts_with("HTTP/1.1 403 Forbidden\r\n"),
            "got: {bad_preflight}"
        );
        assert!(
            !bad_preflight
                .to_ascii_lowercase()
                .contains("access-control-allow-origin"),
            "rejected preflight must NOT emit Access-Control-Allow-Origin"
        );

        // 1c. Anti-DNS-rebinding Host validation: unexpected or missing Host -> 403 Forbidden!
        let evil_host = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: attacker.rebind.invalid:8080\r\nConnection: close\r\n\r\n",
        );
        assert!(
            evil_host.starts_with("HTTP/1.1 403 Forbidden\r\n"),
            "unexpected Host must be rejected with 403: {evil_host}"
        );
        let no_host = send_raw_http(&addr, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n");
        assert!(
            no_host.starts_with("HTTP/1.1 403 Forbidden\r\n"),
            "missing HTTP/1.1 Host must be rejected with 403: {no_host}"
        );
        // Configured --allowed-hosts entry & IPv6 loopback [::1]:8080 are accepted!
        let ok_extra = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: mybox.local:8080\r\nConnection: close\r\n\r\n",
        );
        assert!(
            ok_extra.starts_with("HTTP/1.1 200 OK\r\n"),
            "allowed host must pass: {ok_extra}"
        );
        let ok_v6 = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: [::1]:8080\r\nConnection: close\r\n\r\n",
        );
        assert!(
            ok_v6.starts_with("HTTP/1.1 200 OK\r\n"),
            "IPv6 loopback Host must pass: {ok_v6}"
        );

        // 1d. Pre-body API key auth BEFORE 100 Continue & BEFORE reading 50 MB body!
        let unauth_100 = send_raw_http(
            &addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: 50000000\r\nConnection: close\r\n\r\n",
        );
        assert!(
            unauth_100.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
            "unauth Expect:100-continue with 50MB Content-Length must reject BEFORE 100 Continue/body: {unauth_100}"
        );
        assert!(!unauth_100.contains("100 Continue"));

        // 1e. Anti-CSRF strict Content-Type: text/plain & missing Content-Type -> 415 Unsupported Media Type!
        let csrf_plain = send_raw_http(
            &addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(
            csrf_plain.starts_with("HTTP/1.1 415 Unsupported Media Type\r\n"),
            "text/plain POST must be rejected with 415: {csrf_plain}"
        );
        let csrf_missing = send_raw_http(
            &addr,
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(
            csrf_missing.starts_with("HTTP/1.1 415 Unsupported Media Type\r\n"),
            "missing Content-Type POST must be rejected with 415: {csrf_missing}"
        );
        // Valid `application/json; charset=utf-8` passes!
        let rbody = r#"{"input":"Hi","max_output_tokens":3,"store":true,"stream":false}"#;
        let ok_charset = send_raw_http(
            &addr,
            &format!(
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                rbody.len(),
                rbody
            ),
        );
        assert!(
            ok_charset.starts_with("HTTP/1.1 200 OK\r\n"),
            "application/json; charset=utf-8 must pass: {ok_charset}"
        );
        // 1f. Unenumerable 128-bit random hex response ID `resp_<32hex>`!
        let rjson = loom_tokenizer::json::parse_json(extract_http_body(&ok_charset)).unwrap();
        let rid = rjson.get("id").and_then(JsonValue::as_str).unwrap();
        assert!(
            rid.starts_with("resp_")
                && rid.len() == 37
                && rid[5..].bytes().all(|b| b.is_ascii_hexdigit()),
            "response ID must be unenumerable 128-bit hex resp_<32hex>, got: {rid}"
        );

        // 1g. Stop-sequence caps (>16 stops or >128-byte stop rejected with 400)!
        let too_many_stops = format!(
            r#"{{"prompt":"Hi","max_tokens":4,"stop":[{}]}}"#,
            (0..17)
                .map(|i| format!(r#""s{i}""#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let resp_17 = send_raw_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                too_many_stops.len(),
                too_many_stops
            ),
        );
        assert!(
            resp_17.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            ">16 stop sequences must return 400: {resp_17}"
        );
        let long_stop = format!(
            r#"{{"prompt":"Hi","max_tokens":4,"stop":"{}"}}"#,
            "x".repeat(129)
        );
        let resp_long = send_raw_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                long_stop.len(),
                long_stop
            ),
        );
        assert!(
            resp_long.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            ">128-byte stop sequence must return 400: {resp_long}"
        );

        // 1h. OOB prompt token IDs on /v1/completions rejected with 400 Bad Request!
        let oob_prompt = r#"{"prompt":[10,9999999],"max_tokens":4}"#;
        let resp_oob = send_raw_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sec-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                oob_prompt.len(),
                oob_prompt
            ),
        );
        assert!(
            resp_oob.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "OOB token ID in prompt must return 400: {resp_oob}"
        );

        // 1i. /health returns 503 Service Unavailable when engine worker is dead!
        worker.mark_dead_for_test();
        let dead_health = send_raw_http(
            &addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            dead_health.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "dead worker must make /health return 503: {dead_health}"
        );

        stop_test_server(&addr, stop, srv_thread, worker, join);

        // 2. Explicit `--cors-allow-origin http://localhost:5173` echoes matched Origin + Vary: Origin!
        let (addr2, stop2, srv2, w2, j2) = spawn_test_server_full(
            "Qwen4-35B-A3B-NVFP4",
            None,
            vec!["http://localhost:5173".to_string()],
            Vec::new(),
        );
        let ok_cors = send_raw_http(
            &addr2,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:5173\r\nConnection: close\r\n\r\n",
        );
        assert!(
            ok_cors.starts_with("HTTP/1.1 204 No Content\r\n"),
            "allowed Origin preflight must return 204: {ok_cors}"
        );
        assert!(ok_cors.contains("Access-Control-Allow-Origin: http://localhost:5173\r\n"));
        assert!(ok_cors.contains("Vary: Origin\r\n"));
        let denied_cors = send_raw_http(
            &addr2,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
        );
        assert!(
            denied_cors.starts_with("HTTP/1.1 403 Forbidden\r\n"),
            "disallowed Origin preflight must still return 403: {denied_cors}"
        );
        stop_test_server(&addr2, stop2, srv2, w2, j2);
    }
}
