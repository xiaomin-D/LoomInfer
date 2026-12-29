//! `loom-server`: Async Axum + Tokio HTTP/1.1 + SSE inference server supporting
//! OpenAI (`/v1/completions`, `/v1/chat/completions`, `/v1/responses`) and
//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) APIs.

use loom_server::config::CliConfig;
use loom_server::http::{build_allowed_hosts, serve_http1, ConnLimiter, ServerContext};
use loom_server::logging::init_logging;
use loom_server::protocol::responses::ResponseStore;
use loom_server::protocol::unix_timestamp_secs;
use loom_server::routes::build_router;
use loom_server::telemetry::{HardwareProbe, RuntimeStats, ServerRuntimeMeta};
use loom_server::vision::VisionAdmissionPool;
use loom_server::worker::{spawn_engine_worker, WorkerHandle};
use std::process;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(15);

fn build_runtime_meta(
    cli: &CliConfig,
    worker: &WorkerHandle,
    effective: &loom_ffi::LoomEffectiveConfig,
) -> ServerRuntimeMeta {
    let draft_mode = if cli.draft_k.is_none() {
        "auto"
    } else {
        "fixed"
    };
    ServerRuntimeMeta {
        model_dir: cli.model_dir.clone(),
        device_id: effective.device_id,
        effective_draft_k: worker.effective_draft_k(),
        draft_mode,
        prefill_chunk_size: cli.prefill_chunk_size,
        dense_quant: effective.dense_quant_str(),
        vram_budget_gib: effective.vram_budget_gib_opt(),
        ram_budget_gib: effective.ram_budget_gib_opt(),
        cpu_cores_cfg: effective.cpu_compute_cores,
    }
}

async fn shutdown_signal(shutdown_tx: watch::Sender<bool>) {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed to install Ctrl-C signal handler");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }

    tracing::info!("shutdown signal received; draining active HTTP requests");
    let _ = shutdown_tx.send(true);
}

#[tokio::main]
async fn main() {
    let cli = match CliConfig::parse_from_env() {
        Ok(c) => c,
        Err(err) => err.exit(),
    };

    init_logging(cli.log_format);

    if let Err(msg) = cli.validate_paths() {
        tracing::error!("{msg}");
        process::exit(1);
    }

    // Bind TCP listener BEFORE initializing GPU weights so port conflicts fail fast
    // and IPv6 addresses (`::1`, `::`) bind cleanly without string-concatenation ambiguity.
    let listener = match TcpListener::bind((cli.host.as_str(), cli.port)).await {
        Ok(l) => l,
        Err(err) => {
            tracing::error!(
                host = %cli.host,
                port = cli.port,
                error = %err,
                "failed to bind TCP listener"
            );
            process::exit(1);
        }
    };
    let bound_addr = match listener.local_addr() {
        Ok(a) => a,
        Err(err) => {
            tracing::error!(error = %err, "failed to query local_addr");
            process::exit(1);
        }
    };

    let tokenizer = match cli.load_tokenizer() {
        Ok(t) => Arc::new(t),
        Err(msg) => {
            tracing::error!("{msg}");
            process::exit(1);
        }
    };

    let model_id = cli.resolve_served_model_id();
    let init_cfg = cli.to_engine_init_config();
    let (worker, worker_join) = match spawn_engine_worker(
        init_cfg,
        tokenizer,
        cli.draft_k,
        cli.prefill_chunk_size,
        cli.idle_timeout_secs,
    ) {
        Ok(w) => w,
        Err(err) => {
            tracing::error!(error = %err, "failed to initialize LoomEngine");
            process::exit(1);
        }
    };

    let caps = worker.capabilities();
    let effective_cfg = worker.effective_config();
    let runtime_meta = Arc::new(build_runtime_meta(&cli, &worker, &effective_cfg));
    let hardware = HardwareProbe::new(runtime_meta.device_id, &cli.model_dir);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let ctx = ServerContext {
        worker: worker.clone(),
        model_id: Arc::from(model_id.as_str()),
        api_key: cli.api_key.clone().map(Arc::new),
        cors_allow_origins: Arc::from(cli.cors_allow_origins.clone()),
        allowed_hosts: Arc::from(build_allowed_hosts(&cli.host, &cli.allowed_hosts)),
        limiter: ConnLimiter::new(cli.max_connections),
        started_at: unix_timestamp_secs(),
        runtime_meta: Arc::clone(&runtime_meta),
        runtime_stats: RuntimeStats::new(),
        hardware: hardware.clone(),
        response_store: ResponseStore::new(),
        vision_pool: VisionAdmissionPool::default(),
        shutdown_rx,
    };

    tracing::info!(
        addr = %bound_addr,
        model = %model_id,
        layers = caps.num_layers,
        hidden_size = caps.hidden_size,
        vocab_size = caps.vocab_size,
        max_active_seqs = caps.max_active_seqs,
        draft_k = runtime_meta.effective_draft_k,
        draft_mode = runtime_meta.draft_mode,
        max_connections = cli.max_connections,
        idle_timeout_secs = cli.idle_timeout_secs,
        auth = ctx.api_key.is_some(),
        dummy_weights = cli.dummy_weights,
        "loom-server ready"
    );

    let app = build_router(ctx);
    let (drain_tx, drain_rx) = oneshot::channel::<()>();
    let serve_fut = serve_http1(listener, app, cli.max_connections, async move {
        shutdown_signal(shutdown_tx).await;
        let _ = drain_tx.send(());
    });
    tokio::pin!(serve_fut);

    tokio::select! {
        res = &mut serve_fut => {
            if let Err(err) = res {
                tracing::error!(error = %err, "HTTP server exited with error");
            }
        }
        _ = drain_rx => {
            match tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, serve_fut).await {
                Ok(Err(err)) => tracing::error!(error = %err, "HTTP server exited with error"),
                Err(_) => tracing::warn!(
                    timeout_secs = SHUTDOWN_DRAIN_TIMEOUT.as_secs(),
                    "HTTP graceful shutdown drain timed out; closing remaining connections"
                ),
                Ok(Ok(())) => {}
            }
        }
    }

    // Shut down the GPU engine worker before the background hardware probe so a
    // slow probe subprocess cannot delay or block clean GPU teardown.
    worker.shutdown();
    // Joining waits for any synchronous cold reload already in progress.
    if worker_join.join().is_err() {
        tracing::error!("engine worker thread panicked during shutdown");
    }
    hardware.shutdown();
    tracing::info!("loom-server shutdown complete");
}
