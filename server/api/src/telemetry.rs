//! Framework and hardware observability (`GET /metrics`, `GET /system`, `GET /hardware`).
//!
//! - Captures live serving telemetry (throughput rings, peak TPS, avg TTFT, recent request log).
//! - Probes host & GPU hardware metrics on a dedicated background thread (`loom-hw-probe`) so
//!   HTTP handlers never hold locks across subprocess calls or block on driver stalls.
//! - Serializes all JSON responses via typed `serde::Serialize` structs with strict finiteness
//!   sanitization so `NaN`/`Inf` values never corrupt JSON or Prometheus output.

use crate::protocol::unix_timestamp_secs;
use loom_ffi::{LoomDrafterKind, LoomModelCapabilities, LoomTelemetrySnapshot};
use loom_scheduler::SchedulerStats;
use serde::Serialize;
use std::collections::VecDeque;
use std::env;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const CMD_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CMD_STDOUT_BYTES: usize = 2 * 1024 * 1024;

const MAX_RECENT_REQUESTS: usize = 24;
const MAX_TPS_HISTORY: usize = 60;
const HW_REFRESH_TTL: Duration = Duration::from_millis(1000);
const DISK_REFRESH_TTL: Duration = Duration::from_secs(10);

#[inline]
pub fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn round2(v: f64) -> f64 {
    (finite_or_zero(v) * 100.0).round() / 100.0
}

#[inline]
fn finite_opt(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

/// Immutable server/engine startup metadata exposed on `/system`.
#[derive(Debug, Clone)]
pub struct ServerRuntimeMeta {
    pub model_dir: String,
    pub device_id: i32,
    pub effective_draft_k: u32,
    pub draft_mode: &'static str,
    pub prefill_chunk_size: usize,
    pub dense_quant: String,
    pub vram_budget_gib: Option<f64>,
    pub ram_budget_gib: Option<f64>,
    pub cpu_cores_cfg: u32,
}

impl Default for ServerRuntimeMeta {
    fn default() -> Self {
        Self {
            model_dir: String::new(),
            device_id: 0,
            effective_draft_k: 0,
            draft_mode: "auto",
            prefill_chunk_size: 16384,
            dense_quant: "auto".to_string(),
            vram_budget_gib: None,
            ram_budget_gib: None,
            cpu_cores_cfg: 0,
        }
    }
}

/// Completed request performance record for `/system`.
#[derive(Debug, Clone, Serialize)]
pub struct RequestRecord {
    pub timestamp: u64,
    pub endpoint: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub total_ms: f64,
    pub finish_reason: String,
}

struct RuntimeStatsInner {
    recent_requests: VecDeque<RequestRecord>,
    tps_history: VecDeque<f64>,
    l1_hit_history: VecDeque<f64>,
    spec_accept_history: VecDeque<f64>,
    prefix_reuse_history: VecDeque<f64>,
    hisparse_hit_history: VecDeque<f64>,
    live_tps: f64,
    peak_tps: f64,
    last_sample: Option<(Instant, u64)>,
    total_ttft_ms_sum: f64,
    total_ttft_samples: u64,
    total_prompt_tokens: u64,
    total_cached_prompt_tokens: u64,
}

#[derive(Clone)]
pub struct RuntimeStats {
    inner: Arc<Mutex<RuntimeStatsInner>>,
}

#[derive(Debug, Clone)]
pub struct RuntimeStatsSnapshot {
    pub live_tps: f64,
    pub peak_tps: f64,
    pub avg_ttft_ms: f64,
    pub total_prompt_tokens: u64,
    pub total_cached_prompt_tokens: u64,
    pub tps_history: Vec<f64>,
    pub l1_hit_history: Vec<f64>,
    pub spec_accept_history: Vec<f64>,
    pub prefix_reuse_history: Vec<f64>,
    pub hisparse_hit_history: Vec<f64>,
    pub recent_requests: Vec<RequestRecord>,
}

fn push_ring(buf: &mut VecDeque<f64>, val: f64) {
    if buf.len() >= MAX_TPS_HISTORY {
        buf.pop_front();
    }
    buf.push_back(round2(val));
}

pub fn compute_spec_accept_rate(avg_draft_accept_len: f64, draft_k: u32) -> f64 {
    if draft_k == 0 || !avg_draft_accept_len.is_finite() || avg_draft_accept_len < 1.0 {
        return 0.0;
    }
    ((avg_draft_accept_len - 1.0) / f64::from(draft_k)).clamp(0.0, 1.0)
}

pub fn compute_prefix_cache_hit_rate(hits: u64, misses: u64) -> f64 {
    let total = hits.saturating_add(misses);
    if total > 0 {
        (hits as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub fn compute_prefix_token_reuse_rate(cached_tokens: u64, prompt_tokens: u64) -> f64 {
    if prompt_tokens > 0 {
        (cached_tokens as f64 / prompt_tokens as f64).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn make_zero_ring() -> VecDeque<f64> {
    let mut ring = VecDeque::with_capacity(MAX_TPS_HISTORY);
    ring.resize(MAX_TPS_HISTORY, 0.0);
    ring
}

impl RuntimeStatsInner {
    fn compute_ring_pcts(
        &self,
        telem: &LoomTelemetrySnapshot,
        draft_k: u32,
    ) -> (f64, f64, f64, f64) {
        let l1_pct = (finite_or_zero(telem.gpu_expert_hit_rate) * 100.0).clamp(0.0, 100.0);
        let spec_pct = (compute_spec_accept_rate(telem.avg_draft_accept_len, draft_k) * 100.0)
            .clamp(0.0, 100.0);
        let prefix_pct = if self.total_prompt_tokens > 0 {
            compute_prefix_token_reuse_rate(
                self.total_cached_prompt_tokens,
                self.total_prompt_tokens,
            ) * 100.0
        } else {
            compute_prefix_cache_hit_rate(telem.prefix_cache_hits, telem.prefix_cache_misses)
                * 100.0
        };
        let hisparse_pct = (finite_or_zero(telem.hisparse_kv_hit_rate) * 100.0).clamp(0.0, 100.0);
        (l1_pct, spec_pct, prefix_pct, hisparse_pct)
    }

    fn push_sample_rings(&mut self, tps: f64, pcts: (f64, f64, f64, f64)) {
        push_ring(&mut self.tps_history, tps);
        push_ring(&mut self.l1_hit_history, pcts.0);
        push_ring(&mut self.spec_accept_history, pcts.1);
        push_ring(&mut self.prefix_reuse_history, pcts.2);
        push_ring(&mut self.hisparse_hit_history, pcts.3);
    }
}

impl RuntimeStats {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(RuntimeStatsInner {
                recent_requests: VecDeque::with_capacity(MAX_RECENT_REQUESTS),
                tps_history: make_zero_ring(),
                l1_hit_history: make_zero_ring(),
                spec_accept_history: make_zero_ring(),
                prefix_reuse_history: make_zero_ring(),
                hisparse_hit_history: make_zero_ring(),
                live_tps: 0.0,
                peak_tps: 0.0,
                last_sample: None,
                total_ttft_ms_sum: 0.0,
                total_ttft_samples: 0,
                total_prompt_tokens: 0,
                total_cached_prompt_tokens: 0,
            })),
        }
    }

    pub fn record_request(&self, mut record: RequestRecord) {
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        if record.ttft_ms.is_finite() && record.ttft_ms >= 0.0 {
            g.total_ttft_ms_sum += record.ttft_ms;
            g.total_ttft_samples += 1;
        }
        g.total_prompt_tokens = g
            .total_prompt_tokens
            .saturating_add(record.prompt_tokens as u64);
        g.total_cached_prompt_tokens = g
            .total_cached_prompt_tokens
            .saturating_add(record.cached_prompt_tokens as u64);
        if record.completion_tokens >= 4
            && record.total_ms >= 10.0
            && record.decode_tps.is_finite()
            && record.decode_tps > g.peak_tps
        {
            g.peak_tps = record.decode_tps;
        }
        if g.recent_requests.len() >= MAX_RECENT_REQUESTS {
            g.recent_requests.pop_back();
        }
        record.timestamp = unix_timestamp_secs();
        record.ttft_ms = round2(record.ttft_ms);
        record.decode_tps = round2(record.decode_tps);
        record.total_ms = round2(record.total_ms);
        g.recent_requests.push_front(record);
    }

    pub fn record_completion_sample(
        &self,
        decode_tps: f64,
        total_tokens_generated: u64,
        telem: &LoomTelemetrySnapshot,
        draft_k: u32,
    ) {
        let Ok(mut g) = self.inner.lock() else { return };
        let pcts = g.compute_ring_pcts(telem, draft_k);
        g.push_sample_rings(finite_or_zero(decode_tps).max(0.0), pcts);
        g.last_sample = Some((Instant::now(), total_tokens_generated));
    }

    pub fn snapshot_and_sample(
        &self,
        total_tokens_generated: u64,
        telem: &LoomTelemetrySnapshot,
        draft_k: u32,
    ) -> RuntimeStatsSnapshot {
        let Ok(mut g) = self.inner.lock() else {
            return RuntimeStatsSnapshot {
                live_tps: 0.0,
                peak_tps: 0.0,
                avg_ttft_ms: 0.0,
                total_prompt_tokens: 0,
                total_cached_prompt_tokens: 0,
                tps_history: Vec::new(),
                l1_hit_history: Vec::new(),
                spec_accept_history: Vec::new(),
                prefix_reuse_history: Vec::new(),
                hisparse_hit_history: Vec::new(),
                recent_requests: Vec::new(),
            };
        };
        let now = Instant::now();
        let pcts = g.compute_ring_pcts(telem, draft_k);
        match g.last_sample {
            None => {
                g.last_sample = Some((now, total_tokens_generated));
                if let Some(last) = g.l1_hit_history.back_mut() {
                    *last = round2(pcts.0);
                }
                if let Some(last) = g.spec_accept_history.back_mut() {
                    *last = round2(pcts.1);
                }
                if let Some(last) = g.prefix_reuse_history.back_mut() {
                    *last = round2(pcts.2);
                }
                if let Some(last) = g.hisparse_hit_history.back_mut() {
                    *last = round2(pcts.3);
                }
            }
            Some((prev_t, prev_tok)) => {
                let dt = now.duration_since(prev_t).as_secs_f64();
                if dt >= 0.45 {
                    let live = finite_or_zero(
                        (total_tokens_generated.saturating_sub(prev_tok) as f64) / dt,
                    );
                    g.live_tps = live;
                    if live > g.peak_tps {
                        g.peak_tps = live;
                    }
                    g.push_sample_rings(live, pcts);
                    g.last_sample = Some((now, total_tokens_generated));
                }
            }
        }
        let avg_ttft_ms = if g.total_ttft_samples > 0 {
            finite_or_zero(g.total_ttft_ms_sum / g.total_ttft_samples as f64)
        } else {
            0.0
        };
        RuntimeStatsSnapshot {
            live_tps: round2(g.live_tps),
            peak_tps: round2(g.peak_tps),
            avg_ttft_ms: round2(avg_ttft_ms),
            total_prompt_tokens: g.total_prompt_tokens,
            total_cached_prompt_tokens: g.total_cached_prompt_tokens,
            tps_history: g.tps_history.iter().copied().collect(),
            l1_hit_history: g.l1_hit_history.iter().copied().collect(),
            spec_accept_history: g.spec_accept_history.iter().copied().collect(),
            prefix_reuse_history: g.prefix_reuse_history.iter().copied().collect(),
            hisparse_hit_history: g.hisparse_hit_history.iter().copied().collect(),
            recent_requests: g.recent_requests.iter().cloned().collect(),
        }
    }
}

impl Default for RuntimeStats {
    fn default() -> Self {
        Self::new()
    }
}

// Hardware Telemetry Snapshot & Non-Blocking Background Probe

#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuTelemetry {
    pub model: String,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub utilization_pct: f64,
    pub load_avg_1m: f64,
    pub load_avg_5m: f64,
    pub load_avg_15m: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MemoryTelemetry {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub available_bytes: u64,
    pub process_rss_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuTelemetry {
    pub available: bool,
    pub vendor: String,
    pub name: String,
    pub driver_version: String,
    pub is_unified_memory: bool,
    pub core_count: Option<u32>,
    pub utilization_pct: Option<f64>,
    pub memory_util_pct: Option<f64>,
    pub renderer_util_pct: Option<f64>,
    pub tiler_util_pct: Option<f64>,
    pub memory_used_bytes: u64,
    pub memory_total_bytes: u64,
    pub temperature_c: Option<f64>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub fan_speed_pct: Option<f64>,
    pub pcie_gen: Option<u32>,
    pub pcie_width: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StorageTelemetry {
    pub path: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareSnapshot {
    pub hostname: String,
    pub os: String,
    pub arch: String,
    pub os_version: String,
    pub cpu: CpuTelemetry,
    pub memory: MemoryTelemetry,
    pub gpu: GpuTelemetry,
    pub storage: StorageTelemetry,
}

impl HardwareSnapshot {
    fn sanitized(mut self) -> Self {
        self.cpu.utilization_pct = finite_or_zero(self.cpu.utilization_pct);
        self.cpu.load_avg_1m = finite_or_zero(self.cpu.load_avg_1m);
        self.cpu.load_avg_5m = finite_or_zero(self.cpu.load_avg_5m);
        self.cpu.load_avg_15m = finite_or_zero(self.cpu.load_avg_15m);
        self.gpu.utilization_pct = finite_opt(self.gpu.utilization_pct);
        self.gpu.memory_util_pct = finite_opt(self.gpu.memory_util_pct);
        self.gpu.renderer_util_pct = finite_opt(self.gpu.renderer_util_pct);
        self.gpu.tiler_util_pct = finite_opt(self.gpu.tiler_util_pct);
        self.gpu.temperature_c = finite_opt(self.gpu.temperature_c);
        self.gpu.power_draw_w = finite_opt(self.gpu.power_draw_w);
        self.gpu.power_limit_w = finite_opt(self.gpu.power_limit_w);
        self.gpu.fan_speed_pct = finite_opt(self.gpu.fan_speed_pct);
        self
    }
}

struct StaticHostInfo {
    hostname: String,
    os_version: String,
    cpu_model: String,
    logical_cores: u32,
    physical_cores: u32,
    mem_total_bytes: u64,
}

struct CachedHardware {
    snapshot: HardwareSnapshot,
    updated_at: Option<Instant>,
}

struct ProbeShared {
    cache: RwLock<CachedHardware>,
    wakeup: (Mutex<bool>, Condvar),
    stop: AtomicBool,
}

/// Non-blocking hardware telemetry probe backed by a dedicated background refresher thread.
#[derive(Clone)]
pub struct HardwareProbe {
    shared: Arc<ProbeShared>,
    worker: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl HardwareProbe {
    pub fn new(device_id: i32, model_dir: &str) -> Self {
        let storage_path = if !model_dir.is_empty() && Path::new(model_dir).exists() {
            model_dir.to_string()
        } else {
            ".".to_string()
        };
        let initial = HardwareSnapshot {
            hostname: String::new(),
            os: env::consts::OS.to_string(),
            arch: env::consts::ARCH.to_string(),
            os_version: String::new(),
            storage: StorageTelemetry {
                path: storage_path.clone(),
                total_bytes: 0,
                free_bytes: 0,
            },
            ..HardwareSnapshot::default()
        };
        let shared = Arc::new(ProbeShared {
            cache: RwLock::new(CachedHardware {
                snapshot: initial,
                updated_at: None,
            }),
            wakeup: (Mutex::new(true), Condvar::new()),
            stop: AtomicBool::new(false),
        });

        let bg_shared = Arc::clone(&shared);
        let dev_id = device_id.max(0);
        let handle = match thread::Builder::new()
            .name("loom-hw-probe".to_string())
            .spawn(move || {
                run_hw_probe_loop(bg_shared, dev_id, storage_path);
            }) {
            Ok(h) => Some(h),
            Err(err) => {
                tracing::warn!(error = %err, "failed to spawn hardware telemetry probe thread");
                None
            }
        };

        Self {
            shared,
            worker: Arc::new(Mutex::new(handle)),
        }
    }

    /// Return the latest hardware snapshot without ever executing subprocesses on the caller thread.
    /// Signals the background probe thread asynchronously if the cached sample is older than `HW_REFRESH_TTL`.
    pub fn sample(&self, engine_telem: Option<&LoomTelemetrySnapshot>) -> HardwareSnapshot {
        let (mut snap, stale) = match self.shared.cache.read() {
            Ok(guard) => {
                let is_stale = guard
                    .updated_at
                    .is_none_or(|ts| ts.elapsed() >= HW_REFRESH_TTL);
                (guard.snapshot.clone(), is_stale)
            }
            Err(_) => (HardwareSnapshot::default(), true),
        };
        if stale {
            if let Ok(mut pending) = self.shared.wakeup.0.lock() {
                *pending = true;
                self.shared.wakeup.1.notify_one();
            }
        }
        apply_engine_gpu_fallback(&mut snap.gpu, engine_telem);
        snap.sanitized()
    }

    /// Gracefully stop the background hardware probe thread.
    pub fn shutdown(&self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Ok(mut pending) = self.shared.wakeup.0.lock() {
            *pending = true;
            self.shared.wakeup.1.notify_all();
        }
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(h) = guard.take() {
                if h.join().is_err() {
                    tracing::error!("hardware probe thread panicked during shutdown");
                }
            }
        }
    }
}

fn run_hw_probe_loop(shared: Arc<ProbeShared>, device_id: i32, storage_path: String) {
    let mut static_info: Option<StaticHostInfo> = None;
    let mut cached_disk: Option<(Instant, StorageTelemetry)> = None;
    #[cfg(target_os = "linux")]
    let mut prev_cpu_ticks: Option<(u64, u64)> = None;

    while !shared.stop.load(Ordering::Acquire) {
        // Wait for an explicit refresh signal or shutdown.
        {
            let Ok(mut pending) = shared.wakeup.0.lock() else {
                return;
            };
            while !*pending && !shared.stop.load(Ordering::Acquire) {
                match shared
                    .wakeup
                    .1
                    .wait_timeout(pending, Duration::from_secs(5))
                {
                    Ok((g, _)) => pending = g,
                    Err(_) => return,
                }
            }
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            *pending = false;
        }

        let now = Instant::now();
        let disk = match cached_disk {
            Some((ts, ref d)) if now.duration_since(ts) < DISK_REFRESH_TTL => d.clone(),
            _ => {
                let d = probe_disk_usage(&storage_path);
                cached_disk = Some((now, d.clone()));
                d
            }
        };

        let sinfo = static_info.get_or_insert_with(collect_static_host_info);
        let mut snap = HardwareSnapshot {
            hostname: sinfo.hostname.clone(),
            os: env::consts::OS.to_string(),
            arch: env::consts::ARCH.to_string(),
            os_version: sinfo.os_version.clone(),
            cpu: CpuTelemetry {
                model: sinfo.cpu_model.clone(),
                logical_cores: sinfo.logical_cores,
                physical_cores: sinfo.physical_cores,
                ..CpuTelemetry::default()
            },
            memory: MemoryTelemetry {
                total_bytes: sinfo.mem_total_bytes,
                ..MemoryTelemetry::default()
            },
            gpu: GpuTelemetry::default(),
            storage: disk,
        };

        #[cfg(target_os = "linux")]
        collect_linux_dynamic(&mut snap, device_id, &mut prev_cpu_ticks);

        #[cfg(target_os = "macos")]
        {
            let _ = device_id;
            collect_macos_dynamic(&mut snap);
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = device_id;

        if let Ok(mut guard) = shared.cache.write() {
            guard.snapshot = snap.sanitized();
            guard.updated_at = Some(Instant::now());
        }
    }
}

fn apply_engine_gpu_fallback(gpu: &mut GpuTelemetry, engine_telem: Option<&LoomTelemetrySnapshot>) {
    let Some(t) = engine_telem else {
        return;
    };
    if t.is_unified_memory != 0 {
        gpu.is_unified_memory = true;
    }
    if gpu.memory_total_bytes == 0 && t.vram_total_bytes > 0 {
        gpu.memory_total_bytes = t.vram_total_bytes;
    }
    if gpu.memory_used_bytes == 0 && t.vram_used_bytes > 0 {
        gpu.memory_used_bytes = t.vram_used_bytes;
    }
    if gpu.memory_util_pct.is_none() && gpu.memory_total_bytes > 0 {
        let pct = (gpu.memory_used_bytes as f64 / gpu.memory_total_bytes as f64) * 100.0;
        gpu.memory_util_pct = Some(pct.clamp(0.0, 100.0));
    }
}

pub fn run_cmd_stdout_with_timeout(bin: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let reader = child.stdout.take().map(|mut stdout| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let mut scratch = [0u8; 8192];
            loop {
                match stdout.read(&mut scratch) {
                    Ok(0) => break,
                    Ok(n) => {
                        let remaining = MAX_CMD_STDOUT_BYTES.saturating_sub(buf.len());
                        if remaining > 0 {
                            buf.extend_from_slice(&scratch[..n.min(remaining)]);
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            buf
        })
    });

    let deadline = Instant::now() + timeout;
    let mut reaped = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                reaped = true;
                break Some(st);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let reap_deadline = Instant::now() + Duration::from_millis(100);
                    while Instant::now() < reap_deadline {
                        if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                            reaped = true;
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.try_wait();
                break None;
            }
        }
    };

    let status = status?;
    if !status.success() {
        return None;
    }
    let bytes = if reaped {
        reader.and_then(|h| h.join().ok()).unwrap_or_default()
    } else {
        Vec::new()
    };
    String::from_utf8(bytes).ok()
}

fn run_cmd_stdout(bin: &str, args: &[&str]) -> Option<String> {
    run_cmd_stdout_with_timeout(bin, args, CMD_PROBE_TIMEOUT)
}

fn probe_disk_usage(path: &str) -> StorageTelemetry {
    let mut out = StorageTelemetry {
        path: path.to_string(),
        total_bytes: 0,
        free_bytes: 0,
    };
    if let Some(txt) = run_cmd_stdout("df", &["-kP", path]) {
        if let Some((tot, free)) = parse_df_kp(&txt) {
            out.total_bytes = tot;
            out.free_bytes = free;
        }
    }
    out
}

pub fn parse_df_kp(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() < 4 {
        return None;
    }
    let total_kb = cols[1].parse::<u64>().ok()?;
    let avail_kb = cols[3].parse::<u64>().ok()?;
    Some((total_kb.saturating_mul(1024), avail_kb.saturating_mul(1024)))
}

fn collect_static_host_info() -> StaticHostInfo {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);

    #[cfg(target_os = "linux")]
    {
        let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "linux".to_string());
        let os_version = std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .ok()
            .map(|s| format!("Linux {}", s.trim()))
            .unwrap_or_else(|| "Linux".to_string());
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let (cpu_model, phys) = parse_proc_cpuinfo(&cpuinfo, logical);
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let (mem_total, _) = parse_proc_meminfo(&meminfo);
        StaticHostInfo {
            hostname,
            os_version,
            cpu_model,
            logical_cores: logical,
            physical_cores: phys,
            mem_total_bytes: mem_total,
        }
    }

    #[cfg(target_os = "macos")]
    {
        let hostname = run_cmd_stdout("sysctl", &["-n", "kern.hostname"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "macos".to_string());
        let os_rel = run_cmd_stdout("sysctl", &["-n", "kern.osrelease"])
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let os_version = if os_rel.is_empty() {
            "macOS".to_string()
        } else {
            format!("macOS (Darwin {os_rel})")
        };
        let cpu_model = run_cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let physical = run_cmd_stdout("sysctl", &["-n", "hw.physicalcpu"])
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(logical);
        let mem_total = run_cmd_stdout("sysctl", &["-n", "hw.memsize"])
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        StaticHostInfo {
            hostname,
            os_version,
            cpu_model,
            logical_cores: logical,
            physical_cores: physical,
            mem_total_bytes: mem_total,
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        StaticHostInfo {
            hostname: "localhost".to_string(),
            os_version: String::new(),
            cpu_model: env::consts::ARCH.to_string(),
            logical_cores: logical,
            physical_cores: logical,
            mem_total_bytes: 0,
        }
    }
}

#[cfg(target_os = "linux")]
fn collect_linux_dynamic(
    snap: &mut HardwareSnapshot,
    device_id: i32,
    prev_ticks: &mut Option<(u64, u64)>,
) {
    if let Ok(la) = std::fs::read_to_string("/proc/loadavg") {
        let (l1, l5, l15) = parse_proc_loadavg(&la);
        snap.cpu.load_avg_1m = l1;
        snap.cpu.load_avg_5m = l5;
        snap.cpu.load_avg_15m = l15;
    }
    if let Ok(stat) = std::fs::read_to_string("/proc/stat") {
        if let Some((total, idle)) = parse_proc_stat_cpu(&stat) {
            if let Some((pt, pi)) = *prev_ticks {
                let dt = total.saturating_sub(pt);
                let di = idle.saturating_sub(pi);
                if dt > 0 {
                    snap.cpu.utilization_pct =
                        (((dt.saturating_sub(di)) as f64) / (dt as f64) * 100.0).clamp(0.0, 100.0);
                }
            } else if snap.cpu.logical_cores > 0 {
                snap.cpu.utilization_pct = ((snap.cpu.load_avg_1m / snap.cpu.logical_cores as f64)
                    * 100.0)
                    .clamp(0.0, 100.0);
            }
            *prev_ticks = Some((total, idle));
        }
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let (total, avail) = parse_proc_meminfo(&meminfo);
        if total > 0 {
            snap.memory.total_bytes = total;
            snap.memory.available_bytes = avail;
            snap.memory.used_bytes = total.saturating_sub(avail);
        }
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        snap.memory.process_rss_bytes = parse_proc_self_rss(&status);
    }

    let dev_arg = device_id.to_string();
    let query = "name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,fan.speed,pcie.link.gen.current,pcie.link.width.current";
    let args = [
        "--query-gpu",
        query,
        "--format=csv,noheader,nounits",
        "-i",
        dev_arg.as_str(),
    ];
    for bin in [
        "nvidia-smi",
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
    ] {
        if let Some(out) = run_cmd_stdout(bin, &args) {
            if let Some(gpu) = parse_nvidia_smi_csv(&out) {
                snap.gpu = gpu;
                break;
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn collect_macos_dynamic(snap: &mut HardwareSnapshot) {
    if let Some(la) = run_cmd_stdout("sysctl", &["-n", "vm.loadavg"]) {
        let (l1, l5, l15) = parse_macos_loadavg(&la);
        snap.cpu.load_avg_1m = l1;
        snap.cpu.load_avg_5m = l5;
        snap.cpu.load_avg_15m = l15;
    }
    if let Some(ps_cpu) = run_cmd_stdout("ps", &["-A", "-o", "%cpu="]) {
        let sum: f64 = ps_cpu
            .lines()
            .filter_map(|l| l.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .sum();
        let cores = snap.cpu.logical_cores.max(1) as f64;
        snap.cpu.utilization_pct = (sum / cores).clamp(0.0, 100.0);
    }
    if let Some(vm) = run_cmd_stdout("vm_stat", &[]) {
        let used = parse_macos_vm_stat_used(&vm);
        if used > 0 && snap.memory.total_bytes > 0 {
            snap.memory.used_bytes = used.min(snap.memory.total_bytes);
            snap.memory.available_bytes = snap.memory.total_bytes.saturating_sub(used);
        }
    }
    let pid = std::process::id().to_string();
    if let Some(rss) = run_cmd_stdout("ps", &["-o", "rss=", "-p", &pid]) {
        if let Ok(kb) = rss.trim().parse::<u64>() {
            snap.memory.process_rss_bytes = kb.saturating_mul(1024);
        }
    }
    if let Some(io) = run_cmd_stdout(
        "ioreg",
        &["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
    ) {
        if let Some(mut gpu) = parse_macos_ioaccelerator(&io) {
            if gpu.memory_total_bytes == 0 && snap.memory.total_bytes > 0 {
                gpu.memory_total_bytes = snap.memory.total_bytes;
            }
            snap.gpu = gpu;
        }
    }
}

// Pure platform telemetry parsers.

#[cfg(any(target_os = "linux", test))]
pub fn parse_proc_cpuinfo(text: &str, fallback_logical: u32) -> (String, u32) {
    let mut model = String::new();
    let mut cpu_cores: Option<u32> = None;
    for line in text.lines() {
        if model.is_empty() && line.starts_with("model name") {
            if let Some((_, rhs)) = line.split_once(':') {
                model = rhs.trim().to_string();
            }
        } else if cpu_cores.is_none() && line.starts_with("cpu cores") {
            if let Some((_, rhs)) = line.split_once(':') {
                cpu_cores = rhs.trim().parse::<u32>().ok();
            }
        }
        if !model.is_empty() && cpu_cores.is_some() {
            break;
        }
    }
    if model.is_empty() {
        model = env::consts::ARCH.to_string();
    }
    (model, cpu_cores.unwrap_or(fallback_logical))
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_proc_meminfo(text: &str) -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    (total_kb.saturating_mul(1024), avail_kb.saturating_mul(1024))
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_proc_self_rss(text: &str) -> u64 {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

pub fn parse_proc_loadavg(text: &str) -> (f64, f64, f64) {
    let mut it = text.split_whitespace();
    let l1 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let l5 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let l15 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    (finite_or_zero(l1), finite_or_zero(l5), finite_or_zero(l15))
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_proc_stat_cpu(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));
    let total: u64 = vals.iter().copied().sum();
    Some((total, idle))
}

#[cfg(any(target_os = "linux", test))]
pub fn parse_nvidia_smi_csv(text: &str) -> Option<GpuTelemetry> {
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if cols.len() < 14 {
        return None;
    }
    let parse_opt_f64 = |s: &str| -> Option<f64> {
        let v = s.parse::<f64>().ok()?;
        v.is_finite().then_some(v)
    };
    let parse_opt_u32 = |s: &str| -> Option<u32> { s.parse::<u32>().ok() };
    let mem_used_mib = parse_opt_f64(cols[4]).unwrap_or(0.0);
    let mem_total_mib = parse_opt_f64(cols[5]).unwrap_or(0.0);
    Some(GpuTelemetry {
        available: true,
        vendor: "NVIDIA".to_string(),
        name: cols[0].to_string(),
        driver_version: cols[1].to_string(),
        is_unified_memory: false,
        core_count: None,
        utilization_pct: parse_opt_f64(cols[2]),
        memory_util_pct: parse_opt_f64(cols[3]),
        renderer_util_pct: None,
        tiler_util_pct: None,
        memory_used_bytes: (mem_used_mib * 1024.0 * 1024.0) as u64,
        memory_total_bytes: (mem_total_mib * 1024.0 * 1024.0) as u64,
        temperature_c: parse_opt_f64(cols[6]),
        power_draw_w: parse_opt_f64(cols[7]),
        power_limit_w: parse_opt_f64(cols[8]),
        sm_clock_mhz: parse_opt_u32(cols[9]),
        mem_clock_mhz: parse_opt_u32(cols[10]),
        fan_speed_pct: parse_opt_f64(cols[11]),
        pcie_gen: parse_opt_u32(cols[12]),
        pcie_width: parse_opt_u32(cols[13]),
    })
}

#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_loadavg(text: &str) -> (f64, f64, f64) {
    let cleaned = text.trim().trim_matches(|c| c == '{' || c == '}');
    parse_proc_loadavg(cleaned)
}

#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_vm_stat_used(text: &str) -> u64 {
    let mut page_size = 16384u64;
    let mut active = 0u64;
    let mut wired = 0u64;
    let mut compressed = 0u64;
    for line in text.lines() {
        if let Some(pos) = line.find("page size of ") {
            let tail = &line[pos + "page size of ".len()..];
            if let Some(ps) = tail
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                page_size = ps;
            }
        } else if let Some((k, v)) = line.split_once(':') {
            let n = v.trim().trim_end_matches('.').parse::<u64>().unwrap_or(0);
            match k.trim() {
                "Pages active" => active = n,
                "Pages wired down" => wired = n,
                "Pages occupied by compressor" => compressed = n,
                _ => {}
            }
        }
    }
    active
        .saturating_add(wired)
        .saturating_add(compressed)
        .saturating_mul(page_size)
}

#[cfg(any(target_os = "macos", test))]
pub fn parse_macos_ioaccelerator(text: &str) -> Option<GpuTelemetry> {
    let mut name = String::new();
    let mut core_count: Option<u32> = None;
    let mut dev_util: Option<f64> = None;
    let mut rend_util: Option<f64> = None;
    let mut tiler_util: Option<f64> = None;
    let mut in_use_bytes: u64 = 0;

    for line in text.lines() {
        let t = line.trim();
        if name.is_empty() && t.starts_with("\"model\"") {
            if let Some((_, rhs)) = t.split_once('=') {
                name = rhs.trim().trim_matches('"').to_string();
            }
        } else if core_count.is_none() && t.starts_with("\"gpu-core-count\"") {
            if let Some((_, rhs)) = t.split_once('=') {
                core_count = rhs.trim().parse::<u32>().ok();
            }
        } else if t.starts_with("\"PerformanceStatistics\"") {
            dev_util = extract_ioreg_number(t, "\"Device Utilization %\"=");
            rend_util = extract_ioreg_number(t, "\"Renderer Utilization %\"=");
            tiler_util = extract_ioreg_number(t, "\"Tiler Utilization %\"=");
            if let Some(v) = extract_ioreg_number(t, "\"In use system memory\"=") {
                in_use_bytes = v.max(0.0) as u64;
            }
        }
    }

    if name.is_empty() && core_count.is_none() && dev_util.is_none() {
        return None;
    }
    if name.is_empty() {
        name = "Apple GPU".to_string();
    }
    Some(GpuTelemetry {
        available: true,
        vendor: "Apple".to_string(),
        name,
        driver_version: "Metal 4".to_string(),
        is_unified_memory: true,
        core_count,
        utilization_pct: dev_util,
        memory_util_pct: None,
        renderer_util_pct: rend_util,
        tiler_util_pct: tiler_util,
        memory_used_bytes: in_use_bytes,
        memory_total_bytes: 0,
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
        sm_clock_mhz: None,
        mem_clock_mhz: None,
        fan_speed_pct: None,
        pcie_gen: None,
        pcie_width: None,
    })
}

#[cfg(any(target_os = "macos", test))]
fn extract_ioreg_number(line: &str, key: &str) -> Option<f64> {
    let start = line.find(key)? + key.len();
    let tail = &line[start..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(tail.len());
    let v = tail[..end].parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

// Typed JSON & Prometheus Expositions

#[derive(Debug, Serialize)]
pub struct MetricsResponse {
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub is_unified_memory: bool,
    pub host_pinned_bytes: u64,
    pub host_kv_used_bytes: u64,
    pub gpu_expert_hit_rate: f64,
    pub gpu_expert_hits: u64,
    pub gpu_expert_misses: u64,
    pub gpu_expert_cache_slots: u32,
    pub gpu_expert_cache_used: u32,
    pub hisparse_kv_hit_rate: f64,
    pub avg_draft_accept_len: f64,
    pub engram_prefetch_ready_rate: f64,
    pub engram_prefetch_wait_us: f64,
    pub l3_prefetch_hit_rate: f64,
    pub measured_imc_gbps: f64,
    pub prefix_cache_hit_rate: f64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_cache_tokens_saved: u64,
    pub prefix_cache_bytes_used: u64,
    pub hotset_preloaded_l1: u32,
    pub hotset_preloaded_l2: u32,
    pub hotset_tokens_observed: u64,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub total_submitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_tokens_generated: u64,
}

impl MetricsResponse {
    pub fn from_snapshot(t: &LoomTelemetrySnapshot, s: &SchedulerStats) -> Self {
        Self {
            vram_used_bytes: t.vram_used_bytes,
            vram_total_bytes: t.vram_total_bytes,
            is_unified_memory: t.is_unified_memory != 0,
            host_pinned_bytes: t.host_pinned_bytes,
            host_kv_used_bytes: t.host_kv_used_bytes,
            gpu_expert_hit_rate: finite_or_zero(t.gpu_expert_hit_rate),
            gpu_expert_hits: t.gpu_expert_hits,
            gpu_expert_misses: t.gpu_expert_misses,
            gpu_expert_cache_slots: t.gpu_expert_cache_slots,
            gpu_expert_cache_used: t.gpu_expert_cache_used,
            hisparse_kv_hit_rate: finite_or_zero(t.hisparse_kv_hit_rate),
            avg_draft_accept_len: finite_or_zero(t.avg_draft_accept_len),
            engram_prefetch_ready_rate: finite_or_zero(t.engram_prefetch_ready_rate),
            engram_prefetch_wait_us: finite_or_zero(t.engram_prefetch_wait_us),
            l3_prefetch_hit_rate: finite_or_zero(t.l3_prefetch_hit_rate),
            measured_imc_gbps: finite_or_zero(t.measured_imc_gbps),
            prefix_cache_hit_rate: compute_prefix_cache_hit_rate(
                t.prefix_cache_hits,
                t.prefix_cache_misses,
            ),
            prefix_cache_hits: t.prefix_cache_hits,
            prefix_cache_misses: t.prefix_cache_misses,
            prefix_cache_tokens_saved: t.prefix_cache_tokens_saved,
            prefix_cache_bytes_used: t.prefix_cache_bytes_used,
            hotset_preloaded_l1: t.hotset_preloaded_l1,
            hotset_preloaded_l2: t.hotset_preloaded_l2,
            hotset_tokens_observed: t.hotset_tokens_observed,
            active_requests: s.active_requests,
            queued_requests: s.queued_requests,
            total_submitted: s.total_submitted,
            total_completed: s.total_completed,
            total_cancelled: s.total_cancelled,
            total_tokens_generated: s.total_tokens_generated,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ShuttleInfo {
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub is_unified_memory: bool,
    pub host_pinned_bytes: u64,
    pub host_kv_used_bytes: u64,
    pub l1_resident_mode: bool,
    pub gpu_expert_hit_rate: f64,
    pub gpu_expert_hits: u64,
    pub gpu_expert_misses: u64,
    pub gpu_expert_cache_slots: u32,
    pub gpu_expert_cache_used: u32,
    pub l3_prefetch_hit_rate: f64,
    pub hisparse_kv_hit_rate: f64,
    pub avg_draft_accept_len: f64,
    pub spec_accept_rate: f64,
    pub engram_prefetch_ready_rate: f64,
    pub engram_prefetch_wait_us: f64,
    pub measured_imc_gbps: f64,
    pub prefix_cache_hit_rate: f64,
    pub prefix_token_reuse_rate: f64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_cache_tokens_saved: u64,
    pub prefix_cache_bytes_used: u64,
    pub hotset_preloaded_l1: u32,
    pub hotset_preloaded_l2: u32,
    pub hotset_tokens_observed: u64,
}

#[derive(Debug, Serialize)]
pub struct ServingInfo {
    pub active_connections: usize,
    pub max_connections: usize,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub total_submitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_prompt_tokens: u64,
    pub total_tokens_generated: u64,
    pub live_tps: f64,
    pub peak_tps: f64,
    pub avg_ttft_ms: f64,
    pub tps_history: Vec<f64>,
    pub l1_hit_history: Vec<f64>,
    pub spec_accept_history: Vec<f64>,
    pub prefix_reuse_history: Vec<f64>,
    pub hisparse_hit_history: Vec<f64>,
    pub recent_requests: Vec<RequestRecord>,
}

#[derive(Debug, Serialize)]
pub struct FrameworkInfo {
    #[serde(flatten)]
    pub residency: crate::worker::ModelResidency,
    pub engine: &'static str,
    pub version: &'static str,
    pub model: String,
    pub model_dir: String,
    pub backend: &'static str,
    pub device_id: i32,
    pub dummy_weights: bool,
    pub layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_context_len: u32,
    pub max_active_seqs: u32,
    pub kv_bytes_per_token_host: u32,
    pub drafter: &'static str,
    pub max_draft_k: u32,
    pub effective_draft_k: u32,
    pub draft_mode: &'static str,
    pub prefill_chunk_size: usize,
    pub dense_quant: String,
    pub vram_budget_gib: Option<f64>,
    pub ram_budget_gib: Option<f64>,
    pub cpu_cores_cfg: u32,
    pub has_engram: bool,
    pub num_engram_layers: u32,
    pub supports_stream_mem_ops: bool,
    pub shuttle: ShuttleInfo,
    pub serving: ServingInfo,
}

#[derive(Debug, Serialize)]
pub struct SystemResponse {
    pub timestamp: u64,
    pub uptime_secs: u64,
    pub framework: FrameworkInfo,
    pub hardware: HardwareSnapshot,
}

pub struct SystemResponseInput<'a> {
    pub residency: crate::worker::ModelResidency,
    pub model_id: &'a str,
    pub caps: &'a LoomModelCapabilities,
    pub dummy_weights: bool,
    pub started_at: u64,
    pub active_conns: usize,
    pub max_conns: usize,
    pub meta: &'a ServerRuntimeMeta,
    pub telem: &'a LoomTelemetrySnapshot,
    pub sched: &'a SchedulerStats,
    pub rt: RuntimeStatsSnapshot,
    pub hw: HardwareSnapshot,
}

pub fn build_system_response(input: SystemResponseInput<'_>) -> SystemResponse {
    let SystemResponseInput {
        residency,
        model_id,
        caps,
        dummy_weights,
        started_at,
        active_conns,
        max_conns,
        meta,
        telem,
        sched,
        rt,
        hw,
    } = input;
    let now = unix_timestamp_secs();
    let uptime_secs = now.saturating_sub(started_at);
    let backend = if telem.is_unified_memory != 0 || hw.gpu.vendor == "Apple" {
        "Metal (Apple UMA)"
    } else if hw.gpu.vendor == "NVIDIA" || telem.vram_total_bytes > 0 {
        "CUDA"
    } else {
        "CPU"
    };
    let drafter = match caps.drafter() {
        LoomDrafterKind::None => "None",
        LoomDrafterKind::Mtp => "MTP",
        LoomDrafterKind::DFly2 => "DFly2/DFlash2",
    };
    let spec_accept_rate =
        compute_spec_accept_rate(telem.avg_draft_accept_len, meta.effective_draft_k);
    let prefix_cache_hit_rate =
        compute_prefix_cache_hit_rate(telem.prefix_cache_hits, telem.prefix_cache_misses);
    let prefix_token_reuse_rate =
        compute_prefix_token_reuse_rate(rt.total_cached_prompt_tokens, rt.total_prompt_tokens);
    let l1_resident_mode = telem.gpu_expert_cache_slots == 0
        && telem.gpu_expert_misses == 0
        && finite_or_zero(telem.gpu_expert_hit_rate) >= 0.9999;

    SystemResponse {
        timestamp: now,
        uptime_secs,
        framework: FrameworkInfo {
            residency,
            engine: "Loom",
            version: env!("CARGO_PKG_VERSION"),
            model: model_id.to_string(),
            model_dir: meta.model_dir.clone(),
            backend,
            device_id: meta.device_id,
            dummy_weights,
            layers: caps.num_layers,
            hidden_size: caps.hidden_size,
            vocab_size: caps.vocab_size,
            max_context_len: caps.max_context_len,
            max_active_seqs: caps.max_active_seqs,
            kv_bytes_per_token_host: caps.kv_bytes_per_token_host,
            drafter,
            max_draft_k: caps.max_draft_k,
            effective_draft_k: meta.effective_draft_k,
            draft_mode: meta.draft_mode,
            prefill_chunk_size: meta.prefill_chunk_size,
            dense_quant: meta.dense_quant.clone(),
            vram_budget_gib: finite_opt(meta.vram_budget_gib),
            ram_budget_gib: finite_opt(meta.ram_budget_gib),
            cpu_cores_cfg: meta.cpu_cores_cfg,
            has_engram: caps.has_engram,
            num_engram_layers: caps.num_engram_layers,
            supports_stream_mem_ops: caps.supports_stream_mem_ops,
            shuttle: ShuttleInfo {
                vram_used_bytes: telem.vram_used_bytes,
                vram_total_bytes: telem.vram_total_bytes,
                is_unified_memory: telem.is_unified_memory != 0,
                host_pinned_bytes: telem.host_pinned_bytes,
                host_kv_used_bytes: telem.host_kv_used_bytes,
                l1_resident_mode,
                gpu_expert_hit_rate: finite_or_zero(telem.gpu_expert_hit_rate),
                gpu_expert_hits: telem.gpu_expert_hits,
                gpu_expert_misses: telem.gpu_expert_misses,
                gpu_expert_cache_slots: telem.gpu_expert_cache_slots,
                gpu_expert_cache_used: telem.gpu_expert_cache_used,
                l3_prefetch_hit_rate: finite_or_zero(telem.l3_prefetch_hit_rate),
                hisparse_kv_hit_rate: finite_or_zero(telem.hisparse_kv_hit_rate),
                avg_draft_accept_len: finite_or_zero(telem.avg_draft_accept_len),
                spec_accept_rate: finite_or_zero(spec_accept_rate),
                engram_prefetch_ready_rate: finite_or_zero(telem.engram_prefetch_ready_rate),
                engram_prefetch_wait_us: finite_or_zero(telem.engram_prefetch_wait_us),
                measured_imc_gbps: finite_or_zero(telem.measured_imc_gbps),
                prefix_cache_hit_rate: finite_or_zero(prefix_cache_hit_rate),
                prefix_token_reuse_rate: finite_or_zero(prefix_token_reuse_rate),
                prefix_cache_hits: telem.prefix_cache_hits,
                prefix_cache_misses: telem.prefix_cache_misses,
                prefix_cache_tokens_saved: telem.prefix_cache_tokens_saved,
                prefix_cache_bytes_used: telem.prefix_cache_bytes_used,
                hotset_preloaded_l1: telem.hotset_preloaded_l1,
                hotset_preloaded_l2: telem.hotset_preloaded_l2,
                hotset_tokens_observed: telem.hotset_tokens_observed,
            },
            serving: ServingInfo {
                active_connections: active_conns,
                max_connections: max_conns,
                active_requests: sched.active_requests,
                queued_requests: sched.queued_requests,
                total_submitted: sched.total_submitted,
                total_completed: sched.total_completed,
                total_cancelled: sched.total_cancelled,
                total_prompt_tokens: rt.total_prompt_tokens,
                total_cached_prompt_tokens: rt.total_cached_prompt_tokens,
                total_tokens_generated: sched.total_tokens_generated,
                live_tps: finite_or_zero(rt.live_tps),
                peak_tps: finite_or_zero(rt.peak_tps),
                avg_ttft_ms: finite_or_zero(rt.avg_ttft_ms),
                tps_history: rt.tps_history,
                l1_hit_history: rt.l1_hit_history,
                spec_accept_history: rt.spec_accept_history,
                prefix_reuse_history: rt.prefix_reuse_history,
                hisparse_hit_history: rt.hisparse_hit_history,
                recent_requests: rt.recent_requests,
            },
        },
        hardware: hw.sanitized(),
    }
}

pub fn format_metrics_prometheus(
    t: &LoomTelemetrySnapshot,
    s: &SchedulerStats,
    hw: &HardwareSnapshot,
) -> String {
    let prefix_hit_rate = compute_prefix_cache_hit_rate(t.prefix_cache_hits, t.prefix_cache_misses);
    let mut out = format!(
        "# TYPE loom_vram_used_bytes gauge\n\
         loom_vram_used_bytes {}\n\
         # TYPE loom_vram_total_bytes gauge\n\
         loom_vram_total_bytes {}\n\
         # TYPE loom_is_unified_memory gauge\n\
         loom_is_unified_memory {}\n\
         # TYPE loom_host_pinned_bytes gauge\n\
         loom_host_pinned_bytes {}\n\
         # TYPE loom_host_kv_used_bytes gauge\n\
         loom_host_kv_used_bytes {}\n\
         # TYPE loom_gpu_expert_hit_rate gauge\n\
         loom_gpu_expert_hit_rate {:.6}\n\
         # TYPE loom_gpu_expert_hits counter\n\
         loom_gpu_expert_hits {}\n\
         # TYPE loom_gpu_expert_misses counter\n\
         loom_gpu_expert_misses {}\n\
         # TYPE loom_gpu_expert_cache_slots gauge\n\
         loom_gpu_expert_cache_slots {}\n\
         # TYPE loom_gpu_expert_cache_used gauge\n\
         loom_gpu_expert_cache_used {}\n\
         # TYPE loom_l3_prefetch_hit_rate gauge\n\
         loom_l3_prefetch_hit_rate {:.6}\n\
         # TYPE loom_measured_imc_gbps gauge\n\
         loom_measured_imc_gbps {:.3}\n\
         # TYPE loom_hisparse_kv_hit_rate gauge\n\
         loom_hisparse_kv_hit_rate {:.6}\n\
         # TYPE loom_avg_draft_accept_len gauge\n\
         loom_avg_draft_accept_len {:.4}\n\
         # TYPE loom_engram_prefetch_ready_rate gauge\n\
         loom_engram_prefetch_ready_rate {:.6}\n\
         # TYPE loom_engram_prefetch_wait_us gauge\n\
         loom_engram_prefetch_wait_us {:.3}\n\
         # TYPE loom_prefix_cache_hit_rate gauge\n\
         loom_prefix_cache_hit_rate {:.6}\n\
         # TYPE loom_prefix_cache_hits counter\n\
         loom_prefix_cache_hits {}\n\
         # TYPE loom_prefix_cache_misses counter\n\
         loom_prefix_cache_misses {}\n\
         # TYPE loom_prefix_cache_tokens_saved counter\n\
         loom_prefix_cache_tokens_saved {}\n\
         # TYPE loom_prefix_cache_bytes_used gauge\n\
         loom_prefix_cache_bytes_used {}\n\
         # TYPE loom_hotset_preloaded_l1 gauge\n\
         loom_hotset_preloaded_l1 {}\n\
         # TYPE loom_hotset_preloaded_l2 gauge\n\
         loom_hotset_preloaded_l2 {}\n\
         # TYPE loom_hotset_tokens_observed counter\n\
         loom_hotset_tokens_observed {}\n\
         # TYPE loom_active_requests gauge\n\
         loom_active_requests {}\n\
         # TYPE loom_total_tokens_generated counter\n\
         loom_total_tokens_generated {}\n\
         # TYPE loom_cpu_utilization_pct gauge\n\
         loom_cpu_utilization_pct {:.2}\n\
         # TYPE loom_system_memory_total_bytes gauge\n\
         loom_system_memory_total_bytes {}\n\
         # TYPE loom_system_memory_used_bytes gauge\n\
         loom_system_memory_used_bytes {}\n\
         # TYPE loom_process_rss_bytes gauge\n\
         loom_process_rss_bytes {}\n",
        t.vram_used_bytes,
        t.vram_total_bytes,
        u32::from(t.is_unified_memory != 0),
        t.host_pinned_bytes,
        t.host_kv_used_bytes,
        finite_or_zero(t.gpu_expert_hit_rate),
        t.gpu_expert_hits,
        t.gpu_expert_misses,
        t.gpu_expert_cache_slots,
        t.gpu_expert_cache_used,
        finite_or_zero(t.l3_prefetch_hit_rate),
        finite_or_zero(t.measured_imc_gbps),
        finite_or_zero(t.hisparse_kv_hit_rate),
        finite_or_zero(t.avg_draft_accept_len),
        finite_or_zero(t.engram_prefetch_ready_rate),
        finite_or_zero(t.engram_prefetch_wait_us),
        finite_or_zero(prefix_hit_rate),
        t.prefix_cache_hits,
        t.prefix_cache_misses,
        t.prefix_cache_tokens_saved,
        t.prefix_cache_bytes_used,
        t.hotset_preloaded_l1,
        t.hotset_preloaded_l2,
        t.hotset_tokens_observed,
        s.active_requests,
        s.total_tokens_generated,
        finite_or_zero(hw.cpu.utilization_pct),
        hw.memory.total_bytes,
        hw.memory.used_bytes,
        hw.memory.process_rss_bytes,
    );
    if let Some(u) = finite_opt(hw.gpu.utilization_pct) {
        out.push_str(&format!(
            "# TYPE loom_gpu_utilization_pct gauge\nloom_gpu_utilization_pct {u:.2}\n"
        ));
    }
    if let Some(temp) = finite_opt(hw.gpu.temperature_c) {
        out.push_str(&format!(
            "# TYPE loom_gpu_temperature_celsius gauge\nloom_gpu_temperature_celsius {temp:.1}\n"
        ));
    }
    if let Some(p) = finite_opt(hw.gpu.power_draw_w) {
        out.push_str(&format!(
            "# TYPE loom_gpu_power_draw_watts gauge\nloom_gpu_power_draw_watts {p:.2}\n"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_and_linux_proc_outputs() {
        let csv = "NVIDIA GeForce RTX 5090, 616.92, 84, 71, 24512, 32607, 63, 412.50, 575.00, 2670, 14001, 55, 5, 16\n";
        let g = parse_nvidia_smi_csv(csv).expect("valid nvidia-smi csv");
        assert!(g.available);
        assert_eq!(g.vendor, "NVIDIA");
        assert_eq!(g.utilization_pct, Some(84.0));
        assert_eq!(g.pcie_gen, Some(5));

        let mem = "MemTotal:       115386428 kB\nMemAvailable:   112936392 kB\n";
        let (tot, avail) = parse_proc_meminfo(mem);
        assert_eq!(tot, 115_386_428 * 1024);
        assert_eq!(avail, 112_936_392 * 1024);

        let stat = "cpu  100 10 50 800 40 0 0 0 0 0\n";
        assert_eq!(parse_proc_stat_cpu(stat), Some((1000, 840)));
    }

    #[test]
    fn parses_macos_ioreg_vmstat_and_df() {
        let io = r#"
      "PerformanceStatistics" = {"In use system memory"=1115586560,"Tiler Utilization %"=11,"Renderer Utilization %"=27,"Device Utilization %"=29}
      "model" = "Apple GPU"
      "gpu-core-count" = 16
"#;
        let g = parse_macos_ioaccelerator(io).expect("valid ioreg");
        assert_eq!(g.vendor, "Apple");
        assert!(g.is_unified_memory);
        assert_eq!(g.core_count, Some(16));
        assert_eq!(g.utilization_pct, Some(29.0));

        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages active: 100.\nPages wired down: 50.\nPages occupied by compressor: 25.\n";
        assert_eq!(parse_macos_vm_stat_used(vm), 175 * 16384);

        let df = "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk3s5 1000 300 700 30% /\n";
        assert_eq!(parse_df_kp(df), Some((1000 * 1024, 700 * 1024)));
    }

    #[test]
    fn sanitizes_nan_and_inf_in_metrics_json_and_prometheus() {
        let telem = LoomTelemetrySnapshot {
            gpu_expert_hit_rate: f64::NAN,
            hisparse_kv_hit_rate: f64::INFINITY,
            avg_draft_accept_len: f64::NEG_INFINITY,
            measured_imc_gbps: f64::NAN,
            ..LoomTelemetrySnapshot::default()
        };
        let stats = SchedulerStats::default();
        let m = MetricsResponse::from_snapshot(&telem, &stats);
        let json = serde_json::to_string(&m).expect("NaN/Inf must serialize cleanly");
        assert!(!json.contains("NaN") && !json.contains("inf"));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["gpu_expert_hit_rate"], 0.0);

        let mut hw = HardwareSnapshot::default();
        hw.cpu.utilization_pct = f64::NAN;
        hw.gpu.temperature_c = Some(f64::INFINITY);
        let prom = format_metrics_prometheus(&telem, &stats, &hw);
        assert!(!prom.contains("NaN") && !prom.contains("inf"));
    }

    #[test]
    fn subprocess_probe_enforces_strict_timeout_and_kills_hung_child() {
        let t0 = Instant::now();
        let res = run_cmd_stdout_with_timeout("sleep", &["10"], Duration::from_millis(150));
        assert!(res.is_none());
        assert!(t0.elapsed() < Duration::from_secs(2));
    }
}
