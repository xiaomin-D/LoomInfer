//! Zero-dependency Framework & Hardware Observability Collector (`GET /system`, `GET /hardware`).
//!
//! - Captures live serving telemetry (throughput history, peak TPS, avg TTFT, recent request log).
//! - Probes real host & GPU hardware metrics (NVIDIA RTX via `nvidia-smi` + `/proc` on Linux/WSL2;
//!   Apple Silicon Metal UMA via `ioreg` + `sysctl` + `vm_stat` + `ps` on macOS).
//! - Strictly TTL-cached (1s dynamic, 10s disk, once-ever static) and NEVER invoked on the engine
//!   inference worker thread, guaranteeing 0.0 us overhead on token generation.

use crate::openai::unix_timestamp_secs;
use loom_ffi::{LoomDrafterKind, LoomModelCapabilities, LoomTelemetrySnapshot};
use loom_scheduler::SchedulerStats;
use loom_tokenizer::json::json_escape;
use std::collections::VecDeque;
use std::env;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const CMD_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CMD_STDOUT_BYTES: usize = 2 * 1024 * 1024;

const MAX_RECENT_REQUESTS: usize = 24;
const MAX_TPS_HISTORY: usize = 60;
const HW_REFRESH_TTL: Duration = Duration::from_millis(1000);
const DISK_REFRESH_TTL: Duration = Duration::from_secs(10);

/// Immutable server/engine startup metadata exposed on `/system`.
#[derive(Debug, Clone)]
pub(crate) struct ServerRuntimeMeta {
    pub(crate) model_dir: String,
    pub(crate) device_id: i32,
    pub(crate) effective_draft_k: u32,
    pub(crate) draft_mode: &'static str,
    pub(crate) prefill_chunk_size: usize,
    pub(crate) dense_quant: String,
    pub(crate) vram_budget_gib: Option<f64>,
    pub(crate) ram_budget_gib: Option<f64>,
    pub(crate) cpu_cores_cfg: u32,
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

/// Completed request performance record for the observability console.
#[derive(Debug, Clone)]
pub(crate) struct RequestRecord {
    pub(crate) timestamp: u64,
    pub(crate) endpoint: String,
    pub(crate) stream: bool,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) ttft_ms: f64,
    pub(crate) decode_tps: f64,
    pub(crate) total_ms: f64,
    pub(crate) finish_reason: String,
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
pub(crate) struct RuntimeStats {
    inner: Arc<Mutex<RuntimeStatsInner>>,
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimeStatsSnapshot {
    pub(crate) live_tps: f64,
    pub(crate) peak_tps: f64,
    pub(crate) avg_ttft_ms: f64,
    pub(crate) total_prompt_tokens: u64,
    pub(crate) total_cached_prompt_tokens: u64,
    pub(crate) tps_history: Vec<f64>,
    pub(crate) l1_hit_history: Vec<f64>,
    pub(crate) spec_accept_history: Vec<f64>,
    pub(crate) prefix_reuse_history: Vec<f64>,
    pub(crate) hisparse_hit_history: Vec<f64>,
    pub(crate) recent_requests: Vec<RequestRecord>,
}

fn push_ring(buf: &mut VecDeque<f64>, val: f64) {
    if buf.len() >= MAX_TPS_HISTORY {
        buf.pop_front();
    }
    buf.push_back(sanitize_f64(val));
}

pub(crate) fn compute_spec_accept_rate(avg_draft_accept_len: f64, draft_k: u32) -> f64 {
    if draft_k == 0 || !avg_draft_accept_len.is_finite() || avg_draft_accept_len < 1.0 {
        return 0.0;
    }
    ((avg_draft_accept_len - 1.0) / f64::from(draft_k)).clamp(0.0, 1.0)
}

pub(crate) fn compute_prefix_cache_hit_rate(hits: u64, misses: u64) -> f64 {
    let total = hits.saturating_add(misses);
    if total > 0 {
        (hits as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(crate) fn compute_prefix_token_reuse_rate(cached_tokens: u64, prompt_tokens: u64) -> f64 {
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
        let l1_pct = (sanitize_f64(telem.gpu_expert_hit_rate) * 100.0).clamp(0.0, 100.0);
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
        let hisparse_pct = (sanitize_f64(telem.hisparse_kv_hit_rate) * 100.0).clamp(0.0, 100.0);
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
    pub(crate) fn new() -> Self {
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_request(
        &self,
        endpoint: &str,
        stream: bool,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tps: f64,
        total_ms: f64,
        finish_reason: &str,
    ) {
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        if ttft_ms.is_finite() && ttft_ms >= 0.0 {
            g.total_ttft_ms_sum += ttft_ms;
            g.total_ttft_samples += 1;
        }
        g.total_prompt_tokens = g.total_prompt_tokens.saturating_add(prompt_tokens as u64);
        g.total_cached_prompt_tokens = g
            .total_cached_prompt_tokens
            .saturating_add(cached_prompt_tokens as u64);
        if completion_tokens >= 4
            && total_ms >= 10.0
            && decode_tps.is_finite()
            && decode_tps > g.peak_tps
        {
            g.peak_tps = decode_tps;
        }
        if g.recent_requests.len() >= MAX_RECENT_REQUESTS {
            g.recent_requests.pop_back();
        }
        g.recent_requests.push_front(RequestRecord {
            timestamp: unix_timestamp_secs(),
            endpoint: endpoint.to_string(),
            stream,
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            ttft_ms: sanitize_f64(ttft_ms),
            decode_tps: sanitize_f64(decode_tps),
            total_ms: sanitize_f64(total_ms),
            finish_reason: finish_reason.to_string(),
        });
    }

    /// Record a completed-request sample into the 60-point telemetry rings so headless
    /// API traffic populates `/system` history even when no client is actively polling `/system`.
    pub(crate) fn record_completion_sample(
        &self,
        decode_tps: f64,
        total_tokens_generated: u64,
        telem: &LoomTelemetrySnapshot,
        draft_k: u32,
    ) {
        let Ok(mut g) = self.inner.lock() else { return };
        let pcts = g.compute_ring_pcts(telem, draft_k);
        g.push_sample_rings(sanitize_f64(decode_tps).max(0.0), pcts);
        g.last_sample = Some((Instant::now(), total_tokens_generated));
    }

    pub(crate) fn snapshot_and_sample(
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
                    *last = pcts.0;
                }
                if let Some(last) = g.spec_accept_history.back_mut() {
                    *last = pcts.1;
                }
                if let Some(last) = g.prefix_reuse_history.back_mut() {
                    *last = pcts.2;
                }
                if let Some(last) = g.hisparse_hit_history.back_mut() {
                    *last = pcts.3;
                }
            }
            Some((prev_t, prev_tok)) => {
                let dt = now.duration_since(prev_t).as_secs_f64();
                if dt >= 0.45 {
                    let live =
                        sanitize_f64((total_tokens_generated.saturating_sub(prev_tok) as f64) / dt);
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
            sanitize_f64(g.total_ttft_ms_sum / g.total_ttft_samples as f64)
        } else {
            0.0
        };
        RuntimeStatsSnapshot {
            live_tps: g.live_tps,
            peak_tps: g.peak_tps,
            avg_ttft_ms,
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

/* ============================================================================
 * Hardware Telemetry Snapshot & Cross-Platform Probe
 * ============================================================================ */

#[derive(Debug, Clone, Default)]
pub(crate) struct CpuTelemetry {
    pub(crate) model: String,
    pub(crate) logical_cores: u32,
    pub(crate) physical_cores: u32,
    pub(crate) utilization_pct: f64,
    pub(crate) load_avg_1m: f64,
    pub(crate) load_avg_5m: f64,
    pub(crate) load_avg_15m: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct MemoryTelemetry {
    pub(crate) total_bytes: u64,
    pub(crate) used_bytes: u64,
    pub(crate) available_bytes: u64,
    pub(crate) process_rss_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GpuTelemetry {
    pub(crate) available: bool,
    pub(crate) vendor: String,
    pub(crate) name: String,
    pub(crate) driver_version: String,
    pub(crate) is_unified_memory: bool,
    pub(crate) core_count: Option<u32>,
    pub(crate) utilization_pct: Option<f64>,
    pub(crate) memory_util_pct: Option<f64>,
    pub(crate) renderer_util_pct: Option<f64>,
    pub(crate) tiler_util_pct: Option<f64>,
    pub(crate) memory_used_bytes: u64,
    pub(crate) memory_total_bytes: u64,
    pub(crate) temperature_c: Option<f64>,
    pub(crate) power_draw_w: Option<f64>,
    pub(crate) power_limit_w: Option<f64>,
    pub(crate) sm_clock_mhz: Option<u32>,
    pub(crate) mem_clock_mhz: Option<u32>,
    pub(crate) fan_speed_pct: Option<f64>,
    pub(crate) pcie_gen: Option<u32>,
    pub(crate) pcie_width: Option<u32>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct StorageTelemetry {
    pub(crate) path: String,
    pub(crate) total_bytes: u64,
    pub(crate) free_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HardwareSnapshot {
    pub(crate) hostname: String,
    pub(crate) os: String,
    pub(crate) arch: String,
    pub(crate) os_version: String,
    pub(crate) cpu: CpuTelemetry,
    pub(crate) memory: MemoryTelemetry,
    pub(crate) gpu: GpuTelemetry,
    pub(crate) storage: StorageTelemetry,
}

struct StaticHostInfo {
    hostname: String,
    os_version: String,
    cpu_model: String,
    logical_cores: u32,
    physical_cores: u32,
    mem_total_bytes: u64,
}

struct HardwareProbeState {
    static_info: Option<StaticHostInfo>,
    cached: Option<(Instant, HardwareSnapshot)>,
    cached_disk: Option<(Instant, StorageTelemetry)>,
    #[cfg(target_os = "linux")]
    prev_cpu_ticks: Option<(u64, u64)>,
}

#[derive(Clone)]
pub(crate) struct HardwareProbe {
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    device_id: i32,
    storage_path: String,
    state: Arc<Mutex<HardwareProbeState>>,
}

impl HardwareProbe {
    pub(crate) fn new(device_id: i32, model_dir: &str) -> Self {
        let storage_path = if !model_dir.is_empty() && Path::new(model_dir).exists() {
            model_dir.to_string()
        } else {
            ".".to_string()
        };
        Self {
            device_id: device_id.max(0),
            storage_path,
            state: Arc::new(Mutex::new(HardwareProbeState {
                static_info: None,
                cached: None,
                cached_disk: None,
                #[cfg(target_os = "linux")]
                prev_cpu_ticks: None,
            })),
        }
    }

    pub(crate) fn sample(&self, engine_telem: Option<&LoomTelemetrySnapshot>) -> HardwareSnapshot {
        let Ok(mut st) = self.state.lock() else {
            return HardwareSnapshot::default();
        };
        let now = Instant::now();
        if let Some((ts, ref snap)) = st.cached {
            if now.duration_since(ts) < HW_REFRESH_TTL {
                let mut out = snap.clone();
                apply_engine_gpu_fallback(&mut out.gpu, engine_telem);
                return out;
            }
        }

        let disk = match st.cached_disk {
            Some((ts, ref d)) if now.duration_since(ts) < DISK_REFRESH_TTL => d.clone(),
            _ => {
                let d = probe_disk_usage(&self.storage_path);
                st.cached_disk = Some((now, d.clone()));
                d
            }
        };

        let sinfo = st.static_info.get_or_insert_with(collect_static_host_info);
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
        collect_linux_dynamic(&mut snap, self.device_id, &mut st.prev_cpu_ticks);

        #[cfg(target_os = "macos")]
        collect_macos_dynamic(&mut snap);

        st.cached = Some((now, snap.clone()));
        apply_engine_gpu_fallback(&mut snap.gpu, engine_telem);
        snap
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

pub(crate) fn run_cmd_stdout_with_timeout(
    bin: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let reader = child.stdout.take().map(|stdout| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout
                .take(MAX_CMD_STDOUT_BYTES as u64)
                .read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    // Bounded reap grace window so a D-state GPU driver wedge can never block HTTP threads.
                    let reap_deadline = Instant::now() + Duration::from_millis(100);
                    while Instant::now() < reap_deadline {
                        if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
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

    // On timeout/failure, do NOT block on reader.join() in case a wedged child/grandchild holds stdout open.
    let status = status?;
    let bytes = reader.and_then(|h| h.join().ok()).unwrap_or_default();
    if !status.success() {
        return None;
    }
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

pub(crate) fn parse_df_kp(text: &str) -> Option<(u64, u64)> {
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
            os_version: env::consts::OS.to_string(),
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

/* ============================================================================
 * Pure Parsers (Cross-Platform Unit-Testable)
 * ============================================================================ */

#[allow(dead_code)]
pub(crate) fn parse_proc_cpuinfo(text: &str, fallback_logical: u32) -> (String, u32) {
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

#[allow(dead_code)]
pub(crate) fn parse_proc_meminfo(text: &str) -> (u64, u64) {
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

#[allow(dead_code)]
pub(crate) fn parse_proc_self_rss(text: &str) -> u64 {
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

#[allow(dead_code)]
pub(crate) fn parse_proc_loadavg(text: &str) -> (f64, f64, f64) {
    let mut it = text.split_whitespace();
    let l1 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let l5 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let l15 = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    (sanitize_f64(l1), sanitize_f64(l5), sanitize_f64(l15))
}

#[allow(dead_code)]
pub(crate) fn parse_proc_stat_cpu(text: &str) -> Option<(u64, u64)> {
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

#[allow(dead_code)]
pub(crate) fn parse_nvidia_smi_csv(text: &str) -> Option<GpuTelemetry> {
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

#[allow(dead_code)]
pub(crate) fn parse_macos_loadavg(text: &str) -> (f64, f64, f64) {
    let cleaned = text.trim().trim_matches(|c| c == '{' || c == '}');
    parse_proc_loadavg(cleaned)
}

#[allow(dead_code)]
pub(crate) fn parse_macos_vm_stat_used(text: &str) -> u64 {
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

#[allow(dead_code)]
pub(crate) fn parse_macos_ioaccelerator(text: &str) -> Option<GpuTelemetry> {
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

fn extract_ioreg_number(line: &str, key: &str) -> Option<f64> {
    let start = line.find(key)? + key.len();
    let tail = &line[start..];
    let end = tail
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(tail.len());
    let v = tail[..end].parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

/* ============================================================================
 * JSON & Prometheus Formatters
 * ============================================================================ */

fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn fmt_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.prec$}"),
        _ => "null".to_string(),
    }
}

fn fmt_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

pub(crate) fn format_hardware_json(hw: &HardwareSnapshot) -> String {
    format!(
        r#"{{"hostname":{},"os":{},"arch":{},"os_version":{},"cpu":{{"model":{},"logical_cores":{},"physical_cores":{},"utilization_pct":{:.1},"load_avg_1m":{:.2},"load_avg_5m":{:.2},"load_avg_15m":{:.2}}},"memory":{{"total_bytes":{},"used_bytes":{},"available_bytes":{},"process_rss_bytes":{}}},"gpu":{{"available":{},"vendor":{},"name":{},"driver_version":{},"is_unified_memory":{},"core_count":{},"utilization_pct":{},"memory_util_pct":{},"renderer_util_pct":{},"tiler_util_pct":{},"memory_used_bytes":{},"memory_total_bytes":{},"temperature_c":{},"power_draw_w":{},"power_limit_w":{},"sm_clock_mhz":{},"mem_clock_mhz":{},"fan_speed_pct":{},"pcie_gen":{},"pcie_width":{}}},"storage":{{"path":{},"total_bytes":{},"free_bytes":{}}}}}"#,
        json_escape(&hw.hostname),
        json_escape(&hw.os),
        json_escape(&hw.arch),
        json_escape(&hw.os_version),
        json_escape(&hw.cpu.model),
        hw.cpu.logical_cores,
        hw.cpu.physical_cores,
        sanitize_f64(hw.cpu.utilization_pct),
        sanitize_f64(hw.cpu.load_avg_1m),
        sanitize_f64(hw.cpu.load_avg_5m),
        sanitize_f64(hw.cpu.load_avg_15m),
        hw.memory.total_bytes,
        hw.memory.used_bytes,
        hw.memory.available_bytes,
        hw.memory.process_rss_bytes,
        hw.gpu.available,
        json_escape(&hw.gpu.vendor),
        json_escape(&hw.gpu.name),
        json_escape(&hw.gpu.driver_version),
        hw.gpu.is_unified_memory,
        fmt_opt_u32(hw.gpu.core_count),
        fmt_opt_f64(hw.gpu.utilization_pct, 1),
        fmt_opt_f64(hw.gpu.memory_util_pct, 1),
        fmt_opt_f64(hw.gpu.renderer_util_pct, 1),
        fmt_opt_f64(hw.gpu.tiler_util_pct, 1),
        hw.gpu.memory_used_bytes,
        hw.gpu.memory_total_bytes,
        fmt_opt_f64(hw.gpu.temperature_c, 1),
        fmt_opt_f64(hw.gpu.power_draw_w, 2),
        fmt_opt_f64(hw.gpu.power_limit_w, 2),
        fmt_opt_u32(hw.gpu.sm_clock_mhz),
        fmt_opt_u32(hw.gpu.mem_clock_mhz),
        fmt_opt_f64(hw.gpu.fan_speed_pct, 1),
        fmt_opt_u32(hw.gpu.pcie_gen),
        fmt_opt_u32(hw.gpu.pcie_width),
        json_escape(&hw.storage.path),
        hw.storage.total_bytes,
        hw.storage.free_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_system_json(
    model_id: &str,
    caps: &LoomModelCapabilities,
    dummy_weights: bool,
    started_at: u64,
    active_conns: usize,
    max_conns: usize,
    meta: &ServerRuntimeMeta,
    telem: &LoomTelemetrySnapshot,
    sched: &SchedulerStats,
    rt: &RuntimeStatsSnapshot,
    hw: &HardwareSnapshot,
) -> String {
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

    let fmt_f64_series = |vals: &[f64]| -> String {
        let mut s = String::from("[");
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{:.2}", sanitize_f64(v)));
        }
        s.push(']');
        s
    };

    let tps_hist = fmt_f64_series(&rt.tps_history);
    let l1_hit_hist = fmt_f64_series(&rt.l1_hit_history);
    let spec_accept_hist = fmt_f64_series(&rt.spec_accept_history);
    let prefix_reuse_hist = fmt_f64_series(&rt.prefix_reuse_history);
    let hisparse_hit_hist = fmt_f64_series(&rt.hisparse_hit_history);

    let draft_k = if meta.effective_draft_k > 0 {
        meta.effective_draft_k
    } else {
        caps.max_draft_k
    };
    let spec_accept_rate = compute_spec_accept_rate(telem.avg_draft_accept_len, draft_k);
    let prefix_cache_hit_rate =
        compute_prefix_cache_hit_rate(telem.prefix_cache_hits, telem.prefix_cache_misses);
    let prefix_token_reuse_rate =
        compute_prefix_token_reuse_rate(rt.total_cached_prompt_tokens, rt.total_prompt_tokens);
    let l1_resident_mode = telem.gpu_expert_cache_slots == 0
        && telem.gpu_expert_misses == 0
        && telem.gpu_expert_hit_rate >= 0.9999;

    let mut reqs_json = String::from("[");
    for (i, r) in rt.recent_requests.iter().enumerate() {
        if i > 0 {
            reqs_json.push(',');
        }
        reqs_json.push_str(&format!(
            r#"{{"timestamp":{},"endpoint":{},"stream":{},"prompt_tokens":{},"cached_prompt_tokens":{},"completion_tokens":{},"ttft_ms":{:.2},"decode_tps":{:.2},"total_ms":{:.2},"finish_reason":{}}}"#,
            r.timestamp,
            json_escape(&r.endpoint),
            r.stream,
            r.prompt_tokens,
            r.cached_prompt_tokens,
            r.completion_tokens,
            sanitize_f64(r.ttft_ms),
            sanitize_f64(r.decode_tps),
            sanitize_f64(r.total_ms),
            json_escape(&r.finish_reason),
        ));
    }
    reqs_json.push(']');

    let hw_json = format_hardware_json(hw);

    format!(
        r#"{{"timestamp":{},"uptime_secs":{},"framework":{{"engine":"Loom","version":{},"model":{},"model_dir":{},"backend":{},"device_id":{},"dummy_weights":{},"layers":{},"hidden_size":{},"vocab_size":{},"max_context_len":{},"max_active_seqs":{},"kv_bytes_per_token_host":{},"drafter":{},"max_draft_k":{},"effective_draft_k":{},"draft_mode":{},"prefill_chunk_size":{},"dense_quant":{},"vram_budget_gib":{},"ram_budget_gib":{},"cpu_cores_cfg":{},"has_engram":{},"num_engram_layers":{},"supports_stream_mem_ops":{},"shuttle":{{"vram_used_bytes":{},"vram_total_bytes":{},"is_unified_memory":{},"host_pinned_bytes":{},"host_kv_used_bytes":{},"l1_resident_mode":{},"gpu_expert_hit_rate":{:.6},"gpu_expert_hits":{},"gpu_expert_misses":{},"gpu_expert_cache_slots":{},"gpu_expert_cache_used":{},"l3_prefetch_hit_rate":{:.6},"hisparse_kv_hit_rate":{:.6},"avg_draft_accept_len":{:.4},"spec_accept_rate":{:.6},"engram_prefetch_ready_rate":{:.6},"engram_prefetch_wait_us":{:.3},"measured_imc_gbps":{:.3},"prefix_cache_hit_rate":{:.6},"prefix_token_reuse_rate":{:.6},"prefix_cache_hits":{},"prefix_cache_misses":{},"prefix_cache_tokens_saved":{},"prefix_cache_bytes_used":{},"hotset_preloaded_l1":{},"hotset_preloaded_l2":{},"hotset_tokens_observed":{}}},"serving":{{"active_connections":{},"max_connections":{},"active_requests":{},"queued_requests":{},"total_submitted":{},"total_completed":{},"total_cancelled":{},"total_prompt_tokens":{},"total_cached_prompt_tokens":{},"total_tokens_generated":{},"live_tps":{:.2},"peak_tps":{:.2},"avg_ttft_ms":{:.2},"tps_history":{},"l1_hit_history":{},"spec_accept_history":{},"prefix_reuse_history":{},"hisparse_hit_history":{},"recent_requests":{}}}}},"hardware":{}}}"#,
        now,
        uptime_secs,
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(model_id),
        json_escape(&meta.model_dir),
        json_escape(backend),
        meta.device_id,
        dummy_weights,
        caps.num_layers,
        caps.hidden_size,
        caps.vocab_size,
        caps.max_context_len,
        caps.max_active_seqs,
        caps.kv_bytes_per_token_host,
        json_escape(drafter),
        caps.max_draft_k,
        meta.effective_draft_k,
        json_escape(meta.draft_mode),
        meta.prefill_chunk_size,
        json_escape(&meta.dense_quant),
        fmt_opt_f64(meta.vram_budget_gib, 2),
        fmt_opt_f64(meta.ram_budget_gib, 2),
        meta.cpu_cores_cfg,
        caps.has_engram,
        caps.num_engram_layers,
        caps.supports_stream_mem_ops,
        telem.vram_used_bytes,
        telem.vram_total_bytes,
        telem.is_unified_memory != 0,
        telem.host_pinned_bytes,
        telem.host_kv_used_bytes,
        l1_resident_mode,
        sanitize_f64(telem.gpu_expert_hit_rate),
        telem.gpu_expert_hits,
        telem.gpu_expert_misses,
        telem.gpu_expert_cache_slots,
        telem.gpu_expert_cache_used,
        sanitize_f64(telem.l3_prefetch_hit_rate),
        sanitize_f64(telem.hisparse_kv_hit_rate),
        sanitize_f64(telem.avg_draft_accept_len),
        sanitize_f64(spec_accept_rate),
        sanitize_f64(telem.engram_prefetch_ready_rate),
        sanitize_f64(telem.engram_prefetch_wait_us),
        sanitize_f64(telem.measured_imc_gbps),
        sanitize_f64(prefix_cache_hit_rate),
        sanitize_f64(prefix_token_reuse_rate),
        telem.prefix_cache_hits,
        telem.prefix_cache_misses,
        telem.prefix_cache_tokens_saved,
        telem.prefix_cache_bytes_used,
        telem.hotset_preloaded_l1,
        telem.hotset_preloaded_l2,
        telem.hotset_tokens_observed,
        active_conns,
        max_conns,
        sched.active_requests,
        sched.queued_requests,
        sched.total_submitted,
        sched.total_completed,
        sched.total_cancelled,
        rt.total_prompt_tokens,
        rt.total_cached_prompt_tokens,
        sched.total_tokens_generated,
        sanitize_f64(rt.live_tps),
        sanitize_f64(rt.peak_tps),
        sanitize_f64(rt.avg_ttft_ms),
        tps_hist,
        l1_hit_hist,
        spec_accept_hist,
        prefix_reuse_hist,
        hisparse_hit_hist,
        reqs_json,
        hw_json,
    )
}

pub(crate) fn format_hardware_prometheus(hw: &HardwareSnapshot) -> String {
    let mut out = format!(
        "# TYPE loom_cpu_utilization_pct gauge\n\
         loom_cpu_utilization_pct {:.2}\n\
         # TYPE loom_system_memory_total_bytes gauge\n\
         loom_system_memory_total_bytes {}\n\
         # TYPE loom_system_memory_used_bytes gauge\n\
         loom_system_memory_used_bytes {}\n\
         # TYPE loom_process_rss_bytes gauge\n\
         loom_process_rss_bytes {}\n",
        sanitize_f64(hw.cpu.utilization_pct),
        hw.memory.total_bytes,
        hw.memory.used_bytes,
        hw.memory.process_rss_bytes,
    );
    if let Some(u) = hw.gpu.utilization_pct {
        out.push_str(&format!(
            "# TYPE loom_gpu_utilization_pct gauge\nloom_gpu_utilization_pct {u:.2}\n"
        ));
    }
    if let Some(t) = hw.gpu.temperature_c {
        out.push_str(&format!(
            "# TYPE loom_gpu_temperature_celsius gauge\nloom_gpu_temperature_celsius {t:.1}\n"
        ));
    }
    if let Some(p) = hw.gpu.power_draw_w {
        out.push_str(&format!(
            "# TYPE loom_gpu_power_draw_watts gauge\nloom_gpu_power_draw_watts {p:.2}\n"
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use loom_tokenizer::json::{parse_json, JsonValue};

    #[test]
    fn parses_nvidia_smi_and_linux_proc_outputs() {
        let csv = "NVIDIA GeForce RTX 5090, 616.92, 84, 71, 24512, 32607, 63, 412.50, 575.00, 2670, 14001, 55, 5, 16\n";
        let g = parse_nvidia_smi_csv(csv).expect("valid nvidia-smi csv");
        assert!(g.available);
        assert_eq!(g.vendor, "NVIDIA");
        assert_eq!(g.name, "NVIDIA GeForce RTX 5090");
        assert_eq!(g.driver_version, "616.92");
        assert_eq!(g.utilization_pct, Some(84.0));
        assert_eq!(g.temperature_c, Some(63.0));
        assert_eq!(g.power_draw_w, Some(412.50));
        assert_eq!(g.power_limit_w, Some(575.00));
        assert_eq!(g.sm_clock_mhz, Some(2670));
        assert_eq!(g.mem_clock_mhz, Some(14001));
        assert_eq!(g.pcie_gen, Some(5));
        assert_eq!(g.pcie_width, Some(16));

        let mem = "MemTotal:       115386428 kB\nMemFree:        113455472 kB\nMemAvailable:   112936392 kB\n";
        let (tot, avail) = parse_proc_meminfo(mem);
        assert_eq!(tot, 115_386_428 * 1024);
        assert_eq!(avail, 112_936_392 * 1024);

        let stat = "cpu  100 10 50 800 40 0 0 0 0 0\ncpu0 50 5 25 400 20 0 0 0 0 0\n";
        assert_eq!(parse_proc_stat_cpu(stat), Some((1000, 840)));
    }

    #[test]
    fn parses_macos_ioreg_vmstat_and_df() {
        let io = r#"
      "PerformanceStatistics" = {"In use system memory"=1115586560,"Tiler Utilization %"=11,"Renderer Utilization %"=27,"Device Utilization %"=29}
      "model" = "Apple M5 Pro"
      "gpu-core-count" = 16
"#;
        let g = parse_macos_ioaccelerator(io).expect("valid ioreg");
        assert_eq!(g.vendor, "Apple");
        assert_eq!(g.name, "Apple M5 Pro");
        assert!(g.is_unified_memory);
        assert_eq!(g.core_count, Some(16));
        assert_eq!(g.utilization_pct, Some(29.0));
        assert_eq!(g.renderer_util_pct, Some(27.0));
        assert_eq!(g.tiler_util_pct, Some(11.0));
        assert_eq!(g.memory_used_bytes, 1_115_586_560);

        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages active: 100.\nPages wired down: 50.\nPages occupied by compressor: 25.\n";
        assert_eq!(parse_macos_vm_stat_used(vm), 175 * 16384);

        let df = "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/disk3s5 1000 300 700 30% /\n";
        assert_eq!(parse_df_kp(df), Some((1000 * 1024, 700 * 1024)));
    }

    #[test]
    fn formats_valid_system_and_hardware_json() {
        let telem = LoomTelemetrySnapshot {
            gpu_expert_hit_rate: 0.92,
            gpu_expert_hits: 920,
            gpu_expert_misses: 80,
            gpu_expert_cache_slots: 1024,
            gpu_expert_cache_used: 900,
            hisparse_kv_hit_rate: 0.985,
            avg_draft_accept_len: 4.5,
            prefix_cache_hits: 3,
            prefix_cache_misses: 1,
            ..LoomTelemetrySnapshot::default()
        };
        let stats = RuntimeStats::new();
        stats.record_request(
            "/v1/chat/completions",
            true,
            64,
            32,
            128,
            85.5,
            512.4,
            335.0,
            "stop",
        );
        stats.record_completion_sample(512.4, 128, &telem, 7);
        let snap = stats.snapshot_and_sample(128, &telem, 7);
        assert!(snap.tps_history.iter().any(|&v| (v - 512.4).abs() < 1e-3));
        let hw = HardwareSnapshot {
            hostname: "test-node".to_string(),
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            os_version: "Linux 6.6".to_string(),
            cpu: CpuTelemetry {
                model: "Ryzen 9 9950X".to_string(),
                logical_cores: 32,
                physical_cores: 16,
                utilization_pct: 12.5,
                load_avg_1m: 1.0,
                load_avg_5m: 0.8,
                load_avg_15m: 0.5,
            },
            memory: MemoryTelemetry {
                total_bytes: 128 << 30,
                used_bytes: 32 << 30,
                available_bytes: 96 << 30,
                process_rss_bytes: 20 << 30,
            },
            gpu: GpuTelemetry {
                available: true,
                vendor: "NVIDIA".to_string(),
                name: "RTX 5090".to_string(),
                driver_version: "616.92".to_string(),
                utilization_pct: Some(77.0),
                temperature_c: Some(58.0),
                power_draw_w: Some(360.0),
                power_limit_w: Some(575.0),
                ..GpuTelemetry::default()
            },
            storage: StorageTelemetry {
                path: "/models".to_string(),
                total_bytes: 2 << 40,
                free_bytes: 1 << 40,
            },
        };
        let caps = LoomModelCapabilities {
            num_layers: 40,
            hidden_size: 2048,
            vocab_size: 248320,
            max_context_len: 262144,
            max_active_seqs: 16,
            max_draft_k: 7,
            drafter_kind: 2,
            ..LoomModelCapabilities::default()
        };
        let body = format_system_json(
            "Qwen4-35B-A3B-NVFP4",
            &caps,
            false,
            1000,
            2,
            128,
            &ServerRuntimeMeta::default(),
            &telem,
            &SchedulerStats::default(),
            &snap,
            &hw,
        );
        let parsed = parse_json(&body).expect("valid system JSON");
        assert_eq!(
            parsed
                .get("framework")
                .and_then(|f| f.get("model"))
                .and_then(JsonValue::as_str),
            Some("Qwen4-35B-A3B-NVFP4")
        );
        let shuttle = parsed
            .get("framework")
            .and_then(|f| f.get("shuttle"))
            .expect("shuttle object");
        assert_eq!(
            shuttle.get("l1_resident_mode").and_then(JsonValue::as_bool),
            Some(false)
        );
        let spec_acc = shuttle
            .get("spec_accept_rate")
            .and_then(JsonValue::as_f64)
            .expect("spec_accept_rate");
        assert!((spec_acc - 0.5).abs() < 1e-6);
        let pfx_hit = shuttle
            .get("prefix_cache_hit_rate")
            .and_then(JsonValue::as_f64)
            .expect("prefix_cache_hit_rate");
        assert!((pfx_hit - 0.75).abs() < 1e-6);
        let pfx_reuse = shuttle
            .get("prefix_token_reuse_rate")
            .and_then(JsonValue::as_f64)
            .expect("prefix_token_reuse_rate");
        assert!((pfx_reuse - 0.5).abs() < 1e-6);
        assert!(parsed
            .get("framework")
            .and_then(|f| f.get("serving"))
            .and_then(|s| s.get("l1_hit_history"))
            .and_then(JsonValue::as_array)
            .is_some_and(|a| a.len() == MAX_TPS_HISTORY));
        assert_eq!(
            parsed
                .get("hardware")
                .and_then(|h| h.get("gpu"))
                .and_then(|g| g.get("name"))
                .and_then(JsonValue::as_str),
            Some("RTX 5090")
        );
    }

    #[test]
    fn subprocess_probe_enforces_strict_timeout_and_kills_hung_child() {
        let t0 = Instant::now();
        let res = run_cmd_stdout_with_timeout("sleep", &["10"], Duration::from_millis(150));
        let elapsed = t0.elapsed();
        assert!(
            res.is_none(),
            "hung subprocess must time out and return None"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "subprocess timeout must kill child promptly (<2s), took {elapsed:?}"
        );
    }
}
