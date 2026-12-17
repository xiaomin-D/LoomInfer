//! Pure-Rust C ABI bindings & safe RAII wrapper for `libloom_runner.so`
//! (`runtime/include/loom.h`). Zero external crate dependencies.

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int};
use std::ptr;

/// Status codes mirroring `enum LoomStatus` in `runtime/include/loom.h`.
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum LoomStatus {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrOomVram = -2,
    ErrOomHost = -3,
    ErrIo = -4,
    ErrCuda = -5,
    ErrUnsupportedModel = -6,
    ErrCapacity = -7,
    ErrNotFound = -8,
    ErrSeqCorrupt = -9,
    ErrInternal = -10,
}

impl LoomStatus {
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            -1 => Some(Self::ErrInvalidArg),
            -2 => Some(Self::ErrOomVram),
            -3 => Some(Self::ErrOomHost),
            -4 => Some(Self::ErrIo),
            -5 => Some(Self::ErrCuda),
            -6 => Some(Self::ErrUnsupportedModel),
            -7 => Some(Self::ErrCapacity),
            -8 => Some(Self::ErrNotFound),
            -9 => Some(Self::ErrSeqCorrupt),
            -10 => Some(Self::ErrInternal),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ok => "LOOM_OK",
            Self::ErrInvalidArg => "LOOM_ERR_INVALID_ARG",
            Self::ErrOomVram => "LOOM_ERR_OOM_VRAM",
            Self::ErrOomHost => "LOOM_ERR_OOM_HOST",
            Self::ErrIo => "LOOM_ERR_IO",
            Self::ErrCuda => "LOOM_ERR_CUDA",
            Self::ErrUnsupportedModel => "LOOM_ERR_UNSUPPORTED_MODEL",
            Self::ErrCapacity => "LOOM_ERR_CAPACITY",
            Self::ErrNotFound => "LOOM_ERR_NOT_FOUND",
            Self::ErrSeqCorrupt => "LOOM_ERR_SEQ_CORRUPT",
            Self::ErrInternal => "LOOM_ERR_INTERNAL",
        }
    }
}

/// Rust error type returned by safe `LoomEngine` methods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoomError {
    InvalidArg(String),
    OomVram,
    OomHost,
    Io,
    Cuda,
    UnsupportedModel,
    Capacity,
    NotFound,
    SeqCorrupt,
    Internal,
    /// Structured C-ABI error carrying both the `LoomStatus` code and `loom_last_error()` detail.
    Detailed {
        status: LoomStatus,
        detail: String,
    },
    UnknownStatus(i32),
}

impl LoomError {
    pub fn from_status(code: c_int, context: &str) -> Self {
        match code {
            -1 => Self::InvalidArg(context.to_string()),
            -2 => Self::OomVram,
            -3 => Self::OomHost,
            -4 => Self::Io,
            -5 => Self::Cuda,
            -6 => Self::UnsupportedModel,
            -7 => Self::Capacity,
            -8 => Self::NotFound,
            -9 => Self::SeqCorrupt,
            -10 => Self::Internal,
            other => Self::UnknownStatus(other),
        }
    }

    /// Construct a `LoomError` from a C-ABI status code, capturing `loom_last_error()` on the
    /// calling thread so diagnostics survive cross-thread propagation.
    pub fn from_ffi(code: c_int, context: &str) -> Self {
        let detail = last_error();
        if code == LoomStatus::ErrInvalidArg as c_int {
            let msg = if detail.is_empty() {
                context.to_string()
            } else if context.is_empty() || detail.starts_with(context) {
                detail
            } else {
                format!("{context}: {detail}")
            };
            return Self::InvalidArg(msg);
        }
        if let Some(status) = LoomStatus::from_code(code) {
            if !detail.is_empty() {
                return Self::Detailed { status, detail };
            }
        }
        Self::from_status(code, context)
    }

    pub fn status(&self) -> Option<LoomStatus> {
        match self {
            Self::InvalidArg(_) => Some(LoomStatus::ErrInvalidArg),
            Self::OomVram => Some(LoomStatus::ErrOomVram),
            Self::OomHost => Some(LoomStatus::ErrOomHost),
            Self::Io => Some(LoomStatus::ErrIo),
            Self::Cuda => Some(LoomStatus::ErrCuda),
            Self::UnsupportedModel => Some(LoomStatus::ErrUnsupportedModel),
            Self::Capacity => Some(LoomStatus::ErrCapacity),
            Self::NotFound => Some(LoomStatus::ErrNotFound),
            Self::SeqCorrupt => Some(LoomStatus::ErrSeqCorrupt),
            Self::Internal => Some(LoomStatus::ErrInternal),
            Self::Detailed { status, .. } => Some(*status),
            Self::UnknownStatus(c) => LoomStatus::from_code(*c),
        }
    }

    pub fn detail(&self) -> Option<&str> {
        match self {
            Self::InvalidArg(msg) if !msg.is_empty() => Some(msg.as_str()),
            Self::Detailed { detail, .. } if !detail.is_empty() => Some(detail.as_str()),
            _ => None,
        }
    }

    pub fn status_code(&self) -> i32 {
        match self {
            Self::InvalidArg(_) => LoomStatus::ErrInvalidArg as i32,
            Self::OomVram => LoomStatus::ErrOomVram as i32,
            Self::OomHost => LoomStatus::ErrOomHost as i32,
            Self::Io => LoomStatus::ErrIo as i32,
            Self::Cuda => LoomStatus::ErrCuda as i32,
            Self::UnsupportedModel => LoomStatus::ErrUnsupportedModel as i32,
            Self::Capacity => LoomStatus::ErrCapacity as i32,
            Self::NotFound => LoomStatus::ErrNotFound as i32,
            Self::SeqCorrupt => LoomStatus::ErrSeqCorrupt as i32,
            Self::Internal => LoomStatus::ErrInternal as i32,
            Self::Detailed { status, .. } => *status as i32,
            Self::UnknownStatus(c) => *c,
        }
    }
}

impl fmt::Display for LoomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArg(msg) if msg.is_empty() => write!(f, "LOOM_ERR_INVALID_ARG (-1)"),
            Self::InvalidArg(msg) => write!(f, "LOOM_ERR_INVALID_ARG (-1): {msg}"),
            Self::OomVram => write!(f, "LOOM_ERR_OOM_VRAM (-2)"),
            Self::OomHost => write!(f, "LOOM_ERR_OOM_HOST (-3)"),
            Self::Io => write!(f, "LOOM_ERR_IO (-4)"),
            Self::Cuda => write!(f, "LOOM_ERR_CUDA (-5)"),
            Self::UnsupportedModel => write!(f, "LOOM_ERR_UNSUPPORTED_MODEL (-6)"),
            Self::Capacity => write!(f, "LOOM_ERR_CAPACITY (-7)"),
            Self::NotFound => write!(f, "LOOM_ERR_NOT_FOUND (-8)"),
            Self::SeqCorrupt => write!(f, "LOOM_ERR_SEQ_CORRUPT (-9)"),
            Self::Internal => write!(f, "LOOM_ERR_INTERNAL (-10)"),
            Self::Detailed { status, detail } if detail.is_empty() => {
                write!(f, "{} ({})", status.name(), *status as i32)
            }
            Self::Detailed { status, detail } => {
                write!(f, "{} ({}): {detail}", status.name(), *status as i32)
            }
            Self::UnknownStatus(code) => write!(f, "LOOM_ERR_UNKNOWN ({code})"),
        }
    }
}

/// Expected runtime C ABI version (`LOOM_ABI_VERSION` in `runtime/include/loom.h`).
pub const LOOM_ABI_VERSION: u32 = 2;

/// Minimum v1 byte size of `LoomEffectiveConfig` (`LOOM_EFFECTIVE_CONFIG_V1_SIZE`).
pub const LOOM_EFFECTIVE_CONFIG_V1_SIZE: u32 = 64;

/// Query the runtime C ABI version reported by `loom_abi_version()`.
pub fn abi_version() -> u32 {
    unsafe { loom_abi_version() }
}

/// Read the thread-local diagnostic message from `loom_last_error()`.
pub fn last_error() -> String {
    let ptr = unsafe { loom_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

impl std::error::Error for LoomError {}

/// Drafter architecture kind mirroring `enum LoomDrafterKind`.
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum LoomDrafterKind {
    None = 0,
    Mtp = 1,
    DFly2 = 2,
}

impl From<u32> for LoomDrafterKind {
    fn from(v: u32) -> Self {
        match v {
            1 => Self::Mtp,
            2 => Self::DFly2,
            _ => Self::None,
        }
    }
}

/// Read-only model capabilities reported by `loom_engine_init`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct LoomModelCapabilities {
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_context_len: u32,
    pub max_active_seqs: u32,
    pub kv_bytes_per_token_host: u32,
    pub has_engram: bool,
    pub num_engram_layers: u32,
    pub engram_n_hashes: u32,
    pub drafter_kind: u32,
    pub max_draft_k: u32,
    pub supports_stream_mem_ops: bool,
}

impl LoomModelCapabilities {
    pub fn drafter(&self) -> LoomDrafterKind {
        LoomDrafterKind::from(self.drafter_kind)
    }
}

/// C ABI configuration passed to `loom_engine_init` / `loom_engine_init_v2`.
/// Preserves 100% exact v1 field offsets (0..47) with v2 tail extension at 48..55.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomEngineConfig {
    pub hf_model_dir: *const c_char,
    pub config_toml_path: *const c_char,
    pub max_layers_override: u32,
    pub dummy_weights: bool,
    pub enable_trace: bool,
    pub cpu_compute_cores: u32,
    pub pinned_budget_bytes: u64,
    pub device_id: i32,
    pub reserved_pad: u32,
    pub struct_size: u32,
    pub reserved_abi_pad: u32,
}

/// Ragged 1D prefill batch descriptor mirroring `LoomPrefillBatchDesc`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomPrefillBatchDesc {
    pub num_seqs: u32,
    pub seq_ids: *const u64,
    pub cu_seqlens: *const u32,
    pub pos_offsets: *const u32,
    pub total_tokens: u32,
    pub token_ids: *const i32,
    pub engram_hashes: *const u64,
}

/// Maximum number of top alternative logprobs returned per generated token (`LOOM_MAX_TOP_LOGPROBS`).
pub const LOOM_MAX_TOP_LOGPROBS: usize = 20;

/// Single candidate `(token_id, logprob)` entry mirroring `LoomLogprobEntry`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct LoomLogprobEntry {
    pub token_id: i32,
    pub logprob: f32,
}

/// Per-generated-token log-probability summary mirroring `LoomTokenLogprob`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LoomTokenLogprob {
    pub token_id: i32,
    pub logprob: f32,
    pub num_top_logprobs: u32,
    pub reserved_pad: u32,
    pub top_logprobs: [LoomLogprobEntry; LOOM_MAX_TOP_LOGPROBS],
}

impl Default for LoomTokenLogprob {
    fn default() -> Self {
        Self {
            token_id: 0,
            logprob: 0.0,
            num_top_logprobs: 0,
            reserved_pad: 0,
            top_logprobs: [LoomLogprobEntry::default(); LOOM_MAX_TOP_LOGPROBS],
        }
    }
}

/// Per-sequence sampling parameters mirroring `LoomSamplingParams`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LoomSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub top_logprobs: u32,
    pub return_logprobs: u32,
}

impl Default for LoomSamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl LoomSamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            top_logprobs: 0,
            return_logprobs: 0,
        }
    }

    pub const fn new(temperature: f32, top_p: f32, top_k: i32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            seed,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            top_logprobs: 0,
            return_logprobs: 0,
        }
    }

    pub const fn with_penalties(
        mut self,
        min_p: f32,
        repetition_penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
    ) -> Self {
        self.min_p = min_p;
        self.repetition_penalty = repetition_penalty;
        self.frequency_penalty = frequency_penalty;
        self.presence_penalty = presence_penalty;
        self
    }

    pub const fn with_logprobs(mut self, return_logprobs: bool, top_logprobs: u32) -> Self {
        self.return_logprobs = if return_logprobs || top_logprobs > 0 {
            1
        } else {
            0
        };
        self.top_logprobs = if top_logprobs > LOOM_MAX_TOP_LOGPROBS as u32 {
            LOOM_MAX_TOP_LOGPROBS as u32
        } else {
            top_logprobs
        };
        self
    }

    pub const fn wants_logprobs(&self) -> bool {
        self.return_logprobs != 0 || self.top_logprobs > 0
    }
}

pub type SamplingParams = LoomSamplingParams;

/// Decode + speculative verify batch descriptor mirroring `LoomDecodeBatchDesc`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomDecodeBatchDesc {
    pub num_seqs: u32,
    pub seq_ids: *const u64,
    pub last_token_ids: *const i32,
    pub draft_k: *const u32,
    pub engram_last_hashes: *const u64,
    pub sampling: *const LoomSamplingParams,
}

/// Block size in tokens for Radix KV prefix cache hashing (matches `LOOM_PREFIX_BLOCK_TOKENS`).
pub const LOOM_PREFIX_BLOCK_TOKENS: usize = 16;

/// Output buffer descriptor mirroring `LoomStepOutput`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomStepOutput {
    pub num_seqs: u32,
    pub accepted_counts: *mut u32,
    pub accepted_tokens: *mut i32,
    pub token_logprobs: *mut LoomTokenLogprob,
}

/// Per-sequence slice descriptor mirroring `LoomUnifiedSeqDesc`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomUnifiedSeqDesc {
    pub seq_id: u64,
    pub token_offset: u32,
    pub num_tokens: u32,
    pub pos_offset: u32,
    pub draft_k: u32,
    pub is_prefill_chunk: bool,
    pub emit_next_token: bool,
    pub sampling: LoomSamplingParams,
}

/// Unified mixed Prefill + Decode batch descriptor mirroring `LoomUnifiedBatchDesc`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomUnifiedBatchDesc {
    pub num_seqs: u32,
    pub seqs: *const LoomUnifiedSeqDesc,
    pub total_input_tokens: u32,
    pub token_ids: *const i32,
}

/// L1 zero-overhead telemetry snapshot mirroring `LoomTelemetrySnapshot`
/// (including M3 & M8 extended counters).
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct LoomTelemetrySnapshot {
    pub gpu_expert_hit_rate: f64,
    pub hisparse_kv_hit_rate: f64,
    pub engram_prefetch_ready_rate: f64,
    pub l3_prefetch_hit_rate: f64,
    pub avg_draft_accept_len: f64,
    pub measured_imc_gbps: f64,
    pub vram_used_bytes: u64,
    pub host_pinned_bytes: u64,
    pub host_kv_used_bytes: u64,
    /* M3 extended counters */
    pub gpu_expert_hits: u64,
    pub gpu_expert_misses: u64,
    pub gpu_expert_cache_slots: u32,
    pub gpu_expert_cache_used: u32,
    pub engram_prefetch_wait_us: f64,
    /* M8 Radix KV prefix cache counters */
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_cache_tokens_saved: u64,
    pub prefix_cache_bytes_used: u64,
    /* V2 device memory metadata */
    pub vram_total_bytes: u64,
    pub is_unified_memory: u32,
    pub reserved_pad: u32,
    /* Always-Warm Persistent HotSet boot preload telemetry */
    pub hotset_preloaded_l1: u32,
    pub hotset_preloaded_l2: u32,
    pub hotset_tokens_observed: u64,
}

/// Effective resolved engine configuration mirroring `LoomEffectiveConfig` in `runtime/include/loom.h`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LoomEffectiveConfig {
    pub struct_size: u32,
    pub reserved_pad: u32,
    pub device_id: i32,
    pub cpu_compute_cores: u32,
    pub cpu_pool_threads: u32,
    pub max_layers_override: u32,
    pub pinned_budget_bytes: u64,
    pub vram_budget_gib: f64,
    pub ram_budget_gib: f64,
    pub dense_quant: [c_char; 16],
}

impl Default for LoomEffectiveConfig {
    fn default() -> Self {
        let mut dense_quant = [0 as c_char; 16];
        for (dst, &b) in dense_quant.iter_mut().zip(b"auto".iter()) {
            *dst = b as c_char;
        }
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            reserved_pad: 0,
            device_id: 0,
            cpu_compute_cores: 0,
            cpu_pool_threads: 0,
            max_layers_override: 0,
            pinned_budget_bytes: 0,
            vram_budget_gib: 0.0,
            ram_budget_gib: 0.0,
            dense_quant,
        }
    }
}

impl LoomEffectiveConfig {
    pub fn dense_quant_str(&self) -> String {
        let bytes: Vec<u8> = self
            .dense_quant
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        let s = String::from_utf8_lossy(&bytes).trim().to_string();
        if s.is_empty() {
            "auto".to_string()
        } else {
            s
        }
    }

    pub fn vram_budget_gib_opt(&self) -> Option<f64> {
        (self.vram_budget_gib.is_finite() && self.vram_budget_gib > 0.0)
            .then_some(self.vram_budget_gib)
    }

    pub fn ram_budget_gib_opt(&self) -> Option<f64> {
        (self.ram_budget_gib.is_finite() && self.ram_budget_gib > 0.0)
            .then_some(self.ram_budget_gib)
    }
}

#[repr(C)]
pub struct LoomEngineOpaque {
    _private: [u8; 0],
}

#[cfg(not(feature = "mock"))]
extern "C" {
    fn loom_abi_version() -> u32;

    fn loom_last_error() -> *const c_char;

    fn loom_engine_init_v2(
        cfg: *const LoomEngineConfig,
        out_handle: *mut *mut LoomEngineOpaque,
        out_caps: *mut LoomModelCapabilities,
    ) -> c_int;

    fn loom_engine_shutdown(handle: *mut LoomEngineOpaque);

    fn loom_seq_create(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        prefix_block_hashes: *const u64,
        num_prefix_blocks: u32,
        out_matched_prefix_tokens: *mut u32,
    ) -> c_int;

    fn loom_seq_release(handle: *mut LoomEngineOpaque, seq_id: u64, keep_as_prefix: bool) -> c_int;

    fn loom_seq_set_logit_mask(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        allowed_bitset: *const u64,
        num_words: u32,
    ) -> c_int;

    fn loom_step_prefill(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomPrefillBatchDesc,
        sampling: *const LoomSamplingParams,
        out_first_tokens: *mut i32,
    ) -> c_int;

    fn loom_step_decode_verify(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomDecodeBatchDesc,
        out_tokens: *mut LoomStepOutput,
    ) -> c_int;

    fn loom_step_unified(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomUnifiedBatchDesc,
        out_tokens: *mut LoomStepOutput,
    ) -> c_int;

    fn loom_get_telemetry(
        handle: *mut LoomEngineOpaque,
        out_stats: *mut LoomTelemetrySnapshot,
    ) -> c_int;

    fn loom_engine_get_effective_config(
        handle: *mut LoomEngineOpaque,
        out_cfg: *mut LoomEffectiveConfig,
    ) -> c_int;
}

#[cfg(feature = "mock")]
mod mock_impl {
    use super::*;
    use std::cell::RefCell;
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, Ordering};

    const MOCK_VOCAB_SIZE: u32 = 120_832;
    const MOCK_MAX_CTX_LEN: u32 = 1_048_576;
    const MOCK_MAX_ACTIVE_SEQS: u32 = 16;
    const MOCK_MAX_DRAFT_K: u32 = 5;

    static MOCK_ENGINE_ACTIVE: AtomicBool = AtomicBool::new(false);

    thread_local! {
        static MOCK_LAST_ERROR: RefCell<Vec<u8>> = RefCell::new(vec![0u8]);
    }

    fn clear_mock_error() {
        MOCK_LAST_ERROR.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            buf.push(0u8);
        });
    }

    fn set_mock_error(msg: &str) {
        MOCK_LAST_ERROR.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            for &b in msg.as_bytes() {
                if b != 0 {
                    buf.push(b);
                }
            }
            buf.push(0u8);
        });
    }

    struct MockSeq {
        kv_len: u32,
        token_history: Vec<i32>,
        logit_mask: Option<Vec<u64>>,
    }

    struct MockEngine {
        caps: LoomModelCapabilities,
        effective_cfg: LoomEffectiveConfig,
        seqs: HashMap<u64, MockSeq>,
        prefix_blocks: HashSet<u64>,
        prefix_cache_hits: u64,
        prefix_cache_misses: u64,
        prefix_cache_tokens_saved: u64,
    }

    fn compute_mock_prefix_hashes(tokens: &[i32]) -> Vec<u64> {
        let mut out = Vec::new();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut off = 0usize;
        while off + LOOM_PREFIX_BLOCK_TOKENS <= tokens.len() {
            for &t in &tokens[off..off + LOOM_PREFIX_BLOCK_TOKENS] {
                let mut x = state ^ (t as i64 as u64);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                state = x ^ (x >> 31);
            }
            out.push(state);
            off += LOOM_PREFIX_BLOCK_TOKENS;
        }
        out
    }

    fn validate_mock_sampling(sp: &LoomSamplingParams) -> bool {
        if !sp.temperature.is_finite() || sp.temperature < 0.0 {
            set_mock_error("invalid sampling temperature");
            return false;
        }
        if !sp.top_p.is_finite() || sp.top_p < 0.0 || sp.top_p > 1.0 {
            set_mock_error("invalid sampling top_p");
            return false;
        }
        if sp.top_k < 0
            || !sp.min_p.is_finite()
            || sp.min_p < 0.0
            || sp.min_p > 1.0
            || !sp.repetition_penalty.is_finite()
            || sp.repetition_penalty < 0.0
            || !sp.frequency_penalty.is_finite()
            || !sp.presence_penalty.is_finite()
            || sp.top_logprobs > LOOM_MAX_TOP_LOGPROBS as u32
            || sp.return_logprobs > 1
        {
            set_mock_error("invalid sampling parameters");
            return false;
        }
        true
    }

    fn pick_mock_token(mask: Option<&[u64]>, preferred: i32, vocab_size: u32) -> i32 {
        let v = vocab_size as i32;
        let pref = ((preferred % v) + v) % v;
        let Some(bits) = mask else {
            return pref;
        };
        let w = (pref as usize) >> 6;
        let b = (pref as usize) & 63;
        if w < bits.len() && ((bits[w] >> b) & 1) != 0 {
            return pref;
        }
        // Mirror C++ Hy4FlashModel::pick_dummy_token: prefer first allowed printable non-whitespace
        // token (>= 33) so JSON structured decoding never gets stuck in a whitespace loop!
        let mut fallback: Option<i32> = None;
        for (wi, &word) in bits.iter().enumerate() {
            if word == 0 {
                continue;
            }
            for bit in 0..64usize {
                if ((word >> bit) & 1) != 0 {
                    let tok = (wi * 64 + bit) as u32;
                    if tok >= vocab_size {
                        continue;
                    }
                    if tok >= 33 {
                        return tok as i32;
                    }
                    if fallback.is_none() {
                        fallback = Some(tok as i32);
                    }
                }
            }
        }
        fallback.unwrap_or(pref)
    }

    fn fill_mock_logprob(
        tok: i32,
        sp: &LoomSamplingParams,
        vocab_size: u32,
        dst: &mut LoomTokenLogprob,
    ) {
        let mut out = LoomTokenLogprob {
            token_id: tok,
            logprob: -0.05,
            num_top_logprobs: sp.top_logprobs.min(LOOM_MAX_TOP_LOGPROBS as u32),
            reserved_pad: 0,
            top_logprobs: [LoomLogprobEntry::default(); LOOM_MAX_TOP_LOGPROBS],
        };
        let n = out.num_top_logprobs as usize;
        for (i, slot) in out.top_logprobs.iter_mut().enumerate().take(n) {
            let tid = if i == 0 {
                tok
            } else {
                ((tok as u32 + i as u32) % vocab_size) as i32
            };
            *slot = LoomLogprobEntry {
                token_id: tid,
                logprob: -0.05 - (i as f32) * 0.5,
            };
        }
        *dst = out;
    }

    pub unsafe fn loom_abi_version() -> u32 {
        LOOM_ABI_VERSION
    }

    pub unsafe fn loom_last_error() -> *const c_char {
        MOCK_LAST_ERROR.with(|cell| cell.borrow().as_ptr() as *const c_char)
    }

    pub unsafe fn loom_engine_init_v2(
        cfg: *const LoomEngineConfig,
        out_handle: *mut *mut LoomEngineOpaque,
        out_caps: *mut LoomModelCapabilities,
    ) -> c_int {
        clear_mock_error();
        if cfg.is_null() || out_handle.is_null() || out_caps.is_null() {
            set_mock_error("cfg, out_handle, and out_caps must be non-NULL");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let c = &*cfg;
        if c.struct_size as usize != std::mem::size_of::<LoomEngineConfig>() {
            set_mock_error("LoomEngineConfig.struct_size mismatch");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        if c.reserved_abi_pad != 0 {
            set_mock_error("LoomEngineConfig.reserved_abi_pad must be 0");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        if c.device_id < 0 || c.reserved_pad != 0 {
            set_mock_error("invalid device_id or reserved_pad");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        if MOCK_ENGINE_ACTIVE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            set_mock_error(
                "single-engine-per-process contract violated: mock engine already active",
            );
            return LoomStatus::ErrCapacity as c_int;
        }
        let layers = if c.max_layers_override > 0 {
            c.max_layers_override
        } else {
            42
        };
        let caps = LoomModelCapabilities {
            num_layers: layers,
            hidden_size: 3072,
            vocab_size: MOCK_VOCAB_SIZE,
            max_context_len: MOCK_MAX_CTX_LEN,
            max_active_seqs: MOCK_MAX_ACTIVE_SEQS,
            kv_bytes_per_token_host: 12 * 1024,
            has_engram: true,
            num_engram_layers: 4,
            engram_n_hashes: 8,
            drafter_kind: LoomDrafterKind::DFly2 as u32,
            max_draft_k: MOCK_MAX_DRAFT_K,
            supports_stream_mem_ops: false,
        };
        *out_caps = caps;
        let effective_cfg = LoomEffectiveConfig {
            device_id: c.device_id,
            cpu_compute_cores: c.cpu_compute_cores,
            cpu_pool_threads: if c.cpu_compute_cores > 0 {
                c.cpu_compute_cores
            } else {
                4
            },
            max_layers_override: c.max_layers_override,
            pinned_budget_bytes: c.pinned_budget_bytes,
            ..LoomEffectiveConfig::default()
        };
        let eng = Box::new(MockEngine {
            caps,
            effective_cfg,
            seqs: HashMap::new(),
            prefix_blocks: HashSet::new(),
            prefix_cache_hits: 0,
            prefix_cache_misses: 0,
            prefix_cache_tokens_saved: 0,
        });
        *out_handle = Box::into_raw(eng) as *mut LoomEngineOpaque;
        0
    }

    pub unsafe fn loom_engine_shutdown(handle: *mut LoomEngineOpaque) {
        if !handle.is_null() {
            drop(Box::from_raw(handle as *mut MockEngine));
            MOCK_ENGINE_ACTIVE.store(false, Ordering::Release);
        }
    }

    pub unsafe fn loom_seq_create(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        prefix_block_hashes: *const u64,
        num_prefix_blocks: u32,
        out_matched_prefix_tokens: *mut u32,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null()
            || out_matched_prefix_tokens.is_null()
            || (num_prefix_blocks > 0 && prefix_block_hashes.is_null())
        {
            set_mock_error("invalid loom_seq_create arguments");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        if eng.seqs.contains_key(&seq_id) {
            set_mock_error("duplicate seq_id in loom_seq_create");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let mut matched_blocks = 0u32;
        if num_prefix_blocks > 0 {
            let hashes =
                std::slice::from_raw_parts(prefix_block_hashes, num_prefix_blocks as usize);
            for &h in hashes {
                if eng.prefix_blocks.contains(&h) {
                    matched_blocks += 1;
                } else {
                    break;
                }
            }
            if matched_blocks > 0 {
                eng.prefix_cache_hits += 1;
                eng.prefix_cache_tokens_saved +=
                    (matched_blocks as u64) * (LOOM_PREFIX_BLOCK_TOKENS as u64);
            } else {
                eng.prefix_cache_misses += 1;
            }
        }
        let matched_tokens = matched_blocks * (LOOM_PREFIX_BLOCK_TOKENS as u32);
        eng.seqs.insert(
            seq_id,
            MockSeq {
                kv_len: matched_tokens,
                token_history: vec![0; matched_tokens as usize],
                logit_mask: None,
            },
        );
        *out_matched_prefix_tokens = matched_tokens;
        0
    }

    pub unsafe fn loom_seq_release(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        keep_as_prefix: bool,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() {
            set_mock_error("null handle in loom_seq_release");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        if let Some(seq) = eng.seqs.remove(&seq_id) {
            if keep_as_prefix {
                for h in compute_mock_prefix_hashes(&seq.token_history) {
                    eng.prefix_blocks.insert(h);
                }
            }
        }
        0
    }

    pub unsafe fn loom_seq_set_logit_mask(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        allowed_bitset: *const u64,
        num_words: u32,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || (num_words > 0 && allowed_bitset.is_null()) {
            set_mock_error("invalid loom_seq_set_logit_mask arguments");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        let Some(seq) = eng.seqs.get_mut(&seq_id) else {
            return 0;
        };
        if allowed_bitset.is_null() || num_words == 0 {
            seq.logit_mask = None;
            return 0;
        }
        let max_words = (eng.caps.vocab_size - 1) / 64 + 1;
        if num_words > max_words {
            set_mock_error("logit mask num_words exceeds vocab size");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let words = std::slice::from_raw_parts(allowed_bitset, num_words as usize);
        let mut any_allowed = false;
        for (w, &raw) in words.iter().enumerate() {
            let base = (w as u32) * 64;
            if base >= eng.caps.vocab_size {
                break;
            }
            let rem = eng.caps.vocab_size - base;
            let bits = if rem < 64 {
                raw & ((1u64 << rem) - 1)
            } else {
                raw
            };
            if bits != 0 {
                any_allowed = true;
                break;
            }
        }
        if !any_allowed {
            set_mock_error("logit mask disallows all tokens");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        seq.logit_mask = Some(words.to_vec());
        0
    }

    pub unsafe fn loom_step_prefill(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomPrefillBatchDesc,
        sampling: *const LoomSamplingParams,
        out_first_tokens: *mut i32,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || batch.is_null() || sampling.is_null() || out_first_tokens.is_null() {
            set_mock_error("null pointer in loom_step_prefill");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let sp = &*sampling;
        if !validate_mock_sampling(sp) {
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        let b = &*batch;
        if b.num_seqs == 0 {
            return 0;
        }
        let sids = std::slice::from_raw_parts(b.seq_ids, b.num_seqs as usize);
        let cu = std::slice::from_raw_parts(b.cu_seqlens, (b.num_seqs as usize) + 1);
        let pos = std::slice::from_raw_parts(b.pos_offsets, b.num_seqs as usize);
        let toks = if b.total_tokens > 0 {
            std::slice::from_raw_parts(b.token_ids, b.total_tokens as usize)
        } else {
            &[]
        };
        for i in 0..b.num_seqs as usize {
            let Some(seq) = eng.seqs.get(&sids[i]) else {
                set_mock_error("unknown seq_id in loom_step_prefill");
                return LoomStatus::ErrNotFound as c_int;
            };
            if pos[i] != seq.kv_len {
                set_mock_error("pos_offset mismatch in loom_step_prefill");
                return LoomStatus::ErrInvalidArg as c_int;
            }
        }
        for i in 0..b.num_seqs as usize {
            let t0 = cu[i] as usize;
            let t1 = cu[i + 1] as usize;
            let Some(seq) = eng.seqs.get_mut(&sids[i]) else {
                return LoomStatus::ErrNotFound as c_int;
            };
            seq.token_history.extend_from_slice(&toks[t0..t1]);
            seq.kv_len += (t1 - t0) as u32;
            let picked = pick_mock_token(seq.logit_mask.as_deref(), 42, eng.caps.vocab_size);
            *out_first_tokens.add(i) = picked;
        }
        0
    }

    pub unsafe fn loom_step_decode_verify(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomDecodeBatchDesc,
        out_tokens: *mut LoomStepOutput,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || batch.is_null() || out_tokens.is_null() {
            set_mock_error("null pointer in loom_step_decode_verify");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        let b = &*batch;
        let o = &mut *out_tokens;
        let stride = (eng.caps.max_draft_k as usize) + 1;
        for i in 0..b.num_seqs as usize {
            if !b.sampling.is_null() && !validate_mock_sampling(&*b.sampling.add(i)) {
                return LoomStatus::ErrInvalidArg as c_int;
            }
            let sid = *b.seq_ids.add(i);
            let Some(seq) = eng.seqs.get_mut(&sid) else {
                set_mock_error("unknown seq_id in loom_step_decode_verify");
                return LoomStatus::ErrNotFound as c_int;
            };
            let last_tok = *b.last_token_ids.add(i);
            let req_k = if seq.logit_mask.is_some() || b.draft_k.is_null() {
                0u32
            } else {
                (*b.draft_k.add(i)).min(eng.caps.max_draft_k)
            };
            let sp = if b.sampling.is_null() {
                LoomSamplingParams::greedy()
            } else {
                *b.sampling.add(i)
            };
            let need_lp = !o.token_logprobs.is_null() && sp.wants_logprobs();
            for j in 0..=req_k as usize {
                let tok = pick_mock_token(
                    seq.logit_mask.as_deref(),
                    last_tok + 1 + j as i32,
                    eng.caps.vocab_size,
                );
                *o.accepted_tokens.add(i * stride + j) = tok;
                if need_lp {
                    fill_mock_logprob(
                        tok,
                        &sp,
                        eng.caps.vocab_size,
                        &mut *o.token_logprobs.add(i * stride + j),
                    );
                }
            }
            seq.kv_len += req_k + 1;
            *o.accepted_counts.add(i) = req_k + 1;
        }
        0
    }

    pub unsafe fn loom_step_unified(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomUnifiedBatchDesc,
        out_tokens: *mut LoomStepOutput,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || batch.is_null() || out_tokens.is_null() {
            set_mock_error("null pointer in loom_step_unified");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &mut *(handle as *mut MockEngine);
        let b = &*batch;
        let o = &mut *out_tokens;
        let stride = (eng.caps.max_draft_k as usize) + 1;
        for i in 0..b.num_seqs as usize {
            let sd = &*b.seqs.add(i);
            if !validate_mock_sampling(&sd.sampling) {
                return LoomStatus::ErrInvalidArg as c_int;
            }
            if (sd.token_offset as u64) + (sd.num_tokens as u64) > (b.total_input_tokens as u64) {
                set_mock_error("unified slice token range out of bounds");
                return LoomStatus::ErrInvalidArg as c_int;
            }
            let Some(seq) = eng.seqs.get(&sd.seq_id) else {
                set_mock_error("unknown seq_id in loom_step_unified");
                return LoomStatus::ErrNotFound as c_int;
            };
            if sd.pos_offset != seq.kv_len {
                set_mock_error("pos_offset mismatch in loom_step_unified");
                return LoomStatus::ErrInvalidArg as c_int;
            }
            if (sd.pos_offset as u64) + (sd.num_tokens as u64) > (eng.caps.max_context_len as u64) {
                set_mock_error("sequence exceeds max_context_len");
                return LoomStatus::ErrInvalidArg as c_int;
            }
        }
        let mut to_publish: Vec<u64> = Vec::new();
        for i in 0..b.num_seqs as usize {
            let sd = &*b.seqs.add(i);
            let Some(seq) = eng.seqs.get_mut(&sd.seq_id) else {
                return LoomStatus::ErrNotFound as c_int;
            };
            let need_lp = !o.token_logprobs.is_null() && sd.sampling.wants_logprobs();
            if sd.is_prefill_chunk {
                if sd.num_tokens > 0 && !b.token_ids.is_null() {
                    let slice = std::slice::from_raw_parts(
                        b.token_ids.add(sd.token_offset as usize),
                        sd.num_tokens as usize,
                    );
                    seq.token_history.extend_from_slice(slice);
                    seq.kv_len = sd.pos_offset + sd.num_tokens;
                }
                if sd.emit_next_token {
                    let tok = pick_mock_token(seq.logit_mask.as_deref(), 42, eng.caps.vocab_size);
                    *o.accepted_tokens.add(i * stride) = tok;
                    if need_lp {
                        fill_mock_logprob(
                            tok,
                            &sd.sampling,
                            eng.caps.vocab_size,
                            &mut *o.token_logprobs.add(i * stride),
                        );
                    }
                    *o.accepted_counts.add(i) = 1;
                    to_publish.extend(compute_mock_prefix_hashes(&seq.token_history));
                } else {
                    *o.accepted_counts.add(i) = 0;
                }
            } else {
                let last_tok = if sd.num_tokens > 0 && !b.token_ids.is_null() {
                    *b.token_ids.add(sd.token_offset as usize)
                } else {
                    42
                };
                let rem_k = eng
                    .caps
                    .max_context_len
                    .saturating_sub(sd.pos_offset.saturating_add(1));
                let k = if seq.logit_mask.is_some() {
                    0u32
                } else {
                    sd.draft_k.min(eng.caps.max_draft_k).min(rem_k)
                };
                for j in 0..=k as usize {
                    let tok = pick_mock_token(
                        seq.logit_mask.as_deref(),
                        last_tok + 1 + j as i32,
                        eng.caps.vocab_size,
                    );
                    *o.accepted_tokens.add(i * stride + j) = tok;
                    if need_lp {
                        fill_mock_logprob(
                            tok,
                            &sd.sampling,
                            eng.caps.vocab_size,
                            &mut *o.token_logprobs.add(i * stride + j),
                        );
                    }
                }
                seq.kv_len += k + 1;
                *o.accepted_counts.add(i) = k + 1;
            }
        }
        for h in to_publish {
            eng.prefix_blocks.insert(h);
        }
        0
    }

    pub unsafe fn loom_get_telemetry(
        handle: *mut LoomEngineOpaque,
        out_stats: *mut LoomTelemetrySnapshot,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || out_stats.is_null() {
            set_mock_error("null pointer in loom_get_telemetry");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &*(handle as *mut MockEngine);
        *out_stats = LoomTelemetrySnapshot {
            prefix_cache_hits: eng.prefix_cache_hits,
            prefix_cache_misses: eng.prefix_cache_misses,
            prefix_cache_tokens_saved: eng.prefix_cache_tokens_saved,
            ..Default::default()
        };
        0
    }

    pub unsafe fn loom_engine_get_effective_config(
        handle: *mut LoomEngineOpaque,
        out_cfg: *mut LoomEffectiveConfig,
    ) -> c_int {
        clear_mock_error();
        if handle.is_null() || out_cfg.is_null() {
            set_mock_error("null pointer in loom_engine_get_effective_config");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let dst = &mut *out_cfg;
        if dst.struct_size < LOOM_EFFECTIVE_CONFIG_V1_SIZE {
            set_mock_error("LoomEffectiveConfig.struct_size too small");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        if dst.reserved_pad != 0 {
            set_mock_error("LoomEffectiveConfig.reserved_pad must be 0");
            return LoomStatus::ErrInvalidArg as c_int;
        }
        let eng = &*(handle as *mut MockEngine);
        let copy_bytes = (dst.struct_size as usize).min(std::mem::size_of::<LoomEffectiveConfig>());
        ptr::copy_nonoverlapping(
            (&eng.effective_cfg as *const LoomEffectiveConfig).cast::<u8>(),
            (dst as *mut LoomEffectiveConfig).cast::<u8>(),
            copy_bytes,
        );
        dst.struct_size = copy_bytes as u32;
        0
    }
}

#[cfg(feature = "mock")]
use mock_impl::*;

/// Safe borrowed per-sequence input item for `LoomEngine::step_unified`.
#[derive(Debug, Copy, Clone)]
pub struct UnifiedSeqInput<'a> {
    pub seq_id: u64,
    pub tokens: &'a [i32],
    pub pos_offset: u32,
    pub draft_k: u32,
    pub is_prefill_chunk: bool,
    pub emit_next_token: bool,
    pub sampling: SamplingParams,
}

/// Per-sequence output from `LoomEngine::step_unified_partial_ex`.
#[derive(Debug, Clone, Default)]
pub struct UnifiedSeqOutput {
    pub tokens: Vec<i32>,
    /// Populated with `tokens.len()` entries when the sequence requested logprobs; empty otherwise.
    pub logprobs: Vec<LoomTokenLogprob>,
}

/// Error returned by `LoomEngine::step_unified_partial`, preserving per-sequence outputs
/// for items that already completed on GPU prior to the failing item.
#[derive(Debug, Clone)]
pub struct UnifiedBatchPartialError {
    pub err: LoomError,
    pub completed: Vec<Option<Vec<i32>>>,
}

/// Error returned by `LoomEngine::step_unified_partial_ex`.
#[derive(Debug, Clone)]
pub struct UnifiedBatchPartialExError {
    pub err: LoomError,
    pub completed: Vec<Option<UnifiedSeqOutput>>,
}

/// Safe owned configuration for initializing `LoomEngine`.
#[derive(Debug, Clone, Default)]
pub struct EngineInitConfig {
    pub hf_model_dir: String,
    pub config_toml_path: Option<String>,
    pub max_layers_override: u32,
    pub dummy_weights: bool,
    pub enable_trace: bool,
    pub cpu_compute_cores: u32,
    pub pinned_budget_bytes: u64,
    pub device_id: i32,
}

impl EngineInitConfig {
    pub fn dummy(max_layers: u32) -> Self {
        Self {
            dummy_weights: true,
            max_layers_override: max_layers,
            cpu_compute_cores: 4,
            ..Self::default()
        }
    }
}

/// Safe ragged 1D prefill batch passed to `LoomEngine::step_prefill`.
#[derive(Debug, Clone)]
pub struct PrefillBatch {
    pub seq_ids: Vec<u64>,
    pub cu_seqlens: Vec<u32>,
    pub pos_offsets: Vec<u32>,
    pub token_ids: Vec<i32>,
    pub engram_hashes: Option<Vec<u64>>,
}

impl PrefillBatch {
    pub fn single(seq_id: u64, pos_offset: u32, tokens: &[i32]) -> Self {
        Self {
            seq_ids: vec![seq_id],
            cu_seqlens: vec![0, tokens.len() as u32],
            pos_offsets: vec![pos_offset],
            token_ids: tokens.to_vec(),
            engram_hashes: None,
        }
    }

    pub fn from_chunks(chunks: &[(u64, u32, &[i32])]) -> Self {
        let mut seq_ids = Vec::with_capacity(chunks.len());
        let mut cu_seqlens = Vec::with_capacity(chunks.len() + 1);
        let mut pos_offsets = Vec::with_capacity(chunks.len());
        let total: usize = chunks.iter().map(|c| c.2.len()).sum();
        let mut token_ids = Vec::with_capacity(total);
        cu_seqlens.push(0);
        for &(seq_id, pos_offset, toks) in chunks {
            seq_ids.push(seq_id);
            pos_offsets.push(pos_offset);
            token_ids.extend_from_slice(toks);
            cu_seqlens.push(token_ids.len() as u32);
        }
        Self {
            seq_ids,
            cu_seqlens,
            pos_offsets,
            token_ids,
            engram_hashes: None,
        }
    }

    pub fn with_engram_hashes(mut self, hashes: Vec<u64>) -> Self {
        self.engram_hashes = Some(hashes);
        self
    }

    pub fn validate(&self) -> Result<(), LoomError> {
        let n = self.seq_ids.len();
        if self.cu_seqlens.len() != n + 1 {
            return Err(LoomError::InvalidArg(format!(
                "cu_seqlens len {} != num_seqs + 1 ({})",
                self.cu_seqlens.len(),
                n + 1
            )));
        }
        if self.pos_offsets.len() != n {
            return Err(LoomError::InvalidArg(format!(
                "pos_offsets len {} != num_seqs ({n})",
                self.pos_offsets.len()
            )));
        }
        if self.cu_seqlens.first().copied().unwrap_or(0) != 0 {
            return Err(LoomError::InvalidArg("cu_seqlens[0] must be 0".to_string()));
        }
        for w in self.cu_seqlens.windows(2) {
            if w[1] < w[0] {
                return Err(LoomError::InvalidArg(
                    "cu_seqlens must be non-decreasing".to_string(),
                ));
            }
        }
        let last = self.cu_seqlens.last().copied().unwrap_or(0) as usize;
        if last != self.token_ids.len() {
            return Err(LoomError::InvalidArg(format!(
                "cu_seqlens last ({last}) != token_ids len ({})",
                self.token_ids.len()
            )));
        }
        Ok(())
    }
}

/// Safe RAII handle to the C++20/CUDA Loom inference engine.
///
/// `Send` so it can be moved to the dedicated engine worker thread,
/// and intentionally `!Sync` to enforce single-owner step execution.
pub struct LoomEngine {
    handle: *mut LoomEngineOpaque,
    caps: LoomModelCapabilities,
}

unsafe impl Send for LoomEngine {}

impl LoomEngine {
    pub fn init(cfg: EngineInitConfig) -> Result<Self, LoomError> {
        let dir_c = CString::new(cfg.hf_model_dir.as_str())
            .map_err(|_| LoomError::InvalidArg("hf_model_dir contains NUL byte".to_string()))?;
        let toml_c = match cfg.config_toml_path.as_deref() {
            Some(path) if !path.is_empty() => Some(CString::new(path).map_err(|_| {
                LoomError::InvalidArg("config_toml_path contains NUL byte".to_string())
            })?),
            _ => None,
        };

        let raw_cfg = LoomEngineConfig {
            hf_model_dir: if cfg.hf_model_dir.is_empty() {
                ptr::null()
            } else {
                dir_c.as_ptr()
            },
            config_toml_path: toml_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            max_layers_override: cfg.max_layers_override,
            dummy_weights: cfg.dummy_weights,
            enable_trace: cfg.enable_trace,
            cpu_compute_cores: cfg.cpu_compute_cores,
            pinned_budget_bytes: cfg.pinned_budget_bytes,
            device_id: cfg.device_id,
            reserved_pad: 0,
            struct_size: std::mem::size_of::<LoomEngineConfig>() as u32,
            reserved_abi_pad: 0,
        };

        let mut handle: *mut LoomEngineOpaque = ptr::null_mut();
        let mut caps = LoomModelCapabilities::default();
        let st = unsafe { loom_engine_init_v2(&raw_cfg, &mut handle, &mut caps) };
        if st != 0 || handle.is_null() {
            return Err(LoomError::from_ffi(st, "loom_engine_init_v2"));
        }
        Ok(Self { handle, caps })
    }

    pub fn capabilities(&self) -> LoomModelCapabilities {
        self.caps
    }

    pub fn create_seq(&mut self, seq_id: u64, prefix_hashes: &[u64]) -> Result<u32, LoomError> {
        let mut matched: u32 = 0;
        let ptr = if prefix_hashes.is_empty() {
            ptr::null()
        } else {
            prefix_hashes.as_ptr()
        };
        let st = unsafe {
            loom_seq_create(
                self.handle,
                seq_id,
                ptr,
                prefix_hashes.len() as u32,
                &mut matched,
            )
        };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_create"))
        } else {
            Ok(matched)
        }
    }

    pub fn release_seq(&mut self, seq_id: u64, keep_as_prefix: bool) -> Result<(), LoomError> {
        let st = unsafe { loom_seq_release(self.handle, seq_id, keep_as_prefix) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_release"))
        } else {
            Ok(())
        }
    }

    /// Install or clear (`None` / empty slice) a per-sequence allowed-token bitset mask.
    pub fn set_seq_logit_mask(
        &mut self,
        seq_id: u64,
        allowed_bitset: Option<&[u64]>,
    ) -> Result<(), LoomError> {
        let (ptr, words) = match allowed_bitset {
            Some(bits) if !bits.is_empty() => (bits.as_ptr(), bits.len() as u32),
            _ => (ptr::null(), 0u32),
        };
        let st = unsafe { loom_seq_set_logit_mask(self.handle, seq_id, ptr, words) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_set_logit_mask"))
        } else {
            Ok(())
        }
    }

    pub fn step_prefill(
        &mut self,
        batch: &PrefillBatch,
        sampling: &SamplingParams,
    ) -> Result<Vec<i32>, LoomError> {
        batch.validate()?;
        let num_seqs = batch.seq_ids.len();
        if num_seqs == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref hashes) = batch.engram_hashes {
            let expected = batch.token_ids.len() * self.caps.engram_n_hashes as usize;
            if expected > 0 && hashes.len() != expected {
                return Err(LoomError::InvalidArg(format!(
                    "engram_hashes len {} != total_tokens * engram_n_hashes ({expected})",
                    hashes.len()
                )));
            }
        }

        let desc = LoomPrefillBatchDesc {
            num_seqs: num_seqs as u32,
            seq_ids: batch.seq_ids.as_ptr(),
            cu_seqlens: batch.cu_seqlens.as_ptr(),
            pos_offsets: batch.pos_offsets.as_ptr(),
            total_tokens: batch.token_ids.len() as u32,
            token_ids: if batch.token_ids.is_empty() {
                ptr::null()
            } else {
                batch.token_ids.as_ptr()
            },
            engram_hashes: batch
                .engram_hashes
                .as_ref()
                .map_or(ptr::null(), |h| h.as_ptr()),
        };

        let mut out_first_tokens = vec![0i32; num_seqs];
        let st = unsafe {
            loom_step_prefill(self.handle, &desc, sampling, out_first_tokens.as_mut_ptr())
        };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_step_prefill"))
        } else {
            Ok(out_first_tokens)
        }
    }

    pub fn step_decode_verify(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[i32],
        draft_k: &[u32],
        sampling: &[SamplingParams],
    ) -> Result<Vec<Vec<i32>>, LoomError> {
        self.step_decode_verify_with_engram(seq_ids, last_tokens, draft_k, None, sampling)
    }

    pub fn step_decode_verify_with_engram(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[i32],
        draft_k: &[u32],
        engram_last_hashes: Option<&[u64]>,
        sampling: &[SamplingParams],
    ) -> Result<Vec<Vec<i32>>, LoomError> {
        let num_seqs = seq_ids.len();
        if last_tokens.len() != num_seqs || draft_k.len() != num_seqs || sampling.len() != num_seqs
        {
            return Err(LoomError::InvalidArg(format!(
                "mismatched decode batch lengths: seqs={}, last_tokens={}, draft_k={}, sampling={}",
                num_seqs,
                last_tokens.len(),
                draft_k.len(),
                sampling.len()
            )));
        }
        if num_seqs == 0 {
            return Ok(Vec::new());
        }
        if let Some(hashes) = engram_last_hashes {
            let expected = num_seqs * self.caps.engram_n_hashes as usize;
            if expected > 0 && hashes.len() != expected {
                return Err(LoomError::InvalidArg(format!(
                    "engram_last_hashes len {} != num_seqs * engram_n_hashes ({expected})",
                    hashes.len()
                )));
            }
        }

        // Clamp draft_k against reported model capability so output stride can never overflow.
        let clamped_draft_k: Vec<u32> = draft_k
            .iter()
            .map(|&k| k.min(self.caps.max_draft_k))
            .collect();
        let stride = (self.caps.max_draft_k as usize) + 1;

        let desc = LoomDecodeBatchDesc {
            num_seqs: num_seqs as u32,
            seq_ids: seq_ids.as_ptr(),
            last_token_ids: last_tokens.as_ptr(),
            draft_k: clamped_draft_k.as_ptr(),
            engram_last_hashes: engram_last_hashes.map_or(ptr::null(), |h| h.as_ptr()),
            sampling: sampling.as_ptr(),
        };

        let mut accepted_counts = vec![0u32; num_seqs];
        let mut accepted_tokens = vec![0i32; num_seqs * stride];
        let mut out = LoomStepOutput {
            num_seqs: num_seqs as u32,
            accepted_counts: accepted_counts.as_mut_ptr(),
            accepted_tokens: accepted_tokens.as_mut_ptr(),
            token_logprobs: ptr::null_mut(),
        };

        let st = unsafe { loom_step_decode_verify(self.handle, &desc, &mut out) };
        if st != 0 {
            return Err(LoomError::from_ffi(st, "loom_step_decode_verify"));
        }

        let mut per_seq = Vec::with_capacity(num_seqs);
        for (i, &ac) in accepted_counts.iter().enumerate() {
            let cnt = (ac as usize).min(stride);
            let base = i * stride;
            per_seq.push(accepted_tokens[base..base + cnt].to_vec());
        }
        Ok(per_seq)
    }

    /// Execute one vLLM V1-style unified step mixing chunked Prefill slices and Decode/SpecVerify
    /// sequences in a single ragged batch.
    pub fn step_unified(
        &mut self,
        items: &[UnifiedSeqInput<'_>],
    ) -> Result<Vec<Vec<i32>>, LoomError> {
        self.step_unified_partial(items).map_err(|e| e.err)
    }

    /// Like `step_unified`, but on error reports which items ALREADY completed on the GPU
    /// (`completed[i] = Some(tokens)`) vs uncompleted (`None`), preventing double-advancing
    /// sequences during multi-sequence fault isolation.
    pub fn step_unified_partial(
        &mut self,
        items: &[UnifiedSeqInput<'_>],
    ) -> Result<Vec<Vec<i32>>, UnifiedBatchPartialError> {
        match self.step_unified_partial_ex(items) {
            Ok(outs) => Ok(outs.into_iter().map(|o| o.tokens).collect()),
            Err(e) => Err(UnifiedBatchPartialError {
                err: e.err,
                completed: e
                    .completed
                    .into_iter()
                    .map(|opt| opt.map(|o| o.tokens))
                    .collect(),
            }),
        }
    }

    /// Extended unified batch step returning both accepted tokens AND optional per-token
    /// `LoomTokenLogprob` structs (zero allocation / zero overhead when no item requests logprobs!).
    pub fn step_unified_partial_ex(
        &mut self,
        items: &[UnifiedSeqInput<'_>],
    ) -> Result<Vec<UnifiedSeqOutput>, UnifiedBatchPartialExError> {
        let num_seqs = items.len();
        if num_seqs == 0 {
            return Ok(Vec::new());
        }
        let any_logprobs = items.iter().any(|it| it.sampling.wants_logprobs());
        let mut flat_tokens: Vec<i32> = Vec::new();
        let mut c_seqs: Vec<LoomUnifiedSeqDesc> = Vec::with_capacity(num_seqs);
        for it in items {
            let token_offset = flat_tokens.len() as u32;
            flat_tokens.extend_from_slice(it.tokens);
            c_seqs.push(LoomUnifiedSeqDesc {
                seq_id: it.seq_id,
                token_offset,
                num_tokens: it.tokens.len() as u32,
                pos_offset: it.pos_offset,
                draft_k: it.draft_k.min(self.caps.max_draft_k),
                is_prefill_chunk: it.is_prefill_chunk,
                emit_next_token: it.emit_next_token,
                sampling: it.sampling,
            });
        }
        let desc = LoomUnifiedBatchDesc {
            num_seqs: num_seqs as u32,
            seqs: c_seqs.as_ptr(),
            total_input_tokens: flat_tokens.len() as u32,
            token_ids: if flat_tokens.is_empty() {
                ptr::null()
            } else {
                flat_tokens.as_ptr()
            },
        };
        let stride = (self.caps.max_draft_k as usize) + 1;
        let mut accepted_counts = vec![u32::MAX; num_seqs];
        let mut accepted_tokens = vec![0i32; num_seqs * stride];
        let mut token_logprobs: Vec<LoomTokenLogprob> = if any_logprobs {
            vec![LoomTokenLogprob::default(); num_seqs * stride]
        } else {
            Vec::new()
        };
        let mut out = LoomStepOutput {
            num_seqs: num_seqs as u32,
            accepted_counts: accepted_counts.as_mut_ptr(),
            accepted_tokens: accepted_tokens.as_mut_ptr(),
            token_logprobs: if any_logprobs {
                token_logprobs.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
        };
        let st = unsafe { loom_step_unified(self.handle, &desc, &mut out) };
        let extract_seq = |i: usize, ac: u32| -> UnifiedSeqOutput {
            let cnt = if ac == u32::MAX {
                0
            } else {
                (ac as usize).min(stride)
            };
            let base = i * stride;
            let logprobs = if any_logprobs && items[i].sampling.wants_logprobs() {
                token_logprobs[base..base + cnt].to_vec()
            } else {
                Vec::new()
            };
            UnifiedSeqOutput {
                tokens: accepted_tokens[base..base + cnt].to_vec(),
                logprobs,
            }
        };
        if st != 0 {
            let completed = accepted_counts
                .iter()
                .enumerate()
                .map(|(i, &ac)| (ac != u32::MAX).then(|| extract_seq(i, ac)))
                .collect();
            return Err(UnifiedBatchPartialExError {
                err: LoomError::from_ffi(st, "loom_step_unified"),
                completed,
            });
        }
        Ok(accepted_counts
            .iter()
            .enumerate()
            .map(|(i, &ac)| extract_seq(i, ac))
            .collect())
    }

    pub fn telemetry(&self) -> Result<LoomTelemetrySnapshot, LoomError> {
        let mut stats = LoomTelemetrySnapshot::default();
        let st = unsafe { loom_get_telemetry(self.handle, &mut stats) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_get_telemetry"))
        } else {
            Ok(stats)
        }
    }

    pub fn effective_config(&self) -> Result<LoomEffectiveConfig, LoomError> {
        let mut cfg = LoomEffectiveConfig::default();
        let st = unsafe { loom_engine_get_effective_config(self.handle, &mut cfg) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_engine_get_effective_config"))
        } else {
            Ok(cfg)
        }
    }
}

impl Drop for LoomEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { loom_engine_shutdown(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::Mutex;

    /// Serialize tests that instantiate a live `LoomEngine` so parallel `cargo test` threads
    /// respect the single-engine-per-process ABI contract.
    static TEST_ENGINE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn abi_struct_sizes_alignments_and_offsets_match_c_header() {
        assert_eq!(size_of::<LoomStatus>(), 4);
        assert_eq!(align_of::<LoomStatus>(), 4);
        assert_eq!(LoomStatus::ErrCapacity as i32, -7);
        assert_eq!(LoomStatus::ErrNotFound as i32, -8);
        assert_eq!(LoomStatus::ErrSeqCorrupt as i32, -9);
        assert_eq!(LoomStatus::ErrInternal as i32, -10);
        assert_eq!(LoomError::from_status(-7, ""), LoomError::Capacity);
        assert_eq!(LoomError::from_status(-8, ""), LoomError::NotFound);
        assert_eq!(LoomError::from_status(-9, ""), LoomError::SeqCorrupt);
        assert_eq!(LoomError::from_status(-10, ""), LoomError::Internal);
        assert_eq!(size_of::<LoomDrafterKind>(), 4);
        assert_eq!(align_of::<LoomDrafterKind>(), 4);

        assert_eq!(size_of::<LoomModelCapabilities>(), 48);
        assert_eq!(align_of::<LoomModelCapabilities>(), 4);
        assert_eq!(offset_of!(LoomModelCapabilities, num_layers), 0);
        assert_eq!(offset_of!(LoomModelCapabilities, hidden_size), 4);
        assert_eq!(offset_of!(LoomModelCapabilities, vocab_size), 8);
        assert_eq!(offset_of!(LoomModelCapabilities, max_context_len), 12);
        assert_eq!(offset_of!(LoomModelCapabilities, max_active_seqs), 16);
        assert_eq!(
            offset_of!(LoomModelCapabilities, kv_bytes_per_token_host),
            20
        );
        assert_eq!(offset_of!(LoomModelCapabilities, has_engram), 24);
        assert_eq!(offset_of!(LoomModelCapabilities, num_engram_layers), 28);
        assert_eq!(offset_of!(LoomModelCapabilities, engram_n_hashes), 32);
        assert_eq!(offset_of!(LoomModelCapabilities, drafter_kind), 36);
        assert_eq!(offset_of!(LoomModelCapabilities, max_draft_k), 40);
        assert_eq!(
            offset_of!(LoomModelCapabilities, supports_stream_mem_ops),
            44
        );

        assert_eq!(abi_version(), LOOM_ABI_VERSION);
        assert_eq!(size_of::<LoomEngineConfig>(), 56);
        assert_eq!(align_of::<LoomEngineConfig>(), 8);
        assert_eq!(offset_of!(LoomEngineConfig, hf_model_dir), 0);
        assert_eq!(offset_of!(LoomEngineConfig, config_toml_path), 8);
        assert_eq!(offset_of!(LoomEngineConfig, max_layers_override), 16);
        assert_eq!(offset_of!(LoomEngineConfig, dummy_weights), 20);
        assert_eq!(offset_of!(LoomEngineConfig, enable_trace), 21);
        assert_eq!(offset_of!(LoomEngineConfig, cpu_compute_cores), 24);
        assert_eq!(offset_of!(LoomEngineConfig, pinned_budget_bytes), 32);
        assert_eq!(offset_of!(LoomEngineConfig, device_id), 40);
        assert_eq!(offset_of!(LoomEngineConfig, reserved_pad), 44);
        assert_eq!(offset_of!(LoomEngineConfig, struct_size), 48);
        assert_eq!(offset_of!(LoomEngineConfig, reserved_abi_pad), 52);

        assert_eq!(size_of::<LoomPrefillBatchDesc>(), 56);
        assert_eq!(align_of::<LoomPrefillBatchDesc>(), 8);
        assert_eq!(offset_of!(LoomPrefillBatchDesc, total_tokens), 32);
        assert_eq!(offset_of!(LoomPrefillBatchDesc, token_ids), 40);
        assert_eq!(offset_of!(LoomPrefillBatchDesc, engram_hashes), 48);

        assert_eq!(size_of::<LoomLogprobEntry>(), 8);
        assert_eq!(align_of::<LoomLogprobEntry>(), 4);
        assert_eq!(size_of::<LoomTokenLogprob>(), 176);
        assert_eq!(align_of::<LoomTokenLogprob>(), 4);
        assert_eq!(offset_of!(LoomTokenLogprob, token_id), 0);
        assert_eq!(offset_of!(LoomTokenLogprob, logprob), 4);
        assert_eq!(offset_of!(LoomTokenLogprob, num_top_logprobs), 8);
        assert_eq!(offset_of!(LoomTokenLogprob, reserved_pad), 12);
        assert_eq!(offset_of!(LoomTokenLogprob, top_logprobs), 16);

        assert_eq!(size_of::<LoomSamplingParams>(), 48);
        assert_eq!(align_of::<LoomSamplingParams>(), 8);
        assert_eq!(offset_of!(LoomSamplingParams, temperature), 0);
        assert_eq!(offset_of!(LoomSamplingParams, top_p), 4);
        assert_eq!(offset_of!(LoomSamplingParams, top_k), 8);
        assert_eq!(offset_of!(LoomSamplingParams, seed), 16);
        assert_eq!(offset_of!(LoomSamplingParams, min_p), 24);
        assert_eq!(offset_of!(LoomSamplingParams, repetition_penalty), 28);
        assert_eq!(offset_of!(LoomSamplingParams, frequency_penalty), 32);
        assert_eq!(offset_of!(LoomSamplingParams, presence_penalty), 36);
        assert_eq!(offset_of!(LoomSamplingParams, top_logprobs), 40);
        assert_eq!(offset_of!(LoomSamplingParams, return_logprobs), 44);

        assert_eq!(size_of::<LoomDecodeBatchDesc>(), 48);
        assert_eq!(align_of::<LoomDecodeBatchDesc>(), 8);
        assert_eq!(offset_of!(LoomDecodeBatchDesc, sampling), 40);

        assert_eq!(size_of::<LoomStepOutput>(), 32);
        assert_eq!(align_of::<LoomStepOutput>(), 8);
        assert_eq!(offset_of!(LoomStepOutput, accepted_tokens), 16);
        assert_eq!(offset_of!(LoomStepOutput, token_logprobs), 24);

        assert_eq!(size_of::<LoomUnifiedSeqDesc>(), 80);
        assert_eq!(align_of::<LoomUnifiedSeqDesc>(), 8);
        assert_eq!(offset_of!(LoomUnifiedSeqDesc, is_prefill_chunk), 24);
        assert_eq!(offset_of!(LoomUnifiedSeqDesc, emit_next_token), 25);
        assert_eq!(offset_of!(LoomUnifiedSeqDesc, sampling), 32);

        assert_eq!(size_of::<LoomUnifiedBatchDesc>(), 32);
        assert_eq!(align_of::<LoomUnifiedBatchDesc>(), 8);
        assert_eq!(offset_of!(LoomUnifiedBatchDesc, seqs), 8);
        assert_eq!(offset_of!(LoomUnifiedBatchDesc, total_input_tokens), 16);
        assert_eq!(offset_of!(LoomUnifiedBatchDesc, token_ids), 24);

        assert_eq!(size_of::<LoomEffectiveConfig>(), 64);
        assert_eq!(align_of::<LoomEffectiveConfig>(), 8);
        assert_eq!(offset_of!(LoomEffectiveConfig, struct_size), 0);
        assert_eq!(offset_of!(LoomEffectiveConfig, reserved_pad), 4);
        assert_eq!(offset_of!(LoomEffectiveConfig, device_id), 8);
        assert_eq!(offset_of!(LoomEffectiveConfig, cpu_compute_cores), 12);
        assert_eq!(offset_of!(LoomEffectiveConfig, cpu_pool_threads), 16);
        assert_eq!(offset_of!(LoomEffectiveConfig, max_layers_override), 20);
        assert_eq!(offset_of!(LoomEffectiveConfig, pinned_budget_bytes), 24);
        assert_eq!(offset_of!(LoomEffectiveConfig, vram_budget_gib), 32);
        assert_eq!(offset_of!(LoomEffectiveConfig, ram_budget_gib), 40);
        assert_eq!(offset_of!(LoomEffectiveConfig, dense_quant), 48);

        assert_eq!(size_of::<LoomTelemetrySnapshot>(), 168);
        assert_eq!(align_of::<LoomTelemetrySnapshot>(), 8);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, vram_used_bytes), 48);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, gpu_expert_hits), 72);
        assert_eq!(
            offset_of!(LoomTelemetrySnapshot, gpu_expert_cache_slots),
            88
        );
        assert_eq!(
            offset_of!(LoomTelemetrySnapshot, engram_prefetch_wait_us),
            96
        );
        assert_eq!(offset_of!(LoomTelemetrySnapshot, prefix_cache_hits), 104);
        assert_eq!(
            offset_of!(LoomTelemetrySnapshot, prefix_cache_bytes_used),
            128
        );
        assert_eq!(offset_of!(LoomTelemetrySnapshot, vram_total_bytes), 136);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, is_unified_memory), 144);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, reserved_pad), 148);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, hotset_preloaded_l1), 152);
        assert_eq!(offset_of!(LoomTelemetrySnapshot, hotset_preloaded_l2), 156);
        assert_eq!(
            offset_of!(LoomTelemetrySnapshot, hotset_tokens_observed),
            160
        );
    }

    #[test]
    fn live_ffi_dummy_weights_round_trip() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2))
            .expect("loom_engine_init(dummy_weights=true) should succeed");
        assert!(
            last_error().is_empty(),
            "LOOM_OK must clear loom_last_error()"
        );
        let caps = engine.capabilities();
        assert_eq!(caps.num_layers, 2);
        assert_eq!(caps.hidden_size, 3072);
        assert_eq!(caps.vocab_size, 120_832);
        assert!(caps.has_engram);
        assert_eq!(caps.drafter(), LoomDrafterKind::DFly2);
        assert!(caps.max_draft_k > 0);

        let matched = engine
            .create_seq(1, &[0x1234_5678, 0x9abc_def0])
            .expect("create_seq");
        assert_eq!(matched, 0);

        let batch = PrefillBatch::single(1, 0, &[120000, 802, 8778, 299, 12749, 341]);
        let sampling = SamplingParams::greedy();
        let first_tokens = engine
            .step_prefill(&batch, &sampling)
            .expect("step_prefill");
        assert_eq!(first_tokens, vec![42]);

        let mut last = first_tokens[0];
        for step in 0..4 {
            let accepted = engine
                .step_decode_verify(&[1], &[last], &[0], &[sampling])
                .expect("step_decode_verify");
            assert_eq!(accepted.len(), 1);
            assert_eq!(accepted[0].len(), 1);
            assert_eq!(accepted[0][0], 42 + step + 1);
            last = accepted[0][0];
        }

        let telem = engine.telemetry().expect("telemetry");
        assert!(telem.gpu_expert_hit_rate >= 0.0);
        assert!(telem.engram_prefetch_wait_us >= 0.0);

        engine.release_seq(1, false).expect("release_seq");
        drop(engine);
    }

    #[test]
    fn concurrent_second_engine_init_rejected_and_reinit_succeeds() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let engine1 = LoomEngine::init(EngineInitConfig::dummy(2)).expect("first engine init");

        // Concurrent second engine in the same process MUST fail with LOOM_ERR_CAPACITY + diagnostic!
        let err = match LoomEngine::init(EngineInitConfig::dummy(2)) {
            Ok(_) => panic!("concurrent second LoomEngine::init must be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.status(), Some(LoomStatus::ErrCapacity));
        assert_eq!(err.status_code(), LoomStatus::ErrCapacity as i32);
        let msg = err.to_string();
        assert!(
            msg.contains("LOOM_ERR_CAPACITY") && msg.contains("single-engine"),
            "expected descriptive single-engine diagnostic, got: {msg}"
        );

        // Shutting down the first engine cleanly allows re-initializing a new engine.
        drop(engine1);
        let engine2 = LoomEngine::init(EngineInitConfig::dummy(2))
            .expect("re-init after shutdown must succeed");
        assert!(last_error().is_empty());
        drop(engine2);
    }

    #[test]
    fn bad_struct_size_and_last_error_diagnostics() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle: *mut LoomEngineOpaque = ptr::null_mut();
        let mut caps = LoomModelCapabilities::default();
        let mut bad_cfg = LoomEngineConfig {
            hf_model_dir: ptr::null(),
            config_toml_path: ptr::null(),
            max_layers_override: 2,
            dummy_weights: true,
            enable_trace: false,
            cpu_compute_cores: 2,
            pinned_budget_bytes: 0,
            device_id: 0,
            reserved_pad: 0,
            struct_size: 12,
            reserved_abi_pad: 0,
        };
        let st = unsafe { loom_engine_init_v2(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st, LoomStatus::ErrInvalidArg as c_int);
        assert!(handle.is_null());
        let diag = last_error();
        assert!(
            diag.contains("struct_size"),
            "expected struct_size diagnostic in loom_last_error(), got: {diag}"
        );

        // struct_size == 0 must also be rejected on strict loom_engine_init_v2!
        bad_cfg.struct_size = 0;
        let st0 = unsafe { loom_engine_init_v2(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st0, LoomStatus::ErrInvalidArg as c_int);
        assert!(last_error().contains("struct_size"));

        // Non-zero reserved_abi_pad must also be rejected on loom_engine_init_v2!
        bad_cfg.struct_size = size_of::<LoomEngineConfig>() as u32;
        bad_cfg.reserved_abi_pad = 1;
        let st_pad = unsafe { loom_engine_init_v2(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st_pad, LoomStatus::ErrInvalidArg as c_int);
        assert!(last_error().contains("reserved_abi_pad"));

        // Unknown seq_id must surface LOOM_ERR_NOT_FOUND + loom_last_error() via LoomError!
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("engine init");
        assert!(last_error().is_empty());
        let err = engine
            .step_unified(&[UnifiedSeqInput {
                seq_id: 999_999,
                tokens: &[10, 11],
                pos_offset: 0,
                draft_k: 0,
                is_prefill_chunk: true,
                emit_next_token: true,
                sampling: SamplingParams::greedy(),
            }])
            .expect_err("unknown seq_id must fail");
        assert_eq!(err.status(), Some(LoomStatus::ErrNotFound));
        assert!(err.detail().is_some());
    }

    #[test]
    fn prefill_batch_validation_rejects_bad_lengths() {
        let bad = PrefillBatch {
            seq_ids: vec![1],
            cu_seqlens: vec![0, 5],
            pos_offsets: vec![0],
            token_ids: vec![1, 2, 3],
            engram_hashes: None,
        };
        assert!(matches!(bad.validate(), Err(LoomError::InvalidArg(_))));
    }

    #[test]
    fn live_ffi_unified_step_and_dummy_prefix_cache_hit() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("dummy engine init");
        assert!(engine.capabilities().max_active_seqs >= 8);

        // Compute 16-token chained hashes matching C++ KvPrefixCache::compute_block_hashes.
        fn hash_blocks(tokens: &[i32]) -> Vec<u64> {
            let mut out = Vec::new();
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
            let block_sz = LOOM_PREFIX_BLOCK_TOKENS;
            for chunk in tokens.chunks_exact(block_sz) {
                for &t in chunk {
                    let mut x = state ^ (t as i64 as u64);
                    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    state = x ^ (x >> 31);
                }
                out.push(state);
            }
            out
        }

        let prompt: Vec<i32> = (100..133).collect(); // 33 tokens -> 2 full 16-token prefix blocks + 1 suffix token
        let hashes = hash_blocks(&prompt[..prompt.len() - 1]);
        assert_eq!(hashes.len(), 2);

        // Seq 1: cold miss -> unified prefill -> release with keep_as_prefix=true
        assert_eq!(engine.create_seq(1, &hashes).expect("create_seq 1"), 0);
        let sampling = SamplingParams::greedy();
        let out1 = engine
            .step_unified(&[UnifiedSeqInput {
                seq_id: 1,
                tokens: &prompt,
                pos_offset: 0,
                draft_k: 0,
                is_prefill_chunk: true,
                emit_next_token: true,
                sampling,
            }])
            .expect("step_unified prefill 1");
        assert_eq!(out1, vec![vec![42]]);

        // Seq 2 arrives concurrently with SAME prefix -> hits 32 cached tokens immediately!
        let matched = engine.create_seq(2, &hashes).expect("create_seq 2");
        assert_eq!(matched, 32);

        // Mixed unified step: seq 1 decodes (K=2 -> 3 tokens) while seq 2 prefills its 1 suffix token!
        let out_mixed = engine
            .step_unified(&[
                UnifiedSeqInput {
                    seq_id: 1,
                    tokens: &[42],
                    pos_offset: 33,
                    draft_k: 2,
                    is_prefill_chunk: false,
                    emit_next_token: true,
                    sampling,
                },
                UnifiedSeqInput {
                    seq_id: 2,
                    tokens: &prompt[32..],
                    pos_offset: 32,
                    draft_k: 0,
                    is_prefill_chunk: true,
                    emit_next_token: true,
                    sampling,
                },
            ])
            .expect("step_unified mixed");
        assert_eq!(out_mixed.len(), 2);
        assert_eq!(out_mixed[0], vec![43, 44, 45]);
        assert_eq!(out_mixed[1], vec![42]);

        let telem = engine.telemetry().expect("telemetry");
        assert!(telem.prefix_cache_hits >= 1);
        assert!(telem.prefix_cache_tokens_saved >= 32);

        engine.release_seq(1, true).expect("release 1");
        engine.release_seq(2, true).expect("release 2");
    }

    #[test]
    fn live_ffi_logprobs_and_logit_mask_round_trip() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("dummy engine init");
        assert_eq!(engine.create_seq(50, &[]).expect("create_seq 50"), 0);

        // Constrain sequence 50 to ONLY allow token 99!
        let mask = [0u64, 1u64 << (99 - 64)];
        engine
            .set_seq_logit_mask(50, Some(&mask))
            .expect("set_seq_logit_mask");
        let sp = SamplingParams::greedy().with_logprobs(true, 5);
        let out = engine
            .step_unified_partial_ex(&[UnifiedSeqInput {
                seq_id: 50,
                tokens: &[10, 11, 12],
                pos_offset: 0,
                draft_k: 3,
                is_prefill_chunk: true,
                emit_next_token: true,
                sampling: sp,
            }])
            .expect("masked prefill with logprobs");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].tokens, vec![99]);
        assert_eq!(out[0].logprobs.len(), 1);
        assert_eq!(out[0].logprobs[0].token_id, 99);
        assert!(out[0].logprobs[0].logprob <= 0.0 && out[0].logprobs[0].logprob.is_finite());
        assert_eq!(out[0].logprobs[0].num_top_logprobs, 5);
        assert_eq!(out[0].logprobs[0].top_logprobs[0].token_id, 99);
        assert!(
            out[0].logprobs[0].top_logprobs[0].logprob <= 0.0
                && out[0].logprobs[0].top_logprobs[0].logprob > -10.0
                && out[0].logprobs[0].top_logprobs[0].logprob.is_finite()
        );
        assert!(
            out[0].logprobs[0].top_logprobs[1].logprob
                <= out[0].logprobs[0].top_logprobs[0].logprob + 1e-6
        );

        // Constrained decode must force draft_k = 0 -> 1 token (99) + 1 logprob!
        let out_dec = engine
            .step_unified_partial_ex(&[UnifiedSeqInput {
                seq_id: 50,
                tokens: &[99],
                pos_offset: 3,
                draft_k: 4,
                is_prefill_chunk: false,
                emit_next_token: true,
                sampling: sp,
            }])
            .expect("masked decode with logprobs");
        assert_eq!(out_dec[0].tokens, vec![99]);
        assert_eq!(out_dec[0].logprobs.len(), 1);

        // Clear mask -> normal speculative decode!
        engine.set_seq_logit_mask(50, None).expect("clear mask");
        let out_free = engine
            .step_unified_partial_ex(&[UnifiedSeqInput {
                seq_id: 50,
                tokens: &[99],
                pos_offset: 4,
                draft_k: 2,
                is_prefill_chunk: false,
                emit_next_token: true,
                sampling: SamplingParams::greedy(),
            }])
            .expect("unmasked decode");
        assert_eq!(out_free[0].tokens, vec![100, 101, 102]);
        assert!(out_free[0].logprobs.is_empty());

        engine.release_seq(50, false).expect("release 50");
    }
}
