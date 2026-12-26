//! Pure-C11 ABI v4 struct definitions and `extern "C"` declarations mirroring
//! `runtime/include/loom.h`.

use std::os::raw::{c_char, c_int};

use loom_common::{SamplingParams, MAX_TOP_LOGPROBS, PREFIX_BLOCK_TOKENS};

/// Expected runtime C ABI version (`LOOM_ABI_VERSION` in `runtime/include/loom.h`).
pub const LOOM_ABI_VERSION: u32 = 4;

/// Minimum v1 byte size of `LoomEffectiveConfig` (`LOOM_EFFECTIVE_CONFIG_V1_SIZE`).
pub const LOOM_EFFECTIVE_CONFIG_V1_SIZE: u32 = 64;

/// Minimum v1 byte size of `LoomVisionConfig` (`LOOM_VISION_CONFIG_V1_SIZE`).
pub const LOOM_VISION_CONFIG_V1_SIZE: u32 = 40;

/// Maximum number of top alternative logprobs returned per generated token (`LOOM_MAX_TOP_LOGPROBS`).
pub const LOOM_MAX_TOP_LOGPROBS: usize = MAX_TOP_LOGPROBS as usize;

/// Block size in tokens for Radix KV prefix cache hashing (`LOOM_PREFIX_BLOCK_TOKENS`).
pub const LOOM_PREFIX_BLOCK_TOKENS: usize = PREFIX_BLOCK_TOKENS;

/// Bitmask constants mirroring `enum LoomConfigFlags` in `runtime/include/loom.h`.
pub const LOOM_CFG_NONE: u32 = 0;
pub const LOOM_CFG_HAS_DEVICE_ID: u32 = 1 << 0;
pub const LOOM_CFG_HAS_CPU_CORES: u32 = 1 << 1;
pub const LOOM_CFG_HAS_PINNED_BUD: u32 = 1 << 2;
pub const LOOM_CFG_HAS_MAX_LAYERS: u32 = 1 << 3;
pub const LOOM_CFG_HAS_VRAM_BUDGET: u32 = 1 << 4;
pub const LOOM_CFG_HAS_RAM_BUDGET: u32 = 1 << 5;
pub const LOOM_CFG_HAS_DENSE_QUANT: u32 = 1 << 6;
pub const LOOM_CFG_HAS_DRAFT_DIR: u32 = 1 << 7;
pub const LOOM_CFG_HAS_AUTO_WARMUP: u32 = 1 << 8;
pub const LOOM_CFG_ALL_VALID_MASK: u32 = 0x1FF;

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

/// Key/value override entry mirroring `LoomConfigOverride` in `runtime/include/loom.h`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomConfigOverride {
    pub key: *const c_char,
    pub value: *const c_char,
}

/// Strictly versioned 96-byte C11 configuration passed to `loom_engine_init`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomEngineConfig {
    pub struct_size: u32,
    pub set_flags: u32,
    pub hf_model_dir: *const c_char,
    pub config_toml_path: *const c_char,
    pub dense_quant: *const c_char,
    pub draft_model_dir: *const c_char,
    pub pinned_budget_bytes: u64,
    pub vram_budget_gib: f64,
    pub ram_budget_gib: f64,
    pub device_id: i32,
    pub cpu_compute_cores: u32,
    pub max_layers_override: u32,
    pub dummy_weights: bool,
    pub auto_warmup: bool,
    pub reserved_pad: [u8; 2],
    pub overrides: *const LoomConfigOverride,
    pub num_overrides: u32,
    pub reserved_abi_pad: u32,
}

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

/// Per-sequence C11 sampling parameters mirroring `LoomSamplingParams`.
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
        Self::from(SamplingParams::greedy())
    }
}

impl From<SamplingParams> for LoomSamplingParams {
    fn from(sp: SamplingParams) -> Self {
        let top_logprobs = sp.top_logprobs.min(MAX_TOP_LOGPROBS);
        Self {
            temperature: sp.temperature,
            top_p: sp.top_p,
            top_k: sp.top_k,
            seed: sp.seed,
            min_p: sp.min_p,
            repetition_penalty: sp.repetition_penalty,
            frequency_penalty: sp.frequency_penalty,
            presence_penalty: sp.presence_penalty,
            top_logprobs,
            return_logprobs: u32::from(sp.return_logprobs || top_logprobs > 0),
        }
    }
}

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

/// L1 zero-overhead telemetry snapshot mirroring `LoomTelemetrySnapshot`.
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
    pub gpu_expert_hits: u64,
    pub gpu_expert_misses: u64,
    pub gpu_expert_cache_slots: u32,
    pub gpu_expert_cache_used: u32,
    pub engram_prefetch_wait_us: f64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_cache_tokens_saved: u64,
    pub prefix_cache_bytes_used: u64,
    pub vram_total_bytes: u64,
    pub is_unified_memory: u32,
    pub reserved_pad: u32,
    pub hotset_preloaded_l1: u32,
    pub hotset_preloaded_l2: u32,
    pub hotset_tokens_observed: u64,
}

/// Effective resolved engine configuration mirroring `LoomEffectiveConfig`.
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

/// Versioned read-only multimodal vision capabilities mirroring `LoomVisionConfig`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LoomVisionConfig {
    pub struct_size: u32,
    pub enabled: u32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub min_pixels: u32,
    pub max_pixels: u32,
    pub use_image_newline: u32,
    pub image_start_token_id: i32,
    pub image_end_token_id: i32,
    pub image_token_id: i32,
}

impl Default for LoomVisionConfig {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            enabled: 0,
            patch_size: 0,
            merge_size: 0,
            min_pixels: 0,
            max_pixels: 0,
            use_image_newline: 0,
            image_start_token_id: -1,
            image_end_token_id: -1,
            image_token_id: -1,
        }
    }
}

impl LoomVisionConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled != 0
    }
}

/// Single decoded RGB8 image span mirroring `LoomImageInput`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LoomImageInput {
    pub rgb_bytes: *const u8,
    pub width: u32,
    pub height: u32,
    pub token_offset: u32,
    pub num_tokens: u32,
}

#[repr(C)]
pub struct LoomEngineOpaque {
    _private: [u8; 0],
}

extern "C" {
    pub(crate) fn loom_abi_version() -> u32;
    pub(crate) fn loom_last_error() -> *const c_char;
    pub(crate) fn loom_engine_init(
        cfg: *const LoomEngineConfig,
        out_handle: *mut *mut LoomEngineOpaque,
        out_caps: *mut LoomModelCapabilities,
    ) -> c_int;
    pub(crate) fn loom_engine_shutdown(handle: *mut LoomEngineOpaque);
    pub(crate) fn loom_seq_create(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        prefix_block_hashes: *const u64,
        num_prefix_blocks: u32,
        out_matched_prefix_tokens: *mut u32,
    ) -> c_int;
    pub(crate) fn loom_seq_release(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        keep_as_prefix: bool,
    ) -> c_int;
    pub(crate) fn loom_seq_set_logit_mask(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        allowed_bitset: *const u64,
        num_words: u32,
    ) -> c_int;
    pub(crate) fn loom_step_unified(
        handle: *mut LoomEngineOpaque,
        batch: *const LoomUnifiedBatchDesc,
        out_tokens: *mut LoomStepOutput,
    ) -> c_int;
    pub(crate) fn loom_get_telemetry(
        handle: *mut LoomEngineOpaque,
        out_stats: *mut LoomTelemetrySnapshot,
    ) -> c_int;
    pub(crate) fn loom_engine_get_effective_config(
        handle: *mut LoomEngineOpaque,
        out_cfg: *mut LoomEffectiveConfig,
    ) -> c_int;
    pub(crate) fn loom_engine_get_vision_config(
        handle: *mut LoomEngineOpaque,
        out_cfg: *mut LoomVisionConfig,
    ) -> c_int;
    pub(crate) fn loom_seq_set_images(
        handle: *mut LoomEngineOpaque,
        seq_id: u64,
        images: *const LoomImageInput,
        num_images: u32,
    ) -> c_int;
}

// Compile-time layout assertions mirroring the static_assert checks in runtime/c_api.cpp.
const _: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<LoomDrafterKind>() == 4);
    assert!(align_of::<LoomDrafterKind>() == 4);
    assert!(size_of::<LoomModelCapabilities>() == 48);
    assert!(align_of::<LoomModelCapabilities>() == 4);
    assert!(size_of::<LoomConfigOverride>() == 16);
    assert!(align_of::<LoomConfigOverride>() == 8);
    assert!(size_of::<LoomEngineConfig>() == 96);
    assert!(align_of::<LoomEngineConfig>() == 8);
    assert!(size_of::<LoomEffectiveConfig>() == 64);
    assert!(align_of::<LoomEffectiveConfig>() == 8);
    assert!(size_of::<LoomVisionConfig>() == 40);
    assert!(align_of::<LoomVisionConfig>() == 4);
    assert!(size_of::<LoomImageInput>() == 24);
    assert!(align_of::<LoomImageInput>() == 8);
    assert!(size_of::<LoomSamplingParams>() == 48);
    assert!(align_of::<LoomSamplingParams>() == 8);
    assert!(size_of::<LoomLogprobEntry>() == 8);
    assert!(align_of::<LoomLogprobEntry>() == 4);
    assert!(size_of::<LoomTokenLogprob>() == 176);
    assert!(align_of::<LoomTokenLogprob>() == 4);
    assert!(size_of::<LoomUnifiedSeqDesc>() == 80);
    assert!(align_of::<LoomUnifiedSeqDesc>() == 8);
    assert!(size_of::<LoomUnifiedBatchDesc>() == 32);
    assert!(align_of::<LoomUnifiedBatchDesc>() == 8);
    assert!(size_of::<LoomStepOutput>() == 32);
    assert!(align_of::<LoomStepOutput>() == 8);
    assert!(size_of::<LoomTelemetrySnapshot>() == 168);
    assert!(align_of::<LoomTelemetrySnapshot>() == 8);
};
