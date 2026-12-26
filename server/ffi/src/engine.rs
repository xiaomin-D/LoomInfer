//! Safe RAII wrapper (`LoomEngine`) around the pure-C11 `libloom_runner` ABI v4.

use std::ffi::{CStr, CString};
use std::ptr;

use loom_common::SamplingParams;

use crate::abi::{
    loom_abi_version, loom_engine_get_effective_config, loom_engine_get_vision_config,
    loom_engine_init, loom_engine_shutdown, loom_get_telemetry, loom_last_error, loom_seq_create,
    loom_seq_release, loom_seq_set_images, loom_seq_set_logit_mask, loom_step_unified,
    LoomConfigOverride, LoomEffectiveConfig, LoomEngineConfig, LoomEngineOpaque, LoomImageInput,
    LoomModelCapabilities, LoomSamplingParams, LoomStepOutput, LoomTelemetrySnapshot,
    LoomTokenLogprob, LoomUnifiedBatchDesc, LoomUnifiedSeqDesc, LoomVisionConfig, LOOM_ABI_VERSION,
    LOOM_CFG_HAS_AUTO_WARMUP, LOOM_CFG_HAS_CPU_CORES, LOOM_CFG_HAS_DENSE_QUANT,
    LOOM_CFG_HAS_DEVICE_ID, LOOM_CFG_HAS_DRAFT_DIR, LOOM_CFG_HAS_MAX_LAYERS,
    LOOM_CFG_HAS_PINNED_BUD, LOOM_CFG_HAS_RAM_BUDGET, LOOM_CFG_HAS_VRAM_BUDGET, LOOM_CFG_NONE,
};
use crate::error::{LoomError, LoomStatus};

/// Query the runtime C ABI version reported by `loom_abi_version()`.
pub fn abi_version() -> u32 {
    // SAFETY: `loom_abi_version` is a pure read-only constant accessor with no preconditions.
    unsafe { loom_abi_version() }
}

/// Read the thread-local diagnostic message from `loom_last_error()`.
pub fn last_error() -> String {
    // SAFETY: `loom_last_error` returns a valid NUL-terminated thread-local string pointer (never
    // mutated until the next Loom C-ABI call on the current thread).
    let ptr = unsafe { loom_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Pointer is non-NULL and NUL-terminated per `loom.h` contract.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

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

/// Safe borrowed RGB8 image input for [`LoomEngine::set_seq_images`].
#[derive(Debug, Copy, Clone)]
pub struct ImageInputRef<'a> {
    pub rgb_bytes: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub token_offset: u32,
    pub num_tokens: u32,
}

/// Whether to retain a released sequence's KV blocks in the Radix prefix cache.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PrefixRetention {
    /// Publish completed KV prefix blocks into the prefix cache before freeing the slot.
    Keep,
    /// Discard sequence KV state immediately without publishing to the prefix cache.
    Drop,
}

/// Per-sequence output from [`LoomEngine::step_unified`].
#[derive(Debug, Clone, Default)]
pub struct UnifiedSeqOutput {
    /// Accepted output token IDs for this sequence slice.
    pub tokens: Vec<i32>,
    /// Populated with `tokens.len()` entries when the sequence requested logprobs; empty otherwise.
    pub logprobs: Vec<LoomTokenLogprob>,
}

/// Error returned by [`LoomEngine::step_unified`], preserving per-sequence outputs for any
/// earlier batch items that already committed before the failing item.
#[derive(Debug, Clone)]
pub struct UnifiedBatchError {
    /// Underlying engine or contract error.
    pub err: LoomError,
    /// `Some(output)` for batch slices committed before failure; `None` for uncommitted slices.
    pub completed: Vec<Option<UnifiedSeqOutput>>,
}

/// Safe owned configuration for initializing `LoomEngine`.
/// Every optional field maps directly to a `LOOM_CFG_HAS_*` presence flag so explicit CLI
/// overrides supersede OS environment variables and `loom.toml`.
#[derive(Debug, Clone, Default)]
pub struct EngineInitConfig {
    pub hf_model_dir: String,
    pub config_toml_path: Option<String>,
    pub dense_quant: Option<String>,
    pub draft_model_dir: Option<String>,
    pub pinned_budget_bytes: Option<u64>,
    pub vram_budget_gib: Option<f64>,
    pub ram_budget_gib: Option<f64>,
    pub device_id: Option<i32>,
    pub cpu_compute_cores: Option<u32>,
    pub max_layers_override: Option<u32>,
    pub dummy_weights: bool,
    pub auto_warmup: Option<bool>,
    pub overrides: Vec<(String, String)>,
}

impl EngineInitConfig {
    pub fn dummy(max_layers: u32) -> Self {
        Self {
            dummy_weights: true,
            max_layers_override: (max_layers > 0).then_some(max_layers),
            cpu_compute_cores: Some(4),
            ..Self::default()
        }
    }
}

/// Safe RAII handle to the C++20/CUDA/Metal Loom inference engine.
///
/// `Send` so it can be moved to the dedicated engine worker thread,
/// and intentionally `!Sync` to enforce single-owner step execution.
pub struct LoomEngine {
    handle: *mut LoomEngineOpaque,
    caps: LoomModelCapabilities,
}

// SAFETY: `loom.h` guarantees a `LoomEngineHandle` may be moved between threads as long as all
// operations on the live handle are serialized by a single owning thread (enforced via `&mut self`
// and `!Sync` on every C-ABI call that touches device or engine state).
unsafe impl Send for LoomEngine {}

impl LoomEngine {
    pub fn init(cfg: EngineInitConfig) -> Result<Self, LoomError> {
        let runtime_abi = abi_version();
        if runtime_abi != LOOM_ABI_VERSION {
            return Err(LoomError::invalid_arg(format!(
                "Loom C ABI version mismatch: library reports v{runtime_abi}, expected v{LOOM_ABI_VERSION}"
            )));
        }

        let dir_c = CString::new(cfg.hf_model_dir.as_str())
            .map_err(|_| LoomError::invalid_arg("hf_model_dir contains NUL byte"))?;
        let toml_c = match cfg.config_toml_path.as_deref() {
            Some(path) if !path.is_empty() => Some(
                CString::new(path)
                    .map_err(|_| LoomError::invalid_arg("config_toml_path contains NUL byte"))?,
            ),
            _ => None,
        };
        let dense_quant_c = match cfg.dense_quant.as_deref() {
            Some(q) if !q.is_empty() => Some(
                CString::new(q)
                    .map_err(|_| LoomError::invalid_arg("dense_quant contains NUL byte"))?,
            ),
            _ => None,
        };
        let draft_dir_c = match cfg.draft_model_dir.as_deref() {
            Some(d) if !d.is_empty() => Some(
                CString::new(d)
                    .map_err(|_| LoomError::invalid_arg("draft_model_dir contains NUL byte"))?,
            ),
            _ => None,
        };

        let mut override_cstrings: Vec<(CString, CString)> =
            Vec::with_capacity(cfg.overrides.len());
        for (k, v) in &cfg.overrides {
            let kc = CString::new(k.as_str())
                .map_err(|_| LoomError::invalid_arg("override key contains NUL byte"))?;
            let vc = CString::new(v.as_str())
                .map_err(|_| LoomError::invalid_arg("override value contains NUL byte"))?;
            override_cstrings.push((kc, vc));
        }
        let raw_overrides: Vec<LoomConfigOverride> = override_cstrings
            .iter()
            .map(|(k, v)| LoomConfigOverride {
                key: k.as_ptr(),
                value: v.as_ptr(),
            })
            .collect();

        let mut set_flags = LOOM_CFG_NONE;
        if cfg.device_id.is_some() {
            set_flags |= LOOM_CFG_HAS_DEVICE_ID;
        }
        if cfg.cpu_compute_cores.is_some() {
            set_flags |= LOOM_CFG_HAS_CPU_CORES;
        }
        if cfg.pinned_budget_bytes.is_some() {
            set_flags |= LOOM_CFG_HAS_PINNED_BUD;
        }
        if cfg.max_layers_override.is_some() {
            set_flags |= LOOM_CFG_HAS_MAX_LAYERS;
        }
        if cfg.vram_budget_gib.is_some() {
            set_flags |= LOOM_CFG_HAS_VRAM_BUDGET;
        }
        if cfg.ram_budget_gib.is_some() {
            set_flags |= LOOM_CFG_HAS_RAM_BUDGET;
        }
        if dense_quant_c.is_some() {
            set_flags |= LOOM_CFG_HAS_DENSE_QUANT;
        }
        if draft_dir_c.is_some() {
            set_flags |= LOOM_CFG_HAS_DRAFT_DIR;
        }
        if cfg.auto_warmup.is_some() {
            set_flags |= LOOM_CFG_HAS_AUTO_WARMUP;
        }

        let num_overrides = u32::try_from(raw_overrides.len())
            .map_err(|_| LoomError::invalid_arg("too many overrides"))?;

        let raw_cfg = LoomEngineConfig {
            struct_size: std::mem::size_of::<LoomEngineConfig>() as u32,
            set_flags,
            hf_model_dir: if cfg.hf_model_dir.is_empty() {
                ptr::null()
            } else {
                dir_c.as_ptr()
            },
            config_toml_path: toml_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            dense_quant: dense_quant_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            draft_model_dir: draft_dir_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            pinned_budget_bytes: cfg.pinned_budget_bytes.unwrap_or(0),
            vram_budget_gib: cfg.vram_budget_gib.unwrap_or(0.0),
            ram_budget_gib: cfg.ram_budget_gib.unwrap_or(0.0),
            device_id: cfg.device_id.unwrap_or(0),
            cpu_compute_cores: cfg.cpu_compute_cores.unwrap_or(0),
            max_layers_override: cfg.max_layers_override.unwrap_or(0),
            dummy_weights: cfg.dummy_weights,
            auto_warmup: cfg.auto_warmup.unwrap_or(true),
            reserved_pad: [0; 2],
            overrides: if raw_overrides.is_empty() {
                ptr::null()
            } else {
                raw_overrides.as_ptr()
            },
            num_overrides,
            reserved_abi_pad: 0,
        };

        let mut handle: *mut LoomEngineOpaque = ptr::null_mut();
        let mut caps = LoomModelCapabilities::default();
        // SAFETY: All pointers inside `raw_cfg` borrow live CStrings / Vec storage for the full
        // duration of `loom_engine_init`, and `out_handle`/`out_caps` point to valid stack memory.
        let st = unsafe { loom_engine_init(&raw_cfg, &mut handle, &mut caps) };
        if st != 0 {
            return Err(LoomError::from_ffi(st, "loom_engine_init"));
        }
        if handle.is_null() {
            return Err(LoomError::new(
                LoomStatus::ErrInternal,
                "loom_engine_init returned LOOM_OK with null handle",
            ));
        }
        Ok(Self { handle, caps })
    }

    pub fn capabilities(&self) -> LoomModelCapabilities {
        self.caps
    }

    /// Explicitly shut down the engine and release GPU/host resources immediately.
    pub fn shutdown(mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self` owns `self.handle` exclusively and nulls it before `Drop` runs.
            unsafe { loom_engine_shutdown(self.handle) };
            self.handle = ptr::null_mut();
        }
    }

    pub fn create_seq(&mut self, seq_id: u64, prefix_hashes: &[u64]) -> Result<u32, LoomError> {
        let num_blocks = u32::try_from(prefix_hashes.len())
            .map_err(|_| LoomError::invalid_arg("prefix_hashes length exceeds u32::MAX"))?;
        let mut matched: u32 = 0;
        let ptr = if prefix_hashes.is_empty() {
            ptr::null()
        } else {
            prefix_hashes.as_ptr()
        };
        // SAFETY: `&mut self` guarantees exclusive ownership of `self.handle`; `ptr` is valid for
        // `num_blocks` u64 items when non-empty and `&mut matched` is valid stack storage.
        let st = unsafe { loom_seq_create(self.handle, seq_id, ptr, num_blocks, &mut matched) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_create"))
        } else {
            Ok(matched)
        }
    }

    /// Release a sequence slot, optionally retaining its KV blocks in the Radix prefix cache.
    pub fn release_seq(
        &mut self,
        seq_id: u64,
        retention: PrefixRetention,
    ) -> Result<(), LoomError> {
        let keep_as_prefix = matches!(retention, PrefixRetention::Keep);
        // SAFETY: `&mut self` guarantees exclusive ownership of `self.handle`.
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
            Some(bits) if !bits.is_empty() => {
                let n = u32::try_from(bits.len()).map_err(|_| {
                    LoomError::invalid_arg("allowed_bitset length exceeds u32::MAX")
                })?;
                (bits.as_ptr(), n)
            }
            _ => (ptr::null(), 0u32),
        };
        // SAFETY: `&mut self` guarantees exclusive ownership of `self.handle`; `ptr` is valid for
        // `words` u64 items when non-empty.
        let st = unsafe { loom_seq_set_logit_mask(self.handle, seq_id, ptr, words) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_set_logit_mask"))
        } else {
            Ok(())
        }
    }

    /// Execute one unified step mixing chunked prefill slices and decode/speculative-verify
    /// sequences, returning accepted tokens and optional per-token logprobs.
    ///
    /// On failure, [`UnifiedBatchError::completed`] preserves any batch slices that committed
    /// before the failing item.
    pub fn step_unified(
        &mut self,
        items: &[UnifiedSeqInput<'_>],
    ) -> Result<Vec<UnifiedSeqOutput>, UnifiedBatchError> {
        let num_seqs = items.len();
        if num_seqs == 0 {
            return Ok(Vec::new());
        }
        let num_seqs_u32 = u32::try_from(num_seqs).map_err(|_| UnifiedBatchError {
            err: LoomError::invalid_arg("unified batch num_seqs exceeds u32::MAX"),
            completed: vec![None; num_seqs],
        })?;
        let any_logprobs = items.iter().any(|it| it.sampling.wants_logprobs());
        let mut flat_tokens: Vec<i32> = Vec::new();
        let mut c_seqs: Vec<LoomUnifiedSeqDesc> = Vec::with_capacity(num_seqs);
        for it in items {
            let token_offset = u32::try_from(flat_tokens.len()).map_err(|_| UnifiedBatchError {
                err: LoomError::invalid_arg("unified batch total_input_tokens exceeds u32::MAX"),
                completed: vec![None; num_seqs],
            })?;
            let num_tokens = u32::try_from(it.tokens.len()).map_err(|_| UnifiedBatchError {
                err: LoomError::invalid_arg("unified slice num_tokens exceeds u32::MAX"),
                completed: vec![None; num_seqs],
            })?;
            flat_tokens.extend_from_slice(it.tokens);
            let draft_k = if it.is_prefill_chunk {
                0
            } else {
                it.draft_k.min(self.caps.max_draft_k)
            };
            c_seqs.push(LoomUnifiedSeqDesc {
                seq_id: it.seq_id,
                token_offset,
                num_tokens,
                pos_offset: it.pos_offset,
                draft_k,
                is_prefill_chunk: it.is_prefill_chunk,
                emit_next_token: it.emit_next_token,
                sampling: LoomSamplingParams::from(it.sampling),
            });
        }
        let total_input_tokens =
            u32::try_from(flat_tokens.len()).map_err(|_| UnifiedBatchError {
                err: LoomError::invalid_arg("unified batch total_input_tokens exceeds u32::MAX"),
                completed: vec![None; num_seqs],
            })?;
        let desc = LoomUnifiedBatchDesc {
            num_seqs: num_seqs_u32,
            seqs: c_seqs.as_ptr(),
            total_input_tokens,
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
            num_seqs: num_seqs_u32,
            accepted_counts: accepted_counts.as_mut_ptr(),
            accepted_tokens: accepted_tokens.as_mut_ptr(),
            token_logprobs: if any_logprobs {
                token_logprobs.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
        };
        // SAFETY: `&mut self` guarantees exclusive engine access; `c_seqs`, `flat_tokens`,
        // `accepted_counts`, `accepted_tokens`, and optional `token_logprobs` all live across the
        // call and match `num_seqs` / `stride` sizes.
        let st = unsafe { loom_step_unified(self.handle, &desc, &mut out) };
        let extract_checked = |i: usize, ac: u32| -> Result<UnifiedSeqOutput, LoomError> {
            if ac == u32::MAX {
                return Err(LoomError::new(
                    LoomStatus::ErrInternal,
                    format!(
                        "loom_step_unified contract violation: slice {i} left accepted_counts as UINT32_MAX"
                    ),
                ));
            }
            let cnt = ac as usize;
            if cnt > stride {
                return Err(LoomError::new(
                    LoomStatus::ErrInternal,
                    format!(
                        "loom_step_unified contract violation: slice {i} accepted_count {cnt} exceeds stride {stride}"
                    ),
                ));
            }
            let base = i * stride;
            let logprobs = if any_logprobs && items[i].sampling.wants_logprobs() {
                token_logprobs[base..base + cnt].to_vec()
            } else {
                Vec::new()
            };
            Ok(UnifiedSeqOutput {
                tokens: accepted_tokens[base..base + cnt].to_vec(),
                logprobs,
            })
        };
        let mut completed: Vec<Option<UnifiedSeqOutput>> = Vec::with_capacity(num_seqs);
        let mut contract_err: Option<LoomError> = None;
        for (i, &ac) in accepted_counts.iter().enumerate() {
            if st != 0 && ac == u32::MAX {
                completed.push(None);
                continue;
            }
            match extract_checked(i, ac) {
                Ok(seq_out) => completed.push(Some(seq_out)),
                Err(err) => {
                    if contract_err.is_none() {
                        contract_err = Some(err);
                    }
                    completed.push(None);
                }
            }
        }
        if st != 0 {
            // Never let a secondary slice contract error overwrite a real engine status
            // such as `LOOM_ERR_SEQ_CORRUPT`, which governs retry vs fail-fast isolation.
            let err = LoomError::from_ffi(st, "loom_step_unified");
            return Err(UnifiedBatchError { err, completed });
        }
        if let Some(err) = contract_err {
            return Err(UnifiedBatchError { err, completed });
        }
        Ok(completed.into_iter().flatten().collect())
    }

    pub fn telemetry(&mut self) -> Result<LoomTelemetrySnapshot, LoomError> {
        let mut stats = LoomTelemetrySnapshot::default();
        // SAFETY: `&mut self` enforces single-thread serialized access (`loom_get_telemetry` binds
        // the GPU device and queries live model telemetry).
        let st = unsafe { loom_get_telemetry(self.handle, &mut stats) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_get_telemetry"))
        } else {
            Ok(stats)
        }
    }

    pub fn effective_config(&self) -> Result<LoomEffectiveConfig, LoomError> {
        let mut cfg = LoomEffectiveConfig::default();
        // SAFETY: `effective_config` is an immutable snapshot populated once at `loom_engine_init`.
        let st = unsafe { loom_engine_get_effective_config(self.handle, &mut cfg) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_engine_get_effective_config"))
        } else {
            Ok(cfg)
        }
    }

    /// Query multimodal vision capabilities for the active model.
    pub fn vision_config(&self) -> Result<LoomVisionConfig, LoomError> {
        let mut cfg = LoomVisionConfig::default();
        // SAFETY: `vision_config` is a read-only capability query initialized once at engine startup.
        let st = unsafe { loom_engine_get_vision_config(self.handle, &mut cfg) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_engine_get_vision_config"))
        } else {
            Ok(cfg)
        }
    }

    /// Attach or clear (`&[]`) decoded RGB8 images on a live sequence before its first prefill step.
    pub fn set_seq_images(
        &mut self,
        seq_id: u64,
        images: &[ImageInputRef<'_>],
    ) -> Result<(), LoomError> {
        if images.is_empty() {
            // SAFETY: `&mut self` guarantees exclusive engine access; NULL + 0 clears sequence images.
            let st = unsafe { loom_seq_set_images(self.handle, seq_id, ptr::null(), 0) };
            return if st != 0 {
                Err(LoomError::from_ffi(st, "loom_seq_set_images"))
            } else {
                Ok(())
            };
        }
        let num_images = u32::try_from(images.len())
            .map_err(|_| LoomError::invalid_arg("images length exceeds u32::MAX"))?;
        let mut raw_images: Vec<LoomImageInput> = Vec::with_capacity(images.len());
        for (idx, img) in images.iter().enumerate() {
            if img.width == 0 || img.height == 0 || img.num_tokens == 0 {
                return Err(LoomError::invalid_arg(format!(
                    "image[{idx}] dimensions and num_tokens must be non-zero"
                )));
            }
            let expected_bytes = (img.width as usize)
                .checked_mul(img.height as usize)
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| {
                    LoomError::invalid_arg(format!("image[{idx}] RGB byte size overflow"))
                })?;
            if img.rgb_bytes.len() != expected_bytes {
                return Err(LoomError::invalid_arg(format!(
                    "image[{idx}] rgb_bytes length {} does not match {}x{}x3 ({expected_bytes})",
                    img.rgb_bytes.len(),
                    img.width,
                    img.height
                )));
            }
            raw_images.push(LoomImageInput {
                rgb_bytes: img.rgb_bytes.as_ptr(),
                width: img.width,
                height: img.height,
                token_offset: img.token_offset,
                num_tokens: img.num_tokens,
            });
        }
        // SAFETY: `&mut self` guarantees exclusive engine access; `raw_images` and every borrowed
        // `rgb_bytes` slice stay alive for the entire duration of `loom_seq_set_images`.
        let st =
            unsafe { loom_seq_set_images(self.handle, seq_id, raw_images.as_ptr(), num_images) };
        if st != 0 {
            Err(LoomError::from_ffi(st, "loom_seq_set_images"))
        } else {
            Ok(())
        }
    }
}

impl Drop for LoomEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is owned exclusively by `self` and has not been shut down yet.
            unsafe { loom_engine_shutdown(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}
