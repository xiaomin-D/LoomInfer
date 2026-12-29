//! Safe Rust C11 ABI v4 bindings & RAII wrapper for `libloom_runner` (`runtime/include/loom.h`).

pub mod abi;
pub mod engine;
pub mod error;

pub use abi::{
    LoomConfigOverride, LoomDrafterKind, LoomEffectiveConfig, LoomEngineConfig, LoomEngineOpaque,
    LoomImageInput, LoomLogprobEntry, LoomModelCapabilities, LoomSamplingParams, LoomStepOutput,
    LoomTelemetrySnapshot, LoomTokenLogprob, LoomUnifiedBatchDesc, LoomUnifiedSeqDesc,
    LoomVisionConfig, LOOM_ABI_VERSION, LOOM_CFG_ALL_VALID_MASK, LOOM_CFG_HAS_AUTO_WARMUP,
    LOOM_CFG_HAS_CPU_CORES, LOOM_CFG_HAS_DENSE_QUANT, LOOM_CFG_HAS_DEVICE_ID,
    LOOM_CFG_HAS_DRAFT_DIR, LOOM_CFG_HAS_MAX_LAYERS, LOOM_CFG_HAS_PINNED_BUD,
    LOOM_CFG_HAS_RAM_BUDGET, LOOM_CFG_HAS_VRAM_BUDGET, LOOM_CFG_NONE,
    LOOM_EFFECTIVE_CONFIG_V1_SIZE, LOOM_MAX_TOP_LOGPROBS, LOOM_PREFIX_BLOCK_TOKENS,
    LOOM_VISION_CONFIG_V1_SIZE,
};
pub use engine::{
    abi_version, last_error, EngineInitConfig, ImageInputRef, LoomEngine, PrefixRetention,
    UnifiedBatchError, UnifiedSeqInput, UnifiedSeqOutput,
};
pub use error::{LoomError, LoomStatus};
pub use loom_common::SamplingParams;

#[cfg(test)]
mod tests {
    use super::*;
    use loom_common::compute_prefix_block_hashes;
    use std::mem::{align_of, offset_of, size_of};
    use std::os::raw::c_int;
    use std::ptr;
    use std::sync::Mutex;

    use crate::abi::loom_engine_init;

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
        assert_eq!(LoomStatus::from_code(-7), Some(LoomStatus::ErrCapacity));
        assert_eq!(LoomStatus::from_code(-8), Some(LoomStatus::ErrNotFound));
        assert_eq!(LoomStatus::from_code(-9), Some(LoomStatus::ErrSeqCorrupt));
        assert_eq!(LoomStatus::from_code(-10), Some(LoomStatus::ErrInternal));
        assert_eq!(
            LoomError::new(LoomStatus::ErrCapacity, "slots full").status(),
            Some(LoomStatus::ErrCapacity)
        );
        // Verify C header constant definitions stay in lockstep with Rust ABI constants.
        let header = include_str!("../../../runtime/include/loom.h");
        assert!(header.contains(&format!("#define LOOM_ABI_VERSION {}u", LOOM_ABI_VERSION)));
        assert!(header.contains(&format!(
            "#define LOOM_PREFIX_BLOCK_TOKENS {}u",
            LOOM_PREFIX_BLOCK_TOKENS
        )));
        assert!(header.contains(&format!(
            "#define LOOM_MAX_TOP_LOGPROBS {}u",
            LOOM_MAX_TOP_LOGPROBS
        )));
        assert!(header.contains(&format!(
            "#define LOOM_EFFECTIVE_CONFIG_V1_SIZE {}u",
            LOOM_EFFECTIVE_CONFIG_V1_SIZE
        )));
        assert!(header.contains(&format!(
            "#define LOOM_VISION_CONFIG_V1_SIZE {}u",
            LOOM_VISION_CONFIG_V1_SIZE
        )));
        assert!(header.contains(&format!(
            "#define LOOM_CFG_ALL_VALID_MASK 0x{:X}u",
            LOOM_CFG_ALL_VALID_MASK
        )));
        let normalized_header: String = header.split_whitespace().collect::<Vec<_>>().join(" ");
        for (name, val) in [
            ("LOOM_CFG_NONE", LOOM_CFG_NONE),
            ("LOOM_CFG_HAS_DEVICE_ID", LOOM_CFG_HAS_DEVICE_ID),
            ("LOOM_CFG_HAS_CPU_CORES", LOOM_CFG_HAS_CPU_CORES),
            ("LOOM_CFG_HAS_PINNED_BUD", LOOM_CFG_HAS_PINNED_BUD),
            ("LOOM_CFG_HAS_MAX_LAYERS", LOOM_CFG_HAS_MAX_LAYERS),
            ("LOOM_CFG_HAS_VRAM_BUDGET", LOOM_CFG_HAS_VRAM_BUDGET),
            ("LOOM_CFG_HAS_RAM_BUDGET", LOOM_CFG_HAS_RAM_BUDGET),
            ("LOOM_CFG_HAS_DENSE_QUANT", LOOM_CFG_HAS_DENSE_QUANT),
            ("LOOM_CFG_HAS_DRAFT_DIR", LOOM_CFG_HAS_DRAFT_DIR),
            ("LOOM_CFG_HAS_AUTO_WARMUP", LOOM_CFG_HAS_AUTO_WARMUP),
        ] {
            let pat = if val == 0 {
                format!("{name} = 0u")
            } else {
                format!("{name} = (1u << {})", val.trailing_zeros())
            };
            assert!(normalized_header.contains(&pat), "loom.h missing '{pat}'");
        }
        for (name, code) in [
            ("LOOM_OK", LoomStatus::Ok as i32),
            ("LOOM_ERR_INVALID_ARG", LoomStatus::ErrInvalidArg as i32),
            ("LOOM_ERR_OOM_VRAM", LoomStatus::ErrOomVram as i32),
            ("LOOM_ERR_OOM_HOST", LoomStatus::ErrOomHost as i32),
            ("LOOM_ERR_IO", LoomStatus::ErrIo as i32),
            ("LOOM_ERR_CUDA", LoomStatus::ErrCuda as i32),
            (
                "LOOM_ERR_UNSUPPORTED_MODEL",
                LoomStatus::ErrUnsupportedModel as i32,
            ),
            ("LOOM_ERR_CAPACITY", LoomStatus::ErrCapacity as i32),
            ("LOOM_ERR_NOT_FOUND", LoomStatus::ErrNotFound as i32),
            ("LOOM_ERR_SEQ_CORRUPT", LoomStatus::ErrSeqCorrupt as i32),
            ("LOOM_ERR_INTERNAL", LoomStatus::ErrInternal as i32),
        ] {
            assert!(
                normalized_header.contains(&format!("{name} = {code}")),
                "loom.h status mismatch for {name} = {code}"
            );
        }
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
        assert_eq!(size_of::<LoomConfigOverride>(), 16);
        assert_eq!(align_of::<LoomConfigOverride>(), 8);
        assert_eq!(offset_of!(LoomConfigOverride, key), 0);
        assert_eq!(offset_of!(LoomConfigOverride, value), 8);

        assert_eq!(size_of::<LoomEngineConfig>(), 96);
        assert_eq!(align_of::<LoomEngineConfig>(), 8);
        assert_eq!(offset_of!(LoomEngineConfig, struct_size), 0);
        assert_eq!(offset_of!(LoomEngineConfig, set_flags), 4);
        assert_eq!(offset_of!(LoomEngineConfig, hf_model_dir), 8);
        assert_eq!(offset_of!(LoomEngineConfig, config_toml_path), 16);
        assert_eq!(offset_of!(LoomEngineConfig, dense_quant), 24);
        assert_eq!(offset_of!(LoomEngineConfig, draft_model_dir), 32);
        assert_eq!(offset_of!(LoomEngineConfig, pinned_budget_bytes), 40);
        assert_eq!(offset_of!(LoomEngineConfig, vram_budget_gib), 48);
        assert_eq!(offset_of!(LoomEngineConfig, ram_budget_gib), 56);
        assert_eq!(offset_of!(LoomEngineConfig, device_id), 64);
        assert_eq!(offset_of!(LoomEngineConfig, cpu_compute_cores), 68);
        assert_eq!(offset_of!(LoomEngineConfig, max_layers_override), 72);
        assert_eq!(offset_of!(LoomEngineConfig, dummy_weights), 76);
        assert_eq!(offset_of!(LoomEngineConfig, auto_warmup), 77);
        assert_eq!(offset_of!(LoomEngineConfig, reserved_pad), 78);
        assert_eq!(offset_of!(LoomEngineConfig, overrides), 80);
        assert_eq!(offset_of!(LoomEngineConfig, num_overrides), 88);
        assert_eq!(offset_of!(LoomEngineConfig, reserved_abi_pad), 92);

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

        assert_eq!(size_of::<LoomVisionConfig>(), 40);
        assert_eq!(align_of::<LoomVisionConfig>(), 4);
        assert_eq!(offset_of!(LoomVisionConfig, struct_size), 0);
        assert_eq!(offset_of!(LoomVisionConfig, enabled), 4);
        assert_eq!(offset_of!(LoomVisionConfig, patch_size), 8);
        assert_eq!(offset_of!(LoomVisionConfig, merge_size), 12);
        assert_eq!(offset_of!(LoomVisionConfig, min_pixels), 16);
        assert_eq!(offset_of!(LoomVisionConfig, max_pixels), 20);
        assert_eq!(offset_of!(LoomVisionConfig, use_image_newline), 24);
        assert_eq!(offset_of!(LoomVisionConfig, image_start_token_id), 28);
        assert_eq!(offset_of!(LoomVisionConfig, image_end_token_id), 32);
        assert_eq!(offset_of!(LoomVisionConfig, image_token_id), 36);

        assert_eq!(size_of::<LoomImageInput>(), 24);
        assert_eq!(align_of::<LoomImageInput>(), 8);
        assert_eq!(offset_of!(LoomImageInput, rgb_bytes), 0);
        assert_eq!(offset_of!(LoomImageInput, width), 8);
        assert_eq!(offset_of!(LoomImageInput, height), 12);
        assert_eq!(offset_of!(LoomImageInput, token_offset), 16);
        assert_eq!(offset_of!(LoomImageInput, num_tokens), 20);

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

        let sampling = SamplingParams::greedy();
        let prompt = [120000, 802, 8778, 299, 12749, 341];
        let first_out = engine
            .step_unified(&[UnifiedSeqInput {
                seq_id: 1,
                tokens: &prompt,
                pos_offset: 0,
                draft_k: 0,
                is_prefill_chunk: true,
                emit_next_token: true,
                sampling,
            }])
            .expect("step_unified prefill");
        assert_eq!(first_out.len(), 1);
        assert_eq!(first_out[0].tokens, vec![42]);

        let mut last = first_out[0].tokens[0];
        let base_pos = prompt.len() as u32;
        for step in 0..4u32 {
            let accepted = engine
                .step_unified(&[UnifiedSeqInput {
                    seq_id: 1,
                    tokens: &[last],
                    pos_offset: base_pos + step,
                    draft_k: 0,
                    is_prefill_chunk: false,
                    emit_next_token: true,
                    sampling,
                }])
                .expect("step_unified decode");
            assert_eq!(accepted.len(), 1);
            assert_eq!(accepted[0].tokens.len(), 1);
            assert_eq!(accepted[0].tokens[0], 42 + step as i32 + 1);
            last = accepted[0].tokens[0];
        }

        let telem = engine.telemetry().expect("telemetry");
        assert!(telem.gpu_expert_hit_rate >= 0.0);
        assert!(telem.engram_prefetch_wait_us >= 0.0);

        engine
            .release_seq(1, PrefixRetention::Drop)
            .expect("release_seq");
        engine.shutdown();
    }

    #[test]
    fn concurrent_second_engine_init_rejected_and_reinit_succeeds() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let engine1 = LoomEngine::init(EngineInitConfig::dummy(2)).expect("first engine init");

        let err = match LoomEngine::init(EngineInitConfig::dummy(2)) {
            Ok(_) => panic!("concurrent second LoomEngine::init must be rejected"),
            Err(e) => e,
        };
        assert!(err.is(LoomStatus::ErrCapacity));
        assert_eq!(err.status_code(), LoomStatus::ErrCapacity as i32);
        let msg = err.to_string();
        assert!(
            msg.contains("LOOM_ERR_CAPACITY") && msg.contains("single-engine"),
            "expected descriptive single-engine diagnostic, got: {msg}"
        );

        engine1.shutdown();
        let engine2 = LoomEngine::init(EngineInitConfig::dummy(2))
            .expect("re-init after shutdown must succeed");
        assert!(last_error().is_empty());
        engine2.shutdown();
    }

    #[test]
    fn bad_struct_size_and_last_error_diagnostics() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle: *mut LoomEngineOpaque = ptr::null_mut();
        let mut caps = LoomModelCapabilities::default();
        let mut bad_cfg = LoomEngineConfig {
            struct_size: 12,
            set_flags: LOOM_CFG_HAS_MAX_LAYERS | LOOM_CFG_HAS_CPU_CORES,
            hf_model_dir: ptr::null(),
            config_toml_path: ptr::null(),
            dense_quant: ptr::null(),
            draft_model_dir: ptr::null(),
            pinned_budget_bytes: 0,
            vram_budget_gib: 0.0,
            ram_budget_gib: 0.0,
            device_id: 0,
            cpu_compute_cores: 2,
            max_layers_override: 2,
            dummy_weights: true,
            auto_warmup: true,
            reserved_pad: [0; 2],
            overrides: ptr::null(),
            num_overrides: 0,
            reserved_abi_pad: 0,
        };
        // SAFETY: Passing valid stack pointers to `loom_engine_init` to verify ABI validation errors.
        let st = unsafe { loom_engine_init(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st, LoomStatus::ErrInvalidArg as c_int);
        assert!(handle.is_null());
        assert!(last_error().contains("struct_size"));

        bad_cfg.struct_size = 0;
        // SAFETY: Same valid stack pointers; expecting early `LOOM_ERR_INVALID_ARG` before init.
        let st0 = unsafe { loom_engine_init(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st0, LoomStatus::ErrInvalidArg as c_int);
        assert!(last_error().contains("struct_size"));

        bad_cfg.struct_size = size_of::<LoomEngineConfig>() as u32;
        bad_cfg.reserved_abi_pad = 1;
        // SAFETY: Same valid stack pointers; expecting rejection of non-zero reserved ABI padding.
        let st_pad = unsafe { loom_engine_init(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st_pad, LoomStatus::ErrInvalidArg as c_int);
        assert!(last_error().contains("reserved_abi_pad"));

        bad_cfg.reserved_abi_pad = 0;
        bad_cfg.set_flags = 1 << 30;
        // SAFETY: Same valid stack pointers; expecting rejection of unknown `set_flags` bits.
        let st_flags = unsafe { loom_engine_init(&bad_cfg, &mut handle, &mut caps) };
        assert_eq!(st_flags, LoomStatus::ErrInvalidArg as c_int);
        assert!(last_error().contains("set_flags"));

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
            .expect_err("unknown seq_id must fail")
            .err;
        assert!(err.is(LoomStatus::ErrNotFound));
        assert!(err.detail().is_some());
    }

    #[test]
    fn live_ffi_unified_step_and_dummy_prefix_cache_hit() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("dummy engine init");
        assert!(engine.capabilities().max_active_seqs >= 8);

        let prompt: Vec<i32> = (100..133).collect();
        let hashes =
            compute_prefix_block_hashes(&prompt[..prompt.len() - 1], LOOM_PREFIX_BLOCK_TOKENS);
        assert_eq!(hashes.len(), 2);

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
        assert_eq!(out1.len(), 1);
        assert_eq!(out1[0].tokens, vec![42]);

        let matched = engine.create_seq(2, &hashes).expect("create_seq 2");
        assert_eq!(matched, 32);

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
        assert_eq!(out_mixed[0].tokens, vec![43, 44, 45]);
        assert_eq!(out_mixed[1].tokens, vec![42]);

        let telem = engine.telemetry().expect("telemetry");
        assert!(telem.prefix_cache_hits >= 1);
        assert!(telem.prefix_cache_tokens_saved >= 32);

        engine
            .release_seq(1, PrefixRetention::Keep)
            .expect("release 1");
        engine
            .release_seq(2, PrefixRetention::Keep)
            .expect("release 2");
    }

    #[test]
    fn live_ffi_logprobs_and_logit_mask_round_trip() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("dummy engine init");
        assert_eq!(engine.create_seq(50, &[]).expect("create_seq 50"), 0);

        let mask = [0u64, 1u64 << (99 - 64)];
        engine
            .set_seq_logit_mask(50, Some(&mask))
            .expect("set_seq_logit_mask");
        let mut sp = SamplingParams::greedy();
        sp.return_logprobs = true;
        sp.top_logprobs = 5;
        let out = engine
            .step_unified(&[UnifiedSeqInput {
                seq_id: 50,
                tokens: &[10, 11, 12],
                pos_offset: 0,
                draft_k: 0,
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

        let out_dec = engine
            .step_unified(&[UnifiedSeqInput {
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

        engine.set_seq_logit_mask(50, None).expect("clear mask");
        let out_free = engine
            .step_unified(&[UnifiedSeqInput {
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

        engine
            .release_seq(50, PrefixRetention::Drop)
            .expect("release 50");
    }

    #[test]
    fn live_ffi_vision_config_and_set_images_on_dummy_engine() {
        let _guard = TEST_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut engine = LoomEngine::init(EngineInitConfig::dummy(2)).expect("dummy engine init");
        let vcfg = engine.vision_config().expect("vision_config");
        assert_eq!(vcfg.struct_size, LOOM_VISION_CONFIG_V1_SIZE);
        assert!(!vcfg.is_enabled());

        assert_eq!(engine.create_seq(77, &[]).expect("create_seq 77"), 0);
        // Clearing images on a text-only engine is a safe no-op.
        engine.set_seq_images(77, &[]).expect("clear images no-op");
        // Attaching non-empty images on a non-vision model returns ErrUnsupportedModel or ErrInvalidArg.
        let rgb = vec![0u8; 32 * 32 * 3];
        let err = engine
            .set_seq_images(
                77,
                &[ImageInputRef {
                    rgb_bytes: &rgb,
                    width: 32,
                    height: 32,
                    token_offset: 1,
                    num_tokens: 4,
                }],
            )
            .expect_err("non-vision engine must reject image attachments");
        assert!(err.is(LoomStatus::ErrUnsupportedModel) || err.is(LoomStatus::ErrInvalidArg));
        // Bad RGB buffer size is rejected safely before crossing FFI.
        let bad_err = engine
            .set_seq_images(
                77,
                &[ImageInputRef {
                    rgb_bytes: &[0u8; 5],
                    width: 32,
                    height: 32,
                    token_offset: 1,
                    num_tokens: 4,
                }],
            )
            .expect_err("mismatched rgb_bytes len must fail");
        assert!(bad_err.is(LoomStatus::ErrInvalidArg));

        engine
            .release_seq(77, PrefixRetention::Drop)
            .expect("release 77");
    }
}
