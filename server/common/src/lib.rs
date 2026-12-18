//! Shared domain primitives for LoomInfer's Rust control plane:
//! canonical `SamplingParams`, prefix block hashing, and shared ABI constants.

use std::fmt;

/// Typed validation error for [`SamplingParams`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamplingError {
    InvalidTemperature,
    InvalidTopP,
    InvalidTopK,
    InvalidMinP,
    InvalidRepetitionPenalty,
    InvalidFrequencyPenalty,
    InvalidPresencePenalty,
    TopLogprobsOutOfRange { max: u32 },
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTemperature => f.write_str("temperature must be a finite number >= 0"),
            Self::InvalidTopP => f.write_str("top_p must be a finite number in (0, 1]"),
            Self::InvalidTopK => f.write_str("top_k must be >= 0"),
            Self::InvalidMinP => f.write_str("min_p must be a finite number in [0, 1]"),
            Self::InvalidRepetitionPenalty => {
                f.write_str("repetition_penalty must be a finite number in (0, 100]")
            }
            Self::InvalidFrequencyPenalty => {
                f.write_str("frequency_penalty must be a finite number in [-2, 2]")
            }
            Self::InvalidPresencePenalty => {
                f.write_str("presence_penalty must be a finite number in [-2, 2]")
            }
            Self::TopLogprobsOutOfRange { max } => {
                write!(f, "top_logprobs must be in [0, {max}]")
            }
        }
    }
}

impl std::error::Error for SamplingError {}

/// Block size in tokens for Radix KV prefix cache hashing (`LOOM_PREFIX_BLOCK_TOKENS`).
pub const PREFIX_BLOCK_TOKENS: usize = 16;

/// Maximum number of top alternative logprobs returned per generated token (`LOOM_MAX_TOP_LOGPROBS`).
pub const MAX_TOP_LOGPROBS: u32 = 20;

/// Single source of truth for sampling and logprob controls across API, scheduler, and FFI.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub return_logprobs: bool,
    pub top_logprobs: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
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
            return_logprobs: false,
            top_logprobs: 0,
        }
    }

    pub const fn wants_logprobs(&self) -> bool {
        self.return_logprobs || self.top_logprobs > 0
    }

    pub fn validate(&self) -> Result<(), SamplingError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingError::InvalidTemperature);
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplingError::InvalidTopP);
        }
        if self.top_k < 0 {
            return Err(SamplingError::InvalidTopK);
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplingError::InvalidMinP);
        }
        if !self.repetition_penalty.is_finite()
            || self.repetition_penalty <= 0.0
            || self.repetition_penalty > 100.0
        {
            return Err(SamplingError::InvalidRepetitionPenalty);
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(SamplingError::InvalidFrequencyPenalty);
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(SamplingError::InvalidPresencePenalty);
        }
        if self.top_logprobs > MAX_TOP_LOGPROBS {
            return Err(SamplingError::TopLogprobsOutOfRange {
                max: MAX_TOP_LOGPROBS,
            });
        }
        Ok(())
    }
}

/// SplitMix64 mixer matching `KvPrefixCache::compute_block_hashes` in C++ runtime.
#[inline]
pub const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute chained block-level rolling prefix hashes for Host Pinned KV reuse.
pub fn compute_prefix_block_hashes(tokens: &[i32], block_size: usize) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tokens.len() / block_size);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for chunk in tokens.chunks_exact(block_size) {
        for &tok in chunk {
            state = mix64(state ^ (tok as i64 as u64));
        }
        out.push(state);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_params_validate_rejects_bad_values() {
        assert!(SamplingParams::greedy().validate().is_ok());
        let mut sp = SamplingParams::greedy();
        sp.temperature = -0.1;
        assert!(sp.validate().is_err());
        sp = SamplingParams::greedy();
        sp.top_p = 1.5;
        assert!(sp.validate().is_err());
        sp = SamplingParams::greedy();
        sp.repetition_penalty = 0.0;
        assert_eq!(sp.validate(), Err(SamplingError::InvalidRepetitionPenalty));
        sp = SamplingParams::greedy();
        sp.top_logprobs = MAX_TOP_LOGPROBS + 1;
        assert!(sp.validate().is_err());
    }

    #[test]
    fn prefix_block_hashes_match_cpp_golden() {
        let toks: Vec<i32> = (0..35).collect();
        let h1 = compute_prefix_block_hashes(&toks, PREFIX_BLOCK_TOKENS);
        let h2 = compute_prefix_block_hashes(&toks[..32], PREFIX_BLOCK_TOKENS);
        assert_eq!(h1.len(), 2);
        assert_eq!(h1, h2);
        // Hardcoded golden hashes matching C++ RadixCache::hash_block (SplitMix64).
        assert_eq!(h1[0], 0xdc2f_0bc9_5960_2c90u64);
        assert_eq!(h1[1], 0xed84_c288_4e7b_632bu64);
    }
}
