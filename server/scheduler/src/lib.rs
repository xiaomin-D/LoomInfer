//! Strongly-typed deterministic FSM Request Scheduler (100% model-agnostic).
//!
//! Manages continuous batching, chunked prefill, strict sequence lifecycle
//! (preventing KV leaks and double-frees), stop-sequence matching, and
//! adaptive DFly2/MTP speculative `draft_k` control.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    Error,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled | Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    Queued,
    Prefilling { offset: usize, total: usize },
    Decoding { generated: usize, max_tokens: usize },
    Finished(FinishReason),
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct RequestParams {
    pub prompt_tokens: Vec<i32>,
    pub prefix_hashes: Vec<u64>,
    pub max_tokens: usize,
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
    pub eos_token_ids: Vec<i32>,
    pub stop_sequences: Vec<String>,
    pub draft_k_override: Option<u32>,
    pub keep_as_prefix: bool,
}

impl RequestParams {
    pub fn new(prompt_tokens: Vec<i32>, max_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            prefix_hashes: Vec::new(),
            max_tokens,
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
            eos_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            draft_k_override: None,
            keep_as_prefix: false,
        }
    }
}

/// Adaptive speculative decoding `draft_k` controller driven by an EMA of
/// accepted token length per step.
#[derive(Debug, Clone)]
pub struct AdaptiveDraftController {
    max_draft_k: u32,
    current_k: u32,
    ema_accept_x100: u32,
    steps_at_zero: u32,
    consecutive_low: u32,
}

impl AdaptiveDraftController {
    pub fn new(max_draft_k: u32, initial_k: u32) -> Self {
        let clamped_init = initial_k.min(max_draft_k);
        let init_ema = if clamped_init == 0 {
            100
        } else {
            (clamped_init.min(2) + 1) * 100
        };
        Self {
            max_draft_k,
            current_k: clamped_init,
            ema_accept_x100: init_ema,
            steps_at_zero: 0,
            consecutive_low: 0,
        }
    }

    pub fn current_k(&self) -> u32 {
        self.current_k
    }

    pub fn max_draft_k(&self) -> u32 {
        self.max_draft_k
    }

    pub fn ema_accept_len(&self) -> f64 {
        self.ema_accept_x100 as f64 / 100.0
    }

    /// Observe `accepted_tokens` (`>= 1`) from a `step_decode_verify` call and
    /// update `current_k` in `[0, max_draft_k]`.
    pub fn observe(&mut self, accepted_tokens: u32) -> u32 {
        if self.max_draft_k == 0 {
            self.current_k = 0;
            return 0;
        }
        let sample = accepted_tokens.max(1) * 100;
        self.ema_accept_x100 = (self.ema_accept_x100 * 3 + sample) / 4;

        if self.current_k == 0 {
            self.steps_at_zero += 1;
            // Periodically re-probe with K=1 after 8 paused steps to recover if entropy drops.
            if self.steps_at_zero >= 8 {
                self.current_k = 1.min(self.max_draft_k);
                self.steps_at_zero = 0;
                self.consecutive_low = 0;
            }
            return self.current_k;
        }

        if accepted_tokens <= 1 {
            self.consecutive_low += 1;
        } else {
            self.consecutive_low = 0;
        }

        let upscale_threshold = self.current_k * 75 + 75;
        if accepted_tokens > self.current_k && self.current_k < self.max_draft_k {
            // Instant SGLang/EAGLE fast recovery on 100% full acceptance (never stay trapped at K=1..2!).
            self.current_k = (self.current_k + 2).min(self.max_draft_k);
        } else if self.ema_accept_x100 >= upscale_threshold && self.current_k < self.max_draft_k {
            self.current_k += 1;
        } else if self.consecutive_low >= 6 && self.ema_accept_x100 <= 115 {
            // Sustained 1-token acceptance: pause drafting temporarily.
            self.current_k = 0;
            self.steps_at_zero = 0;
        } else if (self.ema_accept_x100 < 150 && self.current_k > 2)
            || (self.consecutive_low >= 4 && self.ema_accept_x100 < 130 && self.current_k > 1)
        {
            self.current_k -= 1;
        }

        self.current_k = self.current_k.min(self.max_draft_k);
        self.current_k
    }
}

/// Incremental stop-sequence detector safe for real-time SSE token streaming.
///
/// Holds back only the minimal trailing suffix that could be a prefix of a
/// configured stop sequence, emitting all safe text immediately.
#[derive(Debug, Clone)]
pub struct StopSequenceMatcher {
    stops: Vec<String>,
    pending: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopCheck {
    Continue(String),
    Matched {
        emit_before_stop: String,
        matched_stop: String,
    },
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            pending: String::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn push_text(&mut self, delta: &str) -> StopCheck {
        if self.stops.is_empty() {
            return StopCheck::Continue(delta.to_string());
        }
        self.pending.push_str(delta);

        // Find the earliest match among all stop sequences.
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(idx) = self.pending.find(stop.as_str()) {
                match earliest {
                    Some((best_idx, _)) if idx >= best_idx => {}
                    _ => earliest = Some((idx, stop.as_str())),
                }
            }
        }
        if let Some((idx, stop)) = earliest {
            let emit = self.pending[..idx].to_string();
            let matched_stop = stop.to_string();
            self.pending.clear();
            return StopCheck::Matched {
                emit_before_stop: emit,
                matched_stop,
            };
        }

        // Hold back the longest suffix of `pending` that is a proper prefix of any stop string.
        let mut hold_bytes = 0usize;
        for stop in &self.stops {
            let max_check = self.pending.len().min(stop.len().saturating_sub(1));
            for len in (1..=max_check).rev() {
                let start = self.pending.len() - len;
                if self.pending.is_char_boundary(start)
                    && stop.is_char_boundary(len)
                    && self.pending[start..] == stop[..len]
                {
                    if len > hold_bytes {
                        hold_bytes = len;
                    }
                    break;
                }
            }
        }

        let safe_end = self.pending.len() - hold_bytes;
        if safe_end == 0 {
            StopCheck::Continue(String::new())
        } else {
            let safe = self.pending[..safe_end].to_string();
            self.pending.drain(..safe_end);
            StopCheck::Continue(safe)
        }
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedSeq {
    pub seq_id: u64,
    pub prefix_hashes: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrefillItem {
    pub seq_id: u64,
    pub pos_offset: u32,
    pub tokens: Vec<i32>,
    pub is_final_chunk: bool,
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

#[derive(Debug, Clone, PartialEq)]
pub struct DecodeItem {
    pub seq_id: u64,
    pub pos_offset: u32,
    pub last_token: i32,
    pub draft_k: u32,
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

#[derive(Debug, Clone, PartialEq)]
pub enum UnifiedItem {
    Prefill(PrefillItem),
    Decode(DecodeItem),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    pub seq_id: u64,
    pub emitted_tokens: Vec<i32>,
    pub finished: Option<FinishReason>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReleaseItem {
    pub seq_id: u64,
    pub keep_as_prefix: bool,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub active_requests: usize,
    pub queued_requests: usize,
    pub total_submitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_tokens_generated: u64,
}

struct SequenceEntry {
    seq_id: u64,
    state: RequestState,
    params: RequestParams,
    last_token: Option<i32>,
    admitted_to_engine: bool,
    release_scheduled: bool,
    draft_ctrl: AdaptiveDraftController,
    prefill_wait_rounds: u32,
}

pub struct Scheduler {
    max_active_seqs: usize,
    chunk_size: usize,
    max_draft_k: u32,
    default_draft_k: u32,
    next_seq_id: u64,
    prefill_rr_cursor: u64,
    entries: HashMap<u64, SequenceEntry>,
    queue: VecDeque<u64>,
    pending_releases: VecDeque<ReleaseItem>,
    total_submitted: u64,
    total_completed: u64,
    total_cancelled: u64,
    total_tokens_generated: u64,
}

impl Scheduler {
    pub fn new(max_active_seqs: usize, chunk_size: usize, max_draft_k: u32) -> Self {
        Self::with_default_draft_k(max_active_seqs, chunk_size, max_draft_k, max_draft_k.min(2))
    }

    pub fn with_default_draft_k(
        max_active_seqs: usize,
        chunk_size: usize,
        max_draft_k: u32,
        default_draft_k: u32,
    ) -> Self {
        Self {
            max_active_seqs: max_active_seqs.max(1),
            chunk_size: chunk_size.max(1),
            max_draft_k,
            default_draft_k: default_draft_k.min(max_draft_k),
            next_seq_id: 1,
            prefill_rr_cursor: 0,
            entries: HashMap::new(),
            queue: VecDeque::new(),
            pending_releases: VecDeque::new(),
            total_submitted: 0,
            total_completed: 0,
            total_cancelled: 0,
            total_tokens_generated: 0,
        }
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    pub fn max_active_seqs(&self) -> usize {
        self.max_active_seqs
    }

    pub fn max_draft_k(&self) -> u32 {
        self.max_draft_k
    }

    /// Submit a new request into the `Queued` state and return its unique `seq_id`.
    pub fn submit(&mut self, params: RequestParams) -> u64 {
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        self.total_submitted += 1;

        let seq_max_k = params
            .draft_k_override
            .map_or(self.max_draft_k, |k| k.min(self.max_draft_k));
        let seq_init_k = params
            .draft_k_override
            .map_or(self.default_draft_k, |k| k.min(seq_max_k));

        let entry = SequenceEntry {
            seq_id,
            state: RequestState::Queued,
            params,
            last_token: None,
            admitted_to_engine: false,
            release_scheduled: false,
            draft_ctrl: AdaptiveDraftController::new(seq_max_k, seq_init_k),
            prefill_wait_rounds: 0,
        };
        self.entries.insert(seq_id, entry);
        self.queue.push_back(seq_id);
        seq_id
    }

    pub fn state(&self, seq_id: u64) -> Option<&RequestState> {
        self.entries.get(&seq_id).map(|e| &e.state)
    }

    pub fn draft_k(&self, seq_id: u64) -> Option<u32> {
        self.entries.get(&seq_id).map(|e| e.draft_ctrl.current_k())
    }

    pub fn active_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| {
                matches!(
                    e.state,
                    RequestState::Prefilling { .. } | RequestState::Decoding { .. }
                )
            })
            .count()
    }

    pub fn queued_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| matches!(e.state, RequestState::Queued))
            .count()
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            active_requests: self.active_count(),
            queued_requests: self.queued_count(),
            total_submitted: self.total_submitted,
            total_completed: self.total_completed,
            total_cancelled: self.total_cancelled,
            total_tokens_generated: self.total_tokens_generated,
        }
    }

    /// Admit queued requests into `Prefilling` up to `max_active_seqs`.
    /// Returns the newly admitted sequences so the engine can call `create_seq`.
    pub fn admit_pending(&mut self) -> Vec<AdmittedSeq> {
        let mut admitted = Vec::new();
        while self.active_count() < self.max_active_seqs {
            let Some(seq_id) = self.queue.pop_front() else {
                break;
            };
            let Some(entry) = self.entries.get_mut(&seq_id) else {
                continue;
            };
            if !matches!(entry.state, RequestState::Queued) {
                // Already cancelled while queued.
                continue;
            }
            let total = entry.params.prompt_tokens.len();
            if total == 0 {
                entry.state = RequestState::Finished(FinishReason::Stop);
                self.total_completed += 1;
                continue;
            }
            entry.state = RequestState::Prefilling { offset: 0, total };
            entry.admitted_to_engine = true;
            admitted.push(AdmittedSeq {
                seq_id,
                prefix_hashes: entry.params.prefix_hashes.clone(),
            });
        }
        admitted
    }

    /// Apply prefix-cache match returned by `loom_seq_create`, always keeping at
    /// least 1 prompt token to prefill so the model outputs the first generated token.
    /// Returns the effective number of cached prompt tokens skipped.
    pub fn apply_matched_prefix(&mut self, seq_id: u64, matched_tokens: u32) -> usize {
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            if let RequestState::Prefilling { offset, total } = &mut entry.state {
                let max_skip = total.saturating_sub(1);
                let skip = (matched_tokens as usize).min(max_skip);
                if skip > *offset {
                    *offset = skip;
                }
                return *offset;
            }
        }
        0
    }

    /// Plan one vLLM V1-style unified step mixing ALL active `Decode` sequences AND fair
    /// round-robin chunked `Prefill` slices under a shared per-step token budget
    /// (zero Prefill vs Decode phase stall, zero multi-request Prefill HoL blocking!).
    pub fn plan_unified_step(&mut self) -> Vec<UnifiedItem> {
        let mut active_ids: Vec<u64> = self
            .entries
            .values()
            .filter(|e| {
                matches!(
                    e.state,
                    RequestState::Prefilling { .. } | RequestState::Decoding { .. }
                )
            })
            .map(|e| e.seq_id)
            .collect();
        active_ids.sort_unstable();

        let mut items = Vec::with_capacity(active_ids.len());
        let mut budget_used: usize = 0;

        // 1. Always admit all active Decoding sequences first so ITL never stalls behind a new Prefill!
        let single_decode = active_ids
            .iter()
            .filter(|id| matches!(self.entries[id].state, RequestState::Decoding { .. }))
            .count()
            == 1;
        for &seq_id in &active_ids {
            let entry = &self.entries[&seq_id];
            if let RequestState::Decoding { generated, .. } = entry.state {
                if let Some(last_token) = entry.last_token {
                    // For B=1, always pass full max_draft_k so C++'s per-step probability-optimal
                    // DFly2 Tree/Confidence gate sees all 5 draft depths without Rust double-throttling!
                    let k = if single_decode && entry.draft_ctrl.max_draft_k() > 0 {
                        entry.draft_ctrl.max_draft_k()
                    } else {
                        entry.draft_ctrl.current_k()
                    };
                    let pos_offset =
                        (entry.params.prompt_tokens.len() + generated.saturating_sub(1)) as u32;
                    budget_used += (k as usize) + 1;
                    items.push(UnifiedItem::Decode(DecodeItem {
                        seq_id,
                        pos_offset,
                        last_token,
                        draft_k: k,
                        temperature: entry.params.temperature,
                        top_p: entry.params.top_p,
                        top_k: entry.params.top_k,
                        seed: entry.params.seed,
                        min_p: entry.params.min_p,
                        repetition_penalty: entry.params.repetition_penalty,
                        frequency_penalty: entry.params.frequency_penalty,
                        presence_penalty: entry.params.presence_penalty,
                        return_logprobs: entry.params.return_logprobs,
                        top_logprobs: entry.params.top_logprobs,
                    }));
                }
            }
        }

        // 2. Pack chunked Prefill slices into the remaining token budget.
        let has_decodes = !items.is_empty();
        let prefill_ids: Vec<u64> = active_ids
            .iter()
            .copied()
            .filter(|id| matches!(self.entries[id].state, RequestState::Prefilling { .. }))
            .collect();
        let num_prefills = prefill_ids.len();
        if num_prefills == 0 {
            return items;
        }

        let total_budget = if has_decodes {
            // When mixing Prefill + Decode, cap chunk budget at <=512 so Path B amortizes unique
            // expert transfers efficiently while keeping active Decode ITL responsive (~1.3s max vs 15s stall)!
            self.chunk_size.min(512).max(budget_used + 128)
        } else if num_prefills > 1 {
            // Multi-sequence concurrent Prefill stays bounded to <=1024 total tokens per unified step.
            self.chunk_size.min(1024)
        } else {
            // Single-sequence pure Prefill: pass full chunk_size (default 16384) so C++ Loom Shuttle
            // Layer-Major Prefill streams each layer's MoE experts ONCE across all 1024-token sub-chunks!
            self.chunk_size
        };
        let mut rem_budget = total_budget.saturating_sub(budget_used);
        if rem_budget == 0 {
            for &seq_id in &prefill_ids {
                if let Some(entry) = self.entries.get_mut(&seq_id) {
                    entry.prefill_wait_rounds = entry.prefill_wait_rounds.saturating_add(1);
                }
            }
            return items;
        }

        if num_prefills == 1 {
            // Fast path: single active prefill receives full remaining budget (zero single-request throughput loss).
            let seq_id = prefill_ids[0];
            if let Some(entry) = self.entries.get_mut(&seq_id) {
                if let RequestState::Prefilling { offset, total } = entry.state {
                    let take = (total - offset).min(rem_budget);
                    let end = offset + take;
                    entry.prefill_wait_rounds = 0;
                    self.prefill_rr_cursor = seq_id;
                    items.push(UnifiedItem::Prefill(PrefillItem {
                        seq_id,
                        pos_offset: offset as u32,
                        tokens: entry.params.prompt_tokens[offset..end].to_vec(),
                        is_final_chunk: end >= total,
                        temperature: entry.params.temperature,
                        top_p: entry.params.top_p,
                        top_k: entry.params.top_k,
                        seed: entry.params.seed,
                        min_p: entry.params.min_p,
                        repetition_penalty: entry.params.repetition_penalty,
                        frequency_penalty: entry.params.frequency_penalty,
                        presence_penalty: entry.params.presence_penalty,
                        return_logprobs: entry.params.return_logprobs,
                        top_logprobs: entry.params.top_logprobs,
                    }));
                }
            }
            return items;
        }

        // Multi-sequence fair Prefill scheduling (>= 2 active prefills):
        //   - Rotate active prefill candidates starting strictly after `prefill_rr_cursor` (round-robin).
        //   - Stable-prioritize requests with higher `prefill_wait_rounds` (wait-aging boost).
        //   - Pass 1: grant each candidate up to fair quantum `min(rem_budget, max(min_q, budget / num_prefills))`
        //     so short requests finish immediately without waiting behind 1M-token prompts!
        //   - Pass 2 (work-conserving): redistribute any leftover budget across remaining candidates so
        //     GPU prefill throughput stays 100% saturated!
        let split_idx = prefill_ids
            .iter()
            .position(|&id| id > self.prefill_rr_cursor)
            .unwrap_or(0);
        let mut ordered: Vec<u64> = Vec::with_capacity(num_prefills);
        ordered.extend_from_slice(&prefill_ids[split_idx..]);
        ordered.extend_from_slice(&prefill_ids[..split_idx]);
        ordered.sort_by(|a, b| {
            let wa = self.entries[a].prefill_wait_rounds;
            let wb = self.entries[b].prefill_wait_rounds;
            wb.cmp(&wa)
        });

        let fair_quantum = if rem_budget >= 16 {
            (rem_budget / num_prefills).max(16).min(rem_budget)
        } else {
            (rem_budget / num_prefills).max(1)
        };

        let mut allocs: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(num_prefills);
        for &seq_id in &ordered {
            if let RequestState::Prefilling { offset, total } = self.entries[&seq_id].state {
                let remaining = total.saturating_sub(offset);
                let take = if rem_budget > 0 && remaining > 0 {
                    remaining.min(fair_quantum).min(rem_budget)
                } else {
                    0
                };
                rem_budget = rem_budget.saturating_sub(take);
                allocs.push((seq_id, offset, total, take));
            }
        }

        // Work-conserving surplus pass: give unused budget (e.g. when a 16-token request finished
        // under a 512-token quantum) to other active prefills in the same priority order.
        if rem_budget > 0 {
            for (_, offset, total, take) in &mut allocs {
                if rem_budget == 0 {
                    break;
                }
                let remaining = total.saturating_sub(*offset + *take);
                if remaining > 0 {
                    let extra = remaining.min(rem_budget);
                    *take += extra;
                    rem_budget = rem_budget.saturating_sub(extra);
                }
            }
        }

        let mut last_scheduled: Option<u64> = None;
        for (seq_id, offset, total, take) in allocs {
            if take == 0 {
                if let Some(entry) = self.entries.get_mut(&seq_id) {
                    entry.prefill_wait_rounds = entry.prefill_wait_rounds.saturating_add(1);
                }
                continue;
            }
            if let Some(entry) = self.entries.get_mut(&seq_id) {
                entry.prefill_wait_rounds = 0;
                let end = offset + take;
                last_scheduled = Some(seq_id);
                items.push(UnifiedItem::Prefill(PrefillItem {
                    seq_id,
                    pos_offset: offset as u32,
                    tokens: entry.params.prompt_tokens[offset..end].to_vec(),
                    is_final_chunk: end >= total,
                    temperature: entry.params.temperature,
                    top_p: entry.params.top_p,
                    top_k: entry.params.top_k,
                    seed: entry.params.seed,
                    min_p: entry.params.min_p,
                    repetition_penalty: entry.params.repetition_penalty,
                    frequency_penalty: entry.params.frequency_penalty,
                    presence_penalty: entry.params.presence_penalty,
                    return_logprobs: entry.params.return_logprobs,
                    top_logprobs: entry.params.top_logprobs,
                }));
            }
        }
        if let Some(cursor_id) = last_scheduled {
            self.prefill_rr_cursor = cursor_id;
        }

        items
    }

    /// Record completion of a chunked prefill item.
    pub fn on_prefill_complete(
        &mut self,
        seq_id: u64,
        chunk_len: usize,
        first_token: i32,
    ) -> Option<StepOutcome> {
        let entry = self.entries.get_mut(&seq_id)?;
        let (offset, total) = match entry.state {
            RequestState::Prefilling { offset, total } => (offset, total),
            _ => return None,
        };

        let new_offset = (offset + chunk_len).min(total);
        if new_offset < total {
            entry.state = RequestState::Prefilling {
                offset: new_offset,
                total,
            };
            return Some(StepOutcome {
                seq_id,
                emitted_tokens: Vec::new(),
                finished: None,
            });
        }

        // Final prompt chunk completed -> evaluate first generated token.
        let max_tokens = entry.params.max_tokens;
        if max_tokens == 0 {
            entry.state = RequestState::Finished(FinishReason::Length);
            self.total_completed += 1;
            self.schedule_release_locked(seq_id, false);
            return Some(StepOutcome {
                seq_id,
                emitted_tokens: Vec::new(),
                finished: Some(FinishReason::Length),
            });
        }

        if entry.params.eos_token_ids.contains(&first_token) {
            entry.state = RequestState::Finished(FinishReason::Stop);
            self.total_completed += 1;
            let keep = entry.params.keep_as_prefix;
            self.schedule_release_locked(seq_id, keep);
            return Some(StepOutcome {
                seq_id,
                emitted_tokens: Vec::new(),
                finished: Some(FinishReason::Stop),
            });
        }

        entry.last_token = Some(first_token);
        self.total_tokens_generated += 1;
        if max_tokens <= 1 {
            entry.state = RequestState::Finished(FinishReason::Length);
            self.total_completed += 1;
            let keep = entry.params.keep_as_prefix;
            self.schedule_release_locked(seq_id, keep);
            Some(StepOutcome {
                seq_id,
                emitted_tokens: vec![first_token],
                finished: Some(FinishReason::Length),
            })
        } else {
            entry.state = RequestState::Decoding {
                generated: 1,
                max_tokens,
            };
            Some(StepOutcome {
                seq_id,
                emitted_tokens: vec![first_token],
                finished: None,
            })
        }
    }

    /// Record completion of a decode+verify step for `seq_id`, updating the
    /// adaptive `draft_k` controller and enforcing EOS and `max_tokens`.
    pub fn on_decode_complete(
        &mut self,
        seq_id: u64,
        accepted_tokens: &[i32],
    ) -> Option<StepOutcome> {
        let cur_k = self.entries.get(&seq_id)?.draft_ctrl.current_k();
        self.on_decode_complete_with_spec(seq_id, accepted_tokens, cur_k, false)
    }

    /// Record completion of a decode step with explicit speculative metadata.
    ///
    /// Non-speculative steps (`is_batched_non_spec == true`, e.g. `B >= 2` batched decode where
    /// the backend intentionally runs 1 tok/seq without drafting, or `drafted_k == 0` when
    /// `current_k > 0`) MUST NOT be fed as `observe(1)` rejections into `AdaptiveDraftController`,
    /// preventing `current_k` from erroneously decaying to `0` across `B >= 2 -> B = 1` transitions.
    pub fn on_decode_complete_with_spec(
        &mut self,
        seq_id: u64,
        accepted_tokens: &[i32],
        drafted_k: u32,
        is_batched_non_spec: bool,
    ) -> Option<StepOutcome> {
        let entry = self.entries.get_mut(&seq_id)?;
        let (mut generated, max_tokens) = match entry.state {
            RequestState::Decoding {
                generated,
                max_tokens,
            } => (generated, max_tokens),
            _ => return None,
        };

        let should_observe =
            !is_batched_non_spec && (drafted_k > 0 || entry.draft_ctrl.current_k() == 0);
        if should_observe {
            entry.draft_ctrl.observe(accepted_tokens.len() as u32);
        }

        let mut emitted = Vec::with_capacity(accepted_tokens.len());
        let mut finished = None;

        for &tok in accepted_tokens {
            if entry.params.eos_token_ids.contains(&tok) {
                finished = Some(FinishReason::Stop);
                break;
            }
            emitted.push(tok);
            entry.last_token = Some(tok);
            generated += 1;
            self.total_tokens_generated += 1;
            if generated >= max_tokens {
                finished = Some(FinishReason::Length);
                break;
            }
        }

        if let Some(reason) = finished {
            entry.state = RequestState::Finished(reason);
            self.total_completed += 1;
            let keep = entry.params.keep_as_prefix;
            self.schedule_release_locked(seq_id, keep);
        } else {
            entry.state = RequestState::Decoding {
                generated,
                max_tokens,
            };
        }

        Some(StepOutcome {
            seq_id,
            emitted_tokens: emitted,
            finished,
        })
    }

    /// Mark an active decoding sequence finished due to a matched text stop sequence.
    pub fn finish_stop_sequence(&mut self, seq_id: u64) -> bool {
        let Some(entry) = self.entries.get_mut(&seq_id) else {
            return false;
        };
        if !matches!(
            entry.state,
            RequestState::Prefilling { .. } | RequestState::Decoding { .. }
        ) {
            return false;
        }
        entry.state = RequestState::Finished(FinishReason::Stop);
        self.total_completed += 1;
        let keep = entry.params.keep_as_prefix;
        self.schedule_release_locked(seq_id, keep);
        true
    }

    /// Mark an active sequence failed due to an engine error.
    pub fn fail_seq(&mut self, seq_id: u64) {
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            if !matches!(
                entry.state,
                RequestState::Finished(_) | RequestState::Cancelled
            ) {
                entry.state = RequestState::Finished(FinishReason::Error);
                self.total_completed += 1;
                self.schedule_release_locked(seq_id, false);
            }
        }
    }

    /// Cancel a queued or active sequence, scheduling KV release if already admitted.
    pub fn cancel(&mut self, seq_id: u64) -> bool {
        let Some(entry) = self.entries.get_mut(&seq_id) else {
            return false;
        };
        match entry.state {
            RequestState::Finished(_) | RequestState::Cancelled => false,
            RequestState::Queued => {
                entry.state = RequestState::Cancelled;
                self.total_cancelled += 1;
                self.entries.remove(&seq_id);
                true
            }
            RequestState::Prefilling { .. } | RequestState::Decoding { .. } => {
                entry.state = RequestState::Cancelled;
                self.total_cancelled += 1;
                self.schedule_release_locked(seq_id, false);
                true
            }
        }
    }

    /// Cancel all queued and active sequences (used on graceful worker shutdown).
    pub fn cancel_all(&mut self) {
        let ids: Vec<u64> = self.entries.keys().copied().collect();
        for id in ids {
            self.cancel(id);
        }
        self.queue.clear();
    }

    /// Drain all finished/cancelled sequences that must be released in the C++ engine.
    /// Guarantees every admitted `seq_id` is released at most once (zero KV leaks / double-frees).
    pub fn drain_releases(&mut self) -> Vec<ReleaseItem> {
        let mut out = Vec::with_capacity(self.pending_releases.len());
        while let Some(item) = self.pending_releases.pop_front() {
            self.entries.remove(&item.seq_id);
            out.push(item);
        }
        out
    }

    fn schedule_release_locked(&mut self, seq_id: u64, keep_as_prefix: bool) {
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            if entry.admitted_to_engine && !entry.release_scheduled {
                entry.release_scheduled = true;
                self.pending_releases.push_back(ReleaseItem {
                    seq_id,
                    keep_as_prefix,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_state_transitions_and_chunked_prefill() {
        let mut sched = Scheduler::new(2, 4, 5);
        let mut req = RequestParams::new(vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 3);
        req.eos_token_ids = vec![120_025];
        let id = sched.submit(req);
        assert_eq!(sched.state(id), Some(&RequestState::Queued));

        let admitted = sched.admit_pending();
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].seq_id, id);
        assert_eq!(
            sched.state(id),
            Some(&RequestState::Prefilling {
                offset: 0,
                total: 10
            })
        );

        // Chunk 1: [0..4]
        let step1 = sched.plan_unified_step();
        assert_eq!(step1.len(), 1);
        let UnifiedItem::Prefill(ref p1) = step1[0] else {
            panic!("expected prefill chunk 1");
        };
        assert_eq!(p1.pos_offset, 0);
        assert_eq!(p1.tokens, vec![10, 11, 12, 13]);
        assert!(!p1.is_final_chunk);
        let out1 = sched.on_prefill_complete(id, 4, 999).unwrap();
        assert!(out1.emitted_tokens.is_empty());
        assert_eq!(out1.finished, None);

        // Chunk 2: [4..8]
        let step2 = sched.plan_unified_step();
        assert_eq!(step2.len(), 1);
        let UnifiedItem::Prefill(ref p2) = step2[0] else {
            panic!("expected prefill chunk 2");
        };
        assert_eq!(p2.pos_offset, 4);
        assert_eq!(p2.tokens, vec![14, 15, 16, 17]);
        assert!(!p2.is_final_chunk);
        let out2 = sched.on_prefill_complete(id, 4, 999).unwrap();
        assert!(out2.emitted_tokens.is_empty());

        // Chunk 3 (final): [8..10]
        let step3 = sched.plan_unified_step();
        assert_eq!(step3.len(), 1);
        let UnifiedItem::Prefill(ref p3) = step3[0] else {
            panic!("expected prefill chunk 3");
        };
        assert_eq!(p3.pos_offset, 8);
        assert_eq!(p3.tokens, vec![18, 19]);
        assert!(p3.is_final_chunk);
        let out3 = sched.on_prefill_complete(id, 2, 100).unwrap();
        assert_eq!(out3.emitted_tokens, vec![100]);
        assert_eq!(out3.finished, None);
        assert_eq!(
            sched.state(id),
            Some(&RequestState::Decoding {
                generated: 1,
                max_tokens: 3
            })
        );

        // Decode step 1: 1 token -> generated=2
        let dec1 = sched.plan_unified_step();
        assert_eq!(dec1.len(), 1);
        let UnifiedItem::Decode(ref d_item) = dec1[0] else {
            panic!("expected decode step 1");
        };
        assert_eq!(d_item.last_token, 100);
        let d1 = sched.on_decode_complete(id, &[101]).unwrap();
        assert_eq!(d1.emitted_tokens, vec![101]);
        assert_eq!(d1.finished, None);

        // Decode step 2: 2 speculative tokens arrive, max_tokens=3 truncates after 1!
        let d2 = sched.on_decode_complete(id, &[102, 103]).unwrap();
        assert_eq!(d2.emitted_tokens, vec![102]);
        assert_eq!(d2.finished, Some(FinishReason::Length));
        assert_eq!(
            sched.state(id),
            Some(&RequestState::Finished(FinishReason::Length))
        );

        let releases = sched.drain_releases();
        assert_eq!(
            releases,
            vec![ReleaseItem {
                seq_id: id,
                keep_as_prefix: false
            }]
        );
        // Draining again must be empty (no double-free!)
        assert!(sched.drain_releases().is_empty());
        assert!(sched.plan_unified_step().is_empty());
    }

    #[test]
    fn eos_finishes_during_speculative_decode_batch() {
        let mut sched = Scheduler::new(2, 16, 4);
        let mut req = RequestParams::new(vec![1, 2, 3], 10);
        req.eos_token_ids = vec![120_025];
        let id = sched.submit(req);
        sched.admit_pending();
        sched.on_prefill_complete(id, 3, 50);

        let out = sched.on_decode_complete(id, &[51, 120_025, 52]).unwrap();
        assert_eq!(out.emitted_tokens, vec![51]);
        assert_eq!(out.finished, Some(FinishReason::Stop));
        assert_eq!(sched.drain_releases().len(), 1);
    }

    #[test]
    fn capacity_backpressure_and_cancellation_cleanup() {
        let mut sched = Scheduler::new(2, 16, 0);
        let id1 = sched.submit(RequestParams::new(vec![1, 2], 5));
        let id2 = sched.submit(RequestParams::new(vec![3, 4], 5));
        let id3 = sched.submit(RequestParams::new(vec![5, 6], 5));

        let admitted = sched.admit_pending();
        assert_eq!(admitted.len(), 2);
        assert_eq!(sched.active_count(), 2);
        assert_eq!(sched.queued_count(), 1);
        assert_eq!(sched.state(id3), Some(&RequestState::Queued));

        // Cancel active id1 -> must schedule engine release and free slot for id3!
        assert!(sched.cancel(id1));
        assert!(!sched.cancel(id1)); // idempotent
        assert_eq!(sched.active_count(), 1);
        assert_eq!(
            sched.drain_releases(),
            vec![ReleaseItem {
                seq_id: id1,
                keep_as_prefix: false
            }]
        );

        // Cancel queued id3 before admission -> must NOT schedule engine release!
        assert!(sched.cancel(id3));
        assert!(sched.drain_releases().is_empty());

        // id2 still runs cleanly
        assert_eq!(sched.active_count(), 1);
        assert!(sched.admit_pending().is_empty());
        assert!(sched.cancel(id2));
        assert_eq!(sched.drain_releases().len(), 1);
        assert!(sched.plan_unified_step().is_empty());
    }

    #[test]
    fn adaptive_draft_k_scales_up_and_down_cleanly() {
        let mut ctrl = AdaptiveDraftController::new(5, 2);
        assert_eq!(ctrl.current_k(), 2);

        // High acceptance ramps K up to max_draft_k = 5
        for _ in 0..12 {
            let k = ctrl.current_k();
            ctrl.observe(k + 1);
        }
        assert_eq!(ctrl.current_k(), 5);
        assert!(ctrl.ema_accept_len() > 4.0);

        // Sustained 1-token acceptance scales K down and eventually pauses to 0
        let mut paused = false;
        for _ in 0..20 {
            if ctrl.observe(1) == 0 {
                paused = true;
                break;
            }
        }
        assert!(
            paused,
            "expected draft_k to pause to 0 after sustained low acceptance"
        );
        assert_eq!(ctrl.current_k(), 0);

        // Periodic probe re-enables K=1 after 8 paused steps
        for _ in 0..7 {
            assert_eq!(ctrl.observe(1), 0);
        }
        assert_eq!(ctrl.observe(1), 1);

        // max_draft_k == 0 always stays 0
        let mut disabled = AdaptiveDraftController::new(0, 3);
        assert_eq!(disabled.current_k(), 0);
        assert_eq!(disabled.observe(4), 0);
    }

    #[test]
    fn stop_sequence_matcher_holds_partial_prefix_across_chunks() {
        let mut m = StopSequenceMatcher::new(vec!["\nUser:".to_string(), "STOP".to_string()]);
        assert_eq!(
            m.push_text("Hello world\n"),
            StopCheck::Continue("Hello world".to_string())
        );
        assert_eq!(m.push_text("Us"), StopCheck::Continue(String::new()));
        assert_eq!(
            m.push_text("er: hi"),
            StopCheck::Matched {
                emit_before_stop: String::new(),
                matched_stop: "\nUser:".to_string(),
            }
        );

        // False alarm prefix flushes cleanly
        let mut m2 = StopSequenceMatcher::new(vec!["STOP".to_string()]);
        assert_eq!(
            m2.push_text("Hi ST"),
            StopCheck::Continue("Hi ".to_string())
        );
        assert_eq!(
            m2.push_text("ART"),
            StopCheck::Continue("START".to_string())
        );
        assert_eq!(m2.flush(), "");
    }

    #[test]
    fn unified_step_mixes_decode_and_chunked_prefill_without_stalling_decode() {
        let mut sched = Scheduler::with_default_draft_k(8, 1024, 5, 5);
        // Submit seq1 (short prompt -> transitions to Decoding).
        let s1 = sched.submit(RequestParams::new(vec![10, 11, 12], 32));
        sched.admit_pending();
        let step1 = sched.plan_unified_step();
        assert_eq!(step1.len(), 1);
        assert!(
            matches!(step1[0], UnifiedItem::Prefill(ref p) if p.seq_id == s1 && p.is_final_chunk)
        );
        sched.on_prefill_complete(s1, 3, 99);

        // Now submit seq2 with a long 2000-token prompt while seq1 is Decoding!
        let long_prompt: Vec<i32> = (0..2000).collect();
        let s2 = sched.submit(RequestParams::new(long_prompt, 32));
        sched.admit_pending();

        // Unified step MUST include BOTH seq1 (Decode) AND a bounded <=512-token slice of seq2 (Prefill)!
        let mixed = sched.plan_unified_step();
        assert_eq!(mixed.len(), 2);
        match &mixed[0] {
            UnifiedItem::Decode(d) => {
                assert_eq!(d.seq_id, s1);
                assert_eq!(d.last_token, 99);
                assert_eq!(d.draft_k, 5);
            }
            _ => panic!("expected Decode seq1 first in unified batch"),
        }
        match &mixed[1] {
            UnifiedItem::Prefill(p) => {
                assert_eq!(p.seq_id, s2);
                assert_eq!(p.pos_offset, 0);
                assert!(!p.is_final_chunk);
                // Decode took 6 tokens -> remaining budget out of 512 is 506 tokens!
                assert_eq!(p.tokens.len(), 506);
            }
            _ => panic!("expected chunked Prefill seq2 second in unified batch"),
        }
    }

    #[test]
    fn apply_matched_prefix_clamps_to_keep_at_least_one_prefill_token() {
        let mut sched = Scheduler::new(4, 64, 0);
        let prompt33: Vec<i32> = (0..33).collect();
        let s1 = sched.submit(RequestParams::new(prompt33, 4));
        sched.admit_pending();
        assert_eq!(sched.apply_matched_prefix(s1, 32), 32);
        assert_eq!(
            sched.state(s1),
            Some(&RequestState::Prefilling {
                offset: 32,
                total: 33
            })
        );

        let prompt32: Vec<i32> = (0..32).collect();
        let s2 = sched.submit(RequestParams::new(prompt32, 4));
        sched.admit_pending();
        // Matching all 32 tokens must clamp to 31 so the final token still prefills and emits token 1.
        assert_eq!(sched.apply_matched_prefix(s2, 32), 31);
        assert_eq!(
            sched.state(s2),
            Some(&RequestState::Prefilling {
                offset: 31,
                total: 32
            })
        );
    }

    #[test]
    fn batched_non_spec_and_zero_draft_k_preserve_draft_k_on_b2_to_b1_recovery() {
        let mut sched = Scheduler::with_default_draft_k(8, 1024, 7, 7);
        let s1 = sched.submit(RequestParams::new(vec![10, 11], 64));
        let s2 = sched.submit(RequestParams::new(vec![20, 21], 12));
        sched.admit_pending();
        sched.on_prefill_complete(s1, 2, 100);
        sched.on_prefill_complete(s2, 2, 200);

        // Run 11 batched non-speculative steps (B=2, 1 token/seq) until s2 hits max_tokens=12.
        // Without the Bug #1 fix, 6+ steps of observe(1) would decay current_k from 7 -> 0!
        for step in 0..11 {
            let plan = sched.plan_unified_step();
            assert_eq!(plan.len(), 2);
            for item in &plan {
                if let UnifiedItem::Decode(d) = item {
                    assert_eq!(
                        d.draft_k, 7,
                        "draft_k must not decay during batched non-spec step {step}"
                    );
                }
            }
            sched.on_decode_complete_with_spec(s1, &[101 + step], 7, true);
            sched.on_decode_complete_with_spec(s2, &[201 + step], 7, true);
        }
        assert_eq!(
            sched.state(s2),
            Some(&RequestState::Finished(FinishReason::Length))
        );
        assert_eq!(sched.draft_k(s1), Some(7));

        // Explicit non-spec step (drafted_k == 0) must ALSO not decay current_k when current_k > 0.
        for step in 0..10 {
            sched.on_decode_complete_with_spec(s1, &[300 + step], 0, false);
        }
        assert_eq!(sched.draft_k(s1), Some(7));

        // Now B=2 has drained to B=1: plan_unified_step MUST immediately resume k=7!
        let plan_b1 = sched.plan_unified_step();
        assert_eq!(plan_b1.len(), 1);
        match &plan_b1[0] {
            UnifiedItem::Decode(d) => {
                assert_eq!(d.seq_id, s1);
                assert_eq!(d.draft_k, 7);
            }
            _ => panic!("expected Decode for surviving B=1 sequence"),
        }
    }

    #[test]
    fn prefill_round_robin_eliminates_1m_hol_blocking_and_preserves_single_req_budget() {
        // 1. Single-request prefill MUST still receive full chunk_size (16384) with zero throughput loss!
        let mut single_sched = Scheduler::new(8, 16_384, 5);
        let solo_id = single_sched.submit(RequestParams::new(vec![7; 32_768], 16));
        single_sched.admit_pending();
        let solo_plan = single_sched.plan_unified_step();
        assert_eq!(solo_plan.len(), 1);
        match &solo_plan[0] {
            UnifiedItem::Prefill(p) => {
                assert_eq!(p.seq_id, solo_id);
                assert_eq!(p.tokens.len(), 16_384);
                assert!(!p.is_final_chunk);
            }
            _ => panic!("expected single-request full-chunk Prefill"),
        }

        // 2. Concurrent 1,048,576-token (1M) request AND 16-token request:
        //    The 16-token request MUST finish prefill on round 1 (zero HoL starvation)!
        let mut sched = Scheduler::new(8, 16_384, 5);
        let huge_id = sched.submit(RequestParams::new(vec![42; 1_048_576], 16));
        let tiny_id = sched.submit(RequestParams::new(vec![99; 16], 16));
        sched.admit_pending();

        let round1 = sched.plan_unified_step();
        assert_eq!(
            round1.len(),
            2,
            "both 1M and 16-token requests must advance on round 1"
        );

        let mut tiny_done_round1 = false;
        let mut huge_chunk_len = 0usize;
        for item in &round1 {
            if let UnifiedItem::Prefill(p) = item {
                if p.seq_id == tiny_id {
                    assert_eq!(p.pos_offset, 0);
                    assert_eq!(p.tokens.len(), 16);
                    assert!(
                        p.is_final_chunk,
                        "16-token request MUST finish prefill completely on round 1"
                    );
                    tiny_done_round1 = true;
                } else if p.seq_id == huge_id {
                    assert_eq!(p.pos_offset, 0);
                    assert!(!p.is_final_chunk);
                    huge_chunk_len = p.tokens.len();
                }
            }
        }
        assert!(
            tiny_done_round1,
            "16-token request must be scheduled and completed on round 1"
        );
        // Work-conserving redistribution keeps the 1024-token multi-prefill budget 100% utilized (16 + 1008 = 1024).
        assert_eq!(huge_chunk_len, 1008);

        // Complete round 1 -> tiny transitions to Decoding; round 2 runs tiny Decode + bounded huge Prefill!
        sched.on_prefill_complete(tiny_id, 16, 123);
        sched.on_prefill_complete(huge_id, huge_chunk_len, 0);
        assert!(matches!(
            sched.state(tiny_id),
            Some(RequestState::Decoding { generated: 1, .. })
        ));
        assert_eq!(
            sched.state(huge_id),
            Some(&RequestState::Prefilling {
                offset: 1008,
                total: 1_048_576,
            })
        );
    }

    #[test]
    fn prefill_rr_and_wait_aging_prevent_starvation_under_tight_budget() {
        // 12 concurrent prefilling sequences with a tight 64-token budget -> min quantum 16 allows
        // 4 sequences per round; RR + wait-aging guarantees ALL 12 advance within 3 rounds!
        let mut sched = Scheduler::new(16, 64, 0);
        let mut ids = Vec::new();
        for i in 0..12 {
            ids.push(sched.submit(RequestParams::new(vec![10 + i; 100], 8)));
        }
        sched.admit_pending();

        let mut seen_rounds: HashMap<u64, usize> = HashMap::new();
        for round in 0..3 {
            let plan = sched.plan_unified_step();
            assert_eq!(
                plan.len(),
                4,
                "64-token budget / 16-token quantum schedules 4 seqs per round"
            );
            for item in plan {
                let UnifiedItem::Prefill(p) = item else {
                    panic!("expected Prefill item");
                };
                assert_eq!(p.tokens.len(), 16);
                *seen_rounds.entry(p.seq_id).or_insert(0) += 1;
                sched.on_prefill_complete(p.seq_id, p.tokens.len(), 0);
            }
            let _ = round;
        }
        for id in ids {
            assert_eq!(
                seen_rounds.get(&id).copied(),
                Some(1),
                "seq {id} must be scheduled exactly once across 3 fair RR+aging rounds"
            );
        }
    }
}
