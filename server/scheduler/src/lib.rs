//! Strongly-typed deterministic FSM Request Scheduler (model-agnostic).
//!
//! Manages continuous batching, fair chunked prefill, strict sequence lifecycle
//! (preventing KV leaks and double-frees), stop-sequence matching, and
//! adaptive speculative `draft_k` control.

pub mod draft;
pub mod stop;

pub use draft::AdaptiveDraftController;
pub use loom_common::SamplingParams;
pub use stop::{StopCheck, StopSequenceMatcher};

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Typed submission error returned by [`Scheduler::submit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    /// Prompt token list must contain at least one token.
    EmptyPrompt,
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPrompt => f.write_str("prompt_tokens must be non-empty"),
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Terminal reason a scheduled request ended.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Reached EOS token or configured stop sequence.
    Stop,
    /// Reached configured `max_tokens` limit.
    Length,
    /// Cancelled by client disconnect or server shutdown.
    Cancelled,
    /// Terminated due to an engine or runtime error.
    Error,
}

impl FinishReason {
    /// Map normal completion reasons to OpenAI wire `finish_reason` strings.
    ///
    /// Returns `None` for [`Self::Cancelled`] and [`Self::Error`] so streaming and non-streaming
    /// endpoints handle errors explicitly instead of emitting a non-standard `"error"` finish reason.
    pub fn as_openai_str(self) -> Option<&'static str> {
        match self {
            Self::Stop => Some("stop"),
            Self::Length => Some("length"),
            Self::Cancelled | Self::Error => None,
        }
    }
}

/// Lifecycle state of an active or queued request in [`Scheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    /// Waiting in the admission queue for a sequence slot.
    Queued,
    /// Executing chunked prompt prefill (`offset` tokens processed out of `total`).
    Prefilling { offset: usize, total: usize },
    /// Generating tokens (`generated` emitted out of `max_tokens`).
    Decoding { generated: usize, max_tokens: usize },
    /// Completed or failed with a terminal [`FinishReason`].
    Finished(FinishReason),
    /// Cancelled before natural completion.
    Cancelled,
}

/// RAII byte-budget lease backed by a process-wide atomic byte counter.
///
/// Dropping the final owner automatically releases `bytes` back to the shared admission pool
/// whether the image finishes encoding, is cancelled while queued, or errors before submission.
#[derive(Debug)]
pub struct ByteLease {
    counter: Arc<AtomicUsize>,
    bytes: usize,
}

impl ByteLease {
    /// Wrap `bytes` that have already been added to `counter`.
    pub fn new(counter: Arc<AtomicUsize>, bytes: usize) -> Self {
        Self { counter, bytes }
    }

    /// Reserved byte count owned by this lease.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for ByteLease {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

/// Decoded RGB8 image span scheduled with a multimodal request.
#[derive(Debug, Clone)]
pub struct ScheduledImage {
    /// Packed RGB8 bytes (`width * height * 3`).
    pub rgb_bytes: Vec<u8>,
    /// Source image width in pixels.
    pub width: u32,
    /// Source image height in pixels.
    pub height: u32,
    /// Starting token index of the `<image_pad>` span inside `prompt_tokens`.
    pub token_offset: u32,
    /// Number of visual tokens expected for this image.
    pub num_tokens: u32,
    /// Optional process-wide RGB memory-budget lease released automatically on drop.
    pub rgb_lease: Option<Arc<ByteLease>>,
}

impl PartialEq for ScheduledImage {
    fn eq(&self, other: &Self) -> bool {
        self.rgb_bytes == other.rgb_bytes
            && self.width == other.width
            && self.height == other.height
            && self.token_offset == other.token_offset
            && self.num_tokens == other.num_tokens
    }
}

impl Eq for ScheduledImage {}

/// Input specification for scheduling a generation request.
#[derive(Debug, Clone)]
pub struct RequestParams {
    /// Encoded prompt token IDs (must be non-empty).
    pub prompt_tokens: Vec<i32>,
    /// Precomputed Radix prefix block hashes for KV cache reuse.
    pub prefix_hashes: Vec<u64>,
    /// Optional decoded RGB8 images bound to this sequence before prefill.
    pub images: Vec<ScheduledImage>,
    /// Maximum number of output tokens to generate.
    pub max_tokens: usize,
    /// Sampling and logprob controls.
    pub sampling: SamplingParams,
    /// Token IDs that terminate generation with [`FinishReason::Stop`].
    pub eos_token_ids: Vec<i32>,
    /// Text stop sequences checked incrementally during streaming post-processing.
    pub stop_sequences: Vec<String>,
    /// Optional per-request speculative draft depth override (`Some(0)` disables drafting).
    pub draft_k_override: Option<u32>,
    /// Retain sequence KV blocks in the prefix cache on normal completion.
    pub keep_as_prefix: bool,
    /// Optional unified queue-slot permit held while pending in channel/scheduler until admission or cancel.
    pub queue_permit: Option<Arc<ByteLease>>,
}

impl RequestParams {
    pub fn new(prompt_tokens: Vec<i32>, max_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            prefix_hashes: Vec::new(),
            images: Vec::new(),
            max_tokens,
            sampling: SamplingParams::greedy(),
            eos_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            draft_k_override: None,
            keep_as_prefix: false,
            queue_permit: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedSeq {
    pub seq_id: u64,
    pub prefix_hashes: Vec<u64>,
    pub images: Vec<ScheduledImage>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrefillItem {
    pub seq_id: u64,
    pub pos_offset: u32,
    pub tokens: Vec<i32>,
    pub is_final_chunk: bool,
    pub sampling: SamplingParams,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodeItem {
    pub seq_id: u64,
    pub pos_offset: u32,
    pub last_token: i32,
    pub draft_k: u32,
    pub sampling: SamplingParams,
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

/// Point-in-time counters exposed by [`Scheduler::stats`].
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Currently admitted prefill + decode requests.
    pub active_requests: usize,
    /// Requests waiting for a sequence slot.
    pub queued_requests: usize,
    /// Cumulative requests submitted since startup.
    pub total_submitted: u64,
    /// Cumulative requests completed cleanly (`Stop` or `Length`).
    pub total_completed: u64,
    /// Cumulative requests terminated by engine/runtime error.
    pub total_failed: u64,
    /// Cumulative requests cancelled by client disconnect or shutdown.
    pub total_cancelled: u64,
    /// Cumulative output tokens emitted across all requests.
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
    total_failed: u64,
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
            total_failed: 0,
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
    ///
    /// Rejects empty `prompt_tokens` upfront so no unadmitted entry can ever leak.
    pub fn submit(&mut self, mut params: RequestParams) -> Result<u64, SchedulerError> {
        if params.prompt_tokens.is_empty() {
            return Err(SchedulerError::EmptyPrompt);
        }
        // Vision sequences embed unique pixel features and 3D MRoPE coordinates; never reuse or
        // publish token-ID-keyed prefix KV blocks for them.
        if !params.images.is_empty() {
            params.prefix_hashes.clear();
            params.keep_as_prefix = false;
        }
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
        Ok(seq_id)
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
            total_failed: self.total_failed,
            total_cancelled: self.total_cancelled,
            total_tokens_generated: self.total_tokens_generated,
        }
    }

    /// Admit a single queued request into `Prefilling` if `active_count() < max_active_seqs`.
    ///
    /// Releases `queue_permit` upon admission so unified queue bounds track pending + queued entries only.
    pub fn admit_next_pending(&mut self) -> Option<AdmittedSeq> {
        if self.active_count() >= self.max_active_seqs {
            return None;
        }
        while let Some(seq_id) = self.queue.pop_front() {
            let Some(entry) = self.entries.get_mut(&seq_id) else {
                continue;
            };
            if !matches!(entry.state, RequestState::Queued) {
                continue;
            }
            let total = entry.params.prompt_tokens.len();
            entry.state = RequestState::Prefilling { offset: 0, total };
            entry.params.queue_permit = None;
            let images = std::mem::take(&mut entry.params.images);
            return Some(AdmittedSeq {
                seq_id,
                prefix_hashes: entry.params.prefix_hashes.clone(),
                images,
            });
        }
        None
    }

    /// Admit queued requests into `Prefilling` up to `max_active_seqs`.
    ///
    /// Callers MUST invoke [`Self::mark_created`] once `loom_seq_create` succeeds so failed
    /// creations never schedule a spurious `loom_seq_release`.
    pub fn admit_pending(&mut self) -> Vec<AdmittedSeq> {
        let mut admitted = Vec::new();
        while let Some(seq) = self.admit_next_pending() {
            admitted.push(seq);
        }
        admitted
    }

    /// Record that `loom_seq_create` succeeded for `seq_id` so subsequent terminal transitions
    /// schedule `loom_seq_release`.
    pub fn mark_created(&mut self, seq_id: u64) {
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            entry.admitted_to_engine = true;
        }
    }

    /// Apply prefix-cache match returned by `loom_seq_create`, keeping at least 1 prompt token.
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

    /// Plan one unified step mixing active `Decode` sequences and fair round-robin chunked
    /// `Prefill` slices under a shared per-step token budget.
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

        let single_decode = active_ids
            .iter()
            .filter(|id| {
                self.entries
                    .get(id)
                    .is_some_and(|e| matches!(e.state, RequestState::Decoding { .. }))
            })
            .count()
            == 1;

        for &seq_id in &active_ids {
            let Some(entry) = self.entries.get(&seq_id) else {
                continue;
            };
            if let RequestState::Decoding { generated, .. } = entry.state {
                if let Some(last_token) = entry.last_token {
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
                        sampling: entry.params.sampling,
                    }));
                }
            }
        }

        let has_decodes = !items.is_empty();
        let prefill_ids: Vec<u64> = active_ids
            .iter()
            .copied()
            .filter(|id| {
                self.entries
                    .get(id)
                    .is_some_and(|e| matches!(e.state, RequestState::Prefilling { .. }))
            })
            .collect();
        let num_prefills = prefill_ids.len();
        if num_prefills == 0 {
            return items;
        }

        let total_budget = if has_decodes {
            self.chunk_size.min(512).max(budget_used + 128)
        } else if num_prefills > 1 {
            self.chunk_size.min(1024)
        } else {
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
                        sampling: entry.params.sampling,
                    }));
                }
            }
            return items;
        }

        let split_idx = prefill_ids
            .iter()
            .position(|&id| id > self.prefill_rr_cursor)
            .unwrap_or(0);
        let mut ordered: Vec<u64> = Vec::with_capacity(num_prefills);
        ordered.extend_from_slice(&prefill_ids[split_idx..]);
        ordered.extend_from_slice(&prefill_ids[..split_idx]);
        ordered.sort_by(|a, b| {
            let wa = self.entries.get(a).map_or(0, |e| e.prefill_wait_rounds);
            let wb = self.entries.get(b).map_or(0, |e| e.prefill_wait_rounds);
            wb.cmp(&wa)
        });

        let fair_quantum = if rem_budget >= 16 {
            (rem_budget / num_prefills).max(16).min(rem_budget)
        } else {
            (rem_budget / num_prefills).max(1)
        };

        let mut allocs: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(num_prefills);
        for &seq_id in &ordered {
            let Some(entry) = self.entries.get(&seq_id) else {
                continue;
            };
            if let RequestState::Prefilling { offset, total } = entry.state {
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
                    sampling: entry.params.sampling,
                }));
            }
        }
        if let Some(cursor_id) = last_scheduled {
            self.prefill_rr_cursor = cursor_id;
        }

        items
    }

    pub fn on_prefill_complete(
        &mut self,
        seq_id: u64,
        chunk_len: usize,
        first_token: Option<i32>,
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

        let Some(first_token) = first_token else {
            self.fail_seq(seq_id);
            return Some(StepOutcome {
                seq_id,
                emitted_tokens: Vec::new(),
                finished: Some(FinishReason::Error),
            });
        };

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

    pub fn on_decode_complete(
        &mut self,
        seq_id: u64,
        accepted_tokens: &[i32],
    ) -> Option<StepOutcome> {
        let cur_k = self.entries.get(&seq_id)?.draft_ctrl.current_k();
        self.on_decode_complete_with_spec(seq_id, accepted_tokens, cur_k, false)
    }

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

    pub fn fail_seq(&mut self, seq_id: u64) {
        let mut remove_immediately = false;
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            if !matches!(
                entry.state,
                RequestState::Finished(_) | RequestState::Cancelled
            ) {
                entry.state = RequestState::Finished(FinishReason::Error);
                self.total_failed += 1;
                if entry.admitted_to_engine {
                    self.schedule_release_locked(seq_id, false);
                } else {
                    remove_immediately = true;
                }
            }
        }
        if remove_immediately {
            self.entries.remove(&seq_id);
        }
    }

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
                let admitted = entry.admitted_to_engine;
                entry.state = RequestState::Cancelled;
                self.total_cancelled += 1;
                if admitted {
                    self.schedule_release_locked(seq_id, false);
                } else {
                    self.entries.remove(&seq_id);
                }
                true
            }
        }
    }

    pub fn cancel_all(&mut self) {
        let ids: Vec<u64> = self.entries.keys().copied().collect();
        for id in ids {
            self.cancel(id);
        }
        self.queue.clear();
    }

    pub fn drain_releases(&mut self) -> Vec<ReleaseItem> {
        let mut out = Vec::with_capacity(self.pending_releases.len());
        while let Some(item) = self.pending_releases.pop_front() {
            self.entries.remove(&item.seq_id);
            out.push(item);
        }
        out
    }

    fn schedule_release_locked(&mut self, seq_id: u64, keep_as_prefix: bool) {
        let mut remove_now = false;
        if let Some(entry) = self.entries.get_mut(&seq_id) {
            if entry.admitted_to_engine {
                if !entry.release_scheduled {
                    entry.release_scheduled = true;
                    self.pending_releases.push_back(ReleaseItem {
                        seq_id,
                        keep_as_prefix,
                    });
                }
            } else {
                remove_now = true;
            }
        }
        if remove_now {
            self.entries.remove(&seq_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admit_and_mark(sched: &mut Scheduler) -> Vec<AdmittedSeq> {
        let admitted = sched.admit_pending();
        for a in &admitted {
            sched.mark_created(a.seq_id);
        }
        admitted
    }

    #[test]
    fn fsm_state_transitions_and_chunked_prefill() {
        let mut sched = Scheduler::new(2, 4, 5);
        assert_eq!(
            sched.submit(RequestParams::new(Vec::new(), 3)),
            Err(SchedulerError::EmptyPrompt)
        );
        let mut req = RequestParams::new(vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 3);
        req.eos_token_ids = vec![120_025];
        let id = sched.submit(req).unwrap();
        assert_eq!(sched.state(id), Some(&RequestState::Queued));

        let admitted = admit_and_mark(&mut sched);
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].seq_id, id);
        assert_eq!(
            sched.state(id),
            Some(&RequestState::Prefilling {
                offset: 0,
                total: 10
            })
        );

        let step1 = sched.plan_unified_step();
        assert_eq!(step1.len(), 1);
        let UnifiedItem::Prefill(ref p1) = step1[0] else {
            panic!("expected prefill chunk 1");
        };
        assert_eq!(p1.pos_offset, 0);
        assert_eq!(p1.tokens, vec![10, 11, 12, 13]);
        assert!(!p1.is_final_chunk);
        let out1 = sched.on_prefill_complete(id, 4, None).unwrap();
        assert!(out1.emitted_tokens.is_empty());
        assert_eq!(out1.finished, None);

        let step2 = sched.plan_unified_step();
        let UnifiedItem::Prefill(ref p2) = step2[0] else {
            panic!("expected prefill chunk 2");
        };
        assert_eq!(p2.pos_offset, 4);
        assert_eq!(p2.tokens, vec![14, 15, 16, 17]);
        assert!(!p2.is_final_chunk);
        let out2 = sched.on_prefill_complete(id, 4, None).unwrap();
        assert!(out2.emitted_tokens.is_empty());

        let step3 = sched.plan_unified_step();
        let UnifiedItem::Prefill(ref p3) = step3[0] else {
            panic!("expected prefill chunk 3");
        };
        assert_eq!(p3.pos_offset, 8);
        assert_eq!(p3.tokens, vec![18, 19]);
        assert!(p3.is_final_chunk);
        let out3 = sched.on_prefill_complete(id, 2, Some(100)).unwrap();
        assert_eq!(out3.emitted_tokens, vec![100]);
        assert_eq!(out3.finished, None);

        let dec1 = sched.plan_unified_step();
        let UnifiedItem::Decode(ref d_item) = dec1[0] else {
            panic!("expected decode step 1");
        };
        assert_eq!(d_item.last_token, 100);
        let d1 = sched.on_decode_complete(id, &[101]).unwrap();
        assert_eq!(d1.emitted_tokens, vec![101]);
        assert_eq!(d1.finished, None);

        let d2 = sched.on_decode_complete(id, &[102, 103]).unwrap();
        assert_eq!(d2.emitted_tokens, vec![102]);
        assert_eq!(d2.finished, Some(FinishReason::Length));

        let releases = sched.drain_releases();
        assert_eq!(
            releases,
            vec![ReleaseItem {
                seq_id: id,
                keep_as_prefix: false
            }]
        );
        assert!(sched.drain_releases().is_empty());
        assert!(sched.plan_unified_step().is_empty());
    }

    #[test]
    fn fail_before_mark_created_does_not_schedule_release_and_counts_failed() {
        let mut sched = Scheduler::new(2, 16, 0);
        let id = sched.submit(RequestParams::new(vec![1, 2], 4)).unwrap();
        let admitted = sched.admit_pending();
        assert_eq!(admitted.len(), 1);
        // Simulate create_seq failure before mark_created.
        sched.fail_seq(id);
        assert!(sched.drain_releases().is_empty());
        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.stats().total_failed, 1);
        assert_eq!(sched.stats().total_completed, 0);
    }

    #[test]
    fn eos_finishes_during_speculative_decode_batch() {
        let mut sched = Scheduler::new(2, 16, 4);
        let mut req = RequestParams::new(vec![1, 2, 3], 10);
        req.eos_token_ids = vec![120_025];
        let id = sched.submit(req).unwrap();
        admit_and_mark(&mut sched);
        sched.on_prefill_complete(id, 3, Some(50));

        let out = sched.on_decode_complete(id, &[51, 120_025, 52]).unwrap();
        assert_eq!(out.emitted_tokens, vec![51]);
        assert_eq!(out.finished, Some(FinishReason::Stop));
        assert_eq!(sched.drain_releases().len(), 1);
    }

    #[test]
    fn capacity_backpressure_and_cancellation_cleanup() {
        let mut sched = Scheduler::new(2, 16, 0);
        let id1 = sched.submit(RequestParams::new(vec![1, 2], 5)).unwrap();
        let id2 = sched.submit(RequestParams::new(vec![3, 4], 5)).unwrap();
        let id3 = sched.submit(RequestParams::new(vec![5, 6], 5)).unwrap();

        let admitted = admit_and_mark(&mut sched);
        assert_eq!(admitted.len(), 2);
        assert_eq!(sched.active_count(), 2);
        assert_eq!(sched.queued_count(), 1);
        assert_eq!(sched.state(id3), Some(&RequestState::Queued));

        assert!(sched.cancel(id1));
        assert!(!sched.cancel(id1));
        assert_eq!(sched.active_count(), 1);
        assert_eq!(
            sched.drain_releases(),
            vec![ReleaseItem {
                seq_id: id1,
                keep_as_prefix: false
            }]
        );

        assert!(sched.cancel(id3));
        assert!(sched.drain_releases().is_empty());
        assert_eq!(sched.active_count(), 1);
        assert!(admit_and_mark(&mut sched).is_empty());
        assert!(sched.cancel(id2));
        assert_eq!(sched.drain_releases().len(), 1);
        assert!(sched.plan_unified_step().is_empty());
    }

    #[test]
    fn adaptive_draft_k_scales_up_and_down_cleanly() {
        let mut ctrl = AdaptiveDraftController::new(5, 2);
        assert_eq!(ctrl.current_k(), 2);

        for _ in 0..12 {
            let k = ctrl.current_k();
            ctrl.observe(k + 1);
        }
        assert_eq!(ctrl.current_k(), 5);
        assert!(ctrl.ema_accept_len() > 4.0);

        let mut paused = false;
        for _ in 0..20 {
            if ctrl.observe(1) == 0 {
                paused = true;
                break;
            }
        }
        assert!(paused);
        assert_eq!(ctrl.current_k(), 0);

        for _ in 0..7 {
            assert_eq!(ctrl.observe(1), 0);
        }
        assert_eq!(ctrl.observe(1), 1);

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
        let s1 = sched
            .submit(RequestParams::new(vec![10, 11, 12], 32))
            .unwrap();
        admit_and_mark(&mut sched);
        let step1 = sched.plan_unified_step();
        assert_eq!(step1.len(), 1);
        sched.on_prefill_complete(s1, 3, Some(99));

        let long_prompt: Vec<i32> = (0..2000).collect();
        let s2 = sched.submit(RequestParams::new(long_prompt, 32)).unwrap();
        admit_and_mark(&mut sched);

        let mixed = sched.plan_unified_step();
        assert_eq!(mixed.len(), 2);
        match &mixed[0] {
            UnifiedItem::Decode(d) => {
                assert_eq!(d.seq_id, s1);
                assert_eq!(d.last_token, 99);
                assert_eq!(d.draft_k, 5);
            }
            _ => panic!("expected Decode seq1 first"),
        }
        match &mixed[1] {
            UnifiedItem::Prefill(p) => {
                assert_eq!(p.seq_id, s2);
                assert_eq!(p.pos_offset, 0);
                assert!(!p.is_final_chunk);
                assert_eq!(p.tokens.len(), 506);
            }
            _ => panic!("expected chunked Prefill seq2 second"),
        }
    }

    #[test]
    fn apply_matched_prefix_clamps_to_keep_at_least_one_prefill_token() {
        let mut sched = Scheduler::new(4, 64, 0);
        let s1 = sched
            .submit(RequestParams::new((0..33).collect(), 4))
            .unwrap();
        admit_and_mark(&mut sched);
        assert_eq!(sched.apply_matched_prefix(s1, 32), 32);

        let s2 = sched
            .submit(RequestParams::new((0..32).collect(), 4))
            .unwrap();
        admit_and_mark(&mut sched);
        assert_eq!(sched.apply_matched_prefix(s2, 32), 31);
    }

    #[test]
    fn batched_non_spec_and_zero_draft_k_preserve_draft_k_on_b2_to_b1_recovery() {
        let mut sched = Scheduler::with_default_draft_k(8, 1024, 7, 7);
        let s1 = sched.submit(RequestParams::new(vec![10, 11], 64)).unwrap();
        let s2 = sched.submit(RequestParams::new(vec![20, 21], 12)).unwrap();
        admit_and_mark(&mut sched);
        sched.on_prefill_complete(s1, 2, Some(100));
        sched.on_prefill_complete(s2, 2, Some(200));

        for step in 0..11 {
            let plan = sched.plan_unified_step();
            assert_eq!(plan.len(), 2);
            for item in &plan {
                if let UnifiedItem::Decode(d) = item {
                    assert_eq!(d.draft_k, 7);
                }
            }
            sched.on_decode_complete_with_spec(s1, &[101 + step], 7, true);
            sched.on_decode_complete_with_spec(s2, &[201 + step], 7, true);
        }
        assert_eq!(sched.draft_k(s1), Some(7));

        for step in 0..10 {
            sched.on_decode_complete_with_spec(s1, &[300 + step], 0, false);
        }
        assert_eq!(sched.draft_k(s1), Some(7));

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
        let mut single_sched = Scheduler::new(8, 16_384, 5);
        let solo_id = single_sched
            .submit(RequestParams::new(vec![7; 32_768], 16))
            .unwrap();
        admit_and_mark(&mut single_sched);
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

        let mut sched = Scheduler::new(8, 16_384, 5);
        let huge_id = sched
            .submit(RequestParams::new(vec![42; 1_048_576], 16))
            .unwrap();
        let tiny_id = sched.submit(RequestParams::new(vec![99; 16], 16)).unwrap();
        admit_and_mark(&mut sched);

        let round1 = sched.plan_unified_step();
        assert_eq!(round1.len(), 2);
        let mut tiny_done = false;
        let mut huge_len = 0usize;
        for item in &round1 {
            if let UnifiedItem::Prefill(p) = item {
                if p.seq_id == tiny_id {
                    assert_eq!(p.tokens.len(), 16);
                    assert!(p.is_final_chunk);
                    tiny_done = true;
                } else if p.seq_id == huge_id {
                    huge_len = p.tokens.len();
                }
            }
        }
        assert!(tiny_done);
        assert_eq!(huge_len, 1008);
    }

    #[test]
    fn prefill_rr_and_wait_aging_prevent_starvation_under_tight_budget() {
        let mut sched = Scheduler::new(16, 64, 0);
        let mut ids = Vec::new();
        for i in 0..12 {
            ids.push(
                sched
                    .submit(RequestParams::new(vec![10 + i; 100], 8))
                    .unwrap(),
            );
        }
        admit_and_mark(&mut sched);

        let mut seen_rounds: HashMap<u64, usize> = HashMap::new();
        for _ in 0..3 {
            let plan = sched.plan_unified_step();
            assert_eq!(plan.len(), 4);
            for item in plan {
                let UnifiedItem::Prefill(p) = item else {
                    panic!("expected Prefill item");
                };
                assert_eq!(p.tokens.len(), 16);
                *seen_rounds.entry(p.seq_id).or_insert(0) += 1;
                sched.on_prefill_complete(p.seq_id, p.tokens.len(), None);
            }
        }
        for id in ids {
            assert_eq!(seen_rounds.get(&id).copied(), Some(1));
        }
    }
}
