//! Dedicated Engine Worker Thread + Decoupled Async Output Post-Processor Thread.
//!
//! - `loom-engine-worker` owns `LoomEngine`, `Scheduler`, and active per-sequence
//!   `JsonConstrainedDecoder` instances exclusively (single-thread GPU context affinity).
//! - `loom-output-postproc` runs concurrently on a separate OS thread fed by a bounded
//!   ring (`64` slots), handling BPE UTF-8 `StreamingDecoder`, `StopSequenceMatcher`,
//!   OpenAI `logprobs` token formatting, and non-dropping `tokio::sync::mpsc` event delivery.
//! - Stop-sequence matches and client disconnects flow back over an unbounded feedback
//!   channel so GPU work cancels promptly with zero extra-token leaks.

mod residency;
pub use residency::{ModelResidency, ModelState};
use residency::{ModelSlot, WorkerSnapshot};

use loom_ffi::{
    EngineInitConfig, ImageInputRef, LoomEffectiveConfig, LoomEngine, LoomError,
    LoomModelCapabilities, LoomStatus, LoomTelemetrySnapshot, LoomTokenLogprob, LoomVisionConfig,
    PrefixRetention, UnifiedSeqInput, UnifiedSeqOutput,
};
use loom_scheduler::{
    ByteLease, FinishReason, RequestParams, RequestState, Scheduler, SchedulerStats, StopCheck,
    StopSequenceMatcher, UnifiedItem,
};
use loom_tokenizer::{CompiledSchema, JsonConstrainedDecoder, StreamingDecoder, Tokenizer};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::mpsc::error::TrySendError as TokioTrySendError;
use tokio::sync::oneshot;

/// Typed error returned by [`WorkerHandle`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerError {
    ShutDown,
    ClosedBeforeAccept,
    NotRunning,
    Overloaded,
    ReloadFailed,
    RestartRequired,
    InvalidRequest(String),
}

impl fmt::Display for WorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShutDown => f.write_str("engine worker shut down"),
            Self::ClosedBeforeAccept => {
                f.write_str("engine worker closed before accepting request")
            }
            Self::NotRunning => f.write_str("engine worker thread is not running"),
            Self::Overloaded => {
                f.write_str("engine worker submission queue is full; retry shortly")
            }
            Self::ReloadFailed => f.write_str("model reload failed; retry or check the server log"),
            Self::RestartRequired => {
                f.write_str("model capabilities or effective settings changed; restart the server")
            }
            Self::InvalidRequest(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for WorkerError {}

const MAX_PENDING_SUBMITS: usize = 512;

const POSTPROC_RING_CAPACITY: usize = 64;
const STREAM_EVENT_CHANNEL_CAPACITY: usize = 64;
const MAX_RETRY_QUEUE_EVENTS: usize = 128;
const MAX_RETRY_QUEUE_BYTES: usize = 512 * 1024;
const RETRY_FLUSH_POLL: Duration = Duration::from_millis(10);
const TERMINAL_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, PartialEq)]
pub struct TopLogprobInfo {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobInfo {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprobInfo>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Started {
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
    },
    Delta {
        text: String,
        logprobs: Vec<TokenLogprobInfo>,
    },
    Finished {
        reason: FinishReason,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        completion_tokens: usize,
        matched_stop: Option<String>,
    },
    Error(String),
}

pub struct SubmitReply {
    pub seq_id: u64,
    pub events: tokio_mpsc::Receiver<StreamEvent>,
}

pub(crate) enum EngineCmd {
    Submit {
        params: Box<RequestParams>,
        skip_special_tokens: bool,
        preserve_chat_markup: bool,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
        reply: oneshot::Sender<Result<SubmitReply, WorkerError>>,
    },
    Cancel {
        seq_id: u64,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: Sender<EngineCmd>,
    queued_and_pending: Arc<AtomicUsize>,
    max_pending_submits: usize,
    caps: LoomModelCapabilities,
    effective_cfg: LoomEffectiveConfig,
    vision_cfg: LoomVisionConfig,
    effective_draft_k: u32,
    tokenizer: Arc<Tokenizer>,
    dummy_weights: bool,
    alive: Arc<AtomicBool>,
    cached_metrics: Arc<RwLock<WorkerSnapshot>>,
}

impl WorkerHandle {
    pub fn capabilities(&self) -> LoomModelCapabilities {
        self.caps
    }

    pub fn effective_config(&self) -> LoomEffectiveConfig {
        self.effective_cfg
    }

    pub fn vision_config(&self) -> LoomVisionConfig {
        self.vision_cfg
    }

    pub fn effective_draft_k(&self) -> u32 {
        self.effective_draft_k
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn is_dummy_weights(&self) -> bool {
        self.dummy_weights
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn mock_for_test() -> (Self, Receiver<EngineCmd>) {
        Self::mock_for_test_with_vision(LoomVisionConfig::default())
    }

    #[cfg(test)]
    pub(crate) fn mock_for_test_with_vision(
        vision_cfg: LoomVisionConfig,
    ) -> (Self, Receiver<EngineCmd>) {
        Self::mock_for_test_with_limits(vision_cfg, MAX_PENDING_SUBMITS)
    }

    #[cfg(test)]
    pub(crate) fn mock_for_test_with_limits(
        vision_cfg: LoomVisionConfig,
        max_pending_submits: usize,
    ) -> (Self, Receiver<EngineCmd>) {
        let (tx, rx) = mpsc::channel();
        let caps = LoomModelCapabilities {
            num_layers: 2,
            hidden_size: 64,
            vocab_size: 131_072,
            max_context_len: 1024,
            max_active_seqs: 4,
            max_draft_k: 0,
            ..LoomModelCapabilities::default()
        };
        let handle = Self {
            tx,
            queued_and_pending: Arc::new(AtomicUsize::new(0)),
            max_pending_submits: max_pending_submits.max(1),
            caps,
            effective_cfg: LoomEffectiveConfig::default(),
            vision_cfg,
            effective_draft_k: 0,
            tokenizer: Arc::new(Tokenizer::dummy()),
            dummy_weights: true,
            alive: Arc::new(AtomicBool::new(true)),
            cached_metrics: Arc::new(RwLock::new(WorkerSnapshot::default())),
        };
        (handle, rx)
    }

    /// Reserve one unified pending+queued submission slot upfront (before prompt tokenization or
    /// image decoding). The returned lease stays attached to `RequestParams.queue_permit` across
    /// the submission channel and `Scheduler` queue until admission, cancellation, or early error.
    pub(crate) fn try_acquire_queue_slot(&self) -> Result<Arc<ByteLease>, WorkerError> {
        let mut cur = self.queued_and_pending.load(Ordering::Acquire);
        loop {
            if cur >= self.max_pending_submits {
                return Err(WorkerError::Overloaded);
            }
            match self.queued_and_pending.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(Arc::new(ByteLease::new(
                        Arc::clone(&self.queued_and_pending),
                        1,
                    )));
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_queue_len(&self) -> usize {
        self.queued_and_pending.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_residency_for_test(&self, residency: ModelResidency) {
        self.cached_metrics.write().unwrap().residency = residency;
    }

    #[cfg(test)]
    pub(crate) fn mark_exited_for_test(&self) {
        self.alive.store(false, Ordering::Release);
    }

    pub async fn submit(
        &self,
        params: RequestParams,
        skip_special_tokens: bool,
    ) -> Result<SubmitReply, WorkerError> {
        self.submit_with_options(params, skip_special_tokens, false, None, false)
            .await
    }

    pub async fn submit_chat_structured(
        &self,
        params: RequestParams,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
    ) -> Result<SubmitReply, WorkerError> {
        self.submit_with_options(params, true, true, compiled_schema, allow_thinking_prefix)
            .await
    }

    async fn submit_with_options(
        &self,
        mut params: RequestParams,
        skip_special_tokens: bool,
        preserve_chat_markup: bool,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
    ) -> Result<SubmitReply, WorkerError> {
        if params.queue_permit.is_none() {
            params.queue_permit = Some(self.try_acquire_queue_slot()?);
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(EngineCmd::Submit {
                params: Box::new(params),
                skip_special_tokens,
                preserve_chat_markup,
                compiled_schema,
                allow_thinking_prefix,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::ShutDown)?;
        reply_rx
            .await
            .map_err(|_| WorkerError::ClosedBeforeAccept)?
    }

    pub fn cancel(&self, seq_id: u64) {
        let _ = self.tx.send(EngineCmd::Cancel { seq_id });
    }

    /// Non-blocking snapshot of engine telemetry and scheduler stats updated after each step.
    /// Returns an error if the worker thread has exited.
    pub fn metrics(&self) -> Result<(LoomTelemetrySnapshot, SchedulerStats), WorkerError> {
        if !self.is_alive() {
            return Err(WorkerError::NotRunning);
        }
        Ok(self.cached_metrics())
    }

    /// Always-available lock-only snapshot of the latest engine telemetry & scheduler stats.
    pub fn cached_metrics(&self) -> (LoomTelemetrySnapshot, SchedulerStats) {
        let snap = self.snapshot();
        (snap.telem, snap.stats)
    }

    pub(crate) fn snapshot(&self) -> WorkerSnapshot {
        *self
            .cached_metrics
            .read()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn residency(&self) -> ModelResidency {
        self.snapshot().residency
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(EngineCmd::Shutdown);
    }
}

// Async Output Post-Processor Thread (`loom-output-postproc`)

enum PostProcMsg {
    Register {
        seq_id: u64,
        tx: tokio_mpsc::Sender<StreamEvent>,
        stop_sequences: Vec<String>,
        skip_special_tokens: bool,
        preserve_chat_markup: bool,
        prompt_tokens: usize,
    },
    Started {
        seq_id: u64,
        cached_prompt_tokens: usize,
    },
    Emit {
        seq_id: u64,
        tokens: Vec<i32>,
        logprobs: Vec<LoomTokenLogprob>,
        finished: Option<FinishReason>,
    },
    Error {
        seq_id: u64,
        message: String,
    },
    Cancel {
        seq_id: u64,
    },
    Shutdown,
}

enum PostProcFeedback {
    StopMatched { seq_id: u64 },
    Disconnected { seq_id: u64 },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum EnqueueStatus {
    SentOrQueued,
    Closed,
    Overflowed,
}

struct PostProcStream {
    tx: tokio_mpsc::Sender<StreamEvent>,
    retry_queue: VecDeque<StreamEvent>,
    retry_queue_bytes: usize,
    draining: bool,
    drain_deadline: Option<Instant>,
    decoder: StreamingDecoder,
    stop_matcher: StopSequenceMatcher,
    skip_special_tokens: bool,
    preserve_chat_markup: bool,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    matched_stop: Option<String>,
    decoded_bytes: usize,
    emitted_bytes: usize,
    pending_logprobs: VecDeque<(usize, TokenLogprobInfo)>,
}

fn estimate_event_bytes(ev: &StreamEvent) -> usize {
    let base = std::mem::size_of::<StreamEvent>();
    match ev {
        StreamEvent::Started { .. } => base,
        StreamEvent::Delta { text, logprobs } => {
            let lp_bytes: usize = logprobs
                .iter()
                .map(|lp| {
                    std::mem::size_of::<TokenLogprobInfo>()
                        + lp.token.capacity()
                        + lp.bytes.capacity()
                        + lp.top_logprobs
                            .iter()
                            .map(|t| {
                                std::mem::size_of::<TopLogprobInfo>()
                                    + t.token.capacity()
                                    + t.bytes.capacity()
                            })
                            .sum::<usize>()
                })
                .sum();
            base + text.capacity() + lp_bytes
        }
        StreamEvent::Finished { matched_stop, .. } => {
            base + matched_stop.as_ref().map_or(0, String::capacity)
        }
        StreamEvent::Error(msg) => base + msg.capacity(),
    }
}

impl PostProcStream {
    fn push_retry(&mut self, ev: StreamEvent) {
        self.retry_queue_bytes = self
            .retry_queue_bytes
            .saturating_add(estimate_event_bytes(&ev));
        self.retry_queue.push_back(ev);
    }

    fn clear_retry_queue(&mut self) {
        self.retry_queue.clear();
        self.retry_queue_bytes = 0;
    }

    fn pop_logprobs_before(&mut self, byte_limit: usize) -> Vec<TokenLogprobInfo> {
        let mut out = Vec::new();
        while let Some(&(start, _)) = self.pending_logprobs.front() {
            if start < byte_limit {
                if let Some((_, lp)) = self.pending_logprobs.pop_front() {
                    out.push(lp);
                }
            } else {
                break;
            }
        }
        out
    }

    /// Flush as many queued events as the receiver channel currently accepts.
    /// Returns `false` if the receiver closed.
    fn flush_retry_queue(&mut self) -> bool {
        while let Some(ev) = self.retry_queue.pop_front() {
            let ev_bytes = estimate_event_bytes(&ev);
            match self.tx.try_send(ev) {
                Ok(()) => {
                    self.retry_queue_bytes = self.retry_queue_bytes.saturating_sub(ev_bytes);
                }
                Err(TokioTrySendError::Full(ev)) => {
                    self.retry_queue.push_front(ev);
                    break;
                }
                Err(TokioTrySendError::Closed(_)) => {
                    self.clear_retry_queue();
                    return false;
                }
            }
        }
        true
    }

    /// Enqueue a non-terminal event without blocking other concurrent streams.
    fn push_event(&mut self, ev: StreamEvent) -> EnqueueStatus {
        if !self.flush_retry_queue() {
            return EnqueueStatus::Closed;
        }
        if self.retry_queue.is_empty() {
            match self.tx.try_send(ev) {
                Ok(()) => return EnqueueStatus::SentOrQueued,
                Err(TokioTrySendError::Closed(_)) => return EnqueueStatus::Closed,
                Err(TokioTrySendError::Full(ev)) => {
                    let ev_bytes = estimate_event_bytes(&ev);
                    if ev_bytes > MAX_RETRY_QUEUE_BYTES {
                        return EnqueueStatus::Overflowed;
                    }
                    self.push_retry(ev);
                    return EnqueueStatus::SentOrQueued;
                }
            }
        }
        let ev_bytes = estimate_event_bytes(&ev);
        if self.retry_queue.len() >= MAX_RETRY_QUEUE_EVENTS
            || self.retry_queue_bytes.saturating_add(ev_bytes) > MAX_RETRY_QUEUE_BYTES
        {
            return EnqueueStatus::Overflowed;
        }
        self.push_retry(ev);
        EnqueueStatus::SentOrQueued
    }

    /// Enqueue a terminal event (`Finished` or `Error`) guaranteeing it is NEVER silently dropped.
    /// Returns `true` if already delivered (or closed) so the stream can be removed immediately;
    /// returns `false` if it remains in `retry_queue` and should keep draining asynchronously.
    fn push_terminal(&mut self, ev: StreamEvent) -> bool {
        if !self.flush_retry_queue() {
            return true;
        }
        if self.retry_queue.is_empty() {
            match self.tx.try_send(ev) {
                Ok(()) | Err(TokioTrySendError::Closed(_)) => return true,
                Err(TokioTrySendError::Full(ev)) => {
                    self.push_retry(ev);
                }
            }
        } else {
            self.push_retry(ev);
        }
        self.draining = true;
        self.drain_deadline = Some(Instant::now() + TERMINAL_DRAIN_TIMEOUT);
        false
    }
}

fn format_token_logprob(tokenizer: &Tokenizer, raw: &LoomTokenLogprob) -> TokenLogprobInfo {
    let (token, bytes) = tokenizer.token_text_and_bytes(raw.token_id);
    let n_top = (raw.num_top_logprobs as usize).min(raw.top_logprobs.len());
    let mut top = Vec::with_capacity(n_top);
    for entry in &raw.top_logprobs[..n_top] {
        let (ttok, tbytes) = tokenizer.token_text_and_bytes(entry.token_id);
        top.push(TopLogprobInfo {
            token: ttok,
            logprob: entry.logprob,
            bytes: tbytes,
        });
    }
    TokenLogprobInfo {
        token,
        logprob: raw.logprob,
        bytes,
        top_logprobs: top,
    }
}

fn flush_all_retry_queues(
    streams: &mut HashMap<u64, PostProcStream>,
    feedback_tx: &Sender<PostProcFeedback>,
) {
    let now = Instant::now();
    let mut to_remove = Vec::new();
    for (&seq_id, st) in streams.iter_mut() {
        if st.retry_queue.is_empty() && !st.draining {
            continue;
        }
        let open = st.flush_retry_queue();
        if !open {
            to_remove.push((seq_id, !st.draining));
        } else if st.draining {
            let expired = st.drain_deadline.is_some_and(|dl| now >= dl);
            if expired && !st.retry_queue.is_empty() {
                tracing::warn!(
                    seq_id,
                    dropped_events = st.retry_queue.len(),
                    "terminal stream drain deadline expired for slow client; dropping buffered events"
                );
            }
            if st.retry_queue.is_empty() || expired {
                to_remove.push((seq_id, false));
            }
        }
    }
    for (seq_id, notify_disconnect) in to_remove {
        streams.remove(&seq_id);
        if notify_disconnect {
            let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
        }
    }
}

fn run_postproc_loop(
    tokenizer: Arc<Tokenizer>,
    rx: Receiver<PostProcMsg>,
    feedback_tx: Sender<PostProcFeedback>,
) {
    let mut streams: HashMap<u64, PostProcStream> = HashMap::new();

    loop {
        let has_pending = streams
            .values()
            .any(|st| !st.retry_queue.is_empty() || st.draining);
        let msg = if has_pending {
            match rx.recv_timeout(RETRY_FLUSH_POLL) {
                Ok(m) => m,
                Err(RecvTimeoutError::Timeout) => {
                    flush_all_retry_queues(&mut streams, &feedback_tx);
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            }
        };

        flush_all_retry_queues(&mut streams, &feedback_tx);

        match msg {
            PostProcMsg::Register {
                seq_id,
                tx,
                stop_sequences,
                skip_special_tokens,
                preserve_chat_markup,
                prompt_tokens,
            } => {
                streams.insert(
                    seq_id,
                    PostProcStream {
                        tx,
                        retry_queue: VecDeque::new(),
                        retry_queue_bytes: 0,
                        draining: false,
                        drain_deadline: None,
                        decoder: StreamingDecoder::new(),
                        stop_matcher: StopSequenceMatcher::new(stop_sequences),
                        skip_special_tokens,
                        preserve_chat_markup,
                        prompt_tokens,
                        cached_prompt_tokens: 0,
                        completion_tokens: 0,
                        matched_stop: None,
                        decoded_bytes: 0,
                        emitted_bytes: 0,
                        pending_logprobs: VecDeque::new(),
                    },
                );
            }
            PostProcMsg::Started {
                seq_id,
                cached_prompt_tokens,
            } => {
                if let Some(st) = streams.get_mut(&seq_id) {
                    if st.draining {
                        continue;
                    }
                    st.cached_prompt_tokens = cached_prompt_tokens;
                    let ev = StreamEvent::Started {
                        prompt_tokens: st.prompt_tokens,
                        cached_prompt_tokens,
                    };
                    if st.push_event(ev) != EnqueueStatus::SentOrQueued {
                        streams.remove(&seq_id);
                        let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
                    }
                }
            }
            PostProcMsg::Emit {
                seq_id,
                tokens,
                logprobs,
                finished,
            } => {
                process_postproc_emit(
                    seq_id,
                    &tokens,
                    &logprobs,
                    finished,
                    &tokenizer,
                    &mut streams,
                    &feedback_tx,
                );
            }
            PostProcMsg::Error { seq_id, message } => {
                let done = if let Some(st) = streams.get_mut(&seq_id) {
                    st.push_terminal(StreamEvent::Error(message))
                } else {
                    false
                };
                if done {
                    streams.remove(&seq_id);
                }
            }
            PostProcMsg::Cancel { seq_id } => {
                streams.remove(&seq_id);
            }
            PostProcMsg::Shutdown => {
                break;
            }
        }
    }

    // Flush active streams on graceful shutdown.
    let mut pending: Vec<PostProcStream> = Vec::new();
    for (_, mut st) in streams.drain() {
        let done = if st.draining {
            !st.flush_retry_queue() || st.retry_queue.is_empty()
        } else {
            let matched_stop = st.matched_stop.take();
            let ev = StreamEvent::Finished {
                reason: FinishReason::Cancelled,
                prompt_tokens: st.prompt_tokens,
                cached_prompt_tokens: st.cached_prompt_tokens,
                completion_tokens: st.completion_tokens,
                matched_stop,
            };
            st.push_terminal(ev)
        };
        if !done && !st.retry_queue.is_empty() {
            pending.push(st);
        }
    }
    if !pending.is_empty() {
        let deadline = Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
        while !pending.is_empty() && Instant::now() < deadline {
            thread::sleep(RETRY_FLUSH_POLL);
            pending.retain_mut(|st| st.flush_retry_queue() && !st.retry_queue.is_empty());
        }
    }
}

fn process_postproc_emit(
    seq_id: u64,
    tokens: &[i32],
    logprobs: &[LoomTokenLogprob],
    finished: Option<FinishReason>,
    tokenizer: &Tokenizer,
    streams: &mut HashMap<u64, PostProcStream>,
    feedback_tx: &Sender<PostProcFeedback>,
) {
    let Some(stream) = streams.get_mut(&seq_id) else {
        return;
    };
    if stream.draining {
        return;
    }

    let dialect = tokenizer.dialect();
    let mut final_reason = finished;
    let mut abort_status: Option<EnqueueStatus> = None;
    let mut stop_matched_now = false;

    for (idx, &tok) in tokens.iter().enumerate() {
        stream.completion_tokens += 1;
        let tok_byte_start = stream.decoded_bytes;
        if let Some(raw_lp) = logprobs.get(idx) {
            stream
                .pending_logprobs
                .push_back((tok_byte_start, format_token_logprob(tokenizer, raw_lp)));
        }
        if tok < 0 {
            continue;
        }
        let keep_special = stream.preserve_chat_markup
            && tokenizer
                .added_token_info(tok as u32)
                .is_some_and(|(content, is_special)| {
                    is_special && dialect.is_preserved_markup_token(content)
                });
        let decoded = stream.decoder.push_token(
            tokenizer,
            tok as u32,
            stream.skip_special_tokens && !keep_special,
        );
        if decoded.is_empty() {
            continue;
        }
        stream.decoded_bytes += decoded.len();
        match stream.stop_matcher.push_text(&decoded) {
            StopCheck::Continue(safe) => {
                if !safe.is_empty() {
                    stream.emitted_bytes += safe.len();
                    let lps = stream.pop_logprobs_before(stream.emitted_bytes);
                    let status = stream.push_event(StreamEvent::Delta {
                        text: safe,
                        logprobs: lps,
                    });
                    if status != EnqueueStatus::SentOrQueued {
                        abort_status = Some(status);
                        break;
                    }
                }
            }
            StopCheck::Matched {
                emit_before_stop,
                matched_stop,
            } => {
                let stop_pos = stream.emitted_bytes + emit_before_stop.len();
                let lps = stream.pop_logprobs_before(stop_pos);
                stream.emitted_bytes = stop_pos;
                stream.pending_logprobs.clear();
                if !emit_before_stop.is_empty() || !lps.is_empty() {
                    let status = stream.push_event(StreamEvent::Delta {
                        text: emit_before_stop,
                        logprobs: lps,
                    });
                    if status != EnqueueStatus::SentOrQueued {
                        abort_status = Some(status);
                        break;
                    }
                }
                stream.matched_stop = Some(matched_stop);
                final_reason = Some(FinishReason::Stop);
                stop_matched_now = true;
                break;
            }
        }
    }

    match abort_status {
        Some(EnqueueStatus::Closed) => {
            streams.remove(&seq_id);
            let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
            return;
        }
        Some(EnqueueStatus::Overflowed) => {
            stream.clear_retry_queue();
            let done = stream.push_terminal(StreamEvent::Error(
                "slow client backpressure: stream event buffer exceeded".to_string(),
            ));
            if done {
                streams.remove(&seq_id);
            }
            let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
            return;
        }
        _ => {}
    }

    if let Some(mut reason) = final_reason {
        let mut flush_matched_stop = false;
        let mut tail = if stop_matched_now {
            String::new()
        } else {
            stream.decoder.flush()
        };
        if !tail.is_empty() {
            stream.decoded_bytes += tail.len();
            match stream.stop_matcher.push_text(&tail) {
                StopCheck::Continue(s) => tail = s,
                StopCheck::Matched {
                    emit_before_stop,
                    matched_stop,
                } => {
                    if stream.matched_stop.is_none() {
                        stream.matched_stop = Some(matched_stop);
                    }
                    reason = FinishReason::Stop;
                    flush_matched_stop = true;
                    tail = emit_before_stop;
                }
            }
        }
        let mut rem = tail;
        if !stop_matched_now && !flush_matched_stop {
            rem.push_str(&stream.stop_matcher.flush());
        }
        let rem_lps = if stop_matched_now {
            stream.pending_logprobs.clear();
            Vec::new()
        } else if flush_matched_stop {
            let stop_pos = stream.emitted_bytes + rem.len();
            let lps = stream.pop_logprobs_before(stop_pos);
            stream.pending_logprobs.clear();
            lps
        } else {
            stream
                .pending_logprobs
                .drain(..)
                .map(|(_, lp)| lp)
                .collect()
        };
        if !rem.is_empty() || !rem_lps.is_empty() {
            let status = stream.push_event(StreamEvent::Delta {
                text: rem,
                logprobs: rem_lps,
            });
            if status == EnqueueStatus::Overflowed {
                stream.clear_retry_queue();
                let done = stream.push_terminal(StreamEvent::Error(
                    "slow client backpressure: stream event buffer exceeded".to_string(),
                ));
                if done {
                    streams.remove(&seq_id);
                }
                let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
                return;
            }
            if status == EnqueueStatus::Closed {
                streams.remove(&seq_id);
                let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
                return;
            }
        }
        let finished_ev = StreamEvent::Finished {
            reason,
            prompt_tokens: stream.prompt_tokens,
            cached_prompt_tokens: stream.cached_prompt_tokens,
            completion_tokens: stream.completion_tokens,
            matched_stop: stream.matched_stop.take(),
        };
        let delivered_now = stream.push_terminal(finished_ev);
        if delivered_now {
            streams.remove(&seq_id);
        }
        if stop_matched_now {
            let _ = feedback_tx.send(PostProcFeedback::StopMatched { seq_id });
        }
    }
}

// Dedicated Engine Worker Thread (`loom-engine-worker`)

/// Spawn the dedicated engine worker thread plus its async output post-processor thread.
/// `LoomEngine::init` runs inside `loom-engine-worker` so GPU context affinity lives on one thread.
/// A zero `idle_timeout_secs` keeps the engine loaded for the entire process lifetime.
pub fn spawn_engine_worker(
    init_cfg: EngineInitConfig,
    tokenizer: Arc<Tokenizer>,
    cli_draft_k: Option<u32>,
    prefill_chunk_size: usize,
    idle_timeout_secs: u64,
) -> Result<(WorkerHandle, JoinHandle<()>), LoomError> {
    let dummy_weights = init_cfg.dummy_weights;
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCmd>();
    let (init_tx, init_rx) = mpsc::channel::<
        Result<
            (
                LoomModelCapabilities,
                LoomEffectiveConfig,
                LoomVisionConfig,
                u32,
            ),
            LoomError,
        >,
    >();
    let tok_worker = Arc::clone(&tokenizer);
    let alive = Arc::new(AtomicBool::new(false));
    let alive_worker = Arc::clone(&alive);
    let cached_metrics = Arc::new(RwLock::new(WorkerSnapshot::default()));
    let cached_metrics_worker = Arc::clone(&cached_metrics);

    let join = thread::Builder::new()
        .name("loom-engine-worker".to_string())
        .spawn(move || {
            struct AliveDropGuard(Arc<AtomicBool>);
            impl Drop for AliveDropGuard {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _alive_guard = AliveDropGuard(Arc::clone(&alive_worker));

            #[cfg(test)]
            let _test_engine_guard = {
                test_engine_mutex()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            };

            let started = Instant::now();
            let mut engine = match LoomEngine::init(init_cfg.clone()) {
                Ok(e) => e,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            };
            let caps = engine.capabilities();
            let effective_cfg = match engine.effective_config() {
                Ok(cfg) => cfg,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    engine.shutdown();
                    return;
                }
            };
            let vision_cfg = match engine.vision_config() {
                Ok(cfg) => cfg,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    engine.shutdown();
                    return;
                }
            };

            let (postproc_tx, postproc_rx) =
                mpsc::sync_channel::<PostProcMsg>(POSTPROC_RING_CAPACITY);
            let (feedback_tx, feedback_rx) = mpsc::channel::<PostProcFeedback>();
            let tok_post = Arc::clone(&tok_worker);
            let postproc_join = match thread::Builder::new()
                .name("loom-output-postproc".to_string())
                .spawn(move || run_postproc_loop(tok_post, postproc_rx, feedback_tx))
            {
                Ok(h) => h,
                Err(err) => {
                    let _ = init_tx.send(Err(LoomError::new(
                        LoomStatus::ErrIo,
                        format!("failed to spawn post-processor thread: {err}"),
                    )));
                    engine.shutdown();
                    return;
                }
            };

            let max_active = (caps.max_active_seqs as usize).max(1);
            let effective_max_k = match cli_draft_k {
                Some(k) => k.min(caps.max_draft_k),
                None => caps.max_draft_k,
            };

            let mut scheduler = Scheduler::with_default_draft_k(
                max_active,
                prefill_chunk_size.max(1),
                effective_max_k,
                effective_max_k,
            );
            refresh_cached_metrics(&mut engine, &scheduler, &cached_metrics_worker);

            {
                let mut snapshot = cached_metrics_worker.write().unwrap_or_else(|e| e.into_inner());
                snapshot.residency.idle_timeout_secs = idle_timeout_secs;
                snapshot.loaded(started);
            }
            let mut slot = ModelSlot {
                live: Some(engine),
                config: init_cfg,
                caps,
                effective: effective_cfg,
                vision_cfg,
                timeout: Duration::from_secs(idle_timeout_secs),
                pending: VecDeque::new(),
            };
            alive_worker.store(true, Ordering::Release);
            let _ = init_tx.send(Ok((caps, effective_cfg, vision_cfg, effective_max_k)));

            run_worker_loop(
                &mut slot,
                &mut scheduler,
                &tok_worker,
                &cmd_rx,
                &postproc_tx,
                &feedback_rx,
                &cached_metrics_worker,
            );

            // Graceful cleanup: flush postproc, release remaining sequences, and shut down engine explicitly.
            let _ = postproc_tx.send(PostProcMsg::Shutdown);
            drop(postproc_tx);
            if postproc_join.join().is_err() {
                tracing::error!("post-processor thread panicked during shutdown");
            }

            scheduler.cancel_all();
            if let Some(mut engine) = slot.live {
                for rel in scheduler.drain_releases() {
                    if let Err(err) = engine.release_seq(rel.seq_id, PrefixRetention::Drop) {
                        tracing::warn!(seq_id = rel.seq_id, error = %err, "release_seq failed during shutdown");
                    }
                }
                engine.shutdown();
            }
        })
        .map_err(|e| {
            LoomError::new(
                LoomStatus::ErrIo,
                format!("failed to spawn engine worker thread: {e}"),
            )
        })?;

    let (caps, effective_cfg, vision_cfg, effective_draft_k) = init_rx
        .recv()
        .map_err(|_| LoomError::new(LoomStatus::ErrIo, "engine worker exited before init"))??;

    Ok((
        WorkerHandle {
            tx: cmd_tx,
            queued_and_pending: Arc::new(AtomicUsize::new(0)),
            max_pending_submits: MAX_PENDING_SUBMITS,
            caps,
            effective_cfg,
            vision_cfg,
            effective_draft_k,
            tokenizer,
            dummy_weights,
            alive,
            cached_metrics,
        },
        join,
    ))
}

fn refresh_cached_metrics(
    engine: &mut LoomEngine,
    scheduler: &Scheduler,
    cached_metrics: &Arc<RwLock<WorkerSnapshot>>,
) {
    let telemetry = engine.telemetry();
    let mut snapshot = cached_metrics.write().unwrap_or_else(|e| e.into_inner());
    snapshot.update_telemetry(telemetry);
    snapshot.stats = scheduler.stats();
}

fn advance_constrained_tokens(
    dec: &mut JsonConstrainedDecoder,
    tokenizer: &Tokenizer,
    tokens: &[i32],
) -> Result<(), i32> {
    for &tok in tokens {
        if !dec.advance_token(tokenizer, tok) {
            return Err(tok);
        }
    }
    Ok(())
}

fn drain_postproc_feedback(
    feedback_rx: &Receiver<PostProcFeedback>,
    scheduler: &mut Scheduler,
    constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>,
) {
    while let Ok(fb) = feedback_rx.try_recv() {
        match fb {
            PostProcFeedback::StopMatched { seq_id } => {
                scheduler.finish_stop_sequence(seq_id);
                constrained_decoders.remove(&seq_id);
            }
            PostProcFeedback::Disconnected { seq_id } => {
                scheduler.cancel(seq_id);
                constrained_decoders.remove(&seq_id);
            }
        }
    }
}

fn handle_cmd(
    cmd: EngineCmd,
    scheduler: &mut Scheduler,
    tokenizer: &Tokenizer,
    postproc_tx: &SyncSender<PostProcMsg>,
    constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>,
) -> bool {
    match cmd {
        EngineCmd::Submit {
            params,
            skip_special_tokens,
            preserve_chat_markup,
            compiled_schema,
            allow_thinking_prefix,
            reply,
        } => {
            let mut params = *params;
            let prompt_tokens = params.prompt_tokens.len();
            let stop_sequences = params.stop_sequences.clone();
            if compiled_schema.is_some() {
                params.draft_k_override = Some(0);
            }
            let seq_id = match scheduler.submit(params) {
                Ok(id) => id,
                Err(err) => {
                    tracing::warn!(error = %err, "rejected submission at scheduler boundary");
                    let _ = reply.send(Err(WorkerError::InvalidRequest(err.to_string())));
                    return false;
                }
            };
            if let Some(schema) = compiled_schema {
                let vocab = tokenizer.schema_vocab_index();
                constrained_decoders.insert(
                    seq_id,
                    JsonConstrainedDecoder::new(vocab, schema, allow_thinking_prefix),
                );
            }
            let (ev_tx, ev_rx) = tokio_mpsc::channel(STREAM_EVENT_CHANNEL_CAPACITY);
            if postproc_tx
                .send(PostProcMsg::Register {
                    seq_id,
                    tx: ev_tx,
                    stop_sequences,
                    skip_special_tokens,
                    preserve_chat_markup,
                    prompt_tokens,
                })
                .is_err()
            {
                tracing::error!(
                    "post-processor thread exited unexpectedly; stopping engine worker"
                );
                scheduler.cancel(seq_id);
                constrained_decoders.remove(&seq_id);
                return true;
            }
            if reply
                .send(Ok(SubmitReply {
                    seq_id,
                    events: ev_rx,
                }))
                .is_err()
            {
                // HTTP caller dropped before receiving SubmitReply; reclaim immediately.
                scheduler.cancel(seq_id);
                constrained_decoders.remove(&seq_id);
                if postproc_tx.send(PostProcMsg::Cancel { seq_id }).is_err() {
                    tracing::error!(
                        "post-processor thread exited unexpectedly; stopping engine worker"
                    );
                    return true;
                }
            }
            false
        }
        EngineCmd::Cancel { seq_id } => {
            scheduler.cancel(seq_id);
            constrained_decoders.remove(&seq_id);
            if postproc_tx.send(PostProcMsg::Cancel { seq_id }).is_err() {
                tracing::error!(
                    "post-processor thread exited unexpectedly; stopping engine worker"
                );
                return true;
            }
            false
        }
        EngineCmd::Shutdown => true,
    }
}

fn run_worker_loop(
    slot: &mut ModelSlot,
    scheduler: &mut Scheduler,
    tokenizer: &Tokenizer,
    cmd_rx: &Receiver<EngineCmd>,
    postproc_tx: &SyncSender<PostProcMsg>,
    feedback_rx: &Receiver<PostProcFeedback>,
    cached_metrics: &Arc<RwLock<WorkerSnapshot>>,
) {
    let mut constrained_decoders: HashMap<u64, JsonConstrainedDecoder> = HashMap::new();
    let max_ctx_len = slot.caps.max_context_len;
    loop {
        let Some(engine) = slot.live.as_mut() else {
            return;
        };
        drain_postproc_feedback(feedback_rx, scheduler, &mut constrained_decoders);

        for rel in scheduler.drain_releases() {
            let retention = if rel.keep_as_prefix {
                PrefixRetention::Keep
            } else {
                PrefixRetention::Drop
            };
            if let Err(err) = engine.release_seq(rel.seq_id, retention) {
                tracing::warn!(seq_id = rel.seq_id, error = %err, "engine.release_seq failed");
            }
            constrained_decoders.remove(&rel.seq_id);
        }

        if scheduler.active_count() == 0 && scheduler.queued_count() == 0 {
            refresh_cached_metrics(engine, scheduler, cached_metrics);
            let Some(cmd) = slot.wait_for_submit(cmd_rx, postproc_tx, cached_metrics) else {
                return;
            };
            if handle_cmd(
                cmd,
                scheduler,
                tokenizer,
                postproc_tx,
                &mut constrained_decoders,
            ) {
                return;
            }
        }

        let Some(engine) = slot.live.as_mut() else {
            return;
        };
        while let Some(cmd) = slot.pending.pop_front().or_else(|| cmd_rx.try_recv().ok()) {
            if handle_cmd(
                cmd,
                scheduler,
                tokenizer,
                postproc_tx,
                &mut constrained_decoders,
            ) {
                return;
            }
        }
        drain_postproc_feedback(feedback_rx, scheduler, &mut constrained_decoders);
        for rel in scheduler.drain_releases() {
            let retention = if rel.keep_as_prefix {
                PrefixRetention::Keep
            } else {
                PrefixRetention::Drop
            };
            if let Err(err) = engine.release_seq(rel.seq_id, retention) {
                tracing::warn!(seq_id = rel.seq_id, error = %err, "engine.release_seq failed");
            }
            constrained_decoders.remove(&rel.seq_id);
        }

        while let Some(admitted) = scheduler.admit_next_pending() {
            let has_images = !admitted.images.is_empty();
            match engine.create_seq(admitted.seq_id, &admitted.prefix_hashes) {
                Ok(matched) => {
                    scheduler.mark_created(admitted.seq_id);
                    if has_images {
                        // Drain pending commands/disconnects right before running ViT encode
                        // so a recently cancelled sequence skips vision work completely.
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            if handle_cmd(
                                cmd,
                                scheduler,
                                tokenizer,
                                postproc_tx,
                                &mut constrained_decoders,
                            ) {
                                return;
                            }
                        }
                        drain_postproc_feedback(feedback_rx, scheduler, &mut constrained_decoders);
                        if !matches!(
                            scheduler.state(admitted.seq_id),
                            Some(RequestState::Prefilling { .. })
                        ) {
                            break;
                        }
                        let image_refs: Vec<ImageInputRef<'_>> = admitted
                            .images
                            .iter()
                            .map(|img| ImageInputRef {
                                rgb_bytes: img.rgb_bytes.as_slice(),
                                width: img.width,
                                height: img.height,
                                token_offset: img.token_offset,
                                num_tokens: img.num_tokens,
                            })
                            .collect();
                        if let Err(err) = engine.set_seq_images(admitted.seq_id, &image_refs) {
                            scheduler.fail_seq(admitted.seq_id);
                            constrained_decoders.remove(&admitted.seq_id);
                            if postproc_tx
                                .send(PostProcMsg::Error {
                                    seq_id: admitted.seq_id,
                                    message: err.to_string(),
                                })
                                .is_err()
                            {
                                tracing::error!(
                                    "post-processor thread exited unexpectedly; stopping engine worker"
                                );
                                return;
                            }
                            break;
                        }
                    }
                    let applied = scheduler.apply_matched_prefix(admitted.seq_id, matched);
                    if postproc_tx
                        .send(PostProcMsg::Started {
                            seq_id: admitted.seq_id,
                            cached_prompt_tokens: applied,
                        })
                        .is_err()
                    {
                        tracing::error!(
                            "post-processor thread exited unexpectedly; stopping engine worker"
                        );
                        return;
                    }
                    // Yield after admitting one multimodal request so active decode streams and
                    // cancellation handling advance before running another ViT encode.
                    if has_images {
                        break;
                    }
                }
                Err(err) => {
                    scheduler.fail_seq(admitted.seq_id);
                    constrained_decoders.remove(&admitted.seq_id);
                    if postproc_tx
                        .send(PostProcMsg::Error {
                            seq_id: admitted.seq_id,
                            message: err.to_string(),
                        })
                        .is_err()
                    {
                        tracing::error!(
                            "post-processor thread exited unexpectedly; stopping engine worker"
                        );
                        return;
                    }
                }
            }
        }

        let unified_items = scheduler.plan_unified_step();
        if unified_items.is_empty() {
            continue;
        }

        let mut ready_items = Vec::with_capacity(unified_items.len());
        for item in unified_items {
            let (seq_id, will_emit) = match &item {
                UnifiedItem::Prefill(p) => (p.seq_id, p.is_final_chunk),
                UnifiedItem::Decode(d) => (d.seq_id, true),
            };
            if will_emit {
                if let Some(dec) = constrained_decoders.get_mut(&seq_id) {
                    let mask = dec.compute_allowed_bitset();
                    if let Err(err) = engine.set_seq_logit_mask(seq_id, mask.as_deref()) {
                        scheduler.fail_seq(seq_id);
                        constrained_decoders.remove(&seq_id);
                        if postproc_tx
                            .send(PostProcMsg::Error {
                                seq_id,
                                message: format!("failed to install constrained logit mask: {err}"),
                            })
                            .is_err()
                        {
                            tracing::error!(
                                "post-processor thread exited unexpectedly; stopping engine worker"
                            );
                            return;
                        }
                        continue;
                    }
                }
            }
            ready_items.push(item);
        }
        let unified_items = ready_items;
        if unified_items.is_empty() {
            continue;
        }

        let decode_tok_holders: Vec<[i32; 1]> = unified_items
            .iter()
            .map(|it| match it {
                UnifiedItem::Decode(d) => [d.last_token],
                UnifiedItem::Prefill(_) => [0],
            })
            .collect();
        let effective_draft_ks: Vec<u32> = unified_items
            .iter()
            .map(|it| match it {
                UnifiedItem::Prefill(_) => 0,
                UnifiedItem::Decode(d) => {
                    if constrained_decoders.contains_key(&d.seq_id) {
                        0
                    } else {
                        let rem_ctx = max_ctx_len.saturating_sub(d.pos_offset).saturating_sub(1);
                        d.draft_k.min(rem_ctx)
                    }
                }
            })
            .collect();
        let ffi_inputs: Vec<UnifiedSeqInput<'_>> = unified_items
            .iter()
            .enumerate()
            .map(|(idx, it)| match it {
                UnifiedItem::Prefill(p) => UnifiedSeqInput {
                    seq_id: p.seq_id,
                    tokens: p.tokens.as_slice(),
                    pos_offset: p.pos_offset,
                    draft_k: 0,
                    is_prefill_chunk: true,
                    emit_next_token: p.is_final_chunk,
                    sampling: p.sampling,
                },
                UnifiedItem::Decode(d) => UnifiedSeqInput {
                    seq_id: d.seq_id,
                    tokens: decode_tok_holders[idx].as_slice(),
                    pos_offset: d.pos_offset,
                    draft_k: effective_draft_ks[idx],
                    is_prefill_chunk: false,
                    emit_next_token: true,
                    sampling: d.sampling,
                },
            })
            .collect();

        let commit_unified_item =
            |item: &UnifiedItem,
             actual_draft_k: u32,
             out: UnifiedSeqOutput,
             is_batched_non_spec: bool,
             scheduler: &mut Scheduler,
             tokenizer: &Tokenizer,
             postproc_tx: &SyncSender<PostProcMsg>,
             constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>|
             -> bool {
                let outcome = match item {
                    UnifiedItem::Prefill(p) => {
                        let first_tok = if p.is_final_chunk {
                            out.tokens.first().copied()
                        } else {
                            None
                        };
                        scheduler.on_prefill_complete(p.seq_id, p.tokens.len(), first_tok)
                    }
                    UnifiedItem::Decode(d) => {
                        if out.tokens.is_empty() {
                            scheduler.fail_seq(d.seq_id);
                            constrained_decoders.remove(&d.seq_id);
                            return postproc_tx
                                .send(PostProcMsg::Error {
                                    seq_id: d.seq_id,
                                    message: "engine returned empty decode output".to_string(),
                                })
                                .is_ok();
                        }
                        scheduler.on_decode_complete_with_spec(
                            d.seq_id,
                            &out.tokens,
                            actual_draft_k,
                            is_batched_non_spec,
                        )
                    }
                };
                if let Some(outcome) = outcome {
                    if outcome.finished == Some(FinishReason::Error) {
                        constrained_decoders.remove(&outcome.seq_id);
                        return postproc_tx
                            .send(PostProcMsg::Error {
                                seq_id: outcome.seq_id,
                                message: "engine returned no token for final prefill chunk"
                                    .to_string(),
                            })
                            .is_ok();
                    }
                    let emitted_len = outcome.emitted_tokens.len();
                    if let Some(dec) = constrained_decoders.get_mut(&outcome.seq_id) {
                        if let Err(bad_tok) =
                            advance_constrained_tokens(dec, tokenizer, &outcome.emitted_tokens)
                        {
                            scheduler.fail_seq(outcome.seq_id);
                            constrained_decoders.remove(&outcome.seq_id);
                            return postproc_tx
                                .send(PostProcMsg::Error {
                                    seq_id: outcome.seq_id,
                                    message: format!(
                                        "constrained decoder rejected emitted token {bad_tok}"
                                    ),
                                })
                                .is_ok();
                        }
                    }
                    if outcome.finished.is_some() {
                        constrained_decoders.remove(&outcome.seq_id);
                    }
                    let mut trimmed_lps = out.logprobs;
                    if trimmed_lps.len() > emitted_len {
                        trimmed_lps.truncate(emitted_len);
                    }
                    return postproc_tx
                        .send(PostProcMsg::Emit {
                            seq_id: outcome.seq_id,
                            tokens: outcome.emitted_tokens,
                            logprobs: trimmed_lps,
                            finished: outcome.finished,
                        })
                        .is_ok();
                }
                true
            };

        match engine.step_unified(&ffi_inputs) {
            Ok(outputs) => {
                let decode_count = unified_items
                    .iter()
                    .filter(|it| matches!(it, UnifiedItem::Decode(_)))
                    .count();
                let all_decodes_single = decode_count >= 2
                    && unified_items
                        .iter()
                        .zip(outputs.iter())
                        .all(|(it, acc)| match it {
                            UnifiedItem::Decode(_) => acc.tokens.len() <= 1,
                            UnifiedItem::Prefill(_) => true,
                        });
                for ((item, &actual_dk), seq_out) in unified_items
                    .iter()
                    .zip(effective_draft_ks.iter())
                    .zip(outputs)
                {
                    if !commit_unified_item(
                        item,
                        actual_dk,
                        seq_out,
                        all_decodes_single,
                        scheduler,
                        tokenizer,
                        postproc_tx,
                        &mut constrained_decoders,
                    ) {
                        tracing::error!(
                            "post-processor thread exited unexpectedly; stopping engine worker"
                        );
                        return;
                    }
                }
            }
            Err(partial) => {
                tracing::warn!(
                    error = %partial.err,
                    batch_size = unified_items.len(),
                    "unified batch step failed"
                );
                if unified_items.len() <= 1 {
                    for item in &unified_items {
                        let sid = match item {
                            UnifiedItem::Prefill(p) => p.seq_id,
                            UnifiedItem::Decode(d) => d.seq_id,
                        };
                        scheduler.fail_seq(sid);
                        constrained_decoders.remove(&sid);
                        if postproc_tx
                            .send(PostProcMsg::Error {
                                seq_id: sid,
                                message: partial.err.to_string(),
                            })
                            .is_err()
                        {
                            tracing::error!(
                                "post-processor thread exited unexpectedly; stopping engine worker"
                            );
                            return;
                        }
                    }
                } else {
                    let isolated = isolate_unified_batch_failure(
                        &partial.completed,
                        &partial.err,
                        unified_items.len(),
                        |idx| {
                            let mut out = engine
                                .step_unified(std::slice::from_ref(&ffi_inputs[idx]))
                                .map_err(|e| e.err)?;
                            out.pop().ok_or_else(|| {
                                LoomError::new(
                                    LoomStatus::ErrInternal,
                                    "engine returned empty output vector for retried slice",
                                )
                            })
                        },
                    );
                    for ((item, &actual_dk), outcome) in unified_items
                        .iter()
                        .zip(effective_draft_ks.iter())
                        .zip(isolated)
                    {
                        let sid = match item {
                            UnifiedItem::Prefill(p) => p.seq_id,
                            UnifiedItem::Decode(d) => d.seq_id,
                        };
                        match outcome {
                            IsolatedItemOutcome::Succeeded(seq_out) => {
                                if !commit_unified_item(
                                    item,
                                    actual_dk,
                                    seq_out,
                                    false,
                                    scheduler,
                                    tokenizer,
                                    postproc_tx,
                                    &mut constrained_decoders,
                                ) {
                                    tracing::error!("post-processor thread exited unexpectedly; stopping engine worker");
                                    return;
                                }
                            }
                            IsolatedItemOutcome::Failed(msg) => {
                                scheduler.fail_seq(sid);
                                constrained_decoders.remove(&sid);
                                if postproc_tx
                                    .send(PostProcMsg::Error {
                                        seq_id: sid,
                                        message: msg,
                                    })
                                    .is_err()
                                {
                                    tracing::error!("post-processor thread exited unexpectedly; stopping engine worker");
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }

        refresh_cached_metrics(engine, scheduler, cached_metrics);
    }
}

#[derive(Debug, Clone)]
enum IsolatedItemOutcome {
    Succeeded(UnifiedSeqOutput),
    Failed(String),
}

fn isolate_unified_batch_failure<F>(
    completed: &[Option<UnifiedSeqOutput>],
    batch_err: &LoomError,
    num_items: usize,
    mut retry_single: F,
) -> Vec<IsolatedItemOutcome>
where
    F: FnMut(usize) -> Result<UnifiedSeqOutput, LoomError>,
{
    let mut outcomes = Vec::with_capacity(num_items);
    let any_completed = completed.iter().any(|c| c.is_some());
    // Per `loom.h`, slices commit in batch index order `0..num_seqs-1`: on `LOOM_ERR_SEQ_CORRUPT`
    // (or `LOOM_ERR_CUDA` after partial commits), the first uncommitted (`None`) item is the
    // failing/poisoned slice and must NOT be retried; subsequent slices remain pre-commit and are
    // retried individually (failing cleanly if the engine also poisoned them).
    let fail_first_none_directly = batch_err.is(LoomStatus::ErrSeqCorrupt)
        || (any_completed && batch_err.is(LoomStatus::ErrCuda));
    let mut failed_culprit = false;

    for idx in 0..num_items {
        if let Some(accepted) = completed.get(idx).and_then(|c| c.as_ref()) {
            outcomes.push(IsolatedItemOutcome::Succeeded(accepted.clone()));
            continue;
        }
        if fail_first_none_directly && !failed_culprit {
            failed_culprit = true;
            outcomes.push(IsolatedItemOutcome::Failed(batch_err.to_string()));
            continue;
        }
        match retry_single(idx) {
            Ok(accepted) => outcomes.push(IsolatedItemOutcome::Succeeded(accepted)),
            Err(seq_err) => outcomes.push(IsolatedItemOutcome::Failed(seq_err.to_string())),
        }
    }
    outcomes
}

#[cfg(test)]
fn test_engine_mutex() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    &LOCK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq_out(toks: Vec<i32>) -> UnifiedSeqOutput {
        UnifiedSeqOutput {
            tokens: toks,
            logprobs: Vec::new(),
        }
    }

    #[test]
    fn partial_batch_failure_preserves_completed_and_never_retries_seq_corrupt() {
        let completed = vec![None, None, None, None];
        let mut retried = Vec::new();
        let oom = LoomError::new(LoomStatus::ErrOomVram, "vram full");
        let outcomes = isolate_unified_batch_failure(&completed, &oom, 4, |idx| {
            retried.push(idx);
            if idx == 2 {
                Err(LoomError::new(LoomStatus::ErrOomVram, "vram full"))
            } else {
                Ok(seq_out(vec![100 + idx as i32]))
            }
        });
        assert_eq!(retried, vec![0, 1, 2, 3]);
        assert!(matches!(&outcomes[0], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![100]));
        assert!(matches!(&outcomes[2], IsolatedItemOutcome::Failed(s) if s.contains("OOM_VRAM")));

        let corrupt = LoomError::new(LoomStatus::ErrSeqCorrupt, "state poisoned");
        let mut retried_corrupt = Vec::new();
        let outcomes2 = isolate_unified_batch_failure(
            &[Some(seq_out(vec![42])), None, None],
            &corrupt,
            3,
            |idx| {
                retried_corrupt.push(idx);
                Ok(seq_out(vec![1]))
            },
        );
        // Item 0 already committed; item 1 is the failing/poisoned culprit and is never retried;
        // item 2 remained pre-commit and is retried individually.
        assert_eq!(retried_corrupt, vec![2]);
        assert!(matches!(&outcomes2[0], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![42]));
        assert!(matches!(&outcomes2[1], IsolatedItemOutcome::Failed(_)));
        assert!(matches!(&outcomes2[2], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![1]));
    }

    #[test]
    fn slow_client_receives_all_deltas_and_terminal_finished_event() {
        let tok = Arc::new(Tokenizer::dummy());
        let (post_tx, post_rx) = mpsc::sync_channel::<PostProcMsg>(64);
        let (fb_tx, _fb_rx) = mpsc::channel::<PostProcFeedback>();
        let join = thread::spawn(move || run_postproc_loop(tok, post_rx, fb_tx));

        // Use a tiny channel capacity (2) to force backpressure into retry_queue.
        let (ev_tx, mut ev_rx) = tokio_mpsc::channel(2);
        post_tx
            .send(PostProcMsg::Register {
                seq_id: 7,
                tx: ev_tx,
                stop_sequences: Vec::new(),
                skip_special_tokens: true,
                preserve_chat_markup: false,
                prompt_tokens: 4,
            })
            .unwrap();
        post_tx
            .send(PostProcMsg::Started {
                seq_id: 7,
                cached_prompt_tokens: 0,
            })
            .unwrap();
        // Send 20 single-byte ASCII tokens + Finished while receiver has NOT read yet.
        let tokens: Vec<i32> = b"hello world from loom".iter().map(|&b| b as i32).collect();
        post_tx
            .send(PostProcMsg::Emit {
                seq_id: 7,
                tokens,
                logprobs: Vec::new(),
                finished: Some(FinishReason::Stop),
            })
            .unwrap();

        // Give postproc time to hit channel Full and buffer in retry_queue.
        thread::sleep(Duration::from_millis(30));

        // Drain from receiver slowly and verify all deltas and Finished arrive intact.
        let mut text = String::new();
        let mut saw_finished = false;
        while let Some(ev) = ev_rx.blocking_recv() {
            match ev {
                StreamEvent::Delta { text: t, .. } => text.push_str(&t),
                StreamEvent::Finished {
                    reason,
                    completion_tokens,
                    ..
                } => {
                    assert_eq!(reason, FinishReason::Stop);
                    assert_eq!(completion_tokens, 21);
                    saw_finished = true;
                    break;
                }
                StreamEvent::Started { .. } => {}
                StreamEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(
            saw_finished,
            "slow client must receive StreamEvent::Finished"
        );
        assert_eq!(text, "hello world from loom");

        let _ = post_tx.send(PostProcMsg::Shutdown);
        let _ = join.join();
    }

    #[test]
    fn async_postproc_stop_sequence_has_zero_extra_token_leak() {
        let tok = Arc::new(Tokenizer::dummy());
        let (tx, rx) = mpsc::sync_channel::<PostProcMsg>(16);
        let (fb_tx, fb_rx) = mpsc::channel::<PostProcFeedback>();
        let t_post = thread::spawn({
            let tok = Arc::clone(&tok);
            move || run_postproc_loop(tok, rx, fb_tx)
        });

        let (ev_tx, mut ev_rx) = tokio_mpsc::channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 7,
            tx: ev_tx,
            stop_sequences: vec!["END".to_string()],
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 4,
        })
        .unwrap();
        tx.send(PostProcMsg::Started {
            seq_id: 7,
            cached_prompt_tokens: 0,
        })
        .unwrap();

        let step_n: Vec<i32> = b"hiEND".iter().map(|&b| b as i32).collect();
        let step_n1: Vec<i32> = b"EXTRA".iter().map(|&b| b as i32).collect();
        tx.send(PostProcMsg::Emit {
            seq_id: 7,
            tokens: step_n,
            logprobs: Vec::new(),
            finished: None,
        })
        .unwrap();
        tx.send(PostProcMsg::Emit {
            seq_id: 7,
            tokens: step_n1,
            logprobs: Vec::new(),
            finished: Some(FinishReason::Length),
        })
        .unwrap();
        tx.send(PostProcMsg::Shutdown).unwrap();
        t_post.join().unwrap();

        let mut text = String::new();
        let mut saw_finished = false;
        let mut matched_stop = None;
        while let Some(ev) = ev_rx.blocking_recv() {
            match ev {
                StreamEvent::Delta { text: d, .. } => text.push_str(&d),
                StreamEvent::Finished {
                    reason,
                    matched_stop: ms,
                    ..
                } => {
                    assert_eq!(reason, FinishReason::Stop);
                    matched_stop = ms;
                    saw_finished = true;
                }
                _ => {}
            }
        }
        assert!(saw_finished);
        assert_eq!(
            text, "hi",
            "Step N+1 'EXTRA' must never leak past stop match"
        );
        assert_eq!(matched_stop.as_deref(), Some("END"));
        assert!(matches!(
            fb_rx.try_recv(),
            Ok(PostProcFeedback::StopMatched { seq_id: 7 })
        ));
    }

    #[test]
    fn async_postproc_client_disconnect_sends_cancel_feedback() {
        let tok = Arc::new(Tokenizer::dummy());
        let (tx, rx) = mpsc::sync_channel::<PostProcMsg>(16);
        let (fb_tx, fb_rx) = mpsc::channel::<PostProcFeedback>();
        let t_post = thread::spawn({
            let tok = Arc::clone(&tok);
            move || run_postproc_loop(tok, rx, fb_tx)
        });

        let (ev_tx, ev_rx) = tokio_mpsc::channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 9,
            tx: ev_tx,
            stop_sequences: Vec::new(),
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 2,
        })
        .unwrap();
        drop(ev_rx);

        tx.send(PostProcMsg::Emit {
            seq_id: 9,
            tokens: vec![b'A' as i32, b'B' as i32],
            logprobs: Vec::new(),
            finished: None,
        })
        .unwrap();
        tx.send(PostProcMsg::Shutdown).unwrap();
        t_post.join().unwrap();

        assert!(matches!(
            fb_rx.try_recv(),
            Ok(PostProcFeedback::Disconnected { seq_id: 9 })
        ));
    }

    #[test]
    fn async_postproc_stop_sequence_does_not_leak_logprobs_and_upgrades_flush_stop() {
        let tok = Arc::new(Tokenizer::dummy());
        let (tx, rx) = mpsc::sync_channel::<PostProcMsg>(16);
        let (fb_tx, fb_rx) = mpsc::channel::<PostProcFeedback>();
        let t_post = thread::spawn({
            let tok = Arc::clone(&tok);
            move || run_postproc_loop(tok, rx, fb_tx)
        });

        let make_lp = |tok_id: i32| LoomTokenLogprob {
            token_id: tok_id,
            logprob: -0.25,
            num_top_logprobs: 0,
            ..LoomTokenLogprob::default()
        };

        // Case 1: stop sequence stripped from both text and logprobs.
        let (ev_tx1, mut ev_rx1) = tokio_mpsc::channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 21,
            tx: ev_tx1,
            stop_sequences: vec!["3.".to_string()],
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 2,
        })
        .unwrap();
        let toks1: Vec<i32> = b"1.\n2.\n3.".iter().map(|&b| b as i32).collect();
        let lps1: Vec<LoomTokenLogprob> = toks1.iter().map(|&t| make_lp(t)).collect();
        tx.send(PostProcMsg::Emit {
            seq_id: 21,
            tokens: toks1,
            logprobs: lps1,
            finished: None,
        })
        .unwrap();

        // Case 2: stop match landing on exact same step as max_tokens upgrades Length -> Stop.
        let (ev_tx2, mut ev_rx2) = tokio_mpsc::channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 22,
            tx: ev_tx2,
            stop_sequences: vec!["END".to_string()],
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 2,
        })
        .unwrap();
        let toks2: Vec<i32> = b"okEND".iter().map(|&b| b as i32).collect();
        let lps2: Vec<LoomTokenLogprob> = toks2.iter().map(|&t| make_lp(t)).collect();
        tx.send(PostProcMsg::Emit {
            seq_id: 22,
            tokens: toks2,
            logprobs: lps2,
            finished: Some(FinishReason::Length),
        })
        .unwrap();

        tx.send(PostProcMsg::Shutdown).unwrap();
        t_post.join().unwrap();

        let mut text1 = String::new();
        let mut lp_text1 = String::new();
        let mut reason1 = None;
        while let Some(ev) = ev_rx1.blocking_recv() {
            match ev {
                StreamEvent::Delta { text, logprobs } => {
                    text1.push_str(&text);
                    for lp in logprobs {
                        lp_text1.push_str(&lp.token);
                    }
                }
                StreamEvent::Finished { reason, .. } => reason1 = Some(reason),
                _ => {}
            }
        }
        assert_eq!(text1, "1.\n2.\n");
        assert_eq!(
            lp_text1, "1.\n2.\n",
            "stripped stop sequence '3.' must NEVER leak into logprobs"
        );
        assert_eq!(reason1, Some(FinishReason::Stop));

        let mut text2 = String::new();
        let mut lp_text2 = String::new();
        let mut reason2 = None;
        while let Some(ev) = ev_rx2.blocking_recv() {
            match ev {
                StreamEvent::Delta { text, logprobs } => {
                    text2.push_str(&text);
                    for lp in logprobs {
                        lp_text2.push_str(&lp.token);
                    }
                }
                StreamEvent::Finished { reason, .. } => reason2 = Some(reason),
                _ => {}
            }
        }
        assert_eq!(text2, "ok");
        assert_eq!(lp_text2, "ok");
        assert_eq!(reason2, Some(FinishReason::Stop));
        assert!(fb_rx.try_recv().is_ok());
    }

    #[test]
    fn slow_client_bounded_queue_overflow_cancels_without_stalling_healthy_stream() {
        let tok = Arc::new(Tokenizer::dummy());
        let (tx, rx) = mpsc::sync_channel::<PostProcMsg>(64);
        let (fb_tx, fb_rx) = mpsc::channel::<PostProcFeedback>();
        let t_post = thread::spawn({
            let tok = Arc::clone(&tok);
            move || run_postproc_loop(tok, rx, fb_tx)
        });

        // Slow stream 77 never reads from its tiny channel (capacity 2).
        let (slow_tx, mut slow_rx) = tokio_mpsc::channel(2);
        // Healthy stream 88 reads normally and must never be stalled by stream 77.
        let (fast_tx, mut fast_rx) = tokio_mpsc::channel(16);

        tx.send(PostProcMsg::Register {
            seq_id: 77,
            tx: slow_tx,
            stop_sequences: Vec::new(),
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 4,
        })
        .unwrap();
        tx.send(PostProcMsg::Register {
            seq_id: 88,
            tx: fast_tx,
            stop_sequences: Vec::new(),
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 4,
        })
        .unwrap();

        // Push more events than channel (2) + MAX_RETRY_QUEUE_EVENTS (128) to trigger overflow.
        let flood: Vec<i32> = vec![b'X' as i32; MAX_RETRY_QUEUE_EVENTS + 16];
        tx.send(PostProcMsg::Emit {
            seq_id: 77,
            tokens: flood,
            logprobs: Vec::new(),
            finished: None,
        })
        .unwrap();
        tx.send(PostProcMsg::Emit {
            seq_id: 88,
            tokens: b"fast".iter().map(|&b| b as i32).collect(),
            logprobs: Vec::new(),
            finished: Some(FinishReason::Stop),
        })
        .unwrap();

        // Healthy stream completes promptly while slow stream is still untouched.
        let mut fast_text = String::new();
        let mut fast_done = false;
        while let Some(ev) = fast_rx.blocking_recv() {
            match ev {
                StreamEvent::Delta { text, .. } => fast_text.push_str(&text),
                StreamEvent::Finished { reason, .. } => {
                    assert_eq!(reason, FinishReason::Stop);
                    fast_done = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(fast_done);
        assert_eq!(fast_text, "fast");

        // Slow stream overflow MUST emit Disconnected cancel feedback to the engine worker.
        let fb = fb_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("disconnect feedback for overflowed slow stream");
        assert!(matches!(fb, PostProcFeedback::Disconnected { seq_id: 77 }));

        // Draining slow_rx eventually observes the terminal StreamEvent::Error.
        let mut saw_error = false;
        while let Some(ev) = slow_rx.blocking_recv() {
            if let StreamEvent::Error(msg) = ev {
                assert!(msg.contains("backpressure"), "msg={msg}");
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "overflowed slow stream must receive Error event");

        let _ = tx.send(PostProcMsg::Shutdown);
        t_post.join().unwrap();
    }

    #[test]
    fn constrained_advance_rejects_disallowed_token_instead_of_ignoring() {
        let tok = Tokenizer::dummy();
        let raw: serde_json::Value = serde_json::from_str(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        )
        .expect("valid json");
        let schema =
            Arc::new(loom_tokenizer::CompiledSchema::compile(&raw, true).expect("valid schema"));
        let mut dec = JsonConstrainedDecoder::new(tok.schema_vocab_index(), schema, false);
        assert_eq!(
            advance_constrained_tokens(&mut dec, &tok, &[b'{' as i32]),
            Ok(())
        );
        let bad = b'z' as i32;
        assert_eq!(advance_constrained_tokens(&mut dec, &tok, &[bad]), Err(bad));
    }

    #[test]
    fn idle_worker_survives_missing_config_then_reloads_and_shuts_down_asleep() {
        let path = std::env::temp_dir().join(format!(
            "loom-idle-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, "[engine]\n").unwrap();
        let init = EngineInitConfig {
            config_toml_path: Some(path.to_string_lossy().into_owned()),
            ..EngineInitConfig::dummy(2)
        };
        let (worker, join) =
            spawn_engine_worker(init, Arc::new(Tokenizer::dummy()), Some(0), 64, 1).unwrap();
        let wait_for_sleep = || {
            let started = Instant::now();
            while worker.residency().model_state != ModelState::Unloaded {
                assert!(started.elapsed() < Duration::from_secs(10));
                worker.cancel(u64::MAX);
                assert!(worker.metrics().is_ok());
                thread::sleep(Duration::from_millis(25));
            }
        };
        wait_for_sleep();
        std::fs::remove_file(&path).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let submit = || worker.submit(RequestParams::new(vec![1, 2, 3], 2), true);
        assert!(matches!(
            rt.block_on(submit()),
            Err(WorkerError::ReloadFailed)
        ));
        assert!(worker.is_alive());
        assert_eq!(worker.residency().model_state, ModelState::LoadFailed);
        assert_eq!(worker.residency().load_count, 1);

        std::fs::write(&path, "[engine]\n").unwrap();
        let mut reply = rt.block_on(submit()).unwrap();
        let mut finished = false;
        while let Some(event) = reply.events.blocking_recv() {
            if matches!(event, StreamEvent::Finished { .. }) {
                finished = true;
                break;
            }
        }
        assert!(finished);
        assert_eq!(worker.residency().load_count, 2);
        wait_for_sleep();
        assert_eq!(worker.cached_metrics().1.total_completed, 1);
        worker.shutdown();
        join.join().unwrap();
        assert!(!worker.is_alive());
        assert_eq!(worker.residency().load_count, 2);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn worker_end_to_end_structured_json_and_logprobs_on_dummy_engine() {
        let tok = Arc::new(Tokenizer::dummy());
        let init = EngineInitConfig {
            dummy_weights: true,
            max_layers_override: Some(2),
            ..EngineInitConfig::default()
        };
        let (handle, join) = spawn_engine_worker(init, Arc::clone(&tok), Some(0), 64, 0)
            .expect("spawn dummy worker");

        let schema_json: serde_json::Value = serde_json::from_str(
            r#"{
              "type": "object",
              "properties": {
                "ok": {"type": "boolean"},
                "n": {"type": "integer"}
              },
              "required": ["ok", "n"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();
        let compiled =
            CompiledSchema::from_response_format(&loom_tokenizer::ResponseFormat::JsonSchema {
                name: "test".to_string(),
                schema: schema_json,
                strict: true,
            })
            .unwrap()
            .unwrap();

        let mut params = RequestParams::new(vec![1, 2, 3, 4], 32);
        params.sampling.temperature = 0.0;
        params.sampling.return_logprobs = true;
        params.sampling.top_logprobs = 2;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (generated, lp_count, finished_reason) = rt.block_on(async {
            let mut reply = handle
                .submit_chat_structured(params, Some(compiled), false)
                .await
                .expect("submit");
            let mut text = String::new();
            let mut lps = 0usize;
            let mut fin = None;
            while let Some(ev) = reply.events.recv().await {
                match ev {
                    StreamEvent::Delta { text: d, logprobs } => {
                        text.push_str(&d);
                        lps += logprobs.len();
                    }
                    StreamEvent::Finished { reason, .. } => {
                        fin = Some(reason);
                        break;
                    }
                    StreamEvent::Started { .. } => {}
                    StreamEvent::Error(e) => panic!("unexpected worker error: {e}"),
                }
            }
            (text, lps, fin)
        });

        assert!(
            matches!(
                finished_reason,
                Some(FinishReason::Stop | FinishReason::Length)
            ),
            "finished_reason={finished_reason:?}"
        );
        assert!(lp_count > 0, "expected non-empty token logprobs");
        if finished_reason == Some(FinishReason::Stop) {
            let parsed: serde_json::Value =
                serde_json::from_str(&generated).expect("schema-constrained valid JSON");
            assert!(parsed.get("ok").and_then(|v| v.as_bool()).is_some());
            assert!(parsed.get("n").and_then(|v| v.as_i64()).is_some());
        } else {
            assert!(generated.starts_with('{'), "generated={generated:?}");
        }

        handle.shutdown();
        join.join().unwrap();
    }

    #[test]
    fn unified_queue_cap_enforces_limit_across_channel_and_scheduler_and_releases_on_admit_and_cancel(
    ) {
        let (handle, _cmd_rx) =
            WorkerHandle::mock_for_test_with_limits(LoomVisionConfig::default(), 2);
        let mut sched = Scheduler::new(1, 64, 0);

        let p1 = handle.try_acquire_queue_slot().expect("slot 1");
        let p2 = handle.try_acquire_queue_slot().expect("slot 2");
        assert_eq!(handle.pending_queue_len(), 2);
        assert_eq!(
            handle.try_acquire_queue_slot().unwrap_err(),
            WorkerError::Overloaded
        );

        let mut req1 = RequestParams::new(vec![1, 2], 4);
        req1.queue_permit = Some(p1);
        let mut req2 = RequestParams::new(vec![3, 4], 4);
        req2.queue_permit = Some(p2);

        let seq1 = sched.submit(req1).expect("submit seq1");
        let seq2 = sched.submit(req2).expect("submit seq2");
        // Permits remain held while entries wait inside Scheduler queue -> 3rd submit still rejected!
        assert_eq!(handle.pending_queue_len(), 2);
        assert_eq!(
            handle.try_acquire_queue_slot().unwrap_err(),
            WorkerError::Overloaded
        );

        // Admitting seq1 releases its queue slot immediately.
        let admitted = sched.admit_next_pending().expect("admit seq1");
        assert_eq!(admitted.seq_id, seq1);
        assert_eq!(handle.pending_queue_len(), 1);

        // Cancelling queued seq2 releases its queue slot immediately.
        sched.cancel(seq2);
        assert_eq!(handle.pending_queue_len(), 0);
        assert!(handle.try_acquire_queue_slot().is_ok());
    }
}
