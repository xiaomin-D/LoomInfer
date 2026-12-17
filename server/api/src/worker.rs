//! Dedicated Engine Worker Thread + Decoupled Async Output Post-Processor Thread.
//!
//! - `loom-engine-worker` owns `LoomEngine`, `Scheduler`, and active per-sequence
//!   `JsonConstrainedDecoder` instances exclusively (single-thread CUDA affinity).
//! - `loom-output-postproc` runs concurrently on a separate lightweight OS thread
//!   fed by a bounded `mpsc::sync_channel` ring (`64` slots), handling BPE UTF-8
//!   `StreamingDecoder`, `StopSequenceMatcher`, OpenAI `logprobs` token formatting,
//!   and `StreamEvent` delivery so `loom-engine-worker` can immediately launch
//!   GPU Step `N+1` right after FFI returns token IDs.
//! - Stop-sequence matches and client disconnects flow back over an unbounded
//!   feedback channel (provably deadlock-free, zero extra-token leak).

use loom_ffi::{
    EngineInitConfig, LoomEffectiveConfig, LoomEngine, LoomError, LoomModelCapabilities,
    LoomTelemetrySnapshot, LoomTokenLogprob, SamplingParams, UnifiedSeqInput, UnifiedSeqOutput,
};
use loom_scheduler::{
    FinishReason, RequestParams, Scheduler, SchedulerStats, StopCheck, StopSequenceMatcher,
    UnifiedItem,
};
use loom_tokenizer::{CompiledSchema, JsonConstrainedDecoder, StreamingDecoder, Tokenizer};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

const POSTPROC_RING_CAPACITY: usize = 64;
const STREAM_EVENT_CHANNEL_CAPACITY: usize = 256;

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
    pub events: Receiver<StreamEvent>,
}

pub enum EngineCmd {
    Submit {
        params: RequestParams,
        skip_special_tokens: bool,
        preserve_chat_markup: bool,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
        reply: Sender<SubmitReply>,
    },
    Cancel {
        seq_id: u64,
    },
    GetMetrics {
        reply: Sender<(LoomTelemetrySnapshot, SchedulerStats)>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: Sender<EngineCmd>,
    caps: LoomModelCapabilities,
    effective_cfg: LoomEffectiveConfig,
    tokenizer: Arc<Tokenizer>,
    dummy_weights: bool,
    alive: Arc<AtomicBool>,
    cached_metrics: Arc<Mutex<(LoomTelemetrySnapshot, SchedulerStats)>>,
}

impl WorkerHandle {
    pub fn capabilities(&self) -> LoomModelCapabilities {
        self.caps
    }

    pub fn effective_config(&self) -> LoomEffectiveConfig {
        self.effective_cfg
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
    pub fn mark_dead_for_test(&self) {
        self.alive.store(false, Ordering::Release);
    }

    pub fn submit(
        &self,
        params: RequestParams,
        skip_special_tokens: bool,
    ) -> Result<SubmitReply, String> {
        self.submit_with_options(params, skip_special_tokens, false, None, false)
    }

    pub fn submit_chat_structured(
        &self,
        params: RequestParams,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
    ) -> Result<SubmitReply, String> {
        self.submit_with_options(params, true, true, compiled_schema, allow_thinking_prefix)
    }

    fn submit_with_options(
        &self,
        params: RequestParams,
        skip_special_tokens: bool,
        preserve_chat_markup: bool,
        compiled_schema: Option<Arc<CompiledSchema>>,
        allow_thinking_prefix: bool,
    ) -> Result<SubmitReply, String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(EngineCmd::Submit {
                params,
                skip_special_tokens,
                preserve_chat_markup,
                compiled_schema,
                allow_thinking_prefix,
                reply: reply_tx,
            })
            .map_err(|_| "engine worker shut down".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "engine worker closed before accepting request".to_string())
    }

    pub fn cancel(&self, seq_id: u64) {
        let _ = self.tx.send(EngineCmd::Cancel { seq_id });
    }

    pub fn metrics(&self) -> Result<(LoomTelemetrySnapshot, SchedulerStats), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(EngineCmd::GetMetrics { reply: reply_tx })
            .map_err(|_| "engine worker shut down".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "engine worker closed before returning metrics".to_string())
    }

    /// Lock-only snapshot of the latest engine telemetry & scheduler stats updated after each
    /// step (never blocks behind an in-flight GPU prefill/decode step on per-request logging!).
    pub fn cached_metrics(&self) -> (LoomTelemetrySnapshot, SchedulerStats) {
        self.cached_metrics
            .lock()
            .map(|g| *g)
            .unwrap_or_else(|e| *e.into_inner())
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(EngineCmd::Shutdown);
    }
}

/* ============================================================================
 * Async Output Post-Processor Thread (`loom-output-postproc`)
 * ============================================================================ */

enum PostProcMsg {
    Register {
        seq_id: u64,
        tx: SyncSender<StreamEvent>,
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

struct PostProcStream {
    tx: SyncSender<StreamEvent>,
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
    /// `(decoded_byte_start, logprob_info)` aligned to `stop_matcher` emission boundaries so
    /// held-back stop-sequence tokens are NEVER leaked into `logprobs.content` on stop match.
    pending_logprobs: VecDeque<(usize, TokenLogprobInfo)>,
}

impl PostProcStream {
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

fn try_send_stream_event(tx: &SyncSender<StreamEvent>, ev: StreamEvent) -> bool {
    match tx.try_send(ev) {
        Ok(()) => true,
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
    }
}

fn run_postproc_loop(
    tokenizer: Arc<Tokenizer>,
    rx: Receiver<PostProcMsg>,
    feedback_tx: Sender<PostProcFeedback>,
) {
    let mut streams: HashMap<u64, PostProcStream> = HashMap::new();

    while let Ok(msg) = rx.recv() {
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
                    st.cached_prompt_tokens = cached_prompt_tokens;
                    if !try_send_stream_event(
                        &st.tx,
                        StreamEvent::Started {
                            prompt_tokens: st.prompt_tokens,
                            cached_prompt_tokens,
                        },
                    ) {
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
                if let Some(st) = streams.remove(&seq_id) {
                    let _ = try_send_stream_event(&st.tx, StreamEvent::Error(message));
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

    // Flush any remaining streams on graceful shutdown.
    for (_, st) in streams.drain() {
        let _ = try_send_stream_event(
            &st.tx,
            StreamEvent::Finished {
                reason: FinishReason::Cancelled,
                prompt_tokens: st.prompt_tokens,
                cached_prompt_tokens: st.cached_prompt_tokens,
                completion_tokens: st.completion_tokens,
                matched_stop: st.matched_stop,
            },
        );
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
        // Already terminated (e.g. StopMatched or Disconnected on previous step):
        // silently drop any in-flight step N+1 tokens -> ZERO extra-token leak!
        return;
    };

    let mut final_reason = finished;
    let mut disconnected = false;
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
                    is_special && is_preserved_chat_markup_token(content)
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
                    if !try_send_stream_event(
                        &stream.tx,
                        StreamEvent::Delta {
                            text: safe,
                            logprobs: lps,
                        },
                    ) {
                        disconnected = true;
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
                    let _ = try_send_stream_event(
                        &stream.tx,
                        StreamEvent::Delta {
                            text: emit_before_stop,
                            logprobs: lps,
                        },
                    );
                }
                stream.matched_stop = Some(matched_stop);
                final_reason = Some(FinishReason::Stop);
                stop_matched_now = true;
                break;
            }
        }
    }

    if disconnected {
        streams.remove(&seq_id);
        let _ = feedback_tx.send(PostProcFeedback::Disconnected { seq_id });
        return;
    }

    // If non-empty logprobs accumulated during a partial UTF-8 sequence and no finish yet,
    // keep them pending until the next decoded char or final flush.
    if let Some(mut reason) = final_reason {
        let mut flush_matched_stop = false;
        let mut tail = if stop_matched_now {
            // Stream already stopped on a matched stop sequence; do not flush trailing bytes past stop.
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
            let _ = try_send_stream_event(
                &stream.tx,
                StreamEvent::Delta {
                    text: rem,
                    logprobs: rem_lps,
                },
            );
        }
        let _ = try_send_stream_event(
            &stream.tx,
            StreamEvent::Finished {
                reason,
                prompt_tokens: stream.prompt_tokens,
                cached_prompt_tokens: stream.cached_prompt_tokens,
                completion_tokens: stream.completion_tokens,
                matched_stop: stream.matched_stop.take(),
            },
        );
        streams.remove(&seq_id);
        if stop_matched_now {
            let _ = feedback_tx.send(PostProcFeedback::StopMatched { seq_id });
        }
    }
}

/* ============================================================================
 * Dedicated Engine Worker Thread (`loom-engine-worker`)
 * ============================================================================ */

/// Spawn the dedicated engine worker thread plus its async output post-processor thread.
/// `LoomEngine::init` runs inside `loom-engine-worker` so CUDA context affinity lives on one thread.
pub fn spawn_engine_worker(
    init_cfg: EngineInitConfig,
    tokenizer: Arc<Tokenizer>,
    cli_draft_k: Option<u32>,
    prefill_chunk_size: usize,
) -> Result<(WorkerHandle, JoinHandle<()>), LoomError> {
    let dummy_weights = init_cfg.dummy_weights;
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCmd>();
    let (init_tx, init_rx) =
        mpsc::channel::<Result<(LoomModelCapabilities, LoomEffectiveConfig), LoomError>>();
    let tok_worker = Arc::clone(&tokenizer);
    let alive = Arc::new(AtomicBool::new(false));
    let alive_worker = Arc::clone(&alive);
    let cached_metrics = Arc::new(Mutex::new((
        LoomTelemetrySnapshot::default(),
        SchedulerStats::default(),
    )));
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

            let mut engine = match LoomEngine::init(init_cfg) {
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
                    eprintln!(
                        "[loom-server] warning: failed to query effective engine config ({err}); \
                         falling back to defaults for /system"
                    );
                    LoomEffectiveConfig::default()
                }
            };

            // Spawn decoupled async output post-processor thread!
            let (postproc_tx, postproc_rx) =
                mpsc::sync_channel::<PostProcMsg>(POSTPROC_RING_CAPACITY);
            let (feedback_tx, feedback_rx) = mpsc::channel::<PostProcFeedback>();
            let tok_post = Arc::clone(&tok_worker);
            let postproc_join = match thread::Builder::new()
                .name("loom-output-postproc".to_string())
                .spawn(move || run_postproc_loop(tok_post, postproc_rx, feedback_tx))
            {
                Ok(h) => h,
                Err(_) => {
                    let _ = init_tx.send(Err(LoomError::Io));
                    drop(engine);
                    return;
                }
            };

            alive_worker.store(true, Ordering::Release);
            let _ = init_tx.send(Ok((caps, effective_cfg)));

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
            let mut constrained_decoders: HashMap<u64, JsonConstrainedDecoder> = HashMap::new();

            if let Ok(mut g) = cached_metrics_worker.lock() {
                *g = (engine.telemetry().unwrap_or_default(), scheduler.stats());
            }

            run_worker_loop(
                &mut engine,
                &mut scheduler,
                &tok_worker,
                &cmd_rx,
                &postproc_tx,
                &feedback_rx,
                &mut constrained_decoders,
                &cached_metrics_worker,
            );

            // Graceful cleanup: flush postproc, cancel & release every remaining sequence before drop.
            let _ = postproc_tx.send(PostProcMsg::Shutdown);
            drop(postproc_tx);
            let _ = postproc_join.join();

            scheduler.cancel_all();
            constrained_decoders.clear();
            for rel in scheduler.drain_releases() {
                let _ = engine.release_seq(rel.seq_id, false);
            }
            drop(engine);
        })
        .map_err(|_| LoomError::Io)?;

    let (caps, effective_cfg) = init_rx.recv().map_err(|_| LoomError::Io)??;

    Ok((
        WorkerHandle {
            tx: cmd_tx,
            caps,
            effective_cfg,
            tokenizer,
            dummy_weights,
            alive,
            cached_metrics,
        },
        join,
    ))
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
    engine: &LoomEngine,
    scheduler: &mut Scheduler,
    tokenizer: &Tokenizer,
    postproc_tx: &SyncSender<PostProcMsg>,
    constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>,
) -> bool {
    match cmd {
        EngineCmd::Submit {
            mut params,
            skip_special_tokens,
            preserve_chat_markup,
            compiled_schema,
            allow_thinking_prefix,
            reply,
        } => {
            let prompt_tokens = params.prompt_tokens.len();
            let stop_sequences = params.stop_sequences.clone();
            // When structured JSON-Schema constraint is active, force draft_k = 0 ONLY for this
            // sequence while keeping unconstrained sequences in the same batch at full spec speed!
            if compiled_schema.is_some() {
                params.draft_k_override = Some(0);
            }
            let seq_id = scheduler.submit(params);
            if let Some(schema) = compiled_schema {
                let vocab = tokenizer.schema_vocab_index();
                constrained_decoders.insert(
                    seq_id,
                    JsonConstrainedDecoder::new(vocab, schema, allow_thinking_prefix),
                );
            }
            let (ev_tx, ev_rx) = mpsc::sync_channel(STREAM_EVENT_CHANNEL_CAPACITY);
            let _ = postproc_tx.send(PostProcMsg::Register {
                seq_id,
                tx: ev_tx,
                stop_sequences,
                skip_special_tokens,
                preserve_chat_markup,
                prompt_tokens,
            });
            let _ = reply.send(SubmitReply {
                seq_id,
                events: ev_rx,
            });
            false
        }
        EngineCmd::Cancel { seq_id } => {
            scheduler.cancel(seq_id);
            constrained_decoders.remove(&seq_id);
            let _ = postproc_tx.send(PostProcMsg::Cancel { seq_id });
            false
        }
        EngineCmd::GetMetrics { reply } => {
            let telem = engine.telemetry().unwrap_or_default();
            let stats = scheduler.stats();
            let _ = reply.send((telem, stats));
            false
        }
        EngineCmd::Shutdown => true,
    }
}

fn is_preserved_chat_markup_token(s: &str) -> bool {
    matches!(
        s,
        "<think>"
            | "</think>"
            | "<think:opensource>"
            | "</think:opensource>"
            | "<|thought|>"
            | "<|/thought|>"
            | "<tool_call>"
            | "</tool_call>"
            | "<tool_calls:opensource>"
            | "</tool_calls:opensource>"
            | "<tool_call:opensource>"
            | "</tool_call:opensource>"
    ) || s.contains("DSML")
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    engine: &mut LoomEngine,
    scheduler: &mut Scheduler,
    tokenizer: &Tokenizer,
    cmd_rx: &Receiver<EngineCmd>,
    postproc_tx: &SyncSender<PostProcMsg>,
    feedback_rx: &Receiver<PostProcFeedback>,
    constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>,
    cached_metrics: &Arc<Mutex<(LoomTelemetrySnapshot, SchedulerStats)>>,
) {
    let max_ctx_len = engine.capabilities().max_context_len;
    loop {
        // 1. Drain async feedback from loom-output-postproc (StopMatched / Disconnected) immediately!
        drain_postproc_feedback(feedback_rx, scheduler, constrained_decoders);

        // 2. Drain any already-queued KV releases first.
        for rel in scheduler.drain_releases() {
            let _ = engine.release_seq(rel.seq_id, rel.keep_as_prefix);
            constrained_decoders.remove(&rel.seq_id);
        }

        // 3. If completely idle, block on cmd_rx (0% CPU idle!).
        if scheduler.active_count() == 0 && scheduler.queued_count() == 0 {
            match cmd_rx.recv() {
                Ok(cmd) => {
                    if handle_cmd(
                        cmd,
                        engine,
                        scheduler,
                        tokenizer,
                        postproc_tx,
                        constrained_decoders,
                    ) {
                        return;
                    }
                }
                Err(_) => return,
            }
        }

        // 4. Non-blocking drain of all newly arrived commands & feedback before stepping the GPU.
        while let Ok(cmd) = cmd_rx.try_recv() {
            if handle_cmd(
                cmd,
                engine,
                scheduler,
                tokenizer,
                postproc_tx,
                constrained_decoders,
            ) {
                return;
            }
        }
        drain_postproc_feedback(feedback_rx, scheduler, constrained_decoders);
        for rel in scheduler.drain_releases() {
            let _ = engine.release_seq(rel.seq_id, rel.keep_as_prefix);
            constrained_decoders.remove(&rel.seq_id);
        }

        // 5. Admit queued requests into engine KV state up to max_active_seqs.
        for admitted in scheduler.admit_pending() {
            match engine.create_seq(admitted.seq_id, &admitted.prefix_hashes) {
                Ok(matched) => {
                    let applied = scheduler.apply_matched_prefix(admitted.seq_id, matched);
                    let _ = postproc_tx.send(PostProcMsg::Started {
                        seq_id: admitted.seq_id,
                        cached_prompt_tokens: applied,
                    });
                }
                Err(err) => {
                    scheduler.fail_seq(admitted.seq_id);
                    constrained_decoders.remove(&admitted.seq_id);
                    let _ = postproc_tx.send(PostProcMsg::Error {
                        seq_id: admitted.seq_id,
                        message: err.to_string(),
                    });
                }
            }
        }

        // 6. Plan one vLLM V1-style unified step (mixed Prefill chunks + active Decode/SpecVerify!).
        let unified_items = scheduler.plan_unified_step();
        if unified_items.is_empty() {
            continue;
        }

        // 7. Install per-sequence structured JSON logit masks ONLY for constrained sequences about to emit!
        //    NEVER silently discard a logit-mask error: fail that sequence immediately rather than
        //    generating unconstrained/stale-masked tokens!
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
                        let _ = postproc_tx.send(PostProcMsg::Error {
                            seq_id,
                            message: format!("failed to install constrained logit mask: {err}"),
                        });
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
                    sampling: SamplingParams::new(p.temperature, p.top_p, p.top_k, p.seed)
                        .with_penalties(
                            p.min_p,
                            p.repetition_penalty,
                            p.frequency_penalty,
                            p.presence_penalty,
                        )
                        .with_logprobs(p.return_logprobs, p.top_logprobs),
                },
                UnifiedItem::Decode(d) => UnifiedSeqInput {
                    seq_id: d.seq_id,
                    tokens: decode_tok_holders[idx].as_slice(),
                    pos_offset: d.pos_offset,
                    draft_k: effective_draft_ks[idx],
                    is_prefill_chunk: false,
                    emit_next_token: true,
                    sampling: SamplingParams::new(d.temperature, d.top_p, d.top_k, d.seed)
                        .with_penalties(
                            d.min_p,
                            d.repetition_penalty,
                            d.frequency_penalty,
                            d.presence_penalty,
                        )
                        .with_logprobs(d.return_logprobs, d.top_logprobs),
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
             constrained_decoders: &mut HashMap<u64, JsonConstrainedDecoder>| {
                let outcome = match item {
                    UnifiedItem::Prefill(p) => {
                        let first_tok = out.tokens.first().copied().unwrap_or(0);
                        scheduler.on_prefill_complete(p.seq_id, p.tokens.len(), first_tok)
                    }
                    UnifiedItem::Decode(d) => scheduler.on_decode_complete_with_spec(
                        d.seq_id,
                        &out.tokens,
                        actual_draft_k,
                        is_batched_non_spec,
                    ),
                };
                if let Some(outcome) = outcome {
                    let emitted_len = outcome.emitted_tokens.len();
                    if let Some(dec) = constrained_decoders.get_mut(&outcome.seq_id) {
                        if let Err(bad_tok) =
                            advance_constrained_tokens(dec, tokenizer, &outcome.emitted_tokens)
                        {
                            scheduler.fail_seq(outcome.seq_id);
                            constrained_decoders.remove(&outcome.seq_id);
                            let _ = postproc_tx.send(PostProcMsg::Error {
                                seq_id: outcome.seq_id,
                                message: format!(
                                    "constrained decoder rejected emitted token {bad_tok}"
                                ),
                            });
                            return;
                        }
                    }
                    if outcome.finished.is_some() {
                        constrained_decoders.remove(&outcome.seq_id);
                    }
                    let mut trimmed_lps = out.logprobs;
                    if trimmed_lps.len() > emitted_len {
                        trimmed_lps.truncate(emitted_len);
                    }
                    // Hand off token IDs + raw logprobs to loom-output-postproc and return immediately
                    // so the GPU worker can launch Step N+1 while CPU detokenization overlaps!
                    let _ = postproc_tx.send(PostProcMsg::Emit {
                        seq_id: outcome.seq_id,
                        tokens: outcome.emitted_tokens,
                        logprobs: trimmed_lps,
                        finished: outcome.finished,
                    });
                }
            };

        // 8. Run FFI GPU step (zero logprob allocation when no item requests logprobs!).
        match engine.step_unified_partial_ex(&ffi_inputs) {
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
                    commit_unified_item(
                        item,
                        actual_dk,
                        seq_out,
                        all_decodes_single,
                        scheduler,
                        tokenizer,
                        postproc_tx,
                        constrained_decoders,
                    );
                }
            }
            Err(partial) => {
                if unified_items.len() <= 1 {
                    for item in &unified_items {
                        let sid = match item {
                            UnifiedItem::Prefill(p) => p.seq_id,
                            UnifiedItem::Decode(d) => d.seq_id,
                        };
                        scheduler.fail_seq(sid);
                        constrained_decoders.remove(&sid);
                        let _ = postproc_tx.send(PostProcMsg::Error {
                            seq_id: sid,
                            message: partial.err.to_string(),
                        });
                    }
                } else {
                    let isolated = isolate_unified_batch_failure(
                        &partial.completed,
                        &partial.err,
                        unified_items.len(),
                        |idx| {
                            engine
                                .step_unified_partial_ex(std::slice::from_ref(&ffi_inputs[idx]))
                                .map(|mut out| out.pop().unwrap_or_default())
                                .map_err(|e| e.err)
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
                                commit_unified_item(
                                    item,
                                    actual_dk,
                                    seq_out,
                                    false,
                                    scheduler,
                                    tokenizer,
                                    postproc_tx,
                                    constrained_decoders,
                                );
                            }
                            IsolatedItemOutcome::Failed(msg) => {
                                scheduler.fail_seq(sid);
                                constrained_decoders.remove(&sid);
                                let _ = postproc_tx.send(PostProcMsg::Error {
                                    seq_id: sid,
                                    message: msg,
                                });
                            }
                        }
                    }
                }
            }
        }
        // Refresh lock-only cached metrics snapshot right after each step so HTTP request logging
        // never blocks behind the next GPU step!
        if let Ok(mut g) = cached_metrics.lock() {
            *g = (engine.telemetry().unwrap_or_default(), scheduler.stats());
        }
    }
}

#[derive(Debug, Clone)]
enum IsolatedItemOutcome {
    Succeeded(UnifiedSeqOutput),
    Failed(String),
}

/// Fault-isolate a failed multi-sequence unified step without double-advancing already-completed
/// sequences or mis-attributing an out-of-order batch failure (e.g. Qwen4 `run_batched_decode_v2`
/// OOM on sequence #5) to innocent sequence `idx == 0`.
fn isolate_unified_batch_failure<F>(
    completed: &[Option<UnifiedSeqOutput>],
    batch_err: &loom_ffi::LoomError,
    num_items: usize,
    mut retry_single: F,
) -> Vec<IsolatedItemOutcome>
where
    F: FnMut(usize) -> Result<UnifiedSeqOutput, loom_ffi::LoomError>,
{
    let mut outcomes = Vec::with_capacity(num_items);
    let any_completed = completed.iter().any(|c| c.is_some());
    // LOOM_ERR_SEQ_CORRUPT is strictly NON-RETRYABLE: never retry uncompleted items that
    // may have had GPU/recurrent state partially mutated; terminate and release them immediately!
    let is_seq_corrupt = batch_err.status() == Some(loom_ffi::LoomStatus::ErrSeqCorrupt);
    let fail_first_none_directly =
        any_completed && batch_err.status() == Some(loom_ffi::LoomStatus::ErrCuda);
    let mut failed_culprit = false;

    for idx in 0..num_items {
        if let Some(accepted) = completed.get(idx).and_then(|c| c.as_ref()) {
            outcomes.push(IsolatedItemOutcome::Succeeded(accepted.clone()));
            continue;
        }
        if is_seq_corrupt {
            outcomes.push(IsolatedItemOutcome::Failed(batch_err.to_string()));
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
fn test_engine_mutex() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

#[cfg(test)]
mod tests {
    use super::*;
    use loom_ffi::LoomError;
    use loom_tokenizer::json::parse_json;
    use loom_tokenizer::ResponseFormat;

    fn seq_out(toks: Vec<i32>) -> UnifiedSeqOutput {
        UnifiedSeqOutput {
            tokens: toks,
            logprobs: Vec::new(),
        }
    }

    #[test]
    fn partial_batch_failure_with_no_completed_preserves_innocent_idx_zero() {
        let completed = vec![None, None, None, None];
        let mut retried = Vec::new();
        let outcomes = isolate_unified_batch_failure(&completed, &LoomError::OomVram, 4, |idx| {
            retried.push(idx);
            if idx == 2 {
                Err(LoomError::OomVram)
            } else {
                Ok(seq_out(vec![100 + idx as i32]))
            }
        });
        assert_eq!(retried, vec![0, 1, 2, 3]);
        assert!(matches!(&outcomes[0], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![100]));
        assert!(matches!(&outcomes[1], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![101]));
        assert!(
            matches!(outcomes[2], IsolatedItemOutcome::Failed(ref s) if s.contains("OOM_VRAM"))
        );
        assert!(matches!(&outcomes[3], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![103]));
    }

    #[test]
    fn partial_batch_failure_commits_completed_without_double_advancing() {
        let completed = vec![Some(seq_out(vec![42])), None, None];
        let mut retried = Vec::new();
        let outcomes = isolate_unified_batch_failure(&completed, &LoomError::Cuda, 3, |idx| {
            retried.push(idx);
            Ok(seq_out(vec![200 + idx as i32]))
        });
        assert_eq!(retried, vec![2]);
        assert!(matches!(&outcomes[0], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![42]));
        assert!(matches!(outcomes[1], IsolatedItemOutcome::Failed(ref s) if s.contains("CUDA")));
        assert!(matches!(&outcomes[2], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![202]));
    }

    #[test]
    fn seq_corrupt_never_retries_uncompleted_sequences() {
        let completed = vec![Some(seq_out(vec![42])), None, None];
        let mut retried = Vec::new();
        let outcomes =
            isolate_unified_batch_failure(&completed, &LoomError::SeqCorrupt, 3, |idx| {
                retried.push(idx);
                Ok(seq_out(vec![999]))
            });
        assert!(
            retried.is_empty(),
            "LOOM_ERR_SEQ_CORRUPT must NEVER retry uncompleted sequences"
        );
        assert!(matches!(&outcomes[0], IsolatedItemOutcome::Succeeded(o) if o.tokens == vec![42]));
        assert!(
            matches!(outcomes[1], IsolatedItemOutcome::Failed(ref s) if s.contains("SEQ_CORRUPT"))
        );
        assert!(
            matches!(outcomes[2], IsolatedItemOutcome::Failed(ref s) if s.contains("SEQ_CORRUPT"))
        );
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

        let (ev_tx, ev_rx) = mpsc::sync_channel(STREAM_EVENT_CHANNEL_CAPACITY);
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

        // Step N contains "hiEND" -> triggers stop match.
        // Step N+1 ("EXTRA") is ALREADY queued in the async ring before feedback arrives!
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
        while let Ok(ev) = ev_rx.recv() {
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

        let (ev_tx, ev_rx) = mpsc::sync_channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 9,
            tx: ev_tx,
            stop_sequences: Vec::new(),
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 2,
        })
        .unwrap();
        // Drop client receiver mid-stream!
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
    fn worker_end_to_end_structured_json_and_logprobs_on_dummy_engine() {
        let tok = Arc::new(Tokenizer::dummy());
        let (handle, join) =
            spawn_engine_worker(EngineInitConfig::dummy(2), Arc::clone(&tok), Some(2), 64)
                .expect("spawn dummy worker");

        let schema_json = parse_json(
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
        let compiled = CompiledSchema::from_response_format(&ResponseFormat::JsonSchema {
            name: "test".to_string(),
            schema: schema_json,
            strict: true,
        })
        .unwrap()
        .unwrap();

        let mut params = RequestParams::new(vec![10, 11, 12], 64);
        params.eos_token_ids = tok.stop_token_ids();
        params.return_logprobs = true;
        params.top_logprobs = 3;

        let reply = handle
            .submit_chat_structured(params, Some(compiled), false)
            .expect("submit structured");

        let mut text = String::new();
        let mut all_lps = Vec::new();
        let mut finish_reason = None;
        for ev in reply.events {
            match ev {
                StreamEvent::Delta { text: t, logprobs } => {
                    text.push_str(&t);
                    all_lps.extend(logprobs);
                }
                StreamEvent::Finished { reason, .. } => {
                    finish_reason = Some(reason);
                    break;
                }
                StreamEvent::Error(e) => panic!("unexpected worker error: {e}"),
                StreamEvent::Started { .. } => {}
            }
        }

        assert_eq!(finish_reason, Some(FinishReason::Stop));
        let parsed = parse_json(&text).expect("worker constrained output must be valid JSON");
        assert!(parsed
            .get("ok")
            .and_then(loom_tokenizer::json::JsonValue::as_bool)
            .is_some());
        assert!(parsed
            .get("n")
            .and_then(loom_tokenizer::json::JsonValue::as_i64)
            .is_some());
        assert!(!all_lps.is_empty(), "logprobs must be returned");
        for lp in &all_lps {
            assert!(lp.logprob <= 0.0 && lp.logprob.is_finite());
            assert_eq!(lp.top_logprobs.len(), 3);
        }

        // Stress test: 8 concurrent requests with stop sequences + disconnects!
        let mut replies = Vec::new();
        for i in 0..8usize {
            let mut p = RequestParams::new(vec![10 + i as i32, 20, 30], 16);
            p.eos_token_ids = tok.stop_token_ids();
            if i % 2 == 0 {
                p.stop_sequences = vec![",".to_string()];
            }
            replies.push(handle.submit(p, true).expect("submit concurrent"));
        }
        // Drop receivers for requests 1 and 5 immediately to test disconnect cancellation!
        let mut live_replies = Vec::new();
        for (i, r) in replies.into_iter().enumerate() {
            if i == 1 || i == 5 {
                drop(r.events);
            } else {
                live_replies.push(r);
            }
        }
        for r in live_replies {
            let mut got_finish = false;
            for ev in r.events {
                if matches!(ev, StreamEvent::Finished { .. }) {
                    got_finish = true;
                    break;
                }
            }
            assert!(got_finish, "concurrent request must complete cleanly");
        }

        handle.shutdown();
        join.join().expect("worker thread clean shutdown");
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

        let make_lp = |id: i32| LoomTokenLogprob {
            token_id: id,
            logprob: -0.25,
            num_top_logprobs: 0,
            reserved_pad: 0,
            top_logprobs: [loom_ffi::LoomLogprobEntry::default(); 20],
        };

        // Case 1: multi-token stop "3." with logprobs enabled -> "3" and "." MUST NOT leak into logprobs!
        let (ev_tx, ev_rx) = mpsc::sync_channel(STREAM_EVENT_CHANNEL_CAPACITY);
        tx.send(PostProcMsg::Register {
            seq_id: 21,
            tx: ev_tx,
            stop_sequences: vec!["3.".to_string()],
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 4,
        })
        .unwrap();
        let toks: Vec<i32> = b"1.\n2.\n3.".iter().map(|&b| b as i32).collect();
        let lps: Vec<LoomTokenLogprob> = toks.iter().map(|&t| make_lp(t)).collect();
        tx.send(PostProcMsg::Emit {
            seq_id: 21,
            tokens: toks,
            logprobs: lps,
            finished: None,
        })
        .unwrap();

        // Case 2: stop match landing on exact same step as max_tokens (FinishReason::Length) -> upgrades to Stop!
        let (ev_tx2, ev_rx2) = mpsc::sync_channel(STREAM_EVENT_CHANNEL_CAPACITY);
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
        while let Ok(ev) = ev_rx.recv() {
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
        while let Ok(ev) = ev_rx2.recv() {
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
    fn slow_client_bounded_queue_backpressure_cancels_without_stalling_postproc() {
        let tok = Arc::new(Tokenizer::dummy());
        let (tx, rx) = mpsc::sync_channel::<PostProcMsg>(16);
        let (fb_tx, fb_rx) = mpsc::channel::<PostProcFeedback>();
        let t_post = thread::spawn({
            let tok = Arc::clone(&tok);
            move || run_postproc_loop(tok, rx, fb_tx)
        });

        // Tiny bounded channel (cap=2) simulating a slow client that stops draining events!
        let (ev_tx, _ev_rx) = mpsc::sync_channel(2);
        tx.send(PostProcMsg::Register {
            seq_id: 77,
            tx: ev_tx,
            stop_sequences: Vec::new(),
            skip_special_tokens: true,
            preserve_chat_markup: false,
            prompt_tokens: 4,
        })
        .unwrap();
        // Emit 5 tokens while receiver never reads -> must hit Full, disconnect cleanly, and never block!
        tx.send(PostProcMsg::Emit {
            seq_id: 77,
            tokens: vec![
                b'A' as i32,
                b'B' as i32,
                b'C' as i32,
                b'D' as i32,
                b'E' as i32,
            ],
            logprobs: Vec::new(),
            finished: None,
        })
        .unwrap();
        tx.send(PostProcMsg::Shutdown).unwrap();
        t_post.join().unwrap();

        assert!(matches!(
            fb_rx.try_recv(),
            Ok(PostProcFeedback::Disconnected { seq_id: 77 })
        ));
    }

    #[test]
    fn constrained_advance_rejects_disallowed_token_instead_of_ignoring() {
        let tok = Tokenizer::dummy();
        let raw = loom_tokenizer::json::parse_json(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        )
        .expect("valid json");
        let schema =
            Arc::new(loom_tokenizer::CompiledSchema::compile(&raw, true).expect("valid schema"));
        let mut dec = JsonConstrainedDecoder::new(tok.schema_vocab_index(), schema, false);
        // Valid opening brace advances cleanly.
        assert_eq!(
            advance_constrained_tokens(&mut dec, &tok, &[b'{' as i32]),
            Ok(())
        );
        // Invalid token ('z' cannot start a JSON object key) MUST fail with Err(bad_tok).
        let bad = b'z' as i32;
        assert_eq!(advance_constrained_tokens(&mut dec, &tok, &[bad]), Err(bad));
    }
}
