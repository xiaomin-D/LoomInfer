//! Only the engine thread may transition model residency. HTTP readers never wait for disk/GPU I/O.

use super::{EngineCmd, PostProcMsg, WorkerError};
use loom_ffi::{
    EngineInitConfig, LoomEffectiveConfig, LoomEngine, LoomError, LoomModelCapabilities,
    LoomTelemetrySnapshot, LoomVisionConfig,
};
use loom_scheduler::SchedulerStats;
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::RwLock;
use std::time::{Duration, Instant};

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    #[default]
    Loading,
    Ready,
    Unloading,
    Unloaded,
    LoadFailed,
    #[serde(rename = "load_failed")]
    RestartRequired,
}

#[derive(Debug, Copy, Clone, Default)]
pub struct ModelResidency {
    pub model_state: ModelState,
    pub idle_timeout_secs: u64,
    pub load_count: u64,
    pub last_load_ms: u64,
}

impl ModelResidency {
    pub fn restart_required(&self) -> bool {
        self.model_state == ModelState::RestartRequired
    }
}

impl Serialize for ModelResidency {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let Self {
            model_state,
            idle_timeout_secs,
            load_count,
            last_load_ms,
        } = *self;
        let restart_required = self.restart_required();
        let mut fields = serializer.serialize_struct("ModelResidency", 5)?;
        fields.serialize_field("model_state", &model_state)?;
        fields.serialize_field("idle_timeout_secs", &idle_timeout_secs)?;
        fields.serialize_field("load_count", &load_count)?;
        fields.serialize_field("last_load_ms", &last_load_ms)?;
        fields.serialize_field("restart_required", &restart_required)?;
        fields.end()
    }
}

// Exhaustive destructuring forces every future ABI field to be classified.
fn core_capabilities(caps: LoomModelCapabilities) -> [u32; 10] {
    let LoomModelCapabilities {
        num_layers,
        hidden_size,
        vocab_size,
        max_context_len,
        max_active_seqs,
        kv_bytes_per_token_host,
        has_engram,
        num_engram_layers,
        engram_n_hashes,
        supports_stream_mem_ops,
        drafter_kind: _,
        max_draft_k: _,
    } = caps;
    [
        num_layers,
        hidden_size,
        vocab_size,
        max_context_len,
        max_active_seqs,
        kv_bytes_per_token_host,
        u32::from(has_engram),
        num_engram_layers,
        engram_n_hashes,
        u32::from(supports_stream_mem_ops),
    ]
}

#[derive(Clone, Copy, Default)]
pub(crate) struct WorkerSnapshot {
    pub telem: LoomTelemetrySnapshot,
    pub stats: SchedulerStats,
    pub residency: ModelResidency,
}

impl WorkerSnapshot {
    pub(super) fn loaded(&mut self, started: Instant) {
        self.residency.model_state = ModelState::Ready;
        self.residency.load_count += 1;
        self.residency.last_load_ms =
            u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    }

    pub(super) fn update_telemetry(&mut self, telemetry: Result<LoomTelemetrySnapshot, LoomError>) {
        match telemetry {
            Ok(telem) => self.telem = telem,
            Err(err) => {
                tracing::warn!(error = %err, "engine.telemetry() failed; retaining previous telemetry snapshot")
            }
        }
    }
}

/// Keeps the original contract for the tokenizer, HTTP metadata and long-lived scheduler.
/// An empty slot is legal only inside wait_for_submit or during shutdown.
pub(super) struct ModelSlot {
    pub live: Option<LoomEngine>,
    pub config: EngineInitConfig,
    pub caps: LoomModelCapabilities,
    pub effective: LoomEffectiveConfig,
    pub vision_cfg: LoomVisionConfig,
    pub timeout: Duration,
    // Submits collected while looking for shutdown must retain FIFO order.
    pub pending: VecDeque<EngineCmd>,
}

fn reject(cmd: EngineCmd, error: WorkerError) {
    if let EngineCmd::Submit { reply, .. } = cmd {
        let _ = reply.send(Err(error));
    }
}

fn cancel(postproc: &SyncSender<PostProcMsg>, seq_id: u64) -> bool {
    if postproc.send(PostProcMsg::Cancel { seq_id }).is_err() {
        tracing::error!("post-processor thread exited unexpectedly; stopping engine worker");
        return false;
    }
    true
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DrafterCompat {
    Unchanged,
    Upgraded,
    Incompatible,
}

fn classify_drafter_change(
    startup: LoomModelCapabilities,
    reloaded: LoomModelCapabilities,
) -> DrafterCompat {
    let kind_ok = startup.drafter_kind == 0 || reloaded.drafter_kind == startup.drafter_kind;
    if !kind_ok || reloaded.max_draft_k < startup.max_draft_k {
        DrafterCompat::Incompatible
    } else if (reloaded.drafter_kind, reloaded.max_draft_k)
        != (startup.drafter_kind, startup.max_draft_k)
    {
        DrafterCompat::Upgraded
    } else {
        DrafterCompat::Unchanged
    }
}

impl ModelSlot {
    fn validate_reload(
        &self,
        caps: LoomModelCapabilities,
        effective: LoomEffectiveConfig,
        vision_cfg: LoomVisionConfig,
    ) -> Result<DrafterCompat, WorkerError> {
        if core_capabilities(caps) != core_capabilities(self.caps)
            || effective != self.effective
            || vision_cfg != self.vision_cfg
        {
            tracing::error!(
                error = %WorkerError::RestartRequired,
                expected_caps = ?self.caps,
                actual_caps = ?caps,
                expected_effective = ?self.effective,
                actual_effective = ?effective,
                expected_vision = ?self.vision_cfg,
                actual_vision = ?vision_cfg,
                "core model capabilities, effective settings, or vision config changed during reload"
            );
            Err(WorkerError::RestartRequired)
        } else {
            match classify_drafter_change(self.caps, caps) {
                DrafterCompat::Incompatible => {
                    tracing::error!(
                        expected_kind = self.caps.drafter_kind,
                        actual_kind = caps.drafter_kind,
                        expected_max_draft_k = self.caps.max_draft_k,
                        actual_max_draft_k = caps.max_draft_k,
                        "drafter capabilities degraded or changed incompatibly during reload; a later inference request may retry"
                    );
                    Err(WorkerError::ReloadFailed)
                }
                compat => Ok(compat),
            }
        }
    }

    fn reload(
        &mut self,
        init: &mut impl FnMut(EngineInitConfig) -> Result<LoomEngine, LoomError>,
    ) -> Result<LoomEngine, WorkerError> {
        let mut check_contract = || {
            let engine = init(self.config.clone())?;
            let effective = match engine.effective_config() {
                Ok(effective) => effective,
                Err(err) => {
                    engine.shutdown();
                    return Err(err);
                }
            };
            let vision_cfg = match engine.vision_config() {
                Ok(vision_cfg) => vision_cfg,
                Err(err) => {
                    engine.shutdown();
                    return Err(err);
                }
            };
            Ok::<_, LoomError>((engine, effective, vision_cfg))
        };
        let (engine, effective, vision_cfg) = match check_contract() {
            Ok(triple) => triple,
            Err(err) => {
                tracing::error!(error = %err, "model reload failed");
                return Err(WorkerError::ReloadFailed);
            }
        };
        let caps = engine.capabilities();
        match self.validate_reload(caps, effective, vision_cfg) {
            Ok(compat) => {
                if compat == DrafterCompat::Upgraded {
                    tracing::info!(
                        startup_kind = self.caps.drafter_kind,
                        reloaded_kind = caps.drafter_kind,
                        startup_max_draft_k = self.caps.max_draft_k,
                        reloaded_max_draft_k = caps.max_draft_k,
                        "drafter capabilities recovered or upgraded during reload; keeping startup draft_k and metadata until restart"
                    );
                }
                Ok(engine)
            }
            Err(err) => {
                engine.shutdown();
                Err(err)
            }
        }
    }

    /// Drain queued commands without losing cancels or shutdown. On a failed load,
    /// all queued submits share that failure; later arrivals may retry transient errors.
    fn drain_commands(
        &mut self,
        commands: &Receiver<EngineCmd>,
        postproc: &SyncSender<PostProcMsg>,
        failure: Option<&WorkerError>,
    ) -> bool {
        let mut stopping = false;
        while let Ok(cmd) = commands.try_recv() {
            match cmd {
                EngineCmd::Shutdown => stopping = true,
                EngineCmd::Cancel { seq_id } => {
                    if !cancel(postproc, seq_id) {
                        stopping = true;
                    }
                }
                EngineCmd::Submit { .. } => self.pending.push_back(cmd),
            }
        }
        let error = if stopping {
            Some(&WorkerError::ShutDown)
        } else {
            failure
        };
        if let Some(error) = error {
            for cmd in self.pending.drain(..) {
                reject(cmd, error.clone());
            }
        }
        !stopping
    }

    /// Called after all releases have drained, with neither active nor queued sequences.
    /// A late cancel can still release buffered output, but must not extend the idle timer.
    pub fn wait_for_submit(
        &mut self,
        commands: &Receiver<EngineCmd>,
        postproc: &SyncSender<PostProcMsg>,
        cache: &RwLock<WorkerSnapshot>,
    ) -> Option<EngineCmd> {
        self.wait_for_submit_with_init(commands, postproc, cache, &mut LoomEngine::init)
    }

    fn wait_for_submit_with_init(
        &mut self,
        commands: &Receiver<EngineCmd>,
        postproc: &SyncSender<PostProcMsg>,
        cache: &RwLock<WorkerSnapshot>,
        init: &mut impl FnMut(EngineInitConfig) -> Result<LoomEngine, LoomError>,
    ) -> Option<EngineCmd> {
        let idle_since = Instant::now();
        loop {
            let cmd = if let Some(cmd) = self.pending.pop_front() {
                cmd
            } else if self.live.is_some() && !self.timeout.is_zero() {
                let remaining = self.timeout.saturating_sub(idle_since.elapsed());
                match commands.recv_timeout(remaining) {
                    Ok(cmd) => cmd,
                    Err(RecvTimeoutError::Disconnected) => return None,
                    Err(RecvTimeoutError::Timeout) => {
                        cache
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .residency
                            .model_state = ModelState::Unloading;
                        self.live.take()?.shutdown();
                        let mut snapshot = cache.write().unwrap_or_else(|e| e.into_inner());
                        // Preserve device traits and cumulative scheduler counters, never stale allocations.
                        snapshot.telem = LoomTelemetrySnapshot {
                            is_unified_memory: snapshot.telem.is_unified_memory,
                            vram_total_bytes: snapshot.telem.vram_total_bytes,
                            ..Default::default()
                        };
                        snapshot.residency.model_state = ModelState::Unloaded;
                        tracing::info!("idle model unloaded");
                        continue;
                    }
                }
            } else {
                commands.recv().ok()?
            };
            match cmd {
                EngineCmd::Shutdown => return None,
                EngineCmd::Cancel { seq_id } => {
                    if !cancel(postproc, seq_id) {
                        return None;
                    }
                }
                EngineCmd::Submit { ref reply, .. } if reply.is_closed() => continue,
                EngineCmd::Submit { .. } if self.live.is_some() => return Some(cmd),
                EngineCmd::Submit { .. } => {
                    if cache
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .residency
                        .restart_required()
                    {
                        let err = WorkerError::RestartRequired;
                        let running = self.drain_commands(commands, postproc, Some(&err));
                        reject(cmd, if running { err } else { WorkerError::ShutDown });
                        if !running {
                            return None;
                        }
                        continue;
                    }
                    if !self.drain_commands(commands, postproc, None) {
                        reject(cmd, WorkerError::ShutDown);
                        return None;
                    }
                    cache
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .residency
                        .model_state = ModelState::Loading;
                    tracing::info!("reloading idle model");
                    let started = Instant::now();
                    match self.reload(init) {
                        Ok(mut engine) => {
                            let telemetry = engine.telemetry();
                            self.live = Some(engine);
                            {
                                let mut snapshot = cache.write().unwrap_or_else(|e| e.into_inner());
                                snapshot.update_telemetry(telemetry);
                                snapshot.loaded(started);
                                tracing::info!(
                                    load_ms = snapshot.residency.last_load_ms,
                                    "model ready"
                                );
                            }
                            // Initialization is synchronous and cannot be interrupted. Never
                            // admit a request if shutdown arrived during the cold load.
                            if !self.drain_commands(commands, postproc, None) {
                                reject(cmd, WorkerError::ShutDown);
                                return None;
                            }
                            return Some(cmd);
                        }
                        Err(err) => {
                            {
                                let mut snapshot = cache.write().unwrap_or_else(|e| e.into_inner());
                                snapshot.residency.model_state =
                                    if err == WorkerError::RestartRequired {
                                        ModelState::RestartRequired
                                    } else {
                                        ModelState::LoadFailed
                                    };
                            }
                            // Drain before replying so a client's subsequent retry is not
                            // mistaken for a request already queued during this failed load.
                            let running = self.drain_commands(commands, postproc, Some(&err));
                            reject(cmd, if running { err } else { WorkerError::ShutDown });
                            if !running {
                                return None;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{test_engine_mutex, SubmitReply};
    use loom_ffi::LoomStatus;
    use loom_scheduler::RequestParams;
    use std::sync::mpsc;
    use tokio::sync::oneshot;

    fn submit() -> (
        EngineCmd,
        oneshot::Receiver<Result<SubmitReply, WorkerError>>,
    ) {
        let (reply, rx) = oneshot::channel();
        (
            EngineCmd::Submit {
                params: Box::new(RequestParams::new(vec![1, 2], 1)),
                skip_special_tokens: true,
                preserve_chat_markup: false,
                compiled_schema: None,
                allow_thinking_prefix: false,
                reply,
            },
            rx,
        )
    }

    fn unloaded_slot() -> ModelSlot {
        let config = EngineInitConfig::dummy(2);
        let engine = LoomEngine::init(config.clone()).unwrap();
        let caps = engine.capabilities();
        let effective = engine.effective_config().unwrap();
        let vision_cfg = engine.vision_config().unwrap();
        engine.shutdown();
        ModelSlot {
            live: None,
            config,
            caps,
            effective,
            vision_cfg,
            timeout: Duration::from_secs(1),
            pending: VecDeque::new(),
        }
    }

    fn assert_error(
        rx: oneshot::Receiver<Result<SubmitReply, WorkerError>>,
        expected: WorkerError,
    ) {
        assert!(matches!(rx.blocking_recv(), Ok(Err(err)) if err == expected));
    }

    struct ShutdownOnDrop<'a>(Option<&'a mpsc::Sender<EngineCmd>>);

    impl<'a> ShutdownOnDrop<'a> {
        fn new(tx: &'a mpsc::Sender<EngineCmd>) -> Self {
            Self(Some(tx))
        }
    }

    impl Drop for ShutdownOnDrop<'_> {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(EngineCmd::Shutdown);
            }
        }
    }

    #[test]
    fn contract_mismatches_are_terminal_without_reinitializing() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for mismatch in 0..11 {
            let mut slot = unloaded_slot();
            match mismatch {
                0 => slot.caps.num_layers += 1,
                1 => slot.caps.hidden_size += 1,
                2 => slot.caps.vocab_size += 1,
                3 => slot.caps.max_context_len += 1,
                4 => slot.caps.max_active_seqs += 1,
                5 => slot.caps.kv_bytes_per_token_host += 1,
                6 => slot.caps.has_engram = !slot.caps.has_engram,
                7 => slot.caps.num_engram_layers += 1,
                8 => slot.caps.engram_n_hashes += 1,
                9 => slot.caps.supports_stream_mem_ops = !slot.caps.supports_stream_mem_ops,
                _ => slot.effective.max_layers_override += 1,
            }
            let cache = RwLock::new(WorkerSnapshot::default());
            let (tx, commands) = mpsc::channel();
            let (postproc, _output) = mpsc::sync_channel(8);
            let mut attempts = 0;
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    let _shutdown = ShutdownOnDrop::new(&tx);
                    for _ in 0..3 {
                        let (cmd, reply) = submit();
                        tx.send(cmd).unwrap();
                        assert_error(reply, WorkerError::RestartRequired);
                    }
                });
                assert!(slot
                    .wait_for_submit_with_init(&commands, &postproc, &cache, &mut |cfg| {
                        attempts += 1;
                        LoomEngine::init(cfg)
                    })
                    .is_none());
            });
            assert_eq!(attempts, 1);
            let snapshot = cache.read().unwrap();
            assert_eq!(snapshot.residency.model_state, ModelState::RestartRequired);
            assert!(snapshot.residency.restart_required());
            assert_eq!(snapshot.residency.load_count, 0);
        }
    }

    #[test]
    fn drafter_degradation_allows_a_subsequent_retry() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Dummy engine reloads with (LOOM_DRAFTER_DFLY2 = 2, max_draft_k = 5).
        // Verify kind mismatch (including 1 -> 2 with smaller or equal max_draft_k) and K drop
        // all fail retryably with ReloadFailed, and a subsequent matching reload succeeds.
        for (startup_kind, startup_k) in [(1, 6), (1, 5), (3, 5), (2, 6)] {
            let mut slot = unloaded_slot();
            let original_caps = slot.caps;
            assert_eq!(original_caps.drafter_kind, 2);
            assert_eq!(original_caps.max_draft_k, 5);
            slot.caps.drafter_kind = startup_kind;
            slot.caps.max_draft_k = startup_k;
            let cache = RwLock::new(WorkerSnapshot::default());
            let (tx, commands) = mpsc::channel();
            let (postproc, _output) = mpsc::sync_channel(8);
            let (cmd, reply) = submit();
            tx.send(cmd).unwrap();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let _shutdown = ShutdownOnDrop::new(&tx);
                    assert_error(reply, WorkerError::ReloadFailed);
                    let residency = cache.read().unwrap().residency;
                    assert_eq!(residency.model_state, ModelState::LoadFailed);
                    assert!(!residency.restart_required());
                });
                assert!(slot.wait_for_submit(&commands, &postproc, &cache).is_none());
            });
            // Simulate the next load restoring the startup drafter contract.
            slot.caps = original_caps;
            let (cmd, reply) = submit();
            tx.send(cmd).unwrap();
            drop(tx);
            let admitted = slot.wait_for_submit(&commands, &postproc, &cache).unwrap();
            reject(admitted, WorkerError::ShutDown);
            assert_error(reply, WorkerError::ShutDown);
            let residency = cache.read().unwrap().residency;
            assert_eq!(residency.model_state, ModelState::Ready);
            assert!(!residency.restart_required());
            assert_eq!(residency.load_count, 1);
            slot.live.take().unwrap().shutdown();
        }
    }

    #[test]
    fn drafter_reload_contract_rejects_degradation_and_kind_switch() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let base_caps = slot.caps;
        let effective = slot.effective;
        let vision_cfg = slot.vision_cfg;
        let make_caps = |kind, max_draft_k| LoomModelCapabilities {
            drafter_kind: kind,
            max_draft_k,
            ..base_caps
        };
        let mut check = |startup: (u32, u32), reloaded: (u32, u32)| {
            slot.caps = make_caps(startup.0, startup.1);
            slot.validate_reload(make_caps(reloaded.0, reloaded.1), effective, vision_cfg)
        };

        // (1, 5) -> (2, 3) is lexicographically larger as a tuple, yet degrades max_draft_k
        // and changes active drafter kind: must be rejected as ReloadFailed.
        assert_eq!(check((1, 5), (2, 3)), Err(WorkerError::ReloadFailed));
        // Switching between distinct non-zero drafter kinds is rejected even at equal max_draft_k.
        assert_eq!(check((1, 5), (2, 5)), Err(WorkerError::ReloadFailed));
        assert_eq!(check((2, 5), (1, 5)), Err(WorkerError::ReloadFailed));
        // Same drafter kind with lower max_draft_k or losing drafter entirely is rejected.
        assert_eq!(check((1, 5), (1, 3)), Err(WorkerError::ReloadFailed));
        assert_eq!(check((1, 5), (0, 0)), Err(WorkerError::ReloadFailed));
        assert_eq!(check((0, 5), (2, 3)), Err(WorkerError::ReloadFailed));
        // Recovery from no drafter (0, 0) -> (2, 5) and same-kind K expansion (1, 5) -> (1, 7) are allowed.
        assert_eq!(check((0, 0), (2, 5)), Ok(DrafterCompat::Upgraded));
        assert_eq!(check((1, 5), (1, 7)), Ok(DrafterCompat::Upgraded));
        // Unchanged drafter capabilities are allowed.
        assert_eq!(check((1, 5), (1, 5)), Ok(DrafterCompat::Unchanged));
        assert_eq!(check((0, 0), (0, 0)), Ok(DrafterCompat::Unchanged));
        // Any change in vision capabilities during reload requires a server restart.
        let mut changed_vision = vision_cfg;
        changed_vision.enabled = u32::from(vision_cfg.enabled == 0);
        assert_eq!(
            slot.validate_reload(slot.caps, effective, changed_vision),
            Err(WorkerError::RestartRequired)
        );
    }

    #[test]
    fn drafter_recovery_and_upgrade_succeed_on_reload() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Dummy engine reports (LOOM_DRAFTER_DFLY2 = 2, max_draft_k = 5).
        // Verify recovery from startup soft-fail (0, 0) and same-kind K increase (2, 4).
        for (startup_kind, startup_k) in [(0, 0), (2, 4)] {
            let mut slot = unloaded_slot();
            assert_eq!(slot.caps.drafter_kind, 2);
            assert_eq!(slot.caps.max_draft_k, 5);
            slot.caps.drafter_kind = startup_kind;
            slot.caps.max_draft_k = startup_k;
            let cache = RwLock::new(WorkerSnapshot::default());
            let (tx, commands) = mpsc::channel();
            let (postproc, _output) = mpsc::sync_channel(8);
            let (cmd, reply) = submit();
            let admitted = std::thread::scope(|scope| {
                scope.spawn(move || {
                    tx.send(cmd).unwrap();
                });
                slot.wait_for_submit(&commands, &postproc, &cache)
            })
            .unwrap();
            reject(admitted, WorkerError::ShutDown);
            assert_error(reply, WorkerError::ShutDown);
            assert_eq!(slot.caps.drafter_kind, startup_kind);
            assert_eq!(slot.caps.max_draft_k, startup_k);
            let residency = cache.read().unwrap().residency;
            assert_eq!(residency.model_state, ModelState::Ready);
            assert!(!residency.restart_required());
            assert_eq!(residency.load_count, 1);
            slot.live.take().unwrap().shutdown();
        }
    }

    #[test]
    fn shutdown_before_reload_rejects_all_submits_and_forwards_cancel() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let (tx, commands) = mpsc::channel();
        let (postproc, output) = mpsc::sync_channel(8);
        let (first, first_reply) = submit();
        let (second, second_reply) = submit();
        tx.send(first).unwrap();
        tx.send(EngineCmd::Cancel { seq_id: 42 }).unwrap();
        tx.send(second).unwrap();
        tx.send(EngineCmd::Shutdown).unwrap();
        assert!(slot
            .wait_for_submit_with_init(&commands, &postproc, &cache, &mut |_| {
                panic!("must not start a cold load after queued shutdown")
            })
            .is_none());
        assert_error(first_reply, WorkerError::ShutDown);
        assert_error(second_reply, WorkerError::ShutDown);
        assert!(matches!(
            output.try_recv(),
            Ok(PostProcMsg::Cancel { seq_id: 42 })
        ));
    }

    #[test]
    fn shutdown_during_reload_never_admits_triggering_or_queued_submit() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let (tx, commands) = mpsc::channel();
        let (postproc, output) = mpsc::sync_channel(8);
        let (cmd, reply) = submit();
        let (queued, queued_reply) = submit();
        let mut queued = Some(queued);
        tx.send(cmd).unwrap();
        assert!(slot
            .wait_for_submit_with_init(&commands, &postproc, &cache, &mut |cfg| {
                tx.send(queued.take().unwrap()).unwrap();
                tx.send(EngineCmd::Shutdown).unwrap();
                tx.send(EngineCmd::Cancel { seq_id: 43 }).unwrap();
                LoomEngine::init(cfg)
            })
            .is_none());
        assert_error(reply, WorkerError::ShutDown);
        assert_error(queued_reply, WorkerError::ShutDown);
        assert!(matches!(
            output.try_recv(),
            Ok(PostProcMsg::Cancel { seq_id: 43 })
        ));
        assert_eq!(cache.read().unwrap().residency.load_count, 1);
        slot.live.take().unwrap().shutdown();
    }

    #[test]
    fn failed_reload_drains_burst_and_cancel_then_allows_later_retry() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let (tx, commands) = mpsc::channel();
        let (postproc, output) = mpsc::sync_channel(8);
        let (first, first_reply) = submit();
        let (queued, queued_reply) = submit();
        tx.send(first).unwrap();
        tx.send(queued).unwrap();
        let mut attempts = 0;
        let admitted = std::thread::scope(|scope| {
            let retry_tx = tx.clone();
            scope.spawn(move || {
                let _shutdown = ShutdownOnDrop::new(&retry_tx);
                assert_error(first_reply, WorkerError::ReloadFailed);
                assert_error(queued_reply, WorkerError::ReloadFailed);
                let (retry, reply) = submit();
                retry_tx.send(retry).unwrap();
                assert_error(reply, WorkerError::ShutDown);
            });
            let cmd = slot.wait_for_submit_with_init(&commands, &postproc, &cache, &mut |cfg| {
                attempts += 1;
                if attempts == 1 {
                    tx.send(EngineCmd::Cancel { seq_id: 44 }).unwrap();
                    Err(LoomError::new(LoomStatus::ErrIo, "transient test failure"))
                } else {
                    LoomEngine::init(cfg)
                }
            });
            let admitted = cmd.is_some();
            if let Some(cmd) = cmd {
                reject(cmd, WorkerError::ShutDown);
            }
            admitted
        });
        assert!(admitted);
        assert_eq!(attempts, 2);
        assert!(matches!(
            output.try_recv(),
            Ok(PostProcMsg::Cancel { seq_id: 44 })
        ));
        assert!(!cache.read().unwrap().residency.restart_required());
        assert_eq!(
            cache.read().unwrap().residency.model_state,
            ModelState::Ready
        );
        slot.live.take().unwrap().shutdown();
    }

    #[test]
    fn shutdown_in_failure_drain_is_not_lost() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let (tx, commands) = mpsc::channel();
        let (postproc, output) = mpsc::sync_channel(8);
        let (cmd, reply) = submit();
        let (queued, queued_reply) = submit();
        let mut queued = Some(queued);
        tx.send(cmd).unwrap();
        assert!(slot
            .wait_for_submit_with_init(&commands, &postproc, &cache, &mut |_| {
                tx.send(queued.take().unwrap()).unwrap();
                tx.send(EngineCmd::Shutdown).unwrap();
                tx.send(EngineCmd::Cancel { seq_id: 45 }).unwrap();
                Err(LoomError::new(LoomStatus::ErrIo, "transient test failure"))
            })
            .is_none());
        assert_error(reply, WorkerError::ShutDown);
        assert_error(queued_reply, WorkerError::ShutDown);
        assert!(matches!(
            output.try_recv(),
            Ok(PostProcMsg::Cancel { seq_id: 45 })
        ));
    }

    #[test]
    fn poisoned_snapshot_survives_reload_and_unload() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let _ = std::panic::catch_unwind(|| {
            let _guard = cache.write().unwrap();
            panic!("poison snapshot for test");
        });
        let (tx, commands) = mpsc::channel();
        let (postproc, _output) = mpsc::sync_channel(8);
        let (cmd, reply) = submit();
        tx.send(cmd).unwrap();
        let admitted = slot.wait_for_submit(&commands, &postproc, &cache).unwrap();
        reject(admitted, WorkerError::ShutDown);
        assert_error(reply, WorkerError::ShutDown);
        assert_eq!(
            cache
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .residency
                .load_count,
            1
        );
        slot.timeout = Duration::from_millis(1);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _shutdown = ShutdownOnDrop::new(&tx);
                let deadline = Instant::now() + Duration::from_secs(5);
                while cache
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .residency
                    .model_state
                    != ModelState::Unloaded
                {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
            });
            assert!(slot.wait_for_submit(&commands, &postproc, &cache).is_none());
        });
        assert!(slot.live.is_none());
    }

    #[test]
    fn dead_postprocessor_stops_idle_worker() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut slot = unloaded_slot();
        let cache = RwLock::new(WorkerSnapshot::default());
        let (tx, commands) = mpsc::channel();
        let (postproc, output) = mpsc::sync_channel(8);
        drop(output);
        tx.send(EngineCmd::Cancel { seq_id: 1 }).unwrap();
        assert!(slot.wait_for_submit(&commands, &postproc, &cache).is_none());
    }

    #[test]
    fn telemetry_failure_retains_device_traits_and_previous_snapshot() {
        let mut snapshot = WorkerSnapshot::default();
        snapshot.telem.is_unified_memory = 1;
        snapshot.telem.vram_total_bytes = 123_456;
        snapshot.telem.vram_used_bytes = 42;
        snapshot.update_telemetry(Err(LoomError::new(
            LoomStatus::ErrIo,
            "telemetry test failure",
        )));
        snapshot.loaded(Instant::now());
        assert_eq!(snapshot.telem.is_unified_memory, 1);
        assert_eq!(snapshot.telem.vram_total_bytes, 123_456);
        assert_eq!(snapshot.telem.vram_used_bytes, 42);
        assert_eq!(snapshot.residency.model_state, ModelState::Ready);
    }
}
