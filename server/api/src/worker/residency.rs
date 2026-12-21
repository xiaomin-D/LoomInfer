//! Only the engine thread may transition model residency. HTTP readers never wait for disk/GPU I/O.

use super::{EngineCmd, PostProcMsg, WorkerError};
use loom_ffi::{
    EngineInitConfig, LoomEffectiveConfig, LoomEngine, LoomError, LoomModelCapabilities,
    LoomTelemetrySnapshot,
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
}

#[derive(Debug, Copy, Clone, Default, Serialize)]
pub struct ModelResidency {
    pub model_state: ModelState,
    pub idle_timeout_secs: u64,
    pub load_count: u64,
    pub last_load_ms: u64,
    pub restart_required: bool,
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
    pub timeout: Duration,
    pub restart_required: bool,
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

impl ModelSlot {
    fn reload(
        &mut self,
        init: &mut impl FnMut(EngineInitConfig) -> Result<LoomEngine, LoomError>,
    ) -> Result<LoomEngine, WorkerError> {
        if self.restart_required {
            return Err(WorkerError::RestartRequired);
        }
        let mut check_contract = || {
            let engine = init(self.config.clone())?;
            let matches =
                engine.capabilities() == self.caps && engine.effective_config()? == self.effective;
            Ok::<_, LoomError>((engine, matches))
        };
        match check_contract() {
            Ok((engine, true)) => Ok(engine),
            Ok((_engine, false)) => {
                self.restart_required = true;
                tracing::error!(
                    "model capabilities or effective settings changed; restart the server"
                );
                Err(WorkerError::RestartRequired)
            }
            Err(err) => {
                tracing::error!(error = %err, "model reload failed");
                Err(WorkerError::ReloadFailed)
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
                    if !self.drain_commands(commands, postproc, None) {
                        reject(cmd, WorkerError::ShutDown);
                        return None;
                    }
                    if !self.restart_required {
                        cache
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .residency
                            .model_state = ModelState::Loading;
                        tracing::info!("reloading idle model");
                    }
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
                                snapshot.residency.model_state = ModelState::LoadFailed;
                                snapshot.residency.restart_required = self.restart_required;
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
                params: RequestParams::new(vec![1, 2], 1),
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
        engine.shutdown();
        ModelSlot {
            live: None,
            config,
            caps,
            effective,
            timeout: Duration::from_secs(1),
            restart_required: false,
            pending: VecDeque::new(),
        }
    }

    fn assert_error(
        rx: oneshot::Receiver<Result<SubmitReply, WorkerError>>,
        expected: WorkerError,
    ) {
        assert!(matches!(rx.blocking_recv(), Ok(Err(err)) if err == expected));
    }

    #[test]
    fn contract_mismatches_are_terminal_without_reinitializing() {
        let _guard = test_engine_mutex()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for mismatch_caps in [true, false] {
            let mut slot = unloaded_slot();
            if mismatch_caps {
                slot.caps.num_layers += 1;
            } else {
                slot.effective.max_layers_override += 1;
            }
            let cache = RwLock::new(WorkerSnapshot::default());
            let (tx, commands) = mpsc::channel();
            let (postproc, _output) = mpsc::sync_channel(8);
            let mut attempts = 0;
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    for _ in 0..3 {
                        let (cmd, reply) = submit();
                        tx.send(cmd).unwrap();
                        assert_error(reply, WorkerError::RestartRequired);
                    }
                    tx.send(EngineCmd::Shutdown).unwrap();
                });
                assert!(slot
                    .wait_for_submit_with_init(&commands, &postproc, &cache, &mut |cfg| {
                        attempts += 1;
                        LoomEngine::init(cfg)
                    })
                    .is_none());
            });
            assert_eq!(attempts, 1);
            assert!(slot.restart_required);
            let snapshot = cache.read().unwrap();
            assert_eq!(snapshot.residency.model_state, ModelState::LoadFailed);
            assert!(snapshot.residency.restart_required);
            assert_eq!(snapshot.residency.load_count, 0);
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
            reject(cmd.unwrap(), WorkerError::ShutDown);
            admitted
        });
        assert!(admitted);
        assert_eq!(attempts, 2);
        assert!(matches!(
            output.try_recv(),
            Ok(PostProcMsg::Cancel { seq_id: 44 })
        ));
        assert!(!slot.restart_required);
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
                tx.send(EngineCmd::Shutdown).unwrap();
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
