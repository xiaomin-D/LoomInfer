//! Only the engine thread may transition model residency. HTTP readers never wait for disk/GPU I/O.

use super::{EngineCmd, PostProcMsg, WorkerError};
use loom_ffi::{
    EngineInitConfig, LoomEffectiveConfig, LoomEngine, LoomError, LoomModelCapabilities,
    LoomStatus, LoomTelemetrySnapshot,
};
use loom_scheduler::SchedulerStats;
use serde::Serialize;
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
        self.residency.last_load_ms = started.elapsed().as_millis() as u64;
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
}

impl ModelSlot {
    fn reload(&self) -> Result<LoomEngine, LoomError> {
        let engine = LoomEngine::init(self.config.clone())?;
        if engine.capabilities() != self.caps || engine.effective_config()? != self.effective {
            return Err(LoomError::new(
                LoomStatus::ErrInvalidArg,
                "model capabilities or effective settings changed; restart the server",
            ));
        }
        Ok(engine)
    }

    /// Called after all releases have drained, with neither active nor queued sequences.
    /// A late cancel can still release buffered output, but must not extend the idle timer.
    pub fn wait_for_submit(
        &mut self,
        commands: &Receiver<EngineCmd>,
        postproc: &SyncSender<PostProcMsg>,
        cache: &RwLock<WorkerSnapshot>,
    ) -> Option<EngineCmd> {
        let idle_since = Instant::now();
        let mut failed_at = None;
        loop {
            let cmd = if self.live.is_some() && !self.timeout.is_zero() {
                let remaining = self.timeout.saturating_sub(idle_since.elapsed());
                match commands.recv_timeout(remaining) {
                    Ok(cmd) => cmd,
                    Err(RecvTimeoutError::Disconnected) => return None,
                    Err(RecvTimeoutError::Timeout) => {
                        cache.write().ok()?.residency.model_state = ModelState::Unloading;
                        self.live.take()?.shutdown();
                        let mut snapshot = cache.write().ok()?;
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
                    postproc.send(PostProcMsg::Cancel { seq_id }).ok()?;
                }
                EngineCmd::Submit { ref reply, .. } if reply.is_closed() => continue,
                // Share one failing attempt across a burst. Only a later request retries.
                EngineCmd::Submit {
                    enqueued_at, reply, ..
                } if failed_at.is_some_and(|t| enqueued_at <= t) => {
                    let _ = reply.send(Err(WorkerError::ReloadFailed));
                }
                EngineCmd::Submit { .. } if self.live.is_some() => return Some(cmd),
                EngineCmd::Submit { .. } => {
                    let started = Instant::now();
                    cache.write().ok()?.residency.model_state = ModelState::Loading;
                    tracing::info!("reloading idle model");
                    match self.reload() {
                        Ok(mut engine) => {
                            let telem = engine.telemetry().unwrap_or_default();
                            self.live = Some(engine);
                            let mut snapshot = cache.write().ok()?;
                            snapshot.telem = telem;
                            snapshot.loaded(started);
                            tracing::info!(
                                load_ms = snapshot.residency.last_load_ms,
                                "model ready"
                            );
                            return Some(cmd);
                        }
                        Err(err) => {
                            failed_at = Some(Instant::now());
                            cache.write().ok()?.residency.model_state = ModelState::LoadFailed;
                            tracing::error!(error = %err, "model reload failed");
                            if let EngineCmd::Submit { reply, .. } = cmd {
                                let _ = reply.send(Err(WorkerError::ReloadFailed));
                            }
                        }
                    }
                }
            }
        }
    }
}
