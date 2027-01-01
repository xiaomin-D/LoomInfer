//! Minimal Inferometer benchinfo 1.1 document. Keep this allowlist independent
//! of diagnostic responses, which include local paths and hardware details.
use loom_ffi::{LoomDrafterKind, LoomModelCapabilities, LoomTelemetrySnapshot};
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct BenchInfo {
    schema: &'static str,
    version: &'static str,
    engine: Engine,
    runtime: Runtime,
}

#[derive(Serialize)]
struct Engine {
    name: &'static str,
    version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_decoding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_method: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_draft_tokens: Option<u32>,
}

#[derive(Serialize)]
struct Runtime {
    #[serde(skip_serializing_if = "Option::is_none")]
    context_size: Option<u32>,
    slots: u32,
}

impl BenchInfo {
    pub(crate) fn new(caps: LoomModelCapabilities, k: u32, telem: &LoomTelemetrySnapshot) -> Self {
        let backend = if telem.is_unified_memory != 0 {
            Some("metal")
        } else if telem.vram_total_bytes > 0 {
            Some("cuda")
        } else {
            None
        };
        // Report the scheduler default. Individual requests can disable drafting.
        // The ABI groups DFly2 and DFlash2 under the same capability.
        let method = match caps.drafter() {
            LoomDrafterKind::None => None,
            LoomDrafterKind::Mtp => Some("mtp"),
            LoomDrafterKind::DFly2 => Some("dfly2/dflash2"),
        };
        let effective = (k == 0 || (k <= caps.max_draft_k && method.is_some())).then_some(k);
        Self {
            schema: "inferometer.benchinfo",
            version: "1.1.0",
            engine: Engine {
                name: "LoomInfer",
                version: env!("CARGO_PKG_VERSION"),
                backend,
                spec_decoding: effective.map(|n| n > 0),
                spec_method: method.filter(|_| effective.is_some_and(|n| n > 0)),
                spec_draft_tokens: effective,
            },
            runtime: Runtime {
                context_size: (caps.max_context_len > 0).then_some(caps.max_context_len),
                slots: caps.max_active_seqs.max(1),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn benchinfo_only_reports_known_scheduler_settings() {
        let caps = LoomModelCapabilities {
            drafter_kind: LoomDrafterKind::DFly2 as u32,
            max_active_seqs: 8,
            max_context_len: 32768,
            max_draft_k: 7,
            ..Default::default()
        };
        let gpu = LoomTelemetrySnapshot {
            vram_total_bytes: 1234,
            ..Default::default()
        };
        let doc = json!(BenchInfo::new(caps, 3, &gpu));
        assert_eq!(
            doc,
            json!({
                "schema": "inferometer.benchinfo", "version":"1.1.0",
                "engine": {"name":"LoomInfer","version":env!("CARGO_PKG_VERSION"),
                           "backend":"cuda","spec_method":"dfly2/dflash2",
                           "spec_decoding":true,"spec_draft_tokens":3},
                "runtime":{"context_size":32768,"slots":8}
            })
        );
        let off = json!(BenchInfo::new(caps, 0, &Default::default()));
        assert_eq!(off["engine"]["spec_decoding"], false);
        assert_eq!(off["engine"]["spec_draft_tokens"], 0);
        assert!(off["engine"].get("spec_method").is_none());
        assert!(off["engine"].get("backend").is_none());
        let uma = LoomTelemetrySnapshot {
            is_unified_memory: 1,
            ..Default::default()
        };
        let invalid = json!(BenchInfo::new(caps, 8, &uma));
        assert_eq!(invalid["engine"]["backend"], "metal");
        assert!(invalid["engine"].get("spec_decoding").is_none());
        assert!(invalid["engine"].get("spec_method").is_none());
        let empty = json!(BenchInfo::new(Default::default(), 1, &gpu));
        assert!(empty["engine"].get("spec_draft_tokens").is_none());
        assert_eq!(empty["runtime"], json!({"slots":1}));
    }
}
