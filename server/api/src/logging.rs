//! Structured logging initialization (`tracing` + `tracing-subscriber`).

use tracing_subscriber::EnvFilter;

/// Output encoding for structured `tracing` logs.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum LogFormat {
    /// Human-readable single-line log output.
    #[default]
    Text,
    /// Structured JSON log lines.
    Json,
}

/// Initialize global `tracing` subscriber using `RUST_LOG` (defaulting to `info`).
pub fn init_logging(format: LogFormat) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr);
    match format {
        LogFormat::Text => {
            let _ = builder.with_target(false).try_init();
        }
        LogFormat::Json => {
            let _ = builder.json().try_init();
        }
    }
}
