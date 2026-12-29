//! CLI argument parsing (`clap`), path validation, and `EngineInitConfig` construction.

use crate::logging::LogFormat;
use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser};
use loom_ffi::EngineInitConfig;
use loom_tokenizer::Tokenizer;
use std::fmt;
use std::path::Path;

/// Typed CLI and startup configuration error.
#[derive(Debug)]
pub enum ConfigError {
    Cli(clap::Error),
    InvalidArg(String),
    MissingModelDir,
    PathNotFound {
        flag: &'static str,
        path: String,
    },
    InvalidPathKind {
        flag: &'static str,
        path: String,
        expected: &'static str,
    },
    MissingModelFile {
        file: &'static str,
        model_dir: String,
    },
    TokenizerLoad {
        model_dir: String,
        detail: String,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cli(e) => write!(f, "{e}"),
            Self::InvalidArg(msg) => f.write_str(msg),
            Self::MissingModelDir => f.write_str(
                "missing model directory: pass <MODEL_DIR>, --model-dir <PATH>, or --dummy-weights",
            ),
            Self::PathNotFound { flag, path } => write!(f, "{flag} '{path}' does not exist"),
            Self::InvalidPathKind {
                flag,
                path,
                expected,
            } => write!(f, "{flag} '{path}' is not {expected}"),
            Self::MissingModelFile { file, model_dir } => {
                write!(f, "missing {file} in model directory '{model_dir}'")
            }
            Self::TokenizerLoad { model_dir, detail } => {
                write!(f, "failed to load tokenizer from {model_dir}: {detail}")
            }
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cli(e) => Some(e),
            _ => None,
        }
    }
}

/// Supported dense backbone quantization precision selected via `--quant`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DenseQuant {
    /// Native BF16 dense backbone.
    Bf16,
    /// FP8-G32 dense backbone.
    Fp8,
}

impl DenseQuant {
    /// Return the canonical lowercase precision identifier passed to the C ABI.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }
}

impl std::str::FromStr for DenseQuant {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            other => Err(ConfigError::InvalidArg(format!(
                "invalid --quant: {other} (expected 'bf16' or 'fp8')"
            ))),
        }
    }
}

/// Speculative draft-k CLI argument (`auto` or `0..=16`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DraftKArg {
    Auto,
    Fixed(u32),
}

impl DraftKArg {
    fn into_option(self) -> Option<u32> {
        match self {
            Self::Auto => None,
            Self::Fixed(k) => Some(k),
        }
    }
}

/// Redacted wrapper for bearer / `x-api-key` secrets so `Debug` never prints key material.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactedSecret(String);

impl RedactedSecret {
    /// Create a validated non-empty secret (trims surrounding whitespace).
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::InvalidArg(
                "invalid --api-key / LOOM_API_KEY: key must not be empty or whitespace".to_string(),
            ));
        }
        Ok(Self(trimmed.to_string()))
    }

    /// Borrow the underlying secret string for constant-time comparison.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"<redacted>\"")
    }
}

#[derive(Parser, Clone)]
#[command(
    name = "loom-server",
    version,
    about = "OpenAI- and Anthropic-compatible LLM inference server backed by LoomInfer",
    after_help = "Examples:\n  loom-server /path/to/Qwen4-35B-A3B-NVFP4 --quant fp8 --port 8080\n  loom-server /path/to/Hy4-flash-NVFP4 --port 8080\n  loom-server /path/to/DeepSeek-V4.1-Flash --config loom.toml --port 8080\n  loom-server --dummy-weights --port 8080"
)]
struct RawCliArgs {
    /// Hugging Face model directory (safetensors + tokenizer.json)
    #[arg(value_name = "MODEL_DIR")]
    model_dir_pos: Option<String>,

    /// Hugging Face model directory (flag alias for positional MODEL_DIR)
    #[arg(
        short = 'm',
        long = "model-dir",
        visible_alias = "model",
        value_name = "PATH"
    )]
    model_dir_flag: Option<String>,

    /// Load LoomInfer TOML configuration file (precedence: CLI > Env > TOML > Auto)
    #[arg(long = "config", value_name = "FILE", value_parser = parse_non_empty)]
    config_toml_path: Option<String>,

    /// GPU device index to run on (default: 0, or LOOM_CUDA_DEVICE)
    #[arg(long = "device", value_name = "N", value_parser = parse_device_id)]
    device_id: Option<i32>,

    /// Model ID exposed on /v1/models & /health (default: dir basename)
    #[arg(
        long = "served-model-name",
        visible_alias = "model-id",
        value_name = "NAME"
    )]
    served_model_name: Option<String>,

    /// Require Bearer / x-api-key on /v1/*, /metrics, /system, /hardware
    #[arg(
        long = "api-key",
        env = "LOOM_API_KEY",
        value_name = "KEY",
        hide_env_values = true
    )]
    api_key: Option<String>,

    /// Allow CORS Origin(s) (comma-separated or repeatable; default: off)
    #[arg(
        long = "cors-allow-origin",
        env = "LOOM_CORS_ALLOW_ORIGIN",
        value_name = "ORIGINS",
        value_parser = parse_csv_allow_empty
    )]
    cors_allow_origins: Vec<Vec<String>>,

    /// Extra allowed HTTP Host header values (comma-separated or repeatable; default: loopback + --host)
    #[arg(
        long = "allowed-hosts",
        env = "LOOM_ALLOWED_HOSTS",
        value_name = "HOSTS",
        value_parser = parse_csv_allow_empty
    )]
    allowed_hosts: Vec<Vec<String>>,

    /// Fast synthetic-weights mode (zero disk I/O)
    #[arg(long = "dummy-weights")]
    dummy_weights: bool,

    /// Optional Qwen4 DFlash2 drafter directory
    #[arg(long = "dflash2-dir", value_name = "PATH", value_parser = parse_non_empty)]
    dflash2_dir: Option<String>,

    /// Disable automatic cold-start self-warmup on tiered MoE models
    #[arg(long = "no-warmup")]
    no_warmup: bool,

    /// Truncate model layers (0 = all layers; overrides loom.toml when explicitly passed)
    #[arg(long = "max-layers", value_name = "N")]
    max_layers: Option<u32>,

    /// Physical cores for CPU MoE SpinPool (0 = auto-detect; overrides loom.toml when explicitly passed)
    #[arg(long = "cpu-cores", value_name = "N")]
    cpu_cores: Option<u32>,

    /// Host pinned RAM cap in GiB (0 = Shuttle auto; overrides loom.toml when explicitly passed)
    #[arg(long = "pinned-budget-gib", value_name = "N", value_parser = parse_pinned_gib)]
    pinned_budget_gib: Option<u64>,

    /// Max speculative draft K (auto = model max, 0 = off)
    #[arg(long = "draft-k", value_name = "auto|N", value_parser = parse_draft_k)]
    draft_k: Option<DraftKArg>,

    /// Qwen4 dense backbone precision (bf16 | fp8)
    #[arg(long = "quant", value_name = "bf16|fp8")]
    dense_quant: Option<DenseQuant>,

    /// Cap Shuttle L1 VRAM budget in GiB
    #[arg(long = "vram-budget", value_name = "GiB", value_parser = parse_budget_gib)]
    vram_budget_gib: Option<f64>,

    /// Cap Shuttle L2 Host RAM budget in GiB
    #[arg(long = "ram-budget", value_name = "GiB", value_parser = parse_budget_gib)]
    ram_budget_gib: Option<f64>,

    /// Max pure-prefill chunk size in tokens
    #[arg(
        long = "chunk-size",
        visible_alias = "prefill-chunk-size",
        value_name = "N",
        default_value_t = 16384
    )]
    prefill_chunk_size: usize,

    /// Max concurrent HTTP requests
    #[arg(long = "max-connections", value_name = "N", default_value_t = 256)]
    max_connections: usize,

    /// Unload the model after N idle seconds and reload on inference (0 disables, max 31536000)
    #[arg(
        long = "idle-timeout-secs",
        value_name = "N",
        default_value_t = 0,
        value_parser = clap::value_parser!(u64).range(..=31_536_000)
    )]
    idle_timeout_secs: u64,

    /// Bind address
    #[arg(long = "host", value_name = "ADDR", default_value = "127.0.0.1", value_parser = parse_non_empty)]
    host: String,

    /// Bind port (1..=65535)
    #[arg(long = "port", value_name = "PORT", default_value_t = 8080, value_parser = parse_port)]
    port: u16,

    /// Log output format (text or json)
    #[arg(long = "log-format", value_enum, default_value_t = LogFormat::Text)]
    log_format: LogFormat,

    /// Advanced runtime override key=value (repeatable; forwarded via C ABI)
    #[arg(long = "override", value_name = "KEY=VAL", value_parser = parse_override_kv)]
    overrides: Vec<(String, String)>,
}

fn parse_non_empty(s: &str) -> Result<String, ConfigError> {
    if s.trim().is_empty() {
        Err(ConfigError::InvalidArg("value cannot be empty".to_string()))
    } else {
        Ok(s.to_string())
    }
}

fn parse_csv_allow_empty(raw: &str) -> Result<Vec<String>, ConfigError> {
    let items: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    Ok(items)
}

fn parse_device_id(s: &str) -> Result<i32, ConfigError> {
    let dev = s.parse::<i32>().map_err(|_| {
        ConfigError::InvalidArg(format!("invalid --device: {s} (expected integer >= 0)"))
    })?;
    if dev < 0 {
        return Err(ConfigError::InvalidArg(format!(
            "invalid --device: {s} (must be >= 0)"
        )));
    }
    Ok(dev)
}

fn parse_pinned_gib(s: &str) -> Result<u64, ConfigError> {
    let gib = s
        .parse::<u64>()
        .map_err(|_| ConfigError::InvalidArg(format!("invalid --pinned-budget-gib: {s}")))?;
    if gib > 1_048_576 {
        return Err(ConfigError::InvalidArg(format!(
            "invalid --pinned-budget-gib: {s} (must be <= 1048576 GiB)"
        )));
    }
    Ok(gib)
}

fn parse_draft_k(s: &str) -> Result<DraftKArg, ConfigError> {
    if s.eq_ignore_ascii_case("auto") {
        Ok(DraftKArg::Auto)
    } else {
        let k = s.parse::<u32>().map_err(|_| {
            ConfigError::InvalidArg(format!(
                "invalid --draft-k: {s} (expected 'auto' or 0..=16)"
            ))
        })?;
        if k > 16 {
            return Err(ConfigError::InvalidArg(format!(
                "invalid --draft-k: {s} (expected 'auto' or 0..=16)"
            )));
        }
        Ok(DraftKArg::Fixed(k))
    }
}

fn parse_budget_gib(s: &str) -> Result<f64, ConfigError> {
    let gib = s
        .parse::<f64>()
        .map_err(|_| ConfigError::InvalidArg(format!("invalid budget value: {s}")))?;
    if !gib.is_finite() || gib <= 0.0 || gib > 1_048_576.0 {
        return Err(ConfigError::InvalidArg(format!(
            "invalid budget value: {s} (must be > 0 and <= 1048576)"
        )));
    }
    Ok(gib)
}

fn parse_port(s: &str) -> Result<u16, ConfigError> {
    let p = s.parse::<u16>().map_err(|_| {
        ConfigError::InvalidArg(format!("invalid --port: {s} (expected integer 1..=65535)"))
    })?;
    if p == 0 {
        return Err(ConfigError::InvalidArg(
            "invalid --port: 0 (expected integer 1..=65535)".to_string(),
        ));
    }
    Ok(p)
}

fn parse_override_kv(s: &str) -> Result<(String, String), ConfigError> {
    let Some((k, v)) = s.split_once('=') else {
        return Err(ConfigError::InvalidArg(format!(
            "invalid --override '{s}' (expected KEY=VALUE format)"
        )));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(ConfigError::InvalidArg(
            "override key cannot be empty".to_string(),
        ));
    }
    let val = v.trim();
    if val.is_empty() {
        return Err(ConfigError::InvalidArg(format!(
            "override '{key}' value cannot be empty"
        )));
    }
    Ok((key.to_string(), val.to_string()))
}

#[derive(Debug, Clone)]
pub struct CliConfig {
    pub model_dir: String,
    pub config_toml_path: Option<String>,
    pub device_id: Option<i32>,
    pub served_model_name: Option<String>,
    pub api_key: Option<RedactedSecret>,
    pub cors_allow_origins: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub dummy_weights: bool,
    pub max_layers: Option<u32>,
    pub cpu_cores: Option<u32>,
    pub pinned_budget_gib: Option<u64>,
    pub draft_k: Option<u32>,
    pub dflash2_dir: Option<String>,
    pub no_warmup: bool,
    pub dense_quant: Option<DenseQuant>,
    pub vram_budget_gib: Option<f64>,
    pub ram_budget_gib: Option<f64>,
    pub prefill_chunk_size: usize,
    pub max_connections: usize,
    pub idle_timeout_secs: u64,
    pub host: String,
    pub port: u16,
    pub log_format: LogFormat,
    pub overrides: Vec<(String, String)>,
}

impl CliConfig {
    /// Parse process command-line arguments (handles `-h`/`--help` and `-V`/`--version`).
    pub fn parse_from_env() -> Result<Self, clap::Error> {
        let matches = RawCliArgs::command().try_get_matches()?;
        let api_key_from_env = matches.value_source("api_key") == Some(ValueSource::EnvVariable);
        let raw = RawCliArgs::from_arg_matches(&matches)?;
        Self::from_raw(raw, api_key_from_env).map_err(|err| {
            let kind = match err {
                ConfigError::MissingModelDir => clap::error::ErrorKind::MissingRequiredArgument,
                _ => clap::error::ErrorKind::ValueValidation,
            };
            clap::Error::raw(kind, err)
        })
    }

    /// Parse explicit argv slice (used in unit tests).
    pub fn parse_from_iter<I, T>(iter: I) -> Result<Self, ConfigError>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let matches = RawCliArgs::command()
            .try_get_matches_from(iter)
            .map_err(ConfigError::Cli)?;
        let api_key_from_env = matches.value_source("api_key") == Some(ValueSource::EnvVariable);
        let raw = RawCliArgs::from_arg_matches(&matches).map_err(ConfigError::Cli)?;
        Self::from_raw(raw, api_key_from_env)
    }

    fn from_raw(raw: RawCliArgs, api_key_from_env: bool) -> Result<Self, ConfigError> {
        let model_dir = raw.model_dir_flag.or(raw.model_dir_pos).unwrap_or_default();
        if !raw.dummy_weights && model_dir.is_empty() {
            return Err(ConfigError::MissingModelDir);
        }
        // Treat an exported empty/whitespace `LOOM_API_KEY=""` (common in Docker/Compose
        // templates such as `LOOM_API_KEY: "${LOOM_API_KEY:-}"`) as unset while still
        // rejecting an explicit empty `--api-key ""` flag on the command line.
        let api_key = match raw.api_key {
            Some(ref k) if api_key_from_env && k.trim().is_empty() => None,
            Some(ref k) => Some(RedactedSecret::parse(k)?),
            None => None,
        };
        if raw.prefill_chunk_size == 0 {
            return Err(ConfigError::InvalidArg(
                "--chunk-size / --prefill-chunk-size must be >= 1".to_string(),
            ));
        }
        if raw.max_connections == 0 {
            return Err(ConfigError::InvalidArg(
                "--max-connections must be >= 1".to_string(),
            ));
        }
        let cors_allow_origins: Vec<String> =
            raw.cors_allow_origins.into_iter().flatten().collect();
        let allowed_hosts: Vec<String> = raw.allowed_hosts.into_iter().flatten().collect();

        Ok(Self {
            model_dir,
            config_toml_path: raw.config_toml_path,
            device_id: raw.device_id,
            served_model_name: raw.served_model_name,
            api_key,
            cors_allow_origins,
            allowed_hosts,
            dummy_weights: raw.dummy_weights,
            max_layers: raw.max_layers,
            cpu_cores: raw.cpu_cores,
            pinned_budget_gib: raw.pinned_budget_gib,
            draft_k: raw.draft_k.and_then(DraftKArg::into_option),
            dflash2_dir: raw.dflash2_dir,
            no_warmup: raw.no_warmup,
            dense_quant: raw.dense_quant,
            vram_budget_gib: raw.vram_budget_gib,
            ram_budget_gib: raw.ram_budget_gib,
            prefill_chunk_size: raw.prefill_chunk_size,
            max_connections: raw.max_connections,
            idle_timeout_secs: raw.idle_timeout_secs,
            host: raw.host,
            port: raw.port,
            log_format: raw.log_format,
            overrides: raw.overrides,
        })
    }

    /// Build the typed C ABI `EngineInitConfig` directly without mutating process environment variables.
    pub fn to_engine_init_config(&self) -> EngineInitConfig {
        EngineInitConfig {
            hf_model_dir: self.model_dir.clone(),
            config_toml_path: self.config_toml_path.clone(),
            dense_quant: self.dense_quant.map(|q| q.as_str().to_string()),
            draft_model_dir: self.dflash2_dir.clone(),
            pinned_budget_bytes: self
                .pinned_budget_gib
                .map(|g| g.saturating_mul(1024 * 1024 * 1024)),
            vram_budget_gib: self.vram_budget_gib,
            ram_budget_gib: self.ram_budget_gib,
            device_id: self.device_id,
            cpu_compute_cores: self.cpu_cores,
            max_layers_override: self.max_layers,
            dummy_weights: self.dummy_weights,
            auto_warmup: self.no_warmup.then_some(false),
            overrides: self.overrides.clone(),
        }
    }

    pub fn resolve_served_model_id(&self) -> String {
        if let Some(name) = self.served_model_name.as_deref() {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        if !self.model_dir.is_empty() {
            if let Some(base) = Path::new(&self.model_dir)
                .file_name()
                .and_then(|s| s.to_str())
            {
                let trimmed = base.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_string();
                }
            }
        }
        if self.dummy_weights {
            "loom-dummy".to_string()
        } else {
            "loom-model".to_string()
        }
    }

    pub fn validate_paths(&self) -> Result<(), ConfigError> {
        if let Some(ref toml_path) = self.config_toml_path {
            let p = Path::new(toml_path);
            if !p.exists() {
                return Err(ConfigError::PathNotFound {
                    flag: "--config file",
                    path: toml_path.clone(),
                });
            }
            if p.is_dir() {
                return Err(ConfigError::InvalidPathKind {
                    flag: "--config path",
                    path: toml_path.clone(),
                    expected: "a TOML file",
                });
            }
        }

        if let Some(ref df_dir) = self.dflash2_dir {
            let p = Path::new(df_dir);
            if !p.exists() {
                return Err(ConfigError::PathNotFound {
                    flag: "--dflash2-dir",
                    path: df_dir.clone(),
                });
            }
            if !p.is_dir() {
                return Err(ConfigError::InvalidPathKind {
                    flag: "--dflash2-dir",
                    path: df_dir.clone(),
                    expected: "a directory",
                });
            }
        }

        if !self.dummy_weights {
            let dir = Path::new(&self.model_dir);
            if !dir.exists() {
                return Err(ConfigError::PathNotFound {
                    flag: "model directory",
                    path: self.model_dir.clone(),
                });
            }
            if !dir.is_dir() {
                return Err(ConfigError::InvalidPathKind {
                    flag: "model path",
                    path: self.model_dir.clone(),
                    expected: "a Hugging Face checkpoint directory",
                });
            }
            if !dir.join("config.json").is_file() {
                return Err(ConfigError::MissingModelFile {
                    file: "config.json",
                    model_dir: self.model_dir.clone(),
                });
            }
            let has_tok = dir.join("tokenizer.json").is_file()
                || dir
                    .join("tokenizer-compat")
                    .join("tokenizer.json")
                    .is_file();
            if !has_tok {
                return Err(ConfigError::MissingModelFile {
                    file: "tokenizer.json (or tokenizer-compat/tokenizer.json)",
                    model_dir: self.model_dir.clone(),
                });
            }
        }
        Ok(())
    }

    pub fn load_tokenizer(&self) -> Result<Tokenizer, ConfigError> {
        let has_tok = !self.model_dir.is_empty()
            && (Path::new(&self.model_dir).join("tokenizer.json").exists()
                || Path::new(&self.model_dir)
                    .join("tokenizer-compat")
                    .join("tokenizer.json")
                    .exists());
        if has_tok {
            Tokenizer::from_model_dir(&self.model_dir).map_err(|e| ConfigError::TokenizerLoad {
                model_dir: self.model_dir.clone(),
                detail: e.to_string(),
            })
        } else if self.dummy_weights {
            Ok(Tokenizer::dummy())
        } else {
            Err(ConfigError::MissingModelFile {
                file: "tokenizer.json (or tokenizer-compat/tokenizer.json)",
                model_dir: self.model_dir.clone(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "loom_cli_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn parses_flags_redacts_api_key_and_rejects_invalid_values() {
        for bad_port in ["0", "-1", "65536", "abc", ""] {
            assert!(CliConfig::parse_from_iter([
                "loom-server",
                "--dummy-weights",
                "--port",
                bad_port
            ])
            .is_err());
        }
        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--config", ""]).is_err()
        );
        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--host", ""]).is_err()
        );
        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--unknown-flag"])
                .is_err()
        );

        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--draft-k", "17"])
                .is_err()
        );
        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--api-key", "   "])
                .is_err()
        );

        let zero_cfg = CliConfig::parse_from_iter([
            "loom-server",
            "--dummy-weights",
            "--max-layers",
            "0",
            "--cpu-cores",
            "0",
            "--pinned-budget-gib",
            "0",
        ])
        .unwrap();
        let init_zero = zero_cfg.to_engine_init_config();
        assert_eq!(init_zero.max_layers_override, Some(0));
        assert_eq!(init_zero.cpu_compute_cores, Some(0));
        assert_eq!(init_zero.pinned_budget_bytes, Some(0));

        let cfg = CliConfig::parse_from_iter([
            "loom-server",
            "--dummy-weights",
            "--api-key",
            " sk-super-secret ",
            "--cors-allow-origin",
            "http://localhost:5173, http://127.0.0.1:3000",
            "--allowed-hosts",
            "mybox.local, 10.0.0.50",
            "--override",
            "kv.paged_max_blocks=64",
            "--log-format",
            "json",
        ])
        .unwrap();

        assert_eq!(
            cfg.api_key.as_ref().map(|k| k.as_str()),
            Some("sk-super-secret")
        );
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-super-secret"));
        assert!(dbg.contains("<redacted>"));
        assert_eq!(
            cfg.cors_allow_origins,
            vec!["http://localhost:5173", "http://127.0.0.1:3000"]
        );
        assert_eq!(cfg.allowed_hosts, vec!["mybox.local", "10.0.0.50"]);
        assert_eq!(
            cfg.overrides,
            vec![("kv.paged_max_blocks".to_string(), "64".to_string())]
        );
        assert_eq!(cfg.log_format, LogFormat::Json);

        // Regression test: valid `--draft-k` values (`auto`, `0`, `4`) must parse cleanly via clap.
        let dk_auto =
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--draft-k", "auto"])
                .unwrap();
        assert_eq!(dk_auto.draft_k, None);
        let dk_zero =
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--draft-k", "0"])
                .unwrap();
        assert_eq!(dk_zero.draft_k, Some(0));
        let dk_four =
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--draft-k", "4"])
                .unwrap();
        assert_eq!(dk_four.draft_k, Some(4));
    }

    #[test]
    fn idle_timeout_defaults_to_disabled_and_accepts_at_most_one_year() {
        let defaults = CliConfig::parse_from_iter(["loom-server", "--dummy-weights"]).unwrap();
        assert_eq!(defaults.idle_timeout_secs, 0);
        let args = ["loom-server", "--dummy-weights", "--idle-timeout-secs"];
        assert!(CliConfig::parse_from_iter(args).is_err());
        let parse = |value| CliConfig::parse_from_iter(args.into_iter().chain([value]));
        for (value, expected) in [("0", 0), ("1", 1), ("300", 300), ("31536000", 31_536_000)] {
            assert_eq!(parse(value).unwrap().idle_timeout_secs, expected);
        }
        for value in [
            "",
            "-1",
            "1.5",
            "abc",
            "--no-warmup",
            "31536001",
            "18446744073709551615",
        ] {
            assert!(parse(value).is_err(), "accepted timeout {value:?}");
        }
    }

    #[test]
    fn validates_model_and_config_paths() {
        let root = unique_tmp_dir("paths");
        fs::create_dir_all(&root).unwrap();

        let mut cfg =
            CliConfig::parse_from_iter(["loom-server", &root.join("missing").to_string_lossy()])
                .unwrap();
        assert!(matches!(
            cfg.validate_paths(),
            Err(ConfigError::PathNotFound { .. })
        ));

        let file = root.join("file");
        fs::write(&file, "x").unwrap();
        cfg.model_dir = file.to_string_lossy().to_string();
        assert!(matches!(
            cfg.validate_paths(),
            Err(ConfigError::InvalidPathKind { .. })
        ));

        let mdir = root.join("model");
        fs::create_dir_all(&mdir).unwrap();
        cfg.model_dir = mdir.to_string_lossy().to_string();
        assert!(matches!(
            cfg.validate_paths(),
            Err(ConfigError::MissingModelFile {
                file: "config.json",
                ..
            })
        ));

        fs::write(mdir.join("config.json"), "{}").unwrap();
        assert!(matches!(
            cfg.validate_paths(),
            Err(ConfigError::MissingModelFile { file, .. }) if file.contains("tokenizer.json")
        ));

        fs::write(mdir.join("tokenizer.json"), "{}").unwrap();
        assert!(cfg.validate_paths().is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_empty_override_value_and_zero_bounds() {
        assert!(CliConfig::parse_from_iter([
            "loom-server",
            "--dummy-weights",
            "--override",
            "qwen4_lmhead_quant=",
        ])
        .is_err());
        assert!(
            CliConfig::parse_from_iter(["loom-server", "--dummy-weights", "--api-key", ""])
                .is_err()
        );
        assert!(CliConfig::parse_from_iter([
            "loom-server",
            "--dummy-weights",
            "--chunk-size",
            "0"
        ])
        .is_err());
        assert!(CliConfig::parse_from_iter([
            "loom-server",
            "--dummy-weights",
            "--max-connections",
            "0"
        ])
        .is_err());
    }

    #[test]
    fn empty_env_api_key_is_unset_while_cli_empty_api_key_is_rejected() {
        let base_raw = |key: Option<&str>| RawCliArgs {
            model_dir_pos: None,
            model_dir_flag: None,
            config_toml_path: None,
            device_id: None,
            served_model_name: None,
            api_key: key.map(str::to_string),
            cors_allow_origins: Vec::new(),
            allowed_hosts: Vec::new(),
            dummy_weights: true,
            max_layers: None,
            cpu_cores: None,
            pinned_budget_gib: None,
            draft_k: None,
            dflash2_dir: None,
            no_warmup: false,
            dense_quant: None,
            vram_budget_gib: None,
            ram_budget_gib: None,
            prefill_chunk_size: 2048,
            max_connections: 256,
            idle_timeout_secs: 0,
            host: "127.0.0.1".to_string(),
            port: 8080,
            log_format: LogFormat::Text,
            overrides: Vec::new(),
        };

        let empty_env = CliConfig::from_raw(base_raw(Some("")), true).unwrap();
        assert!(empty_env.api_key.is_none());

        let ws_env = CliConfig::from_raw(base_raw(Some("   \t ")), true).unwrap();
        assert!(ws_env.api_key.is_none());

        let valid_env = CliConfig::from_raw(base_raw(Some(" sk-env-key ")), true).unwrap();
        assert_eq!(
            valid_env.api_key.as_ref().map(|k| k.as_str()),
            Some("sk-env-key")
        );

        assert!(CliConfig::from_raw(base_raw(Some("")), false).is_err());
        assert!(CliConfig::from_raw(base_raw(Some("   ")), false).is_err());
    }
}
