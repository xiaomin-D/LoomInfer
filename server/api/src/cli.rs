//! CLI argument parsing, help text, and tokenizer loading for `loom-server`.

use loom_tokenizer::Tokenizer;
use std::env;
use std::path::Path;
use std::process;

#[derive(Clone)]
pub(crate) struct CliConfig {
    pub(crate) model_dir: String,
    pub(crate) config_toml_path: Option<String>,
    pub(crate) device_id: Option<i32>,
    pub(crate) served_model_name: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) cors_allow_origins: Vec<String>,
    pub(crate) allowed_hosts: Vec<String>,
    pub(crate) dummy_weights: bool,
    pub(crate) max_layers: u32,
    pub(crate) cpu_cores: u32,
    pub(crate) pinned_budget_gib: u64,
    pub(crate) draft_k: Option<u32>,
    pub(crate) dflash2_dir: Option<String>,
    pub(crate) no_warmup: bool,
    pub(crate) dense_quant: Option<String>,
    pub(crate) vram_budget_gib: Option<f64>,
    pub(crate) ram_budget_gib: Option<f64>,
    pub(crate) prefill_chunk_size: usize,
    pub(crate) max_connections: usize,
    pub(crate) host: String,
    pub(crate) port: u16,
}

impl std::fmt::Debug for CliConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CliConfig")
            .field("model_dir", &self.model_dir)
            .field("config_toml_path", &self.config_toml_path)
            .field("device_id", &self.device_id)
            .field("served_model_name", &self.served_model_name)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("cors_allow_origins", &self.cors_allow_origins)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("dummy_weights", &self.dummy_weights)
            .field("max_layers", &self.max_layers)
            .field("cpu_cores", &self.cpu_cores)
            .field("pinned_budget_gib", &self.pinned_budget_gib)
            .field("draft_k", &self.draft_k)
            .field("dflash2_dir", &self.dflash2_dir)
            .field("no_warmup", &self.no_warmup)
            .field("dense_quant", &self.dense_quant)
            .field("vram_budget_gib", &self.vram_budget_gib)
            .field("ram_budget_gib", &self.ram_budget_gib)
            .field("prefill_chunk_size", &self.prefill_chunk_size)
            .field("max_connections", &self.max_connections)
            .field("host", &self.host)
            .field("port", &self.port)
            .finish()
    }
}

fn parse_csv_env(var_name: &str) -> Vec<String> {
    env::var(var_name)
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            model_dir: String::new(),
            config_toml_path: None,
            device_id: None,
            served_model_name: None,
            api_key: env::var("LOOM_API_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            cors_allow_origins: parse_csv_env("LOOM_CORS_ALLOW_ORIGIN"),
            allowed_hosts: parse_csv_env("LOOM_ALLOWED_HOSTS"),
            dummy_weights: false,
            max_layers: 0,
            cpu_cores: 0,
            pinned_budget_gib: 0,
            draft_k: None,
            dflash2_dir: None,
            no_warmup: false,
            dense_quant: None,
            vram_budget_gib: None,
            ram_budget_gib: None,
            prefill_chunk_size: 16384,
            max_connections: 256,
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

pub(crate) fn resolve_served_model_id(cfg: &CliConfig) -> String {
    if let Some(name) = cfg.served_model_name.as_deref() {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if !cfg.model_dir.is_empty() {
        if let Some(base) = Path::new(&cfg.model_dir)
            .file_name()
            .and_then(|s| s.to_str())
        {
            let trimmed = base.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    if cfg.dummy_weights {
        "loom-dummy".to_string()
    } else {
        "loom-model".to_string()
    }
}

pub(crate) fn usage_text() -> &'static str {
    concat!(
        "Usage: loom-server [MODEL_DIR] [OPTIONS]\n",
        "\n",
        "Examples:\n",
        "  loom-server /path/to/Qwen4-35B-A3B-NVFP4 --quant fp8 --port 8080\n",
        "  loom-server /path/to/Hy4-flash-NVFP4 --port 8080\n",
        "  loom-server /path/to/DeepSeek-V4.1-Flash --config loom.toml --port 8080\n",
        "  loom-server --dummy-weights --port 8080\n",
        "\n",
        "Options:\n",
        "  -m, --model, --model-dir <PATH>  Hugging Face model directory (safetensors + tokenizer.json)\n",
        "  --config <FILE>                  Load LoomInfer TOML configuration file (precedence: CLI > Env > TOML > Auto)\n",
        "  --device <N>                     GPU device index to run on (default: 0, or LOOM_CUDA_DEVICE)\n",
        "  --served-model-name <NAME>       Model ID exposed on /v1/models & /health (default: dir basename)\n",
        "  --draft-k <auto|N>               Max speculative draft K (auto = model max, 0 = off; default: auto)\n",
        "  --dflash2-dir <PATH>             Optional Qwen4 DFlash2 drafter directory (LOOM_DFLASH2_DIR)\n",
        "  --no-warmup                      Disable automatic cold-start self-warmup on tiered MoE models\n",
        "  --quant <bf16|fp8>               Qwen4 dense backbone precision (sets LOOM_QWEN4_DENSE_QUANT)\n",
        "  --vram-budget <GiB>              Cap Shuttle L1 VRAM budget in GiB (sets LOOM_VRAM_BUDGET_GIB)\n",
        "  --ram-budget <GiB>               Cap Shuttle L2 Host RAM budget in GiB (sets LOOM_RAM_BUDGET_GIB)\n",
        "  --api-key <KEY>                  Require Bearer / x-api-key on /v1/*, /metrics, /system, /hardware (or LOOM_API_KEY)\n",
        "  --cors-allow-origin <ORIGINS>    Allow CORS Origin(s) (comma-separated or repeatable; default: off; or LOOM_CORS_ALLOW_ORIGIN)\n",
        "  --allowed-hosts <HOSTS>          Extra allowed HTTP Host header values (comma-separated; default: loopback + --host)\n",
        "  --dummy-weights                  Fast <1s synthetic-weights mode (0 disk I/O)\n",
        "  --max-layers <N>                 Truncate model layers (0 = all layers, default: 0)\n",
        "  --cpu-cores <N>                  Physical cores for CPU MoE SpinPool (0 = auto-detect, default: 0)\n",
        "  --pinned-budget-gib <N>          Host pinned RAM cap in GiB (0 = Shuttle auto, default: 0)\n",
        "  --chunk-size <N>                 Max pure-prefill chunk size in tokens (default: 16384)\n",
        "  --max-connections <N>            Max concurrent HTTP connections (default: 256)\n",
        "  --host <ADDR>                    Bind address (default: 127.0.0.1)\n",
        "  --port <PORT>                    Bind port (default: 8080)\n",
        "  -V, --version                    Print version and exit\n",
        "  -h, --help                       Show this help message\n",
        "\n",
        "Environment:\n",
        "  LOOM_L3_CACHE_DIR=<DIR>          Persist hot-expert profile (shuttle_experts.prof) & L3 Radix cache\n",
        "  LOOM_API_KEY=<KEY>               Default Bearer / x-api-key token if --api-key is omitted\n",
        "  LOOM_CORS_ALLOW_ORIGIN=<ORIGINS> Default comma-separated CORS allowlist (default: off)\n",
        "  LOOM_ALLOWED_HOSTS=<HOSTS>       Default comma-separated extra allowed Host headers"
    )
}

pub(crate) fn print_usage() {
    eprintln!("{}", usage_text());
}

pub(crate) fn parse_cli_args(args: &[String]) -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg {
            "-h" | "--help" => {
                println!("{}", usage_text());
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("loom-server {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            "-m" | "--model" | "--model-dir" => {
                cfg.model_dir = next_val(&mut i, arg)?;
            }
            "--config" => {
                let p = next_val(&mut i, "--config")?;
                if p.trim().is_empty() {
                    return Err("--config path cannot be empty".to_string());
                }
                cfg.config_toml_path = Some(p);
            }
            "--device" => {
                let v = next_val(&mut i, "--device")?;
                let dev = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --device: {v} (expected integer >= 0)"))?;
                if dev < 0 {
                    return Err(format!("invalid --device: {v} (must be >= 0)"));
                }
                cfg.device_id = Some(dev);
            }
            "--served-model-name" => {
                cfg.served_model_name = Some(next_val(&mut i, "--served-model-name")?);
            }
            "--api-key" => {
                let k = next_val(&mut i, "--api-key")?;
                cfg.api_key = if k.trim().is_empty() { None } else { Some(k) };
            }
            "--cors-allow-origin" => {
                let raw = next_val(&mut i, "--cors-allow-origin")?;
                let items: Vec<String> = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if items.is_empty() {
                    return Err("--cors-allow-origin cannot be empty".to_string());
                }
                cfg.cors_allow_origins.extend(items);
            }
            "--allowed-hosts" => {
                let raw = next_val(&mut i, "--allowed-hosts")?;
                let items: Vec<String> = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if items.is_empty() {
                    return Err("--allowed-hosts cannot be empty".to_string());
                }
                cfg.allowed_hosts.extend(items);
            }
            "--dummy-weights" => {
                cfg.dummy_weights = true;
            }
            "--dflash2-dir" => {
                let d = next_val(&mut i, "--dflash2-dir")?;
                if d.trim().is_empty() {
                    return Err("--dflash2-dir path cannot be empty".to_string());
                }
                cfg.dflash2_dir = Some(d);
            }
            "--no-warmup" => {
                cfg.no_warmup = true;
            }
            "--max-layers" => {
                let v = next_val(&mut i, "--max-layers")?;
                cfg.max_layers = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-layers: {v}"))?;
            }
            "--cpu-cores" => {
                let v = next_val(&mut i, "--cpu-cores")?;
                cfg.cpu_cores = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --cpu-cores: {v}"))?;
            }
            "--pinned-budget-gib" => {
                let v = next_val(&mut i, "--pinned-budget-gib")?;
                let gib = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --pinned-budget-gib: {v}"))?;
                if gib > 1_048_576 {
                    return Err(format!(
                        "invalid --pinned-budget-gib: {v} (must be <= 1048576 GiB)"
                    ));
                }
                cfg.pinned_budget_gib = gib;
            }
            "--draft-k" => {
                let v = next_val(&mut i, "--draft-k")?;
                if v.eq_ignore_ascii_case("auto") {
                    cfg.draft_k = None;
                } else {
                    cfg.draft_k = Some(
                        v.parse::<u32>()
                            .map_err(|_| {
                                format!("invalid --draft-k: {v} (expected 'auto' or 0..=16)")
                            })?
                            .min(16),
                    );
                }
            }
            "--quant" => {
                let v = next_val(&mut i, "--quant")?.to_ascii_lowercase();
                if v != "bf16" && v != "fp8" {
                    return Err(format!("invalid --quant: {v} (expected 'bf16' or 'fp8')"));
                }
                cfg.dense_quant = Some(v);
            }
            "--vram-budget" => {
                let v = next_val(&mut i, "--vram-budget")?;
                let gib = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --vram-budget: {v}"))?;
                if !gib.is_finite() || gib <= 0.0 || gib > 1_048_576.0 {
                    return Err(format!(
                        "invalid --vram-budget: {v} (must be > 0 and <= 1048576)"
                    ));
                }
                cfg.vram_budget_gib = Some(gib);
            }
            "--ram-budget" => {
                let v = next_val(&mut i, "--ram-budget")?;
                let gib = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --ram-budget: {v}"))?;
                if !gib.is_finite() || gib <= 0.0 || gib > 1_048_576.0 {
                    return Err(format!(
                        "invalid --ram-budget: {v} (must be > 0 and <= 1048576)"
                    ));
                }
                cfg.ram_budget_gib = Some(gib);
            }
            "--chunk-size" => {
                let v = next_val(&mut i, "--chunk-size")?;
                cfg.prefill_chunk_size = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --chunk-size: {v}"))?
                    .max(1);
            }
            "--max-connections" => {
                let v = next_val(&mut i, "--max-connections")?;
                cfg.max_connections = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-connections: {v}"))?
                    .max(1);
            }
            "--host" => {
                let h = next_val(&mut i, "--host")?;
                if h.trim().is_empty() {
                    return Err("--host cannot be empty".to_string());
                }
                cfg.host = h;
            }
            "--port" => {
                let v = next_val(&mut i, "--port")?;
                let p = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port: {v} (expected integer 1..=65535)"))?;
                if p == 0 {
                    return Err("invalid --port: 0 (expected integer 1..=65535)".to_string());
                }
                cfg.port = p;
            }
            other if !other.starts_with('-') && cfg.model_dir.is_empty() => {
                cfg.model_dir = other.to_string();
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if !cfg.dummy_weights && cfg.model_dir.is_empty() {
        return Err(
            "missing model directory: pass <MODEL_DIR>, --model-dir <PATH>, or --dummy-weights"
                .to_string(),
        );
    }
    Ok(cfg)
}

pub(crate) fn validate_cli_paths(cfg: &CliConfig) -> Result<(), String> {
    if let Some(ref toml_path) = cfg.config_toml_path {
        let p = Path::new(toml_path);
        if !p.exists() {
            return Err(format!("--config file '{toml_path}' does not exist"));
        }
        if p.is_dir() {
            return Err(format!(
                "--config path '{toml_path}' is a directory (expected a TOML file)"
            ));
        }
    }

    if let Some(ref df_dir) = cfg.dflash2_dir {
        let p = Path::new(df_dir);
        if !p.exists() {
            return Err(format!("--dflash2-dir '{df_dir}' does not exist"));
        }
        if !p.is_dir() {
            return Err(format!("--dflash2-dir '{df_dir}' is not a directory"));
        }
    }

    if !cfg.dummy_weights {
        let dir = Path::new(&cfg.model_dir);
        if !dir.exists() {
            return Err(format!(
                "model directory '{}' does not exist",
                cfg.model_dir
            ));
        }
        if !dir.is_dir() {
            return Err(format!(
                "model path '{}' is not a directory (expected a Hugging Face checkpoint directory)",
                cfg.model_dir
            ));
        }
        let config_json = dir.join("config.json");
        if !config_json.is_file() {
            return Err(format!(
                "missing config.json in model directory '{}' (expected a Hugging Face safetensors checkpoint)",
                cfg.model_dir
            ));
        }
        let has_tok = dir.join("tokenizer.json").is_file()
            || dir
                .join("tokenizer-compat")
                .join("tokenizer.json")
                .is_file();
        if !has_tok {
            return Err(format!(
                "missing tokenizer.json (or tokenizer-compat/tokenizer.json) in model directory '{}'",
                cfg.model_dir
            ));
        }
    }
    Ok(())
}

pub(crate) fn load_tokenizer(cfg: &CliConfig) -> Result<Tokenizer, String> {
    let has_tok = !cfg.model_dir.is_empty()
        && (Path::new(&cfg.model_dir).join("tokenizer.json").exists()
            || Path::new(&cfg.model_dir)
                .join("tokenizer-compat")
                .join("tokenizer.json")
                .exists());
    if has_tok {
        Tokenizer::from_model_dir(&cfg.model_dir)
            .map_err(|e| format!("failed to load tokenizer from {}: {e}", cfg.model_dir))
    } else if cfg.dummy_weights {
        Ok(Tokenizer::dummy())
    } else {
        Err(format!(
            "missing tokenizer.json (or tokenizer-compat/tokenizer.json) in model directory '{}'",
            cfg.model_dir
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_cli_args, validate_cli_paths, CliConfig};
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn mk(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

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
    fn rejects_invalid_ports_configs_hosts_and_unknown_flags() {
        for bad_port in ["0", "-1", "65536", "abc", ""] {
            let err = parse_cli_args(&mk(&["loom-server", "--dummy-weights", "--port", bad_port]))
                .unwrap_err();
            assert!(err.contains("invalid --port"), "port={bad_port}: {err}");
        }
        let err_empty_cfg =
            parse_cli_args(&mk(&["loom-server", "--dummy-weights", "--config", ""])).unwrap_err();
        assert!(err_empty_cfg.contains("--config"), "got: {err_empty_cfg}");

        let err_empty_host =
            parse_cli_args(&mk(&["loom-server", "--dummy-weights", "--host", ""])).unwrap_err();
        assert!(err_empty_host.contains("--host"), "got: {err_empty_host}");

        let err_unknown =
            parse_cli_args(&mk(&["loom-server", "--dummy-weights", "--unknown-flag"])).unwrap_err();
        assert!(
            err_unknown.contains("unknown argument"),
            "got: {err_unknown}"
        );

        let sec = parse_cli_args(&mk(&[
            "loom-server",
            "--dummy-weights",
            "--cors-allow-origin",
            "http://localhost:5173, http://127.0.0.1:3000",
            "--allowed-hosts",
            "mybox.local, 10.0.0.50",
        ]))
        .expect("should parse --cors-allow-origin and --allowed-hosts");
        assert_eq!(
            sec.cors_allow_origins,
            vec![
                "http://localhost:5173".to_string(),
                "http://127.0.0.1:3000".to_string()
            ]
        );
        assert_eq!(
            sec.allowed_hosts,
            vec!["mybox.local".to_string(), "10.0.0.50".to_string()]
        );
        assert!(parse_cli_args(&mk(&[
            "loom-server",
            "--dummy-weights",
            "--cors-allow-origin",
            "   "
        ]))
        .is_err());
        assert!(parse_cli_args(&mk(&[
            "loom-server",
            "--dummy-weights",
            "--allowed-hosts",
            ""
        ]))
        .is_err());
    }

    #[test]
    fn validates_missing_model_dir_config_tokenizer_and_toml_paths() {
        let root = unique_tmp_dir("paths");
        fs::create_dir_all(&root).unwrap();

        // 1. Non-existent model dir
        let mut cfg = CliConfig {
            model_dir: root.join("does_not_exist").to_string_lossy().to_string(),
            ..Default::default()
        };
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("does not exist"), "got: {err}");

        // 2. Model path is a file, not a directory
        let not_a_dir = root.join("regular_file");
        fs::write(&not_a_dir, "hello").unwrap();
        cfg.model_dir = not_a_dir.to_string_lossy().to_string();
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("is not a directory"), "got: {err}");

        // 3. Model dir exists but missing config.json
        let mdir = root.join("partial_model");
        fs::create_dir_all(&mdir).unwrap();
        cfg.model_dir = mdir.to_string_lossy().to_string();
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("missing config.json"), "got: {err}");

        // 4. Model dir has config.json but missing tokenizer.json
        fs::write(
            mdir.join("config.json"),
            r#"{"architectures":["Qwen4MoeForCausalLM"]}"#,
        )
        .unwrap();
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("missing tokenizer.json"), "got: {err}");

        // 5. Model dir with both config.json and tokenizer.json passes path validation
        fs::write(mdir.join("tokenizer.json"), "{}").unwrap();
        assert!(validate_cli_paths(&cfg).is_ok());

        // 6. Missing --config file & directory passed as --config fail crisply
        cfg.config_toml_path = Some(root.join("missing.toml").to_string_lossy().to_string());
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("--config file"), "got: {err}");

        cfg.config_toml_path = Some(mdir.to_string_lossy().to_string());
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(err.contains("is a directory"), "got: {err}");

        // 7. Missing or non-directory --dflash2-dir fails fast before model load
        cfg.config_toml_path = None;
        cfg.dflash2_dir = Some(root.join("missing_dflash2").to_string_lossy().to_string());
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(
            err.contains("--dflash2-dir") && err.contains("does not exist"),
            "got: {err}"
        );

        cfg.dflash2_dir = Some(not_a_dir.to_string_lossy().to_string());
        let err = validate_cli_paths(&cfg).unwrap_err();
        assert!(
            err.contains("--dflash2-dir") && err.contains("is not a directory"),
            "got: {err}"
        );

        cfg.dflash2_dir = Some(mdir.to_string_lossy().to_string());
        assert!(validate_cli_paths(&cfg).is_ok());

        let _ = fs::remove_dir_all(&root);
    }
}
