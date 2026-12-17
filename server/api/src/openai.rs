//! OpenAI-compatible DTO parsing, validation, multi-model Reasoning/ToolCall streaming parser
//! (Hy4 `<tool_call:opensource>`, Qwen4 `<tool_call><function=...>`, and DeepSeek-V4.1 `<｜DSML｜ calls>`),
//! and JSON/SSE formatters.

use crate::worker::TokenLogprobInfo;
use loom_ffi::{LoomModelCapabilities, LoomTelemetrySnapshot, LOOM_MAX_TOP_LOGPROBS};
use loom_scheduler::SchedulerStats;
use loom_tokenizer::json::{json_escape, parse_json, push_json_escaped, JsonValue};
use loom_tokenizer::{
    ChatMessage, ChatRole, ReasoningEffort, ResponseFormat, ToolCall, ARG_KEY_BEGIN_TOKEN,
    ARG_KEY_END_TOKEN, ARG_VALUE_BEGIN_TOKEN, ARG_VALUE_END_TOKEN, DSV41_DSML_CALLS_BEGIN,
    DSV41_DSML_CALLS_END, DSV41_DSML_INVOKE_BEGIN, DSV41_DSML_INVOKE_END, DSV41_DSML_PARAM_BEGIN,
    DSV41_DSML_PARAM_END, QWEN_TOOL_CALL_BEGIN_TOKEN, QWEN_TOOL_CALL_END_TOKEN, THINK_BEGIN_TOKEN,
    THINK_END_TOKEN, TOOL_CALLS_BEGIN_TOKEN, TOOL_CALLS_END_TOKEN, TOOL_CALL_BEGIN_TOKEN,
    TOOL_CALL_END_TOKEN,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

pub const THOUGHT_BEGIN_TOKEN: &str = "<|thought|>";
pub const THOUGHT_END_TOKEN: &str = "<|/thought|>";

pub fn next_tool_call_id(prefix: &str) -> String {
    let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{call_num}")
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Debug, Clone)]
pub enum CompletionPrompt {
    Text(String),
    TokenIds(Vec<i32>),
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ParsedSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: CompletionPrompt,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub return_logprobs: bool,
    pub top_logprobs: u32,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub add_bos: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
    AllowedTools { required: bool, names: Vec<String> },
}

#[derive(Debug, Clone)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<JsonValue>,
    #[allow(dead_code)]
    pub tool_choice: ToolChoice,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub reasoning_effort: ReasoningEffort,
}

/// Parse OpenAI `response_format` or Responses API `text.format`.
pub fn parse_response_format(val: Option<&JsonValue>) -> Result<ResponseFormat, String> {
    let Some(v) = val else {
        return Ok(ResponseFormat::Text);
    };
    if matches!(v, JsonValue::Null) {
        return Ok(ResponseFormat::Text);
    }
    if v.as_object().is_none() {
        return Err("'response_format' must be a JSON object".to_string());
    }
    let fmt_type = v
        .get("type")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "'response_format.type' must be a string".to_string())?;
    match fmt_type {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        "json_schema" => {
            // Chat Completions nests under `json_schema: {name, schema, strict}`;
            // Responses API places `{name, schema, strict}` directly on `text.format`.
            let inner = v.get("json_schema").unwrap_or(v);
            if inner.as_object().is_none() {
                return Err("'response_format.json_schema' must be an object".to_string());
            }
            let name = inner
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("response")
                .to_string();
            let schema = inner
                .get("schema")
                .cloned()
                .ok_or_else(|| "'json_schema' requires a 'schema' field".to_string())?;
            if schema.as_object().is_none() && schema.as_bool().is_none() {
                return Err("'json_schema.schema' must be a JSON object".to_string());
            }
            let strict = inner
                .get("strict")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            Ok(ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            })
        }
        other => Err(format!("unsupported response_format type '{other}'")),
    }
}

pub const MAX_STOP_SEQUENCES: usize = 16;
pub const MAX_STOP_SEQUENCE_BYTES: usize = 128;

pub fn parse_stop_field(val: Option<&JsonValue>) -> Result<Vec<String>, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::String(s)) => {
            if s.len() > MAX_STOP_SEQUENCE_BYTES {
                return Err(format!(
                    "each 'stop' sequence must be <= {MAX_STOP_SEQUENCE_BYTES} bytes"
                ));
            }
            Ok(vec![s.clone()])
        }
        Some(JsonValue::Array(arr)) => {
            if arr.len() > MAX_STOP_SEQUENCES {
                return Err(format!(
                    "'stop' supports at most {MAX_STOP_SEQUENCES} sequences"
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v
                    .as_str()
                    .ok_or_else(|| "stop array elements must be strings".to_string())?;
                if s.len() > MAX_STOP_SEQUENCE_BYTES {
                    return Err(format!(
                        "each 'stop' sequence must be <= {MAX_STOP_SEQUENCE_BYTES} bytes"
                    ));
                }
                out.push(s.to_string());
            }
            Ok(out)
        }
        Some(_) => Err("'stop' must be a string or an array of strings".to_string()),
    }
}

pub fn parse_optional_max_tokens(
    val: Option<&JsonValue>,
    field_name: &str,
) -> Result<usize, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(usize::MAX),
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 => {
            let u = *n as u64;
            if u == 0 {
                Ok(usize::MAX)
            } else {
                Ok(usize::try_from(u).unwrap_or(usize::MAX))
            }
        }
        Some(_) => Err(format!("'{field_name}' must be a non-negative integer")),
    }
}

pub fn normalize_tool_definition(tool: &JsonValue) -> JsonValue {
    // Already OpenAI Chat Completions nested shape: {"type":"function","function":{...}}
    if let Some(func) = tool.get("function") {
        if func.as_object().is_some() {
            return tool.clone();
        }
    }
    // Flat OpenAI Responses or Anthropic shape: {name, description?, parameters?|input_schema?}
    if let Some(name) = tool.get("name").and_then(JsonValue::as_str) {
        let mut func_fields = Vec::new();
        func_fields.push(("name".to_string(), JsonValue::String(name.to_string())));
        if let Some(desc) = tool.get("description").and_then(JsonValue::as_str) {
            func_fields.push((
                "description".to_string(),
                JsonValue::String(desc.to_string()),
            ));
        }
        let is_custom = tool.get("type").and_then(JsonValue::as_str) == Some("custom");
        let params = tool
            .get("parameters")
            .or_else(|| tool.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| {
                if is_custom {
                    JsonValue::Object(vec![
                        ("type".to_string(), JsonValue::String("object".to_string())),
                        (
                            "properties".to_string(),
                            JsonValue::Object(vec![(
                                "input".to_string(),
                                JsonValue::Object(vec![(
                                    "type".to_string(),
                                    JsonValue::String("string".to_string()),
                                )]),
                            )]),
                        ),
                        (
                            "required".to_string(),
                            JsonValue::Array(vec![JsonValue::String("input".to_string())]),
                        ),
                    ])
                } else {
                    JsonValue::Object(vec![
                        ("type".to_string(), JsonValue::String("object".to_string())),
                        ("properties".to_string(), JsonValue::Object(Vec::new())),
                    ])
                }
            });
        func_fields.push(("parameters".to_string(), params));
        let mut top = vec![
            (
                "type".to_string(),
                JsonValue::String("function".to_string()),
            ),
            ("function".to_string(), JsonValue::Object(func_fields)),
        ];
        if let Some(ns) = tool
            .get("namespace")
            .filter(|v| !matches!(v, JsonValue::Null))
        {
            top.push(("namespace".to_string(), ns.clone()));
        }
        return JsonValue::Object(top);
    }
    tool.clone()
}

pub fn parse_openai_tool_choice(val: Option<&JsonValue>) -> Result<ToolChoice, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(ToolChoice::Auto),
        Some(JsonValue::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(format!("unsupported tool_choice string '{other}'")),
        },
        Some(obj @ JsonValue::Object(_)) => {
            if let Some(t) = obj.get("type").and_then(JsonValue::as_str) {
                match t {
                    "auto" => return Ok(ToolChoice::Auto),
                    "none" => return Ok(ToolChoice::None),
                    "required" | "any" => return Ok(ToolChoice::Required),
                    "allowed_tools" => {
                        let mode = obj
                            .get("mode")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("auto");
                        if mode == "none" {
                            return Ok(ToolChoice::None);
                        }
                        let required = match mode {
                            "auto" => false,
                            "required" => true,
                            other => {
                                return Err(format!("unsupported allowed_tools mode '{other}'"))
                            }
                        };
                        let names = obj
                            .get("tools")
                            .and_then(JsonValue::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|item| {
                                        item.get("name")
                                            .and_then(JsonValue::as_str)
                                            .or_else(|| {
                                                item.get("function")
                                                    .and_then(|f| f.get("name"))
                                                    .and_then(JsonValue::as_str)
                                            })
                                            .filter(|s| !s.trim().is_empty())
                                            .map(str::to_string)
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default();
                        return Ok(ToolChoice::AllowedTools { required, names });
                    }
                    "function" | "custom" | "tool" => {
                        if let Some(name) = obj
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(JsonValue::as_str)
                            .or_else(|| obj.get("name").and_then(JsonValue::as_str))
                        {
                            if name.trim().is_empty() {
                                return Err(
                                    "tool_choice function name must not be empty".to_string()
                                );
                            }
                            return Ok(ToolChoice::Function(name.to_string()));
                        }
                        return Err(format!("tool_choice type='{t}' missing string 'name'"));
                    }
                    _ => {}
                }
            }
            if let Some(name) = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str)
                .or_else(|| obj.get("name").and_then(JsonValue::as_str))
            {
                if name.trim().is_empty() {
                    return Err("tool_choice function name must not be empty".to_string());
                }
                return Ok(ToolChoice::Function(name.to_string()));
            }
            Err("invalid tool_choice object".to_string())
        }
        Some(_) => Err("invalid 'tool_choice' field".to_string()),
    }
}

const DSV41_DSML_CALLS_DELIM: &str = "\n\n<｜DSML｜ calls>";

pub fn qualify_tool_name(raw_name: &str, ns_val: Option<&JsonValue>) -> String {
    let ns_name = ns_val.and_then(|v| {
        v.as_str()
            .or_else(|| v.get("name").and_then(JsonValue::as_str))
    });
    match ns_name {
        Some(prefix) if !prefix.is_empty() && !raw_name.contains("::") => {
            format!("{prefix}::{raw_name}")
        }
        _ => raw_name.to_string(),
    }
}

fn tool_matches_name(tool: &JsonValue, target_name: &str) -> bool {
    let f = tool.get("function").unwrap_or(tool);
    let Some(raw) = f.get("name").and_then(JsonValue::as_str) else {
        return false;
    };
    if raw == target_name {
        return true;
    }
    let ns = tool
        .get("namespace")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| f.get("namespace").filter(|v| !matches!(v, JsonValue::Null)));
    qualify_tool_name(raw, ns) == target_name
}

pub fn apply_tool_choice(
    tools: Vec<JsonValue>,
    choice: &ToolChoice,
) -> Result<Vec<JsonValue>, String> {
    match choice {
        ToolChoice::None => Ok(Vec::new()),
        ToolChoice::Auto => Ok(tools),
        ToolChoice::Required => {
            if tools.is_empty() {
                return Err("tool_choice='required' requires at least one tool".to_string());
            }
            Ok(tools)
        }
        ToolChoice::Function(target_name) => {
            let filtered: Vec<JsonValue> = tools
                .into_iter()
                .filter(|t| tool_matches_name(t, target_name))
                .collect();
            if filtered.is_empty() {
                return Err(format!(
                    "tool_choice references unknown function '{target_name}'"
                ));
            }
            Ok(filtered)
        }
        ToolChoice::AllowedTools { required, names } => {
            let filtered: Vec<JsonValue> = tools
                .into_iter()
                .filter(|t| names.iter().any(|allowed| tool_matches_name(t, allowed)))
                .collect();
            if *required && filtered.is_empty() {
                return Err(
                    "tool_choice allowed_tools mode='required' matched no declared tools"
                        .to_string(),
                );
            }
            Ok(filtered)
        }
    }
}

fn parse_optional_f32(root: &JsonValue, field: &str, default_val: f32) -> Result<f32, String> {
    match root.get(field) {
        None | Some(JsonValue::Null) => Ok(default_val),
        Some(JsonValue::Number(n)) if n.is_finite() => Ok(*n as f32),
        Some(_) => Err(format!("'{field}' must be a finite number")),
    }
}

fn parse_optional_i32(root: &JsonValue, field: &str, default_val: i32) -> Result<i32, String> {
    match root.get(field) {
        None | Some(JsonValue::Null) => Ok(default_val),
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| format!("'{field}' must be an integer")),
    }
}

pub fn validate_sampling(root: &JsonValue) -> Result<ParsedSampling, String> {
    if let Some(n) = root.get("n").and_then(JsonValue::as_u64) {
        if n != 1 {
            return Err(format!("only n=1 is supported (got n={n})"));
        }
    }
    let temperature = parse_optional_f32(root, "temperature", 1.0)?;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be a finite number >= 0.0".to_string());
    }
    let default_top_p = if temperature <= 0.0 { 1.0 } else { 0.95 };
    let top_p = parse_optional_f32(root, "top_p", default_top_p)?;
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err("top_p must be in (0.0, 1.0]".to_string());
    }
    let default_top_k = if temperature <= 0.0 { 1 } else { 20 };
    let top_k = parse_optional_i32(root, "top_k", default_top_k)?;
    if top_k < 0 {
        return Err("top_k must be >= 0".to_string());
    }
    let min_p = parse_optional_f32(root, "min_p", 0.0)?;
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be in [0.0, 1.0]".to_string());
    }
    let repetition_penalty = parse_optional_f32(root, "repetition_penalty", 1.0)?;
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 || repetition_penalty > 100.0 {
        return Err("repetition_penalty must be in (0.0, 100.0]".to_string());
    }
    let frequency_penalty = parse_optional_f32(root, "frequency_penalty", 0.0)?;
    if !frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err("frequency_penalty must be in [-2.0, 2.0]".to_string());
    }
    let presence_penalty = parse_optional_f32(root, "presence_penalty", 0.0)?;
    if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err("presence_penalty must be in [-2.0, 2.0]".to_string());
    }
    let explicit_seed = root.get("seed").and_then(JsonValue::as_u64).unwrap_or(0);
    let seed = if explicit_seed != 0 || temperature <= 0.0 {
        explicit_seed
    } else {
        static SEED_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ctr = SEED_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        let mut z = ns ^ ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mixed = z ^ (z >> 31);
        if mixed == 0 {
            1
        } else {
            mixed
        }
    };
    Ok(ParsedSampling {
        temperature,
        top_p,
        top_k,
        seed,
        min_p,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
    })
}

pub fn parse_completion_request(
    body: &str,
    default_model: &str,
) -> Result<CompletionRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let prompt = match root.get("prompt") {
        Some(JsonValue::String(s)) => CompletionPrompt::Text(s.clone()),
        Some(JsonValue::Array(arr)) if !arr.is_empty() => {
            if arr.iter().all(|v| v.as_i64().is_some()) {
                let ids = arr
                    .iter()
                    .filter_map(|v| v.as_i64().map(|n| n as i32))
                    .collect();
                CompletionPrompt::TokenIds(ids)
            } else if let Some(s) = arr[0].as_str() {
                CompletionPrompt::Text(s.to_string())
            } else {
                return Err("prompt array must contain token IDs or a string".to_string());
            }
        }
        _ => return Err("missing or invalid 'prompt' field".to_string()),
    };

    // Unlimited by default (runs until EOS/stop) when omitted, null, or 0; no upper clamp.
    let max_tokens = parse_optional_max_tokens(root.get("max_tokens"), "max_tokens")?;
    let sampling = validate_sampling(&root)?;
    let stop = parse_stop_field(root.get("stop"))?;
    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let add_bos = root
        .get("add_bos")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    let (return_logprobs, top_logprobs) = match root.get("logprobs") {
        None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => (false, 0u32),
        Some(JsonValue::Bool(true)) => (true, 1u32),
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => {
            let k = *n as u64;
            if k > LOOM_MAX_TOP_LOGPROBS as u64 {
                return Err(format!(
                    "'logprobs' must be in 0..={LOOM_MAX_TOP_LOGPROBS} (got {k})"
                ));
            }
            (true, k as u32)
        }
        Some(_) => {
            return Err(format!(
                "'logprobs' must be an integer in 0..={LOOM_MAX_TOP_LOGPROBS}, boolean, or null"
            ));
        }
    };

    Ok(CompletionRequest {
        model,
        prompt,
        max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        return_logprobs,
        top_logprobs,
        stop,
        stream,
        include_usage,
        add_bos,
    })
}

pub fn extract_message_content(val: Option<&JsonValue>) -> String {
    match val {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let mut joined = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    joined.push_str(s);
                } else if let Some(text) = p.get("text").and_then(JsonValue::as_str) {
                    joined.push_str(text);
                } else if let Some(refusal) = p.get("refusal").and_then(JsonValue::as_str) {
                    joined.push_str(refusal);
                }
            }
            joined
        }
        _ => String::new(),
    }
}

/// Validate and normalize tool call arguments to a JSON object string (dict-only).
/// Accepts omitted/null/empty (normalized to `"{}"`), a JSON object, or a JSON string
/// that parses to a JSON object. Rejects arrays, numbers, booleans, or non-object strings.
pub fn parse_dict_tool_arguments(
    val: Option<&JsonValue>,
    field_desc: &str,
) -> Result<String, String> {
    match val {
        None | Some(JsonValue::Null) => Ok("{}".to_string()),
        Some(obj @ JsonValue::Object(_)) => Ok(obj.to_json_string()),
        Some(JsonValue::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok("{}".to_string());
            }
            match parse_json(trimmed) {
                Ok(obj @ JsonValue::Object(_)) => Ok(obj.to_json_string()),
                _ => Err(format!("{field_desc} must be a JSON object")),
            }
        }
        Some(_) => Err(format!("{field_desc} must be a JSON object")),
    }
}

/// Resolve `ReasoningEffort` using DeepSeek-V4.1-Flash-1214 precedence:
/// `thinking_mode` ("thinking"|"chat") > `thinking` (bool) > `enable_thinking` (bool)
/// > `reasoning_effort` ("none" disables thinking only when thinking was not explicitly enabled).
pub fn resolve_reasoning_effort(
    root: &JsonValue,
    effort_val: Option<&JsonValue>,
    response_format: &ResponseFormat,
) -> Result<ReasoningEffort, String> {
    let kw = root.get("chat_template_kwargs");
    let thinking_mode_raw = root
        .get("thinking_mode")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| {
            kw.and_then(|k| k.get("thinking_mode"))
                .filter(|v| !matches!(v, JsonValue::Null))
        });
    let thinking_mode_toggle = match thinking_mode_raw {
        None => None,
        Some(JsonValue::String(s)) if s == "thinking" => Some(true),
        Some(JsonValue::String(s)) if s == "chat" => Some(false),
        Some(JsonValue::String(other)) => {
            return Err(format!(
                "invalid 'thinking_mode' '{other}' (expected \"thinking\" or \"chat\")"
            ));
        }
        Some(_) => {
            return Err("'thinking_mode' must be \"thinking\" or \"chat\"".to_string());
        }
    };

    let thinking_bool = root
        .get("thinking")
        .and_then(JsonValue::as_bool)
        .or_else(|| {
            kw.and_then(|k| k.get("thinking"))
                .and_then(JsonValue::as_bool)
        });
    let enable_thinking = root
        .get("enable_thinking")
        .and_then(JsonValue::as_bool)
        .or_else(|| {
            kw.and_then(|k| k.get("enable_thinking"))
                .and_then(JsonValue::as_bool)
        });
    let explicit_toggle = thinking_mode_toggle.or(thinking_bool).or(enable_thinking);

    if explicit_toggle == Some(false) {
        return Ok(ReasoningEffort::NoThink);
    }

    let parsed_effort = effort_val.map(|val| {
        if let Some(s) = val.as_str() {
            ReasoningEffort::parse(s).unwrap_or(ReasoningEffort::High)
        } else if let Some(n) = val.as_u64() {
            ReasoningEffort::from_budget(n).unwrap_or(ReasoningEffort::High)
        } else {
            ReasoningEffort::High
        }
    });

    if explicit_toggle == Some(true) {
        // Explicit thinking=true / thinking_mode="thinking" / enable_thinking=true keeps
        // thinking enabled even when reasoning_effort is "none" (mapped to budget 75 = High).
        return Ok(match parsed_effort {
            Some(ReasoningEffort::NoThink) | None => ReasoningEffort::High,
            Some(other) => other,
        });
    }

    if let Some(eff) = parsed_effort {
        Ok(eff)
    } else if response_format.is_constrained() {
        // Default to direct JSON output in `content` unless the caller explicitly requested reasoning.
        Ok(ReasoningEffort::NoThink)
    } else {
        Ok(ReasoningEffort::High)
    }
}

fn parse_assistant_tool_calls(val: Option<&JsonValue>) -> Result<Vec<ToolCall>, String> {
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item
            .get("id")
            .or_else(|| item.get("tool_call_id"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let func = item.get("function").unwrap_or(item);
        let Some(raw_name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let ns_val = item
            .get("namespace")
            .filter(|v| !matches!(v, JsonValue::Null))
            .or_else(|| {
                func.get("namespace")
                    .filter(|v| !matches!(v, JsonValue::Null))
            });
        let name = qualify_tool_name(raw_name, ns_val);
        let arguments = parse_dict_tool_arguments(func.get("arguments"), "tool call 'arguments'")?;
        out.push(ToolCall {
            id,
            name,
            arguments,
        });
    }
    Ok(out)
}

pub fn parse_chat_completion_request(
    body: &str,
    default_model: &str,
) -> Result<ChatCompletionRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing or invalid 'messages' array".to_string())?;
    if raw_msgs.is_empty() {
        return Err("'messages' array must not be empty".to_string());
    }

    let mut messages = Vec::with_capacity(raw_msgs.len());
    for m in raw_msgs {
        let role_str = m
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "each message must have a string 'role'".to_string())?;
        let role = ChatRole::parse(role_str);
        let content = match m.get("content") {
            Some(v @ JsonValue::Object(_)) if role == ChatRole::Tool => v.to_json_string(),
            other => extract_message_content(other),
        };
        let reasoning_content = m
            .get("reasoning")
            .and_then(JsonValue::as_str)
            .or_else(|| m.get("reasoning_content").and_then(JsonValue::as_str))
            .or_else(|| m.get("thinking").and_then(JsonValue::as_str))
            .map(str::to_string);
        let tool_calls = parse_assistant_tool_calls(m.get("tool_calls"))?;
        let tool_call_id = m
            .get("tool_call_id")
            .or_else(|| m.get("id"))
            .and_then(JsonValue::as_str)
            .map(str::to_string);
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }

    let raw_tools = root
        .get("tools")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter(|t| {
                    t.get("function").is_some()
                        || t.get("name").and_then(JsonValue::as_str).is_some()
                })
                .map(normalize_tool_definition)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let tool_choice = parse_openai_tool_choice(root.get("tool_choice"))?;
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    // Unlimited by default (runs until EOS/stop) when omitted, null, or 0; no upper clamp.
    let (max_tok_val, max_tok_field) = match root.get("max_completion_tokens") {
        Some(v) => (Some(v), "max_completion_tokens"),
        None => (root.get("max_tokens"), "max_tokens"),
    };
    let max_tokens = parse_optional_max_tokens(max_tok_val, max_tok_field)?;
    let sampling = validate_sampling(&root)?;
    let stop = parse_stop_field(root.get("stop"))?;
    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    // Resolve reasoning_effort from explicit field (string or 1..=100 int), reasoning.effort,
    // chat_template_kwargs, thinking_mode ("chat"|"thinking"), thinking (bool), or enable_thinking.
    let effort_val = root
        .get("reasoning_effort")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| {
            root.get("reasoning")
                .and_then(|r| r.get("effort"))
                .filter(|v| !matches!(v, JsonValue::Null))
        })
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|kw| kw.get("reasoning_effort"))
                .filter(|v| !matches!(v, JsonValue::Null))
        });

    let response_format = parse_response_format(root.get("response_format"))?;

    let logprobs_opt = match root.get("logprobs") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Bool(b)) => Some(*b),
        Some(_) => return Err("'logprobs' must be a boolean".to_string()),
    };
    let top_logprobs_opt = match root.get("top_logprobs") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => {
            let k = *n as u64;
            if k > LOOM_MAX_TOP_LOGPROBS as u64 {
                return Err(format!(
                    "'top_logprobs' must be in 0..={LOOM_MAX_TOP_LOGPROBS} (got {k})"
                ));
            }
            Some(k as u32)
        }
        Some(_) => {
            return Err(format!(
                "'top_logprobs' must be an integer in 0..={LOOM_MAX_TOP_LOGPROBS}"
            ));
        }
    };
    if logprobs_opt == Some(false) && top_logprobs_opt.is_some() {
        return Err("'top_logprobs' cannot be specified when 'logprobs' is false".to_string());
    }
    let logprobs = logprobs_opt.unwrap_or(false) || top_logprobs_opt.is_some();
    let top_logprobs = top_logprobs_opt.unwrap_or(0);

    let reasoning_effort = resolve_reasoning_effort(&root, effort_val, &response_format)?;
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(ChatCompletionRequest {
        model,
        messages,
        tools,
        tool_choice,
        max_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        logprobs,
        top_logprobs,
        response_format,
        allow_thinking_prefix,
        stop,
        stream,
        include_usage,
        reasoning_effort,
    })
}

/// Typed streaming output emitted by `ChatStreamParser`, matching OpenAI Chat Completions fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatDelta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ParsePhase {
    Reasoning,
    Content,
    Hy4ToolCalls,
    QwenToolCall,
    DsmlToolCalls,
}

/// Streaming parser that cleanly separates:
///   - `<think:opensource>...</think:opensource>`, `<think>...</think>`, and `<|thought|>...<|/thought|>` -> `reasoning_content`
///   - normal text -> `content`
///   - Hy4 `<tool_calls:opensource><tool_call:opensource>...</tool_calls:opensource>` -> `tool_calls`
///   - Qwen4 `<tool_call><function=...>...</function></tool_call>` & JSON `<tool_call>{...}</tool_call>` -> `tool_calls`
///   - DeepSeek-V4.1 `<｜DSML｜ calls><｜DSML｜ invoke ...>...</｜DSML｜ calls>` -> `tool_calls`
///
/// Holds back minimal partial tag suffixes so markup never leaks across chunk boundaries.
pub struct ChatStreamParser<'a> {
    phase: ParsePhase,
    buf: String,
    tools: &'a [JsonValue],
    tool_index: usize,
    saw_tool_calls: bool,
    stripped_leading_think_open: bool,
}

impl<'a> ChatStreamParser<'a> {
    pub fn new(reasoning_effort: ReasoningEffort, tools: &'a [JsonValue]) -> Self {
        Self {
            phase: if reasoning_effort == ReasoningEffort::NoThink {
                ParsePhase::Content
            } else {
                ParsePhase::Reasoning
            },
            buf: String::new(),
            tools,
            tool_index: 0,
            saw_tool_calls: false,
            stripped_leading_think_open: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.saw_tool_calls
    }

    pub fn push(&mut self, text: &str) -> Vec<ChatDelta> {
        self.buf.push_str(text);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<ChatDelta> {
        self.drain(true)
    }

    fn emit_tool_call(&mut self, call: ToolCall, out: &mut Vec<ChatDelta>) {
        let idx = self.tool_index;
        self.tool_index += 1;
        self.saw_tool_calls = true;
        out.push(ChatDelta::ToolCall { index: idx, call });
    }

    fn drain_wrapped_tool_calls(
        &mut self,
        eof: bool,
        tags: (&str, &str, &str),
        parse_block: fn(&str, &[JsonValue]) -> Option<ToolCall>,
        reset_on_eof: bool,
        out: &mut Vec<ChatDelta>,
    ) -> bool {
        let (item_begin, item_end, group_end) = tags;
        let item_end_pos = self.buf.find(item_end);
        let group_end_pos = self.buf.find(group_end);

        if let Some(end_pos) = item_end_pos {
            if group_end_pos.is_none_or(|close_pos| end_pos < close_pos) {
                let block = self.buf[..end_pos].to_string();
                self.buf.drain(..end_pos + item_end.len());
                if let Some(call) = parse_block(&block, self.tools) {
                    self.emit_tool_call(call, out);
                }
                return true;
            }
        }
        if let Some(close_pos) = group_end_pos {
            let leftover = self.buf[..close_pos].trim().to_string();
            self.buf.drain(..close_pos + group_end.len());
            if leftover.contains(item_begin) {
                if let Some(call) = parse_block(&leftover, self.tools) {
                    self.emit_tool_call(call, out);
                }
            }
            self.phase = ParsePhase::Content;
            return true;
        }
        if eof {
            let leftover = std::mem::take(&mut self.buf);
            if leftover.contains(item_begin) {
                if let Some(call) = parse_block(&leftover, self.tools) {
                    self.emit_tool_call(call, out);
                }
            } else if !leftover.trim().is_empty() {
                out.push(ChatDelta::Content(leftover));
            }
            if reset_on_eof {
                self.phase = ParsePhase::Content;
            }
        }
        false
    }

    fn drain(&mut self, eof: bool) -> Vec<ChatDelta> {
        let mut out = Vec::new();
        loop {
            match self.phase {
                ParsePhase::Reasoning => {
                    if !self.stripped_leading_think_open {
                        if let Some(rest) = self
                            .buf
                            .strip_prefix(THINK_BEGIN_TOKEN)
                            .or_else(|| self.buf.strip_prefix("<think>"))
                            .or_else(|| self.buf.strip_prefix(THOUGHT_BEGIN_TOKEN))
                        {
                            self.buf = rest.to_string();
                            self.stripped_leading_think_open = true;
                            continue;
                        }
                        if !eof
                            && (THINK_BEGIN_TOKEN.starts_with(self.buf.as_str())
                                || "<think>".starts_with(self.buf.as_str())
                                || THOUGHT_BEGIN_TOKEN.starts_with(self.buf.as_str()))
                        {
                            break;
                        }
                        self.stripped_leading_think_open = true;
                    }

                    let end_tags = [THINK_END_TOKEN, "</think>", THOUGHT_END_TOKEN];
                    if let Some((pos, tag_len)) = find_earliest_tag(&self.buf, &end_tags) {
                        if pos > 0 {
                            out.push(ChatDelta::Reasoning(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + tag_len);
                        self.phase = ParsePhase::Content;
                        continue;
                    }

                    let tool_tags = [
                        TOOL_CALLS_BEGIN_TOKEN,
                        TOOL_CALL_BEGIN_TOKEN,
                        QWEN_TOOL_CALL_BEGIN_TOKEN,
                        DSV41_DSML_CALLS_DELIM,
                        DSV41_DSML_CALLS_BEGIN,
                        DSV41_DSML_INVOKE_BEGIN,
                    ];
                    if !self.tools.is_empty() {
                        if let Some((pos, _)) = find_earliest_tag(&self.buf, &tool_tags) {
                            if pos > 0 {
                                out.push(ChatDelta::Reasoning(self.buf[..pos].to_string()));
                            }
                            self.buf.drain(..pos);
                            self.phase = ParsePhase::Content;
                            continue;
                        }
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            out.push(ChatDelta::Reasoning(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }

                    let hold = if self.tools.is_empty() {
                        longest_partial_tag_suffix(&self.buf, &end_tags)
                    } else {
                        longest_partial_tag_suffix(
                            &self.buf,
                            &[
                                THINK_END_TOKEN,
                                "</think>",
                                THOUGHT_END_TOKEN,
                                TOOL_CALLS_BEGIN_TOKEN,
                                TOOL_CALL_BEGIN_TOKEN,
                                QWEN_TOOL_CALL_BEGIN_TOKEN,
                                DSV41_DSML_CALLS_DELIM,
                                DSV41_DSML_CALLS_BEGIN,
                                DSV41_DSML_INVOKE_BEGIN,
                            ],
                        )
                    };
                    let safe = self.buf.len().saturating_sub(hold);
                    if safe > 0 && self.buf.is_char_boundary(safe) {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        out.push(ChatDelta::Reasoning(emit));
                    }
                    break;
                }
                ParsePhase::Content => {
                    let think_open_tags = [THINK_BEGIN_TOKEN, "<think>", THOUGHT_BEGIN_TOKEN];
                    let stray_think_close = [THINK_END_TOKEN, "</think>", THOUGHT_END_TOKEN];
                    let hy4_tool_tags = [TOOL_CALLS_BEGIN_TOKEN, TOOL_CALL_BEGIN_TOKEN];
                    let qwen_tool_tags = [QWEN_TOOL_CALL_BEGIN_TOKEN];
                    let dsml_tool_tags = [
                        DSV41_DSML_CALLS_DELIM,
                        DSV41_DSML_CALLS_BEGIN,
                        DSV41_DSML_INVOKE_BEGIN,
                    ];

                    let mut best: Option<(usize, usize, u8)> = None;
                    if let Some((p, l)) = find_earliest_tag(&self.buf, &think_open_tags) {
                        best = Some((p, l, 0));
                    }
                    if let Some((p, l)) = find_earliest_tag(&self.buf, &stray_think_close) {
                        if best.is_none_or(|(bp, _, _)| p < bp) {
                            best = Some((p, l, 1));
                        }
                    }
                    if !self.tools.is_empty() {
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &hy4_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 2));
                            }
                        }
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &qwen_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 3));
                            }
                        }
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &dsml_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 4));
                            }
                        }
                    }

                    if let Some((pos, tag_len, kind)) = best {
                        if pos > 0 {
                            out.push(ChatDelta::Content(self.buf[..pos].to_string()));
                        }
                        match kind {
                            0 => {
                                self.buf.drain(..pos + tag_len);
                                self.stripped_leading_think_open = true;
                                self.phase = ParsePhase::Reasoning;
                            }
                            1 => {
                                self.buf.drain(..pos + tag_len);
                            }
                            2 => {
                                if self.buf[pos..].starts_with(TOOL_CALLS_BEGIN_TOKEN) {
                                    self.buf.drain(..pos + TOOL_CALLS_BEGIN_TOKEN.len());
                                } else {
                                    self.buf.drain(..pos);
                                }
                                self.phase = ParsePhase::Hy4ToolCalls;
                            }
                            3 => {
                                self.buf.drain(..pos + tag_len);
                                self.phase = ParsePhase::QwenToolCall;
                            }
                            _ => {
                                if self.buf[pos..].starts_with(DSV41_DSML_CALLS_DELIM) {
                                    self.buf.drain(..pos + DSV41_DSML_CALLS_DELIM.len());
                                } else if self.buf[pos..].starts_with(DSV41_DSML_CALLS_BEGIN) {
                                    self.buf.drain(..pos + DSV41_DSML_CALLS_BEGIN.len());
                                } else {
                                    self.buf.drain(..pos);
                                }
                                self.phase = ParsePhase::DsmlToolCalls;
                            }
                        }
                        continue;
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            out.push(ChatDelta::Content(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }

                    let hold = if self.tools.is_empty() {
                        longest_partial_tag_suffix(
                            &self.buf,
                            &[
                                THINK_BEGIN_TOKEN,
                                "<think>",
                                THOUGHT_BEGIN_TOKEN,
                                THINK_END_TOKEN,
                                "</think>",
                                THOUGHT_END_TOKEN,
                            ],
                        )
                    } else {
                        longest_partial_tag_suffix(
                            &self.buf,
                            &[
                                THINK_BEGIN_TOKEN,
                                "<think>",
                                THOUGHT_BEGIN_TOKEN,
                                THINK_END_TOKEN,
                                "</think>",
                                THOUGHT_END_TOKEN,
                                TOOL_CALLS_BEGIN_TOKEN,
                                TOOL_CALL_BEGIN_TOKEN,
                                QWEN_TOOL_CALL_BEGIN_TOKEN,
                                DSV41_DSML_CALLS_DELIM,
                                DSV41_DSML_CALLS_BEGIN,
                                DSV41_DSML_INVOKE_BEGIN,
                            ],
                        )
                    };
                    let safe = self.buf.len().saturating_sub(hold);
                    if safe > 0 && self.buf.is_char_boundary(safe) {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        out.push(ChatDelta::Content(emit));
                    }
                    break;
                }
                ParsePhase::Hy4ToolCalls => {
                    if self.drain_wrapped_tool_calls(
                        eof,
                        (
                            TOOL_CALL_BEGIN_TOKEN,
                            TOOL_CALL_END_TOKEN,
                            TOOL_CALLS_END_TOKEN,
                        ),
                        parse_hy4_tool_call_block,
                        false,
                        &mut out,
                    ) {
                        continue;
                    }
                    break;
                }
                ParsePhase::QwenToolCall => {
                    if let Some(end_pos) = self.buf.find(QWEN_TOOL_CALL_END_TOKEN) {
                        let block = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos + QWEN_TOOL_CALL_END_TOKEN.len());
                        if let Some(call) = parse_qwen_tool_call_block(&block, self.tools) {
                            self.emit_tool_call(call, &mut out);
                        } else if !block.trim().is_empty() {
                            out.push(ChatDelta::Content(block));
                        }
                        self.phase = ParsePhase::Content;
                        continue;
                    }
                    if eof {
                        let leftover = std::mem::take(&mut self.buf);
                        if let Some(call) = parse_qwen_tool_call_block(&leftover, self.tools) {
                            self.emit_tool_call(call, &mut out);
                        } else if !leftover.trim().is_empty() {
                            out.push(ChatDelta::Content(leftover));
                        }
                        self.phase = ParsePhase::Content;
                    }
                    break;
                }
                ParsePhase::DsmlToolCalls => {
                    if self.drain_wrapped_tool_calls(
                        eof,
                        (
                            DSV41_DSML_INVOKE_BEGIN,
                            DSV41_DSML_INVOKE_END,
                            DSV41_DSML_CALLS_END,
                        ),
                        parse_dsml_invoke_block,
                        true,
                        &mut out,
                    ) {
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }
}

fn find_earliest_tag(haystack: &str, tags: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            if best.is_none_or(|(bp, _)| pos < bp) {
                best = Some((pos, tag.len()));
            }
        }
    }
    best
}

fn longest_partial_tag_suffix(haystack: &str, tags: &[&str]) -> usize {
    let bytes = haystack.as_bytes();
    let mut max_keep = 0usize;
    for &tag in tags {
        let tb = tag.as_bytes();
        let max_len = bytes.len().min(tb.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if bytes[bytes.len() - len..] == tb[..len] {
                if len > max_keep {
                    max_keep = len;
                }
                break;
            }
        }
    }
    max_keep
}

fn find_param_schema_type<'a>(
    tools: &'a [JsonValue],
    fn_name: &str,
    arg_key: &str,
) -> Option<&'a str> {
    for tool in tools {
        if tool_matches_name(tool, fn_name) {
            let f = tool.get("function").unwrap_or(tool);
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(arg_key))
                .and_then(|prop| prop.get("type"))
                .and_then(JsonValue::as_str);
        }
    }
    None
}

fn append_typed_arg_value(
    args_json: &mut String,
    tools: &[JsonValue],
    fn_name: &str,
    key: &str,
    raw_val: &str,
) {
    let expected_type = find_param_schema_type(tools, fn_name, key);
    let trimmed = raw_val.trim();
    let emit_as_json = match expected_type {
        Some("string") => false,
        Some("integer" | "number" | "boolean" | "array" | "object") => true,
        _ => {
            (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                || trimmed == "true"
                || trimmed == "false"
                || trimmed == "null"
        }
    };
    if emit_as_json {
        if let Ok(parsed_val) = parse_json(trimmed) {
            args_json.push_str(&parsed_val.to_json_string());
            return;
        }
    }
    push_json_escaped(args_json, raw_val);
}

fn parse_hy4_tool_call_block(block: &str, tools: &[JsonValue]) -> Option<ToolCall> {
    let body = match block.find(TOOL_CALL_BEGIN_TOKEN) {
        Some(pos) => &block[pos + TOOL_CALL_BEGIN_TOKEN.len()..],
        None => block,
    };
    let (raw_name, mut rest) = match body.find(ARG_KEY_BEGIN_TOKEN) {
        Some(pos) => (&body[..pos], &body[pos..]),
        None => (body, ""),
    };
    let name = raw_name.trim().to_string();
    if name.is_empty() {
        return None;
    }

    let mut args_json = String::from("{");
    let mut first = true;
    while let Some(ks) = rest.find(ARG_KEY_BEGIN_TOKEN) {
        let after_ks = &rest[ks + ARG_KEY_BEGIN_TOKEN.len()..];
        let Some(ke) = after_ks.find(ARG_KEY_END_TOKEN) else {
            break;
        };
        let key = after_ks[..ke].trim();
        let after_ke = &after_ks[ke + ARG_KEY_END_TOKEN.len()..];
        let Some(vs) = after_ke.find(ARG_VALUE_BEGIN_TOKEN) else {
            break;
        };
        let after_vs = &after_ke[vs + ARG_VALUE_BEGIN_TOKEN.len()..];
        let (raw_val, next_rest) = match after_vs.find(ARG_VALUE_END_TOKEN) {
            Some(ve) => (&after_vs[..ve], &after_vs[ve + ARG_VALUE_END_TOKEN.len()..]),
            None => (after_vs, ""),
        };
        rest = next_rest;

        if !first {
            args_json.push(',');
        }
        first = false;
        push_json_escaped(&mut args_json, key);
        args_json.push(':');
        append_typed_arg_value(&mut args_json, tools, &name, key, raw_val);
    }
    args_json.push('}');

    let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    Some(ToolCall {
        id: format!("call_loom_{call_num}"),
        name,
        arguments: args_json,
    })
}

/// Parse Qwen4 native tool calls in either XML (`<function=name><parameter=k>v</parameter></function>`)
/// or JSON (`{"name": "...", "arguments": {...}}`) format.
fn parse_qwen_tool_call_block(block: &str, tools: &[JsonValue]) -> Option<ToolCall> {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Qwen4 XML format: <function=fn_name>\n<parameter=k>\nv\n</parameter>\n</function>
    if let Some(fstart) = trimmed.find("<function=") {
        let after_f = &trimmed[fstart + "<function=".len()..];
        let gt = after_f.find('>')?;
        let name = after_f[..gt].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body_end = after_f.find("</function>").unwrap_or(after_f.len());
        let mut rest = &after_f[gt + 1..body_end];

        let mut args_json = String::from("{");
        let mut first = true;
        while let Some(ps) = rest.find("<parameter=") {
            let after_ps = &rest[ps + "<parameter=".len()..];
            let Some(pgt) = after_ps.find('>') else {
                break;
            };
            let key = after_ps[..pgt].trim();
            let after_pgt = &after_ps[pgt + 1..];
            let (raw_val, next_rest) = match after_pgt.find("</parameter>") {
                Some(pe) => (&after_pgt[..pe], &after_pgt[pe + "</parameter>".len()..]),
                None => (after_pgt, ""),
            };
            rest = next_rest;
            // Strip single leading/trailing formatting newline added by the Qwen4 XML template.
            let clean_val = raw_val
                .strip_prefix("\r\n")
                .or_else(|| raw_val.strip_prefix('\n'))
                .unwrap_or(raw_val);
            let clean_val = clean_val
                .strip_suffix("\r\n")
                .or_else(|| clean_val.strip_suffix('\n'))
                .unwrap_or(clean_val);

            if !first {
                args_json.push(',');
            }
            first = false;
            push_json_escaped(&mut args_json, key);
            args_json.push(':');
            append_typed_arg_value(&mut args_json, tools, &name, key, clean_val);
        }
        args_json.push('}');

        let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
        return Some(ToolCall {
            id: format!("call_loom_{call_num}"),
            name,
            arguments: args_json,
        });
    }

    // 2. JSON fallback: {"name": "...", "arguments": {...}} (also accepts "parameters")
    if let Ok(obj) = parse_json(trimmed) {
        if let Some(name) = obj.get("name").and_then(JsonValue::as_str) {
            let arguments = match obj.get("arguments").or_else(|| obj.get("parameters")) {
                Some(JsonValue::String(s)) => match parse_json(s.trim()) {
                    Ok(v @ JsonValue::Object(_)) => v.to_json_string(),
                    _ => "{}".to_string(),
                },
                Some(v @ JsonValue::Object(_)) => v.to_json_string(),
                _ => "{}".to_string(),
            };
            let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
            return Some(ToolCall {
                id: format!("call_loom_{call_num}"),
                name: name.to_string(),
                arguments,
            });
        }
    }

    None
}

fn extract_xml_attr<'a>(tag_attrs: &'a str, attr_name: &str) -> Option<&'a str> {
    let needle = format!("{attr_name}=\"");
    let mut offset = 0usize;
    while let Some(rel) = tag_attrs[offset..].find(&needle) {
        let pos = offset + rel;
        let boundary_ok = pos == 0
            || tag_attrs[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if boundary_ok {
            let start = pos + needle.len();
            let rest = &tag_attrs[start..];
            let end = rest.find('"')?;
            return Some(&rest[..end]);
        }
        offset = pos + needle.len();
    }
    None
}

/// Parse a DeepSeek-V4.1 DSML `<｜DSML｜ invoke name="..."><｜DSML｜ parameter ...>...</｜DSML｜ parameter>` block.
fn parse_dsml_invoke_block(block: &str, tools: &[JsonValue]) -> Option<ToolCall> {
    let inv_pos = block.find(DSV41_DSML_INVOKE_BEGIN)?;
    let after_inv = &block[inv_pos + DSV41_DSML_INVOKE_BEGIN.len()..];
    let gt = after_inv.find('>')?;
    let inv_attrs = &after_inv[..gt];
    let name = extract_xml_attr(inv_attrs, "name")?.trim().to_string();
    if name.is_empty() {
        return None;
    }

    let mut rest = &after_inv[gt + 1..];
    let mut args_json = String::from("{");
    let mut first = true;
    while let Some(ps) = rest.find(DSV41_DSML_PARAM_BEGIN) {
        let after_ps = &rest[ps + DSV41_DSML_PARAM_BEGIN.len()..];
        let Some(pgt) = after_ps.find('>') else {
            break;
        };
        let pattrs = &after_ps[..pgt];
        let after_pgt = &after_ps[pgt + 1..];
        let (raw_val, next_rest) = match after_pgt.find(DSV41_DSML_PARAM_END) {
            Some(pe) => (
                &after_pgt[..pe],
                &after_pgt[pe + DSV41_DSML_PARAM_END.len()..],
            ),
            None => (after_pgt, ""),
        };
        rest = next_rest;

        let Some(key) = extract_xml_attr(pattrs, "name") else {
            continue;
        };
        let string_attr = extract_xml_attr(pattrs, "string");

        if !first {
            args_json.push(',');
        }
        first = false;
        push_json_escaped(&mut args_json, key);
        args_json.push(':');
        match string_attr {
            Some("true") => push_json_escaped(&mut args_json, raw_val),
            Some("false") => {
                let trimmed = raw_val.trim();
                if let Ok(parsed_val) = parse_json(trimmed) {
                    args_json.push_str(&parsed_val.to_json_string());
                } else {
                    push_json_escaped(&mut args_json, raw_val);
                }
            }
            _ => append_typed_arg_value(&mut args_json, tools, &name, key, raw_val),
        }
    }
    args_json.push('}');

    let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    Some(ToolCall {
        id: format!("call_loom_{call_num}"),
        name,
        arguments: args_json,
    })
}

pub fn format_health_json(
    model_id: &str,
    caps: &LoomModelCapabilities,
    dummy_weights: bool,
) -> String {
    format!(
        r#"{{"status":"ok","model":{},"layers":{},"hidden_size":{},"vocab_size":{},"max_active_seqs":{},"max_draft_k":{},"dummy_weights":{}}}"#,
        json_escape(model_id),
        caps.num_layers,
        caps.hidden_size,
        caps.vocab_size,
        caps.max_active_seqs,
        caps.max_draft_k,
        dummy_weights
    )
}

pub fn format_single_model_json(
    model_id: &str,
    caps: &LoomModelCapabilities,
    created: u64,
) -> String {
    format!(
        r#"{{"id":{},"object":"model","created":{},"owned_by":"loom","max_model_len":{},"num_layers":{}}}"#,
        json_escape(model_id),
        created,
        caps.max_context_len,
        caps.num_layers
    )
}

pub fn format_models_json(model_id: &str, caps: &LoomModelCapabilities, created: u64) -> String {
    format!(
        r#"{{"object":"list","data":[{}]}}"#,
        format_single_model_json(model_id, caps, created)
    )
}

pub fn format_metrics_json(t: &LoomTelemetrySnapshot, s: &SchedulerStats) -> String {
    let prefix_total = t.prefix_cache_hits.saturating_add(t.prefix_cache_misses);
    let prefix_hit_rate = if prefix_total > 0 {
        t.prefix_cache_hits as f64 / prefix_total as f64
    } else {
        0.0
    };
    format!(
        r#"{{"vram_used_bytes":{},"vram_total_bytes":{},"is_unified_memory":{},"host_pinned_bytes":{},"host_kv_used_bytes":{},"gpu_expert_hit_rate":{:.6},"gpu_expert_hits":{},"gpu_expert_misses":{},"gpu_expert_cache_slots":{},"gpu_expert_cache_used":{},"hisparse_kv_hit_rate":{:.6},"avg_draft_accept_len":{:.4},"engram_prefetch_ready_rate":{:.6},"engram_prefetch_wait_us":{:.3},"l3_prefetch_hit_rate":{:.6},"measured_imc_gbps":{:.3},"prefix_cache_hit_rate":{:.6},"prefix_cache_hits":{},"prefix_cache_misses":{},"prefix_cache_tokens_saved":{},"prefix_cache_bytes_used":{},"hotset_preloaded_l1":{},"hotset_preloaded_l2":{},"hotset_tokens_observed":{},"active_requests":{},"queued_requests":{},"total_submitted":{},"total_completed":{},"total_cancelled":{},"total_tokens_generated":{}}}"#,
        t.vram_used_bytes,
        t.vram_total_bytes,
        t.is_unified_memory != 0,
        t.host_pinned_bytes,
        t.host_kv_used_bytes,
        t.gpu_expert_hit_rate,
        t.gpu_expert_hits,
        t.gpu_expert_misses,
        t.gpu_expert_cache_slots,
        t.gpu_expert_cache_used,
        t.hisparse_kv_hit_rate,
        t.avg_draft_accept_len,
        t.engram_prefetch_ready_rate,
        t.engram_prefetch_wait_us,
        t.l3_prefetch_hit_rate,
        t.measured_imc_gbps,
        prefix_hit_rate,
        t.prefix_cache_hits,
        t.prefix_cache_misses,
        t.prefix_cache_tokens_saved,
        t.prefix_cache_bytes_used,
        t.hotset_preloaded_l1,
        t.hotset_preloaded_l2,
        t.hotset_tokens_observed,
        s.active_requests,
        s.queued_requests,
        s.total_submitted,
        s.total_completed,
        s.total_cancelled,
        s.total_tokens_generated
    )
}

pub fn format_metrics_prometheus(t: &LoomTelemetrySnapshot, s: &SchedulerStats) -> String {
    let prefix_total = t.prefix_cache_hits.saturating_add(t.prefix_cache_misses);
    let prefix_hit_rate = if prefix_total > 0 {
        t.prefix_cache_hits as f64 / prefix_total as f64
    } else {
        0.0
    };
    format!(
        "# TYPE loom_vram_used_bytes gauge\n\
         loom_vram_used_bytes {}\n\
         # TYPE loom_vram_total_bytes gauge\n\
         loom_vram_total_bytes {}\n\
         # TYPE loom_is_unified_memory gauge\n\
         loom_is_unified_memory {}\n\
         # TYPE loom_host_pinned_bytes gauge\n\
         loom_host_pinned_bytes {}\n\
         # TYPE loom_host_kv_used_bytes gauge\n\
         loom_host_kv_used_bytes {}\n\
         # TYPE loom_gpu_expert_hit_rate gauge\n\
         loom_gpu_expert_hit_rate {:.6}\n\
         # TYPE loom_gpu_expert_hits counter\n\
         loom_gpu_expert_hits {}\n\
         # TYPE loom_gpu_expert_misses counter\n\
         loom_gpu_expert_misses {}\n\
         # TYPE loom_gpu_expert_cache_slots gauge\n\
         loom_gpu_expert_cache_slots {}\n\
         # TYPE loom_gpu_expert_cache_used gauge\n\
         loom_gpu_expert_cache_used {}\n\
         # TYPE loom_l3_prefetch_hit_rate gauge\n\
         loom_l3_prefetch_hit_rate {:.6}\n\
         # TYPE loom_measured_imc_gbps gauge\n\
         loom_measured_imc_gbps {:.3}\n\
         # TYPE loom_hisparse_kv_hit_rate gauge\n\
         loom_hisparse_kv_hit_rate {:.6}\n\
         # TYPE loom_avg_draft_accept_len gauge\n\
         loom_avg_draft_accept_len {:.4}\n\
         # TYPE loom_engram_prefetch_ready_rate gauge\n\
         loom_engram_prefetch_ready_rate {:.6}\n\
         # TYPE loom_engram_prefetch_wait_us gauge\n\
         loom_engram_prefetch_wait_us {:.3}\n\
         # TYPE loom_prefix_cache_hit_rate gauge\n\
         loom_prefix_cache_hit_rate {:.6}\n\
         # TYPE loom_prefix_cache_hits counter\n\
         loom_prefix_cache_hits {}\n\
         # TYPE loom_prefix_cache_misses counter\n\
         loom_prefix_cache_misses {}\n\
         # TYPE loom_prefix_cache_tokens_saved counter\n\
         loom_prefix_cache_tokens_saved {}\n\
         # TYPE loom_prefix_cache_bytes_used gauge\n\
         loom_prefix_cache_bytes_used {}\n\
         # TYPE loom_hotset_preloaded_l1 gauge\n\
         loom_hotset_preloaded_l1 {}\n\
         # TYPE loom_hotset_preloaded_l2 gauge\n\
         loom_hotset_preloaded_l2 {}\n\
         # TYPE loom_hotset_tokens_observed counter\n\
         loom_hotset_tokens_observed {}\n\
         # TYPE loom_active_requests gauge\n\
         loom_active_requests {}\n\
         # TYPE loom_total_tokens_generated counter\n\
         loom_total_tokens_generated {}\n",
        t.vram_used_bytes,
        t.vram_total_bytes,
        u32::from(t.is_unified_memory != 0),
        t.host_pinned_bytes,
        t.host_kv_used_bytes,
        t.gpu_expert_hit_rate,
        t.gpu_expert_hits,
        t.gpu_expert_misses,
        t.gpu_expert_cache_slots,
        t.gpu_expert_cache_used,
        t.l3_prefetch_hit_rate,
        t.measured_imc_gbps,
        t.hisparse_kv_hit_rate,
        t.avg_draft_accept_len,
        t.engram_prefetch_ready_rate,
        t.engram_prefetch_wait_us,
        prefix_hit_rate,
        t.prefix_cache_hits,
        t.prefix_cache_misses,
        t.prefix_cache_tokens_saved,
        t.prefix_cache_bytes_used,
        t.hotset_preloaded_l1,
        t.hotset_preloaded_l2,
        t.hotset_tokens_observed,
        s.active_requests,
        s.total_tokens_generated
    )
}

fn push_bytes_json_array(out: &mut String, bytes: &[u8]) {
    out.push('[');
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push(']');
}

fn push_finite_f32(out: &mut String, v: f32) {
    if v.is_finite() {
        out.push_str(&format!("{v:.6}"));
    } else {
        out.push_str("-100.0");
    }
}

/// Format OpenAI Chat Completions `logprobs` object: `{"content":[{token,logprob,bytes,top_logprobs}]}`.
pub fn format_chat_logprobs_json(items: &[TokenLogprobInfo]) -> String {
    let mut out = String::from(r#"{"content":["#);
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(r#"{"token":"#);
        push_json_escaped(&mut out, &item.token);
        out.push_str(r#","logprob":"#);
        push_finite_f32(&mut out, item.logprob);
        out.push_str(r#","bytes":"#);
        push_bytes_json_array(&mut out, &item.bytes);
        out.push_str(r#","top_logprobs":["#);
        for (ti, top) in item.top_logprobs.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            out.push_str(r#"{"token":"#);
            push_json_escaped(&mut out, &top.token);
            out.push_str(r#","logprob":"#);
            push_finite_f32(&mut out, top.logprob);
            out.push_str(r#","bytes":"#);
            push_bytes_json_array(&mut out, &top.bytes);
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

/// Format OpenAI Legacy `/v1/completions` `logprobs` object:
/// `{"tokens":[...],"token_logprobs":[...],"top_logprobs":[{...}],"text_offset":[...]}`.
pub fn format_completion_logprobs_json(items: &[TokenLogprobInfo], start_offset: usize) -> String {
    let mut out = String::from(r#"{"tokens":["#);
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, &it.token);
    }
    out.push_str(r#"],"token_logprobs":["#);
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_finite_f32(&mut out, it.logprob);
    }
    out.push_str(r#"],"top_logprobs":["#);
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if it.top_logprobs.is_empty() {
            out.push_str("null");
        } else {
            out.push('{');
            for (ti, top) in it.top_logprobs.iter().enumerate() {
                if ti > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, &top.token);
                out.push(':');
                push_finite_f32(&mut out, top.logprob);
            }
            out.push('}');
        }
    }
    out.push_str(r#"],"text_offset":["#);
    let mut off = start_offset;
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&off.to_string());
        off = off.saturating_add(it.token.len());
    }
    out.push_str("]}");
    out
}

fn format_openai_usage_json(
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
) -> String {
    match reasoning_tokens {
        Some(rt) => format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}},"completion_tokens_details":{{"reasoning_tokens":{}}}}}"#,
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
            cached_prompt_tokens,
            rt
        ),
        None => format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
            prompt_tokens,
            completion_tokens,
            prompt_tokens + completion_tokens,
            cached_prompt_tokens
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_completion_response_with_logprobs(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
    finish_reason: &str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let lp_json = logprobs.map_or_else(
        || "null".to_string(),
        |items| format_completion_logprobs_json(items, 0),
    );
    format!(
        r#"{{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"text":{},"index":0,"logprobs":{},"finish_reason":{}}}],"usage":{}}}"#,
        json_escape(id),
        created,
        json_escape(model),
        json_escape(text),
        lp_json,
        json_escape(finish_reason),
        format_openai_usage_json(prompt_tokens, cached_prompt_tokens, completion_tokens, None)
    )
}

pub fn format_completion_sse_chunk_with_logprobs(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
    text_offset: usize,
    finish_reason: Option<&str>,
) -> String {
    let fr = finish_reason.map_or_else(|| "null".to_string(), json_escape);
    let lp_json = logprobs.filter(|items| !items.is_empty()).map_or_else(
        || "null".to_string(),
        |items| format_completion_logprobs_json(items, text_offset),
    );
    format!(
        r#"{{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"text":{},"index":0,"logprobs":{},"finish_reason":{}}}]}}"#,
        json_escape(id),
        created,
        json_escape(model),
        json_escape(text),
        lp_json,
        fr
    )
}

pub fn format_completion_sse_usage_chunk(
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    format!(
        r#"{{"id":{},"object":"text_completion","created":{},"model":{},"choices":[],"usage":{}}}"#,
        json_escape(id),
        created,
        json_escape(model),
        format_openai_usage_json(prompt_tokens, cached_prompt_tokens, completion_tokens, None)
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn format_chat_completion_response(
    id: &str,
    created: u64,
    model: &str,
    reasoning_content: &str,
    content: &str,
    tool_calls: &[ToolCall],
    finish_reason: &str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    format_chat_completion_response_with_logprobs(
        id,
        created,
        model,
        reasoning_content,
        content,
        tool_calls,
        None,
        finish_reason,
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn format_chat_completion_response_with_logprobs(
    id: &str,
    created: u64,
    model: &str,
    reasoning_content: &str,
    content: &str,
    tool_calls: &[ToolCall],
    logprobs: Option<&[TokenLogprobInfo]>,
    finish_reason: &str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
) -> String {
    let mut msg = String::from(r#"{"role":"assistant""#);
    if !reasoning_content.is_empty() {
        msg.push_str(r#","reasoning_content":"#);
        push_json_escaped(&mut msg, reasoning_content);
    }
    msg.push_str(r#","content":"#);
    if content.is_empty() && !tool_calls.is_empty() {
        msg.push_str("null");
    } else {
        push_json_escaped(&mut msg, content);
    }
    if !tool_calls.is_empty() {
        msg.push_str(r#","tool_calls":["#);
        for (idx, tc) in tool_calls.iter().enumerate() {
            if idx > 0 {
                msg.push(',');
            }
            msg.push_str(&format!(
                r#"{{"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                json_escape(&tc.id),
                json_escape(&tc.name),
                json_escape(&tc.arguments)
            ));
        }
        msg.push(']');
    }
    msg.push('}');
    let lp_json = logprobs.map_or_else(|| "null".to_string(), format_chat_logprobs_json);
    format!(
        r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{},"logprobs":{},"finish_reason":{}}}],"usage":{}}}"#,
        json_escape(id),
        created,
        json_escape(model),
        msg,
        lp_json,
        json_escape(finish_reason),
        format_openai_usage_json(
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            Some(reasoning_tokens)
        )
    )
}

fn format_chat_sse_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta_json: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
    finish_reason: Option<&str>,
) -> String {
    let fr = finish_reason.map_or_else(|| "null".to_string(), json_escape);
    match logprobs {
        Some(items) if !items.is_empty() => format!(
            r#"{{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{"index":0,"delta":{delta_json},"logprobs":{},"finish_reason":{fr}}}]}}"#,
            json_escape(id),
            created,
            json_escape(model),
            format_chat_logprobs_json(items)
        ),
        _ => format!(
            r#"{{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[{{"index":0,"delta":{delta_json},"finish_reason":{fr}}}]}}"#,
            json_escape(id),
            created,
            json_escape(model)
        ),
    }
}

pub fn format_chat_sse_role_chunk(id: &str, created: u64, model: &str) -> String {
    format_chat_sse_chunk(id, created, model, r#"{"role":"assistant"}"#, None, None)
}

pub fn format_chat_sse_delta_chunk_with_logprobs(
    id: &str,
    created: u64,
    model: &str,
    content_delta: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
) -> String {
    format_chat_sse_chunk(
        id,
        created,
        model,
        &format!(r#"{{"content":{}}}"#, json_escape(content_delta)),
        logprobs,
        None,
    )
}

pub fn format_chat_sse_reasoning_delta_chunk_with_logprobs(
    id: &str,
    created: u64,
    model: &str,
    reasoning_delta: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
) -> String {
    format_chat_sse_chunk(
        id,
        created,
        model,
        &format!(
            r#"{{"reasoning_content":{}}}"#,
            json_escape(reasoning_delta)
        ),
        logprobs,
        None,
    )
}

pub fn format_chat_sse_tool_call_delta_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    call: &ToolCall,
) -> String {
    let delta = format!(
        r#"{{"tool_calls":[{{"index":{index},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}]}}"#,
        json_escape(&call.id),
        json_escape(&call.name),
        json_escape(&call.arguments)
    );
    format_chat_sse_chunk(id, created, model, &delta, None, None)
}

pub fn format_chat_sse_finish_chunk(
    id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
) -> String {
    format_chat_sse_chunk(id, created, model, "{}", None, Some(finish_reason))
}

pub fn format_chat_sse_usage_chunk(
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
) -> String {
    format!(
        r#"{{"id":{},"object":"chat.completion.chunk","created":{},"model":{},"choices":[],"usage":{}}}"#,
        json_escape(id),
        created,
        json_escape(model),
        format_openai_usage_json(
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            Some(reasoning_tokens)
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<JsonValue> {
        let tools_json = r#"[{
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "number"}
                    }
                }
            }
        }]"#;
        parse_json(tools_json).unwrap().as_array().unwrap().to_vec()
    }

    #[test]
    fn splits_hy4_reasoning_content_and_tool_calls_across_chunk_boundaries() {
        let tools = sample_tools();
        let mut parser = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let stream = "先思考一下</think:opensource>好的，我来读文件。<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>README.md</arg_value:opensource><arg_key:opensource>limit</arg_key:opensource><arg_value:opensource>50</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());

        for ch in stream.chars() {
            let s = ch.to_string();
            for ev in parser.push(&s) {
                match ev {
                    ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                    ChatDelta::Content(c) => content.push_str(&c),
                    ChatDelta::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                ChatDelta::Content(c) => content.push_str(&c),
                ChatDelta::ToolCall { call, .. } => calls.push(call),
            }
        }

        assert_eq!(reasoning, "先思考一下");
        assert_eq!(content, "好的，我来读文件。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        let parsed_args = parse_json(&calls[0].arguments).unwrap();
        assert_eq!(
            parsed_args.get("path").and_then(JsonValue::as_str),
            Some("README.md")
        );
        assert_eq!(
            parsed_args.get("limit").and_then(JsonValue::as_i64),
            Some(50)
        );
    }

    #[test]
    fn splits_qwen4_reasoning_and_xml_tool_calls_across_chunk_boundaries() {
        let tools = sample_tools();
        let mut parser = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let stream = "Plan read</think>Checking file.\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=limit>\n25\n</parameter>\n</function>\n</tool_call>";
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());

        for ch in stream.chars() {
            let s = ch.to_string();
            for ev in parser.push(&s) {
                match ev {
                    ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                    ChatDelta::Content(c) => content.push_str(&c),
                    ChatDelta::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                ChatDelta::Content(c) => content.push_str(&c),
                ChatDelta::ToolCall { call, .. } => calls.push(call),
            }
        }

        assert_eq!(reasoning, "Plan read");
        assert_eq!(content, "Checking file.\n");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        let parsed_args = parse_json(&calls[0].arguments).unwrap();
        assert_eq!(
            parsed_args.get("path").and_then(JsonValue::as_str),
            Some("Cargo.toml")
        );
        assert_eq!(
            parsed_args.get("limit").and_then(JsonValue::as_i64),
            Some(25)
        );
    }

    #[test]
    fn validates_bad_sampling_params() {
        let bad_temp = r#"{"prompt":"hi","temperature":-0.5}"#;
        assert!(parse_completion_request(bad_temp, "qwen4").is_err());

        let bad_temp_type = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#;
        assert!(parse_chat_completion_request(bad_temp_type, "qwen4").is_err());

        let bad_top_k_type = r#"{"messages":[{"role":"user","content":"hi"}],"top_k":"ten"}"#;
        assert!(parse_chat_completion_request(bad_top_k_type, "qwen4").is_err());

        let null_temp = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":null}"#,
            "qwen4",
        )
        .unwrap();
        assert!((null_temp.temperature - 1.0).abs() < 1e-6);

        let bad_top_p = r#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#;
        assert!(parse_chat_completion_request(bad_top_p, "qwen4").is_err());

        let bad_n = r#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#;
        assert!(parse_chat_completion_request(bad_n, "qwen4").is_err());

        let ok = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            "Qwen4-35B-A3B-NVFP4",
        )
        .unwrap();
        assert_eq!(ok.model, "Qwen4-35B-A3B-NVFP4");
        assert!((ok.temperature - 1.0).abs() < 1e-6);
        assert!((ok.top_p - 0.95).abs() < 1e-6);
        assert_eq!(ok.top_k, 20);

        let greedy = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.0}"#,
            "Qwen4-35B-A3B-NVFP4",
        )
        .unwrap();
        assert_eq!(greedy.temperature, 0.0);
        assert_eq!(greedy.top_p, 1.0);
        assert_eq!(greedy.top_k, 1);
        assert_eq!(greedy.seed, 0);

        // DeepSeek-V4.1 continuous integer reasoning_effort and thinking_mode="chat"
        let budget_req = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":42}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(budget_req.reasoning_effort, ReasoningEffort::Budget(42));

        let chat_mode_req = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking_mode":"chat"}}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(chat_mode_req.reasoning_effort, ReasoningEffort::NoThink);
    }

    #[test]
    fn splits_deepseek_v41_reasoning_and_dsml_tool_calls_across_chunk_boundaries() {
        let tools = sample_tools();
        let mut parser = ChatStreamParser::new(ReasoningEffort::Budget(75), &tools);
        let stream = "Thinking step 1</think>Let me read that.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">100</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());

        for ch in stream.chars() {
            let s = ch.to_string();
            for ev in parser.push(&s) {
                match ev {
                    ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                    ChatDelta::Content(c) => content.push_str(&c),
                    ChatDelta::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                ChatDelta::Content(c) => content.push_str(&c),
                ChatDelta::ToolCall { call, .. } => calls.push(call),
            }
        }

        assert_eq!(reasoning, "Thinking step 1");
        assert_eq!(content, "Let me read that.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        let parsed_args = parse_json(&calls[0].arguments).unwrap();
        assert_eq!(
            parsed_args.get("path").and_then(JsonValue::as_str),
            Some("src/main.rs")
        );
        assert_eq!(
            parsed_args.get("limit").and_then(JsonValue::as_i64),
            Some(100)
        );
    }

    #[test]
    fn splits_pipe_thought_tags_and_json_tool_calls_across_chunk_boundaries() {
        let tools = sample_tools();
        // Test <|thought|>...<|/thought|> starting from NoThink mode + JSON <tool_call>
        let mut parser = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let stream = "<|thought|>step A -> step B<|/thought|>Reading now.<tool_call>{\"name\":\"read\",\"parameters\":{\"path\":\"lib.rs\",\"limit\":10}}</tool_call>";
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for ch in stream.chars() {
            let s = ch.to_string();
            for ev in parser.push(&s) {
                match ev {
                    ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                    ChatDelta::Content(c) => content.push_str(&c),
                    ChatDelta::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                ChatDelta::Content(c) => content.push_str(&c),
                ChatDelta::ToolCall { call, .. } => calls.push(call),
            }
        }
        assert_eq!(reasoning, "step A -> step B");
        assert_eq!(content, "Reading now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        let args = parse_json(&calls[0].arguments).unwrap();
        assert_eq!(args.get("path").and_then(JsonValue::as_str), Some("lib.rs"));
        assert_eq!(args.get("limit").and_then(JsonValue::as_i64), Some(10));

        // Also test <|thought|>...<|/thought|> when parser starts in Reasoning phase
        let mut p2 = ChatStreamParser::new(ReasoningEffort::High, &[]);
        let (mut r2, mut c2) = (String::new(), String::new());
        for ch in "<|thought|>internal<|/thought|>visible".chars() {
            for ev in p2.push(&ch.to_string()) {
                match ev {
                    ChatDelta::Reasoning(r) => r2.push_str(&r),
                    ChatDelta::Content(c) => c2.push_str(&c),
                    ChatDelta::ToolCall { .. } => {}
                }
            }
        }
        for ev in p2.finish() {
            match ev {
                ChatDelta::Reasoning(r) => r2.push_str(&r),
                ChatDelta::Content(c) => c2.push_str(&c),
                ChatDelta::ToolCall { .. } => {}
            }
        }
        assert_eq!(r2, "internal");
        assert_eq!(c2, "visible");
    }

    #[test]
    fn enforces_tool_choice_max_completion_tokens_and_cached_tokens_usage() {
        let base_tools = r#"[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}},{"type":"function","function":{"name":"write","parameters":{"type":"object"}}}]"#;

        // tool_choice = "none" clears tools
        let req_none = parse_chat_completion_request(
            &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":"none","max_completion_tokens":64}}"#),
            "m",
        )
        .unwrap();
        assert_eq!(req_none.tool_choice, ToolChoice::None);
        assert!(req_none.tools.is_empty());
        assert_eq!(req_none.max_tokens, 64);

        // tool_choice = specific function filters to that function
        let req_fn = parse_chat_completion_request(
            &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":{{"type":"function","function":{{"name":"write"}}}}}}"#),
            "m",
        )
        .unwrap();
        assert_eq!(
            req_fn.tool_choice,
            ToolChoice::Function("write".to_string())
        );
        assert_eq!(req_fn.tools.len(), 1);
        assert_eq!(
            req_fn.tools[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str),
            Some("write")
        );

        // tool_choice referencing unknown function fails cleanly
        assert!(parse_chat_completion_request(
            &format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":{{"type":"function","function":{{"name":"nope"}}}}}}"#),
            "m",
        )
        .is_err());

        // negative max_completion_tokens fails cleanly
        assert!(parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":-5}"#,
            "m",
        )
        .is_err());

        // usage.prompt_tokens_details.cached_tokens present in both non-streaming & SSE usage
        let resp = format_chat_completion_response(
            "chatcmpl-1",
            1700000000,
            "m",
            "thought",
            "answer",
            &[],
            "stop",
            128,
            96,
            12,
        );
        let parsed = parse_json(&resp).unwrap();
        assert_eq!(
            parsed
                .get("usage")
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(JsonValue::as_u64),
            Some(96)
        );

        let sse_usage = format_chat_sse_usage_chunk("chatcmpl-1", 1700000000, "m", 128, 96, 12, 5);
        let parsed_sse = parse_json(&sse_usage).unwrap();
        assert_eq!(
            parsed_sse
                .get("usage")
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(JsonValue::as_u64),
            Some(96)
        );
        assert_eq!(
            parsed_sse
                .get("usage")
                .and_then(|u| u.get("completion_tokens_details"))
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(JsonValue::as_u64),
            Some(5)
        );
    }

    #[test]
    fn sampling_penalties_and_min_p_parse_and_validate() {
        let req = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"top_k":0,"min_p":0.05,"repetition_penalty":1.15,"frequency_penalty":0.25,"presence_penalty":-0.5}"#,
            "m",
        )
        .unwrap();
        assert!((req.min_p - 0.05).abs() < 1e-6);
        assert!((req.repetition_penalty - 1.15).abs() < 1e-6);
        assert!((req.frequency_penalty - 0.25).abs() < 1e-6);
        assert!((req.presence_penalty - (-0.5)).abs() < 1e-6);

        let def =
            parse_chat_completion_request(r#"{"messages":[{"role":"user","content":"hi"}]}"#, "m")
                .unwrap();
        assert_eq!(def.min_p, 0.0);
        assert_eq!(def.repetition_penalty, 1.0);
        assert_eq!(def.frequency_penalty, 0.0);
        assert_eq!(def.presence_penalty, 0.0);

        for bad in [
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":1.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"repetition_penalty":101.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"frequency_penalty":2.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":-2.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":"bad"}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_logprobs":21}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":false,"top_logprobs":2}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x"}}}"#,
        ] {
            assert!(
                parse_chat_completion_request(bad, "m").is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn parses_logprobs_and_response_format_and_formats_openai_logprobs_json() {
        use crate::worker::TopLogprobInfo;

        // response_format defaults reasoning_effort to NoThink when thinking wasn't explicitly set
        let req_schema = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5,"response_format":{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}}"#,
            "m",
        )
        .unwrap();
        assert!(req_schema.logprobs);
        assert_eq!(req_schema.top_logprobs, 5);
        assert_eq!(req_schema.reasoning_effort, ReasoningEffort::NoThink);
        assert!(!req_schema.allow_thinking_prefix);
        assert!(matches!(
            req_schema.response_format,
            ResponseFormat::JsonSchema { .. }
        ));

        // Explicit reasoning_effort with response_format enables allow_thinking_prefix!
        let req_think = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","response_format":{"type":"json_object"}}"#,
            "m",
        )
        .unwrap();
        assert_eq!(req_think.reasoning_effort, ReasoningEffort::High);
        assert!(req_think.allow_thinking_prefix);
        assert_eq!(req_think.response_format, ResponseFormat::JsonObject);

        // /v1/completions logprobs parsing
        let cmpl = parse_completion_request(r#"{"prompt":"hi","logprobs":4}"#, "m").unwrap();
        assert!(cmpl.return_logprobs);
        assert_eq!(cmpl.top_logprobs, 4);
        assert!(parse_completion_request(r#"{"prompt":"hi","logprobs":25}"#, "m").is_err());

        // Format OpenAI Chat & Completion logprobs JSON and verify valid parse!
        let sample_lps = vec![TokenLogprobInfo {
            token: "Hi".to_string(),
            logprob: -0.125,
            bytes: vec![72, 105],
            top_logprobs: vec![
                TopLogprobInfo {
                    token: "Hi".to_string(),
                    logprob: -0.125,
                    bytes: vec![72, 105],
                },
                TopLogprobInfo {
                    token: "Hello".to_string(),
                    logprob: -2.25,
                    bytes: vec![72, 101, 108, 108, 111],
                },
            ],
        }];
        let chat_json = format_chat_completion_response_with_logprobs(
            "chatcmpl-1",
            1700000000,
            "m",
            "",
            "Hi",
            &[],
            Some(&sample_lps),
            "stop",
            4,
            0,
            1,
            0,
        );
        let parsed = parse_json(&chat_json).unwrap();
        let content_lps = parsed
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("logprobs"))
            .and_then(|l| l.get("content"))
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(content_lps.len(), 1);
        assert_eq!(
            content_lps[0].get("token").and_then(JsonValue::as_str),
            Some("Hi")
        );

        let cmpl_json = format_completion_response_with_logprobs(
            "cmpl-1",
            1700000000,
            "m",
            "Hi",
            Some(&sample_lps),
            "stop",
            4,
            0,
            1,
        );
        let parsed_c = parse_json(&cmpl_json).unwrap();
        let clp = parsed_c
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("logprobs"))
            .unwrap();
        assert_eq!(
            clp.get("tokens")
                .and_then(JsonValue::as_array)
                .map(|a| a.len()),
            Some(1)
        );
    }

    #[test]
    fn deepseek_v41_1214_parallel_dsml_calls_effort_thinking_alias_and_dict_only_args() {
        let tools_json = r#"[
            {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"lines":{"type":"array"}}}}},
            {"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"case_sensitive":{"type":"boolean"}}}}},
            {"type":"function","function":{"name":"pwd","parameters":{"type":"object","properties":{}}}}
        ]"#;
        let tools = parse_json(tools_json).unwrap().as_array().unwrap().to_vec();

        // 1. Parallel DSML tool calls (3 invokes in one <｜DSML｜ calls> block) + second block after text,
        // streamed both 1-char-at-a-time and in a single chunk (guards group_end vs item_end ordering!).
        let stream = "Plan both reads</think>Checking files.\n\n\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke foo_name=\"wrong\" name=\"read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">src/lib.rs</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"lines\" string=\"false\">[1, 20]</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"grep\">\n\
<｜DSML｜ parameter name=\"pattern\" string=\"true\">fn main</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"case_sensitive\" string=\"false\">true</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"pwd\">\n\n</｜DSML｜ invoke>\n\
</｜DSML｜ calls>Middle text\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">Cargo.toml</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";

        for chunk_mode in ["char_by_char", "single_chunk"] {
            let mut parser = ChatStreamParser::new(ReasoningEffort::High, &tools);
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut indexed_calls: Vec<(usize, ToolCall)> = Vec::new();

            if chunk_mode == "char_by_char" {
                for ch in stream.chars() {
                    for ev in parser.push(&ch.to_string()) {
                        match ev {
                            ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                            ChatDelta::Content(c) => content.push_str(&c),
                            ChatDelta::ToolCall { index, call } => {
                                indexed_calls.push((index, call))
                            }
                        }
                    }
                }
            } else {
                for ev in parser.push(stream) {
                    match ev {
                        ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                        ChatDelta::Content(c) => content.push_str(&c),
                        ChatDelta::ToolCall { index, call } => indexed_calls.push((index, call)),
                    }
                }
            }
            for ev in parser.finish() {
                match ev {
                    ChatDelta::Reasoning(r) => reasoning.push_str(&r),
                    ChatDelta::Content(c) => content.push_str(&c),
                    ChatDelta::ToolCall { index, call } => indexed_calls.push((index, call)),
                }
            }

            assert_eq!(reasoning, "Plan both reads", "mode={chunk_mode}");
            assert_eq!(content, "Checking files.Middle text", "mode={chunk_mode}");
            assert_eq!(indexed_calls.len(), 4, "mode={chunk_mode}");
            assert_eq!(
                indexed_calls.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(indexed_calls[0].1.name, "read");
            let a0 = parse_json(&indexed_calls[0].1.arguments).unwrap();
            assert_eq!(
                a0.get("path").and_then(JsonValue::as_str),
                Some("src/lib.rs")
            );
            assert_eq!(
                a0.get("lines")
                    .and_then(JsonValue::as_array)
                    .map(|a| a.len()),
                Some(2)
            );
            assert_eq!(indexed_calls[1].1.name, "grep");
            let a1 = parse_json(&indexed_calls[1].1.arguments).unwrap();
            assert_eq!(
                a1.get("pattern").and_then(JsonValue::as_str),
                Some("fn main")
            );
            assert_eq!(
                a1.get("case_sensitive").and_then(JsonValue::as_bool),
                Some(true)
            );
            assert_eq!(indexed_calls[2].1.name, "pwd");
            assert_eq!(indexed_calls[2].1.arguments, "{}");
            assert_eq!(indexed_calls[3].1.name, "read");
            let a3 = parse_json(&indexed_calls[3].1.arguments).unwrap();
            assert_eq!(
                a3.get("path").and_then(JsonValue::as_str),
                Some("Cargo.toml")
            );

            // Verify OpenAI non-streaming JSON & SSE tool_call delta chunks carry all parallel calls
            let calls_only: Vec<ToolCall> = indexed_calls.iter().map(|(_, c)| c.clone()).collect();
            let resp_json = format_chat_completion_response(
                "chatcmpl-p",
                1700000000,
                "DeepSeek-V4.1-Flash",
                &reasoning,
                &content,
                &calls_only,
                "tool_calls",
                64,
                0,
                32,
            );
            let parsed_resp = parse_json(&resp_json).unwrap();
            let tc_arr = parsed_resp
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("tool_calls"))
                .and_then(JsonValue::as_array)
                .unwrap();
            assert_eq!(tc_arr.len(), 4);
            for (idx, tc) in &indexed_calls {
                let sse = format_chat_sse_tool_call_delta_chunk(
                    "chatcmpl-p",
                    1700000000,
                    "DeepSeek-V4.1-Flash",
                    *idx,
                    tc,
                );
                let parsed_sse = parse_json(&sse).unwrap();
                let sse_idx = parsed_sse
                    .get("choices")
                    .and_then(JsonValue::as_array)
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(JsonValue::as_array)
                    .and_then(|a| a.first())
                    .and_then(|t| t.get("index"))
                    .and_then(JsonValue::as_u64);
                assert_eq!(sse_idx, Some(*idx as u64));
            }
        }

        // 2. OpenAI reasoning_effort mappings + thinking boolean alias & precedence
        let cases = [
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"}"#,
                ReasoningEffort::NoThink,
                None,
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"minimal"}"#,
                ReasoningEffort::Low,
                Some(50),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"}"#,
                ReasoningEffort::Medium,
                Some(75),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"xhigh"}"#,
                ReasoningEffort::XHigh,
                Some(75),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"max"}"#,
                ReasoningEffort::Max,
                Some(100),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"thinking":false}"#,
                ReasoningEffort::NoThink,
                None,
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"thinking":true,"reasoning_effort":"none"}"#,
                ReasoningEffort::High,
                Some(75),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":false}}"#,
                ReasoningEffort::NoThink,
                None,
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":true,"reasoning_effort":"none"}}"#,
                ReasoningEffort::High,
                Some(75),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"thinking_mode":"thinking","thinking":false,"reasoning_effort":"none"}"#,
                ReasoningEffort::High,
                Some(75),
            ),
            (
                r#"{"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","thinking":true}"#,
                ReasoningEffort::NoThink,
                None,
            ),
        ];
        for (body, expected_eff, expected_budget) in cases {
            let req = parse_chat_completion_request(body, "DeepSeek-V4.1-Flash").unwrap();
            assert_eq!(req.reasoning_effort, expected_eff, "body={body}");
            assert_eq!(
                req.reasoning_effort.dsv41_budget(),
                expected_budget,
                "body={body}"
            );
        }
        assert!(parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking_mode":"bogus"}"#,
            "DeepSeek-V4.1-Flash"
        )
        .is_err());

        // 3. Dict-only tool call arguments enforcement on incoming assistant tool_calls
        let ok_dict_req = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":{"path":"a.rs"}}},{"id":"c2","type":"function","function":{"name":"pwd","arguments":"{}"}}]}]}"#,
            "DeepSeek-V4.1-Flash",
        ).unwrap();
        assert_eq!(ok_dict_req.messages[1].tool_calls.len(), 2);
        let parsed_ok_args = parse_json(&ok_dict_req.messages[1].tool_calls[0].arguments).unwrap();
        assert_eq!(
            parsed_ok_args.get("path").and_then(JsonValue::as_str),
            Some("a.rs")
        );

        for bad_args in [
            r#"[1, 2]"#,
            r#"42"#,
            r#"true"#,
            r#""[1, 2]""#,
            r#""not-json""#,
        ] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"read","arguments":{bad_args}}}}}]}}]}}"#
            );
            assert!(
                parse_chat_completion_request(&body, "DeepSeek-V4.1-Flash").is_err(),
                "expected dict-only rejection for arguments={bad_args}"
            );
        }

        // 4. Official `</think>\n\n<｜DSML｜ calls>` delimiter without preamble prose emits content="" -> OpenAI "content":null
        let mut p_empty = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let empty_prose_stream = "Need parallel tools</think>\n\n<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"pwd\">\n\n</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        let (mut r_empty, mut c_empty, mut tc_empty) = (String::new(), String::new(), Vec::new());
        for ch in empty_prose_stream.chars() {
            for ev in p_empty.push(&ch.to_string()) {
                match ev {
                    ChatDelta::Reasoning(r) => r_empty.push_str(&r),
                    ChatDelta::Content(c) => c_empty.push_str(&c),
                    ChatDelta::ToolCall { call, .. } => tc_empty.push(call),
                }
            }
        }
        for ev in p_empty.finish() {
            match ev {
                ChatDelta::Reasoning(r) => r_empty.push_str(&r),
                ChatDelta::Content(c) => c_empty.push_str(&c),
                ChatDelta::ToolCall { call, .. } => tc_empty.push(call),
            }
        }
        assert_eq!(r_empty, "Need parallel tools");
        assert_eq!(c_empty, "");
        assert_eq!(tc_empty.len(), 1);
        let null_resp = format_chat_completion_response(
            "chatcmpl-null",
            1700000000,
            "DeepSeek-V4.1-Flash",
            &r_empty,
            &c_empty,
            &tc_empty,
            "tool_calls",
            32,
            0,
            12,
        );
        let parsed_null = parse_json(&null_resp).unwrap();
        assert!(matches!(
            parsed_null
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content")),
            Some(JsonValue::Null)
        ));

        // 5. Object namespace on declared tool & incoming assistant tool_calls + qualified tool_choice match
        let ns_req = parse_chat_completion_request(
            r#"{
                "messages": [
                    {"role": "user", "content": "find"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "namespace": {"name": "search", "description": "Search"}, "function": {"name": "lookup", "arguments": {"q": "abc"}}}
                    ]}
                ],
                "tools": [
                    {"type": "function", "namespace": {"name": "search", "description": "Search"}, "function": {"name": "lookup", "parameters": {"type": "object"}}}
                ],
                "tool_choice": {"type": "function", "function": {"name": "search::lookup"}}
            }"#,
            "DeepSeek-V4.1-Flash",
        ).unwrap();
        assert_eq!(ns_req.tools.len(), 1);
        assert_eq!(ns_req.messages[1].tool_calls[0].name, "search::lookup");
    }
}
