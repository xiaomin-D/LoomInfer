//! Shared typed JSON wire primitives, strict request validation, tool normalization,
//! and OpenAI/Anthropic error envelopes.

use crate::vision::{format_image_sentinel, new_image_sentinel_prefix, RawImageInput};
use loom_common::{SamplingError, SamplingParams};
use loom_tokenizer::{
    mix64, qualify_tool_name, ReasoningEffort, ResponseFormat, ToolCall, ToolDefinition, ToolKind,
    ToolNamespace,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum number of stop sequences accepted on any inference endpoint.
pub const MAX_STOP_SEQUENCES: usize = 16;
/// Maximum UTF-8 byte length of a single stop sequence.
pub const MAX_STOP_SEQUENCE_BYTES: usize = 128;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);
static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Allocate a monotonically increasing per-process request sequence number.
pub fn next_request_seq() -> u64 {
    NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed)
}

/// Return the current UNIX timestamp in whole seconds.
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Generate 128 bits of cryptographic randomness encoded as 32 lowercase hex characters.
pub(crate) fn random_hex_128() -> String {
    let mut bytes = [0u8; 16];
    let got_urandom = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if !got_urandom {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let s0 = mix64(
            (nanos as u64)
                ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ next_request_seq(),
        );
        let s1 = mix64(((nanos >> 64) as u64) ^ (&bytes as *const [u8; 16] as usize as u64));
        bytes[..8].copy_from_slice(&s0.to_le_bytes());
        bytes[8..].copy_from_slice(&s1.to_le_bytes());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Generate a cryptographically random 128-bit hex response ID (`resp_<32hex>`).
pub fn generate_random_response_id() -> String {
    format!("resp_{}", random_hex_128())
}

/// Serialize a DTO for SSE emission, logging if serialization unexpectedly fails.
pub(crate) fn encode_sse_json<T: Serialize>(value: &T, context: &'static str) -> Option<String> {
    match serde_json::to_string(value) {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::error!(context, error = %err, "failed to serialize SSE JSON payload");
            None
        }
    }
}

// Typed Protocol Error

/// Validation and parsing errors produced at the HTTP protocol boundary.
#[derive(Debug)]
pub enum ProtocolError {
    /// Request body was not valid JSON or failed typed schema deserialization.
    InvalidJson(serde_json::Error),
    /// Request violated protocol semantics or parameter bounds.
    InvalidRequest(String),
    /// Sampling parameters failed validation.
    InvalidSampling(SamplingError),
    /// Prompt tokenized to zero tokens.
    EmptyPrompt,
    /// Prompt contained a token ID outside `[0, vocab_size)`.
    TokenOutOfRange {
        /// Offending token ID.
        token: i32,
        /// Model vocabulary upper bound (exclusive).
        vocab_size: u32,
    },
    /// Prompt token count reached or exceeded the model context limit.
    PromptTooLong {
        /// Prompt length in tokens.
        len: usize,
        /// Model maximum context length.
        max_context_len: u32,
    },
}

impl ProtocolError {
    /// Construct an [`Self::InvalidRequest`] with a descriptive message.
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidRequest(msg.into())
    }
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(e) => write!(f, "invalid JSON: {e}"),
            Self::InvalidRequest(msg) => f.write_str(msg),
            Self::InvalidSampling(e) => write!(f, "{e}"),
            Self::EmptyPrompt => f.write_str("prompt tokenized to 0 tokens"),
            Self::TokenOutOfRange { token, vocab_size } => {
                write!(
                    f,
                    "prompt token ID {token} is out of vocabulary range [0, {vocab_size})"
                )
            }
            Self::PromptTooLong {
                len,
                max_context_len,
            } => write!(
                f,
                "prompt length ({len} tokens) reaches or exceeds model max_context_len ({max_context_len})"
            ),
        }
    }
}

impl std::error::Error for ProtocolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidJson(e) => Some(e),
            Self::InvalidSampling(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for ProtocolError {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidJson(err)
    }
}

impl From<SamplingError> for ProtocolError {
    fn from(err: SamplingError) -> Self {
        Self::InvalidSampling(err)
    }
}

// Typed Error Envelopes

#[derive(Debug, Serialize)]
struct OpenAiErrorInner<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    err_type: &'a str,
    param: Option<&'a str>,
    code: Option<&'a str>,
}

#[derive(Debug, Serialize)]
struct OpenAiErrorEnvelope<'a> {
    error: OpenAiErrorInner<'a>,
}

#[derive(Debug, Serialize)]
struct AnthropicErrorInner<'a> {
    #[serde(rename = "type")]
    err_type: &'a str,
    message: &'a str,
}

#[derive(Debug, Serialize)]
struct AnthropicErrorEnvelope<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    error: AnthropicErrorInner<'a>,
}

/// Format an OpenAI-compatible JSON error envelope.
pub fn format_openai_error_json(err_type: &str, message: &str) -> String {
    let env = OpenAiErrorEnvelope {
        error: OpenAiErrorInner {
            message,
            err_type,
            param: None,
            code: None,
        },
    };
    serde_json::to_string(&env).unwrap_or_else(|_| {
        r#"{"error":{"message":"internal serialization error","type":"server_error","param":null,"code":null}}"#
            .to_string()
    })
}

/// Format an Anthropic-compatible JSON error envelope.
pub fn format_anthropic_error_json(err_type: &str, message: &str) -> String {
    let env = AnthropicErrorEnvelope {
        kind: "error",
        error: AnthropicErrorInner { err_type, message },
    };
    serde_json::to_string(&env).unwrap_or_else(|_| {
        r#"{"type":"error","error":{"type":"api_error","message":"internal serialization error"}}"#
            .to_string()
    })
}

/// Format an error JSON envelope matching the protocol family of `path`.
pub fn format_api_error_json(path: &str, err_type: &str, message: &str) -> String {
    if path.starts_with("/v1/messages") {
        format_anthropic_error_json(err_type, message)
    } else {
        format_openai_error_json(err_type, message)
    }
}

// Shared Typed Wire Request Primitives

/// Empty JSON object `{}` for schema and SSE payload serialization.
#[derive(Debug, Default, Copy, Clone, Serialize)]
pub(crate) struct EmptyObject {}

/// Seed wire representation supporting full 64-bit unsigned seeds as well as negative
/// random-seed sentinels (e.g. `seed: -1`).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum SeedWire {
    Unsigned(u64),
    Signed(i64),
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SamplingWire {
    #[serde(default)]
    pub n: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<SeedWire>,
}

impl SamplingWire {
    pub fn into_params(self) -> Result<SamplingParams, ProtocolError> {
        if let Some(n) = self.n {
            if n != 1 {
                return Err(ProtocolError::invalid(format!(
                    "only n=1 is supported (got n={n})"
                )));
            }
        }
        let temperature = self.temperature.unwrap_or(1.0);
        let default_top_p = if temperature <= 0.0 { 1.0 } else { 0.95 };
        let top_p = self.top_p.unwrap_or(default_top_p);
        let default_top_k = if temperature <= 0.0 { 1 } else { 20 };
        let top_k = self.top_k.unwrap_or(default_top_k);
        let min_p = self.min_p.unwrap_or(0.0);
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);

        let explicit_seed = match self.seed {
            Some(SeedWire::Unsigned(u)) if u > 0 => u,
            Some(SeedWire::Signed(s)) if s > 0 => s as u64,
            _ => 0,
        };
        let seed = if explicit_seed != 0 || temperature <= 0.0 {
            explicit_seed
        } else {
            let ctr = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15);
            let mixed = mix64(ns ^ ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if mixed == 0 {
                1
            } else {
                mixed
            }
        };

        let params = SamplingParams {
            temperature,
            top_p,
            top_k,
            seed,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            return_logprobs: false,
            top_logprobs: 0,
        };
        params.validate()?;
        Ok(params)
    }
}

/// Whether `max_tokens` must be supplied on a given endpoint.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum MaxTokensRequirement {
    Optional,
    Required,
}

/// Validate and resolve an optional max-tokens limit (`0` is always rejected).
pub(crate) fn resolve_max_tokens(
    opt: Option<u64>,
    field_name: &str,
    requirement: MaxTokensRequirement,
) -> Result<usize, ProtocolError> {
    match opt {
        None => match requirement {
            MaxTokensRequirement::Optional => Ok(usize::MAX),
            MaxTokensRequirement::Required => Err(ProtocolError::invalid(format!(
                "missing required integer '{field_name}'"
            ))),
        },
        Some(0) => Err(ProtocolError::invalid(format!(
            "'{field_name}' must be >= 1"
        ))),
        Some(u) => Ok(usize::try_from(u).unwrap_or(usize::MAX)),
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum StopWire {
    Single(String),
    Multiple(Vec<String>),
}

impl StopWire {
    pub fn into_vec(self) -> Result<Vec<String>, ProtocolError> {
        let items = match self {
            Self::Single(s) => vec![s],
            Self::Multiple(arr) => {
                if arr.len() > MAX_STOP_SEQUENCES {
                    return Err(ProtocolError::invalid(format!(
                        "'stop' supports at most {MAX_STOP_SEQUENCES} sequences"
                    )));
                }
                arr
            }
        };
        for s in &items {
            if s.len() > MAX_STOP_SEQUENCE_BYTES {
                return Err(ProtocolError::invalid(format!(
                    "each 'stop' sequence must be <= {MAX_STOP_SEQUENCE_BYTES} bytes"
                )));
            }
        }
        Ok(items)
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamOptionsWire {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum EffortWire {
    Name(String),
    Budget(u64),
}

impl EffortWire {
    pub fn parse(&self) -> Result<ReasoningEffort, ProtocolError> {
        match self {
            Self::Name(s) => ReasoningEffort::parse(s).ok_or_else(|| {
                ProtocolError::invalid(format!(
                    "invalid reasoning effort '{s}' (expected none/low/medium/high/xhigh/max)"
                ))
            }),
            Self::Budget(n) => ReasoningEffort::from_budget(*n).ok_or_else(|| {
                ProtocolError::invalid(format!("invalid reasoning effort budget {n}"))
            }),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ReasoningWire {
    #[serde(default)]
    pub effort: Option<EffortWire>,
    #[serde(default)]
    pub summary: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ChatTemplateKwargsWire {
    #[serde(default)]
    pub reasoning_effort: Option<EffortWire>,
    #[serde(default)]
    pub thinking_mode: Option<String>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ThinkingToggleWire {
    Bool(bool),
    Object {
        #[serde(rename = "type", default)]
        kind: Option<String>,
        #[serde(default)]
        budget_tokens: Option<u64>,
    },
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ReasoningControlsWire {
    #[serde(default)]
    pub thinking_mode: Option<String>,
    #[serde(default)]
    pub thinking: Option<ThinkingToggleWire>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<EffortWire>,
    #[serde(default)]
    pub reasoning: Option<ReasoningWire>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargsWire>,
}

impl ReasoningControlsWire {
    pub fn resolve(
        &self,
        effort_override: Option<&EffortWire>,
        response_format: &ResponseFormat,
    ) -> Result<ReasoningEffort, ProtocolError> {
        let parsed_effort = match effort_override {
            Some(val) => Some(val.parse()?),
            None => None,
        };

        if let Some(ThinkingToggleWire::Object {
            kind,
            budget_tokens,
        }) = self.thinking.as_ref()
        {
            match kind.as_deref() {
                Some("disabled") => return Ok(ReasoningEffort::NoThink),
                Some("enabled") => {
                    if let Some(budget) = *budget_tokens {
                        return Ok(match budget {
                            0 => ReasoningEffort::NoThink,
                            1..=2048 => ReasoningEffort::Low,
                            2049..=8192 => ReasoningEffort::Medium,
                            8193..=24576 => ReasoningEffort::High,
                            _ => ReasoningEffort::Max,
                        });
                    }
                    return Ok(match parsed_effort {
                        Some(ReasoningEffort::NoThink) | None => ReasoningEffort::High,
                        Some(other) => other,
                    });
                }
                Some("adaptive") => {
                    // Fall through to honor explicit toggles (`enable_thinking`, `thinking_mode`,
                    // `chat_template_kwargs`) and `parsed_effort` rather than bypassing them.
                }
                Some(other) => {
                    return Err(ProtocolError::invalid(format!(
                        "unsupported thinking.type '{other}' (expected \"enabled\", \"disabled\", or \"adaptive\")"
                    )));
                }
                None => {
                    return Err(ProtocolError::invalid(
                        "'thinking' object requires a string 'type' field",
                    ));
                }
            }
        }

        let kw = self.chat_template_kwargs.as_ref();
        let thinking_mode_raw = self
            .thinking_mode
            .as_deref()
            .or_else(|| kw.and_then(|k| k.thinking_mode.as_deref()));
        let thinking_mode_toggle = match thinking_mode_raw {
            None => None,
            Some("thinking") => Some(true),
            Some("chat") => Some(false),
            Some(other) => {
                return Err(ProtocolError::invalid(format!(
                    "invalid 'thinking_mode' '{other}' (expected \"thinking\" or \"chat\")"
                )));
            }
        };

        let thinking_bool = match self.thinking.as_ref() {
            Some(ThinkingToggleWire::Bool(b)) => Some(*b),
            _ => None,
        }
        .or_else(|| kw.and_then(|k| k.thinking));
        let enable_thinking = self
            .enable_thinking
            .or_else(|| kw.and_then(|k| k.enable_thinking));
        let explicit_toggle = thinking_mode_toggle.or(thinking_bool).or(enable_thinking);

        if explicit_toggle == Some(false) {
            return Ok(ReasoningEffort::NoThink);
        }

        if explicit_toggle == Some(true) {
            return Ok(match parsed_effort {
                Some(ReasoningEffort::NoThink) | None => ReasoningEffort::High,
                Some(other) => other,
            });
        }

        if let Some(eff) = parsed_effort {
            Ok(eff)
        } else if response_format.is_constrained() {
            Ok(ReasoningEffort::NoThink)
        } else {
            Ok(ReasoningEffort::High)
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct JsonSchemaInnerWire {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ResponseFormatWire {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaInnerWire>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

impl ResponseFormatWire {
    pub fn into_response_format(self) -> Result<ResponseFormat, ProtocolError> {
        match self.kind.as_str() {
            "text" => Ok(ResponseFormat::Text),
            "json_object" => Ok(ResponseFormat::JsonObject),
            "json_schema" => {
                let (name, schema, strict) = match self.json_schema {
                    Some(inner) => (
                        inner.name.unwrap_or_else(|| "response".to_string()),
                        inner.schema,
                        inner.strict.unwrap_or(true),
                    ),
                    None => (
                        self.name.unwrap_or_else(|| "response".to_string()),
                        self.schema,
                        self.strict.unwrap_or(true),
                    ),
                };
                let schema = schema.ok_or_else(|| {
                    ProtocolError::invalid("'json_schema' requires a 'schema' field")
                })?;
                if !schema.is_object() && !schema.is_boolean() {
                    return Err(ProtocolError::invalid(
                        "'json_schema.schema' must be a JSON object",
                    ));
                }
                Ok(ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                })
            }
            other => Err(ProtocolError::invalid(format!(
                "unsupported response_format type '{other}'"
            ))),
        }
    }
}

// Typed Tool Definitions, Namespaces, Arguments, and Tool Choice

/// Typed tool namespace wire value (`"ns"` or `{"name": "ns", "description": "..."}`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub(crate) enum ToolNamespaceWire {
    Name(String),
    Object {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
}

impl ToolNamespaceWire {
    pub fn into_namespace(self) -> Option<ToolNamespace> {
        match self {
            Self::Name(name) => {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then(|| ToolNamespace {
                    name: trimmed.to_string(),
                    description: None,
                })
            }
            Self::Object { name, description } => {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then(|| ToolNamespace {
                    name: trimmed.to_string(),
                    description: description.filter(|d| !d.is_empty()),
                })
            }
        }
    }

    pub fn name_str(&self) -> Option<&str> {
        let s = match self {
            Self::Name(n) => n.as_str(),
            Self::Object { name, .. } => name.as_str(),
        };
        let trimmed = s.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }
}

/// Typed tool-call argument wire value: either a JSON object or a JSON-encoded object string.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum ToolArgumentsWire {
    Object(Map<String, Value>),
    JsonString(String),
}

impl ToolArgumentsWire {
    pub fn into_object(self, field_desc: &str) -> Result<Map<String, Value>, ProtocolError> {
        match self {
            Self::Object(map) => Ok(map),
            Self::JsonString(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Ok(Map::new());
                }
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(Value::Object(map)) => Ok(map),
                    _ => Err(ProtocolError::invalid(format!(
                        "{field_desc} must be a JSON object"
                    ))),
                }
            }
        }
    }
}

#[derive(Serialize)]
struct DefaultEmptySchemaDto {
    #[serde(rename = "type")]
    kind: &'static str,
    properties: EmptyObject,
}

#[derive(Serialize)]
struct CustomInputPropDto {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct CustomInputPropsDto {
    input: CustomInputPropDto,
}

#[derive(Serialize)]
struct DefaultCustomSchemaDto {
    #[serde(rename = "type")]
    kind: &'static str,
    properties: CustomInputPropsDto,
    required: [&'static str; 1],
}

/// Default empty JSON Schema (`{"type":"object","properties":{}}`) for tools without parameters.
pub(crate) fn default_empty_tool_schema() -> Value {
    serde_json::to_value(DefaultEmptySchemaDto {
        kind: "object",
        properties: EmptyObject {},
    })
    .unwrap_or_else(|_| Value::Object(Map::new()))
}

/// Default JSON Schema for free-form custom tools (`{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}`).
pub(crate) fn default_custom_tool_schema() -> Value {
    serde_json::to_value(DefaultCustomSchemaDto {
        kind: "object",
        properties: CustomInputPropsDto {
            input: CustomInputPropDto { kind: "string" },
        },
        required: ["input"],
    })
    .unwrap_or_else(|_| Value::Object(Map::new()))
}

/// Validate an optional dynamic JSON Schema object on a tool definition.
pub(crate) fn validate_tool_schema(
    schema: Option<Value>,
    kind: ToolKind,
    field_desc: &str,
) -> Result<Value, ProtocolError> {
    match schema {
        None | Some(Value::Null) => Ok(match kind {
            ToolKind::Custom => default_custom_tool_schema(),
            ToolKind::Function => default_empty_tool_schema(),
        }),
        Some(obj @ Value::Object(_)) => Ok(obj),
        Some(_) => Err(ProtocolError::invalid(format!(
            "{field_desc} must be a JSON object"
        ))),
    }
}

/// Normalized tool-choice directive parsed from OpenAI, Responses, or Anthropic requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
    AllowedTools { required: bool, names: Vec<String> },
}

#[derive(Debug, Deserialize)]
pub(crate) struct ToolChoiceFunctionRefWire {
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AllowedToolEntryWire {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub function: Option<ToolChoiceFunctionRefWire>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AllowedToolsInnerWire {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<AllowedToolEntryWire>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ToolChoiceObjectWire {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub function: Option<ToolChoiceFunctionRefWire>,
    #[serde(default)]
    pub tools: Option<Vec<AllowedToolEntryWire>>,
    #[serde(default)]
    pub allowed_tools: Option<AllowedToolsInnerWire>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ToolChoiceWire {
    Mode(String),
    Object(ToolChoiceObjectWire),
}

impl ToolChoiceWire {
    pub fn into_openai_choice(self) -> Result<ToolChoice, ProtocolError> {
        match self {
            Self::Mode(s) => match s.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" => Ok(ToolChoice::Required),
                other => Err(ProtocolError::invalid(format!(
                    "unsupported tool_choice string '{other}'"
                ))),
            },
            Self::Object(obj) => {
                if let Some(t) = obj.kind.as_deref() {
                    return match t {
                        "auto" => Ok(ToolChoice::Auto),
                        "none" => Ok(ToolChoice::None),
                        "required" | "any" => Ok(ToolChoice::Required),
                        "allowed_tools" => {
                            let (mode_opt, tools_opt) = match obj.allowed_tools {
                                Some(nested) => {
                                    (nested.mode.or(obj.mode), nested.tools.or(obj.tools))
                                }
                                None => (obj.mode, obj.tools),
                            };
                            let mode = mode_opt.as_deref().unwrap_or("auto");
                            if mode == "none" {
                                return Ok(ToolChoice::None);
                            }
                            let required = match mode {
                                "auto" => false,
                                "required" => true,
                                other => {
                                    return Err(ProtocolError::invalid(format!(
                                        "unsupported allowed_tools mode '{other}'"
                                    )));
                                }
                            };
                            let raw_tools = tools_opt.ok_or_else(|| {
                                ProtocolError::invalid(
                                    "tool_choice type='allowed_tools' requires a 'tools' array",
                                )
                            })?;
                            let mut names = Vec::with_capacity(raw_tools.len());
                            for item in raw_tools {
                                let name = item
                                    .name
                                    .or_else(|| item.function.and_then(|f| f.name))
                                    .filter(|s| !s.trim().is_empty())
                                    .ok_or_else(|| {
                                        ProtocolError::invalid(
                                            "allowed_tools entry missing non-empty string 'name'",
                                        )
                                    })?;
                                names.push(name);
                            }
                            if names.is_empty() {
                                return Err(ProtocolError::invalid(
                                    "tool_choice type='allowed_tools' requires at least one tool",
                                ));
                            }
                            Ok(ToolChoice::AllowedTools { required, names })
                        }
                        "function" | "custom" | "tool" => {
                            let name = obj.function.and_then(|f| f.name).or(obj.name).ok_or_else(
                                || {
                                    ProtocolError::invalid(format!(
                                        "tool_choice type='{t}' missing string 'name'"
                                    ))
                                },
                            )?;
                            if name.trim().is_empty() {
                                return Err(ProtocolError::invalid(
                                    "tool_choice function name must not be empty",
                                ));
                            }
                            Ok(ToolChoice::Function(name))
                        }
                        other => Err(ProtocolError::invalid(format!(
                            "unsupported tool_choice type '{other}'"
                        ))),
                    };
                }
                if let Some(name) = obj.function.and_then(|f| f.name).or(obj.name) {
                    if name.trim().is_empty() {
                        return Err(ProtocolError::invalid(
                            "tool_choice function name must not be empty",
                        ));
                    }
                    return Ok(ToolChoice::Function(name));
                }
                Err(ProtocolError::invalid("invalid tool_choice object"))
            }
        }
    }

    pub fn into_anthropic_choice(self) -> Result<ToolChoice, ProtocolError> {
        match self {
            Self::Mode(s) => match s.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "any" | "required" => Ok(ToolChoice::Required),
                other => Err(ProtocolError::invalid(format!(
                    "unsupported tool_choice string '{other}'"
                ))),
            },
            Self::Object(obj) => {
                let kind = obj.kind.as_deref().ok_or_else(|| {
                    ProtocolError::invalid("tool_choice object missing string 'type'")
                })?;
                match kind {
                    "auto" => Ok(ToolChoice::Auto),
                    "none" => Ok(ToolChoice::None),
                    "any" | "required" => Ok(ToolChoice::Required),
                    "tool" | "function" => {
                        let name = obj
                            .name
                            .or_else(|| obj.function.and_then(|f| f.name))
                            .filter(|s| !s.trim().is_empty())
                            .ok_or_else(|| {
                                ProtocolError::invalid(
                                    "tool_choice type='tool' missing string 'name'",
                                )
                            })?;
                        Ok(ToolChoice::Function(name))
                    }
                    other => Err(ProtocolError::invalid(format!(
                        "unsupported tool_choice type '{other}'"
                    ))),
                }
            }
        }
    }
}

pub(crate) fn apply_tool_choice(
    tools: Vec<ToolDefinition>,
    choice: &ToolChoice,
) -> Result<Vec<ToolDefinition>, ProtocolError> {
    match choice {
        ToolChoice::None => Ok(Vec::new()),
        ToolChoice::Auto => Ok(tools),
        ToolChoice::Required => {
            if tools.is_empty() {
                return Err(ProtocolError::invalid(
                    "tool_choice='required' requires at least one tool",
                ));
            }
            Ok(tools)
        }
        ToolChoice::Function(target_name) => {
            let filtered: Vec<ToolDefinition> = tools
                .into_iter()
                .filter(|t| t.matches_name(target_name))
                .collect();
            if filtered.is_empty() {
                return Err(ProtocolError::invalid(format!(
                    "tool_choice references unknown function '{target_name}'"
                )));
            }
            Ok(filtered)
        }
        ToolChoice::AllowedTools { required, names } => {
            let filtered: Vec<ToolDefinition> = tools
                .into_iter()
                .filter(|t| names.iter().any(|allowed| t.matches_name(allowed)))
                .collect();
            if *required && filtered.is_empty() {
                return Err(ProtocolError::invalid(
                    "tool_choice allowed_tools mode='required' matched no declared tools",
                ));
            }
            Ok(filtered)
        }
    }
}

// Shared Text / Message Content Wire Types

/// Policy for handling a raw JSON object supplied as message `content`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum ObjectContentPolicy {
    /// Serialize the JSON object to compact text (permitted for tool outputs).
    Stringify,
    /// Reject raw JSON objects with 400 Bad Request (standard user/assistant/system turns).
    Reject,
}

fn validate_image_detail(detail: Option<&str>) -> Result<(), ProtocolError> {
    if let Some(d) = detail {
        let norm = d.trim().to_ascii_lowercase();
        if !matches!(norm.as_str(), "auto" | "low" | "high" | "original") {
            return Err(ProtocolError::invalid(format!(
                "unsupported image 'detail' value '{d}' (expected 'auto', 'low', 'high', or 'original')"
            )));
        }
    }
    Ok(())
}

/// Wire payload for OpenAI `image_url` (`{"url": "...", "detail": "..."}` or shorthand string).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ImageUrlWire {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl ImageUrlWire {
    pub fn into_url(self) -> Result<String, ProtocolError> {
        match self {
            Self::Url(u) => Ok(u),
            Self::Object { url, detail } => {
                validate_image_detail(detail.as_deref())?;
                Ok(url)
            }
        }
    }
}

/// Supported typed content part objects (text + inline image inputs; rejects unsupported
/// modalities such as `input_audio` or `document`).
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum TypedContentPartWire {
    Text {
        text: String,
    },
    InputText {
        text: String,
    },
    OutputText {
        text: String,
    },
    ReasoningText {
        text: String,
    },
    SummaryText {
        text: String,
    },
    Refusal {
        refusal: String,
    },
    ImageUrl {
        image_url: ImageUrlWire,
    },
    InputImage {
        image_url: ImageUrlWire,
        #[serde(default)]
        detail: Option<String>,
    },
}

enum ParsedContentPart {
    Text(String),
    Image(RawImageInput),
}

impl TypedContentPartWire {
    fn into_part(self) -> Result<ParsedContentPart, ProtocolError> {
        match self {
            Self::Text { text }
            | Self::InputText { text }
            | Self::OutputText { text }
            | Self::ReasoningText { text }
            | Self::SummaryText { text } => Ok(ParsedContentPart::Text(text)),
            Self::Refusal { refusal } => Ok(ParsedContentPart::Text(refusal)),
            Self::ImageUrl { image_url } => Ok(ParsedContentPart::Image(RawImageInput::DataUrl(
                image_url.into_url()?,
            ))),
            Self::InputImage { image_url, detail } => {
                validate_image_detail(detail.as_deref())?;
                Ok(ParsedContentPart::Image(RawImageInput::DataUrl(
                    image_url.into_url()?,
                )))
            }
        }
    }
}

/// Single element inside a message or system content array.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ContentPartWire {
    Text(String),
    Typed(TypedContentPartWire),
}

impl ContentPartWire {
    fn into_part(self) -> Result<ParsedContentPart, ProtocolError> {
        match self {
            Self::Text(s) => Ok(ParsedContentPart::Text(s)),
            Self::Typed(t) => t.into_part(),
        }
    }
}

/// Message content payload: plain string, array of typed text/image parts, or (for tool results) a JSON object.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum MessageContentWire {
    Text(String),
    Parts(Vec<ContentPartWire>),
    Object(Map<String, Value>),
}

impl MessageContentWire {
    pub fn into_text(
        self,
        object_policy: ObjectContentPolicy,
        joiner: &str,
    ) -> Result<String, ProtocolError> {
        match self {
            Self::Text(s) => Ok(s),
            Self::Parts(parts) => {
                let mut texts = Vec::with_capacity(parts.len());
                for p in parts {
                    match p.into_part()? {
                        ParsedContentPart::Text(s) => {
                            if !s.is_empty() {
                                texts.push(s);
                            }
                        }
                        ParsedContentPart::Image(_) => {
                            return Err(ProtocolError::invalid(
                                "image content blocks are only supported in user messages",
                            ));
                        }
                    }
                }
                Ok(texts.join(joiner))
            }
            Self::Object(obj) => match object_policy {
                ObjectContentPolicy::Stringify => serde_json::to_string(&obj)
                    .map_err(|e| ProtocolError::invalid(format!("invalid tool output JSON: {e}"))),
                ObjectContentPolicy::Reject => Err(ProtocolError::invalid(
                    "message 'content' must be a string or array of content parts",
                )),
            },
        }
    }

    pub fn into_text_and_images(
        self,
        object_policy: ObjectContentPolicy,
        joiner: &str,
        images: &mut Vec<RawImageInput>,
        sentinel_prefix: &mut String,
    ) -> Result<String, ProtocolError> {
        match self {
            Self::Text(s) => Ok(s),
            Self::Parts(parts) => {
                let mut chunks = Vec::with_capacity(parts.len());
                for p in parts {
                    match p.into_part()? {
                        ParsedContentPart::Text(s) => {
                            if !s.is_empty() {
                                chunks.push(s);
                            }
                        }
                        ParsedContentPart::Image(img) => {
                            if images.len() >= crate::vision::MAX_IMAGES_PER_REQUEST {
                                return Err(ProtocolError::invalid(format!(
                                    "request exceeds maximum of {} images",
                                    crate::vision::MAX_IMAGES_PER_REQUEST
                                )));
                            }
                            if sentinel_prefix.is_empty() {
                                *sentinel_prefix = new_image_sentinel_prefix();
                            }
                            let idx = images.len();
                            images.push(img);
                            chunks.push(format_image_sentinel(sentinel_prefix, idx));
                        }
                    }
                }
                Ok(chunks.join(joiner))
            }
            Self::Object(_) => self.into_text(object_policy, joiner),
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct AssistantToolFunctionWire {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub namespace: Option<ToolNamespaceWire>,
    #[serde(default)]
    pub arguments: Option<ToolArgumentsWire>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AssistantToolCallWire {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub namespace: Option<ToolNamespaceWire>,
    #[serde(default)]
    pub arguments: Option<ToolArgumentsWire>,
    #[serde(default)]
    pub function: Option<AssistantToolFunctionWire>,
}

pub(crate) fn normalize_assistant_tool_calls(
    items: Option<Vec<AssistantToolCallWire>>,
) -> Result<Vec<ToolCall>, ProtocolError> {
    let Some(arr) = items else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item.id.or(item.tool_call_id).unwrap_or_default();
        let (raw_name, func_ns, func_args) = match item.function {
            Some(f) => (f.name, f.namespace, f.arguments),
            None => (item.name, None, item.arguments),
        };
        let raw_name = raw_name.filter(|s| !s.trim().is_empty()).ok_or_else(|| {
            ProtocolError::invalid("assistant tool_call missing non-empty 'name'")
        })?;
        let ns_name = item
            .namespace
            .as_ref()
            .and_then(ToolNamespaceWire::name_str)
            .or_else(|| func_ns.as_ref().and_then(ToolNamespaceWire::name_str));
        let name = qualify_tool_name(&raw_name, ns_name);
        let arguments = match func_args {
            Some(a) => a.into_object("tool call 'arguments'")?,
            None => Map::new(),
        };
        out.push(ToolCall {
            id,
            name,
            arguments,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct SampleEnvelope {
        #[serde(default)]
        max_tokens: Option<u64>,
        #[serde(default)]
        stream: Option<bool>,
        #[serde(flatten)]
        sampling: SamplingWire,
    }

    #[test]
    fn strict_json_validation_preserves_u64_seed_and_accepts_negative_sentinel() {
        let parsed: SampleEnvelope =
            serde_json::from_str(r#"{"seed": 9007199254740995, "temperature": 0.7}"#).unwrap();
        let sp = parsed.sampling.into_params().unwrap();
        assert_eq!(sp.seed, 9_007_199_254_740_995u64);
        assert_eq!(parsed.stream, None);
        assert_eq!(
            resolve_max_tokens(
                parsed.max_tokens,
                "max_tokens",
                MaxTokensRequirement::Optional
            )
            .unwrap(),
            usize::MAX
        );

        let neg_seed: SampleEnvelope =
            serde_json::from_str(r#"{"seed": -1, "temperature": 0.7}"#).unwrap();
        assert_ne!(neg_seed.sampling.into_params().unwrap().seed, 0);

        assert!(resolve_max_tokens(Some(0), "max_tokens", MaxTokensRequirement::Optional).is_err());
        assert!(serde_json::from_str::<SampleEnvelope>(r#"{"max_tokens": 1.9}"#).is_err());
        assert!(serde_json::from_str::<SampleEnvelope>(r#"{"n": -1}"#).is_err());
        assert!(serde_json::from_str::<SampleEnvelope>(r#"{"stream": "true"}"#).is_err());
    }

    #[test]
    fn nested_allowed_tools_and_thinking_object_resolve_strictly() {
        let choice: ToolChoiceWire = serde_json::from_str(
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"read_file"}}]}}"#,
        )
        .unwrap();
        assert_eq!(
            choice.into_openai_choice().unwrap(),
            ToolChoice::AllowedTools {
                required: true,
                names: vec!["read_file".to_string()],
            }
        );

        let controls: ReasoningControlsWire =
            serde_json::from_str(r#"{"thinking":{"type":"disabled"}}"#).unwrap();
        assert_eq!(
            controls.resolve(None, &ResponseFormat::Text).unwrap(),
            ReasoningEffort::NoThink
        );

        let bad_effort = EffortWire::Name("invalid_level".to_string());
        assert!(controls
            .resolve(Some(&bad_effort), &ResponseFormat::Text)
            .is_err());
    }

    #[test]
    fn multimodal_image_blocks_parse_for_user_and_unsupported_modalities_reject() {
        let parsed: MessageContentWire = serde_json::from_str(
            r#"[{"type":"text","text":"Describe: "},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]"#,
        )
        .unwrap();
        let mut images = Vec::new();
        let mut prefix = String::new();
        let txt = parsed
            .into_text_and_images(ObjectContentPolicy::Reject, "", &mut images, &mut prefix)
            .unwrap();
        assert_eq!(images.len(), 1);
        assert!(!prefix.is_empty());
        assert!(txt.starts_with("Describe: "));
        assert!(txt.contains(&prefix));

        // Non-user text-only extraction still rejects image blocks.
        let parsed2: MessageContentWire = serde_json::from_str(
            r#"[{"type":"input_image","image_url":"data:image/png;base64,AAA"}]"#,
        )
        .unwrap();
        assert!(parsed2.into_text(ObjectContentPolicy::Reject, "").is_err());

        // Unsupported audio / document blocks remain rejected at wire parse time.
        assert!(serde_json::from_str::<MessageContentWire>(
            r#"[{"type":"input_audio","data":"AAA"}]"#
        )
        .is_err());
        assert!(serde_json::from_str::<MessageContentWire>(
            r#"[{"type":"document","data":"AAA"}]"#
        )
        .is_err());
    }
}
