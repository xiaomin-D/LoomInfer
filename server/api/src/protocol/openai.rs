//! OpenAI-compatible `/v1/completions`, `/v1/chat/completions`, `/health`, and `/v1/models`
//! typed request parsing and `serde::Serialize` response/SSE DTOs.

use crate::protocol::wire::{
    apply_tool_choice, encode_sse_json, normalize_assistant_tool_calls, resolve_max_tokens,
    validate_tool_schema, AssistantToolCallWire, MaxTokensRequirement, MessageContentWire,
    ObjectContentPolicy, ProtocolError, ReasoningControlsWire, ResponseFormatWire, SamplingWire,
    StopWire, StreamOptionsWire, ToolChoice, ToolChoiceWire, ToolNamespaceWire,
};
use crate::vision::RawImageInput;
use crate::worker::TokenLogprobInfo;
use loom_common::{SamplingParams, MAX_TOP_LOGPROBS};
use loom_ffi::LoomModelCapabilities;
use loom_tokenizer::{
    ChatMessage, ChatRole, ReasoningEffort, ResponseFormat, ToolCall, ToolDefinition, ToolKind,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Prompt input accepted by `/v1/completions`.
#[derive(Debug, Clone)]
pub(crate) enum CompletionPrompt {
    Text(String),
    TokenIds(Vec<i32>),
}

/// Validated `/v1/completions` request.
#[derive(Debug, Clone)]
pub(crate) struct CompletionRequest {
    pub model: String,
    pub prompt: CompletionPrompt,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub add_bos: bool,
}

/// Validated `/v1/chat/completions` request.
#[derive(Debug, Clone)]
pub(crate) struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<RawImageInput>,
    pub image_sentinel_prefix: String,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub reasoning_effort: ReasoningEffort,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompletionPromptWire {
    Text(String),
    TokenIds(Vec<i32>),
    Texts(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompletionLogprobsWire {
    Flag(bool),
    TopN(u64),
}

#[derive(Debug, Deserialize)]
struct CompletionRequestWire {
    #[serde(default)]
    model: Option<String>,
    prompt: CompletionPromptWire,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(flatten)]
    sampling: SamplingWire,
    #[serde(default)]
    stop: Option<StopWire>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptionsWire>,
    #[serde(default)]
    add_bos: Option<bool>,
    #[serde(default)]
    logprobs: Option<CompletionLogprobsWire>,
}

pub(crate) fn parse_completion_request(
    body: &str,
    default_model: &str,
) -> Result<CompletionRequest, ProtocolError> {
    let raw: CompletionRequestWire = serde_json::from_str(body)?;
    let model = raw
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let prompt = match raw.prompt {
        CompletionPromptWire::Text(s) => CompletionPrompt::Text(s),
        CompletionPromptWire::TokenIds(ids) if !ids.is_empty() => CompletionPrompt::TokenIds(ids),
        CompletionPromptWire::Texts(mut arr) if arr.len() == 1 => {
            CompletionPrompt::Text(arr.swap_remove(0))
        }
        CompletionPromptWire::Texts(arr) if arr.len() > 1 => {
            return Err(ProtocolError::invalid(
                "batched 'prompt' arrays with multiple strings are not supported",
            ));
        }
        _ => return Err(ProtocolError::invalid("missing or invalid 'prompt' field")),
    };

    let max_tokens =
        resolve_max_tokens(raw.max_tokens, "max_tokens", MaxTokensRequirement::Optional)?;
    let mut sampling = raw.sampling.into_params()?;
    let stop = match raw.stop {
        Some(sw) => sw.into_vec()?,
        None => Vec::new(),
    };
    let stream = raw.stream.unwrap_or(false);
    let include_usage = raw
        .stream_options
        .and_then(|so| so.include_usage)
        .unwrap_or(false);
    let add_bos = raw.add_bos.unwrap_or(true);

    let (return_logprobs, top_logprobs) = match raw.logprobs {
        None | Some(CompletionLogprobsWire::Flag(false)) => (false, 0u32),
        Some(CompletionLogprobsWire::Flag(true)) => (true, 1u32),
        Some(CompletionLogprobsWire::TopN(k)) => {
            if k > MAX_TOP_LOGPROBS as u64 {
                return Err(ProtocolError::invalid(format!(
                    "'logprobs' must be in 0..={MAX_TOP_LOGPROBS} (got {k})"
                )));
            }
            (true, k as u32)
        }
    };
    sampling.return_logprobs = return_logprobs;
    sampling.top_logprobs = top_logprobs;

    Ok(CompletionRequest {
        model,
        prompt,
        max_tokens,
        sampling,
        stop,
        stream,
        include_usage,
        add_bos,
    })
}

#[derive(Debug, Deserialize)]
struct OpenAiFunctionSpecWire {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
    #[serde(default)]
    input_schema: Option<Value>,
    #[serde(default)]
    strict: Option<bool>,
    #[serde(default)]
    defer_loading: Option<bool>,
    #[serde(default)]
    namespace: Option<ToolNamespaceWire>,
}

#[derive(Debug, Deserialize)]
struct OpenAiCustomSpecWire {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    namespace: Option<ToolNamespaceWire>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolWire {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    function: Option<OpenAiFunctionSpecWire>,
    #[serde(default)]
    custom: Option<OpenAiCustomSpecWire>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
    #[serde(default)]
    input_schema: Option<Value>,
    #[serde(default)]
    strict: Option<bool>,
    #[serde(default)]
    defer_loading: Option<bool>,
    #[serde(default)]
    namespace: Option<ToolNamespaceWire>,
}

impl OpenAiToolWire {
    fn into_definition(self) -> Result<ToolDefinition, ProtocolError> {
        let kind = self.kind.as_deref();
        match kind {
            Some("custom") => {
                if self.function.is_some() {
                    return Err(ProtocolError::invalid(
                        "custom tool must not specify a 'function' object",
                    ));
                }
                let (name, description, inner_ns) = match self.custom {
                    Some(c) => (c.name, c.description.or(self.description), c.namespace),
                    None => {
                        let name = self
                            .name
                            .ok_or_else(|| ProtocolError::invalid("custom tool missing 'name'"))?;
                        (name, self.description, None)
                    }
                };
                if name.trim().is_empty() {
                    return Err(ProtocolError::invalid(
                        "custom tool 'name' must not be empty",
                    ));
                }
                let parameters = validate_tool_schema(
                    self.parameters.or(self.input_schema),
                    ToolKind::Custom,
                    "custom tool",
                )?;
                let ns = self
                    .namespace
                    .or(inner_ns)
                    .and_then(ToolNamespaceWire::into_namespace);
                Ok(ToolDefinition {
                    kind: ToolKind::Custom,
                    name,
                    description,
                    parameters,
                    namespace: ns,
                    defer_loading: false,
                    strict: None,
                })
            }
            None | Some("function") => {
                if self.custom.is_some() {
                    return Err(ProtocolError::invalid(
                        "function tool must not specify a 'custom' object",
                    ));
                }
                let (name, description, raw_params, strict, defer_loading, inner_ns) =
                    match self.function {
                        Some(function) => (
                            function.name,
                            function.description.or(self.description),
                            function
                                .parameters
                                .or(function.input_schema)
                                .or(self.parameters)
                                .or(self.input_schema),
                            function.strict.or(self.strict),
                            function.defer_loading.or(self.defer_loading),
                            function.namespace,
                        ),
                        None => {
                            let name = self.name.ok_or_else(|| {
                                ProtocolError::invalid(
                                    "function tool missing 'function' object or top-level 'name'",
                                )
                            })?;
                            (
                                name,
                                self.description,
                                self.parameters.or(self.input_schema),
                                self.strict,
                                self.defer_loading,
                                None,
                            )
                        }
                    };
                if name.trim().is_empty() {
                    return Err(ProtocolError::invalid(
                        "tool function 'name' must not be empty",
                    ));
                }
                let parameters = validate_tool_schema(
                    raw_params,
                    ToolKind::Function,
                    "tool function 'parameters'",
                )?;
                let ns = self
                    .namespace
                    .or(inner_ns)
                    .and_then(ToolNamespaceWire::into_namespace);
                Ok(ToolDefinition {
                    kind: ToolKind::Function,
                    name,
                    description,
                    parameters,
                    namespace: ns,
                    defer_loading: defer_loading.unwrap_or(false),
                    strict,
                })
            }
            Some(other) => Err(ProtocolError::invalid(format!(
                "unsupported tool type '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiMessageWire {
    role: String,
    #[serde(default)]
    content: Option<MessageContentWire>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<AssistantToolCallWire>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequestWire {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<OpenAiMessageWire>,
    #[serde(default)]
    tools: Option<Vec<OpenAiToolWire>>,
    #[serde(default)]
    tool_choice: Option<ToolChoiceWire>,
    #[serde(default)]
    max_completion_tokens: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(flatten)]
    sampling: SamplingWire,
    #[serde(default)]
    stop: Option<StopWire>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptionsWire>,
    #[serde(default)]
    response_format: Option<ResponseFormatWire>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<u64>,
    #[serde(flatten)]
    reasoning_controls: ReasoningControlsWire,
}

pub(crate) fn parse_chat_completion_request(
    body: &str,
    default_model: &str,
) -> Result<ChatCompletionRequest, ProtocolError> {
    let raw: ChatCompletionRequestWire = serde_json::from_str(body)?;
    let model = raw
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    if raw.messages.is_empty() {
        return Err(ProtocolError::invalid("'messages' array must not be empty"));
    }

    let mut messages = Vec::with_capacity(raw.messages.len());
    let mut images = Vec::new();
    let mut image_sentinel_prefix = String::new();
    for m in raw.messages {
        let role = ChatRole::parse(&m.role);
        let object_policy = if role == ChatRole::Tool {
            ObjectContentPolicy::Stringify
        } else {
            ObjectContentPolicy::Reject
        };
        let content = match m.content {
            Some(c) if role == ChatRole::User => {
                c.into_text_and_images(object_policy, "", &mut images, &mut image_sentinel_prefix)?
            }
            Some(c) => c.into_text(object_policy, "")?,
            None => String::new(),
        };
        let reasoning_content = m.reasoning.or(m.reasoning_content).or(m.thinking);
        let tool_calls = normalize_assistant_tool_calls(m.tool_calls)?;
        let tool_call_id = m.tool_call_id.or(m.id);
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }

    let raw_tools = match raw.tools {
        Some(arr) => arr
            .into_iter()
            .map(OpenAiToolWire::into_definition)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let tool_choice = match raw.tool_choice {
        Some(tc) => tc.into_openai_choice()?,
        None => ToolChoice::Auto,
    };
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    let (max_tok_opt, max_tok_field) = match raw.max_completion_tokens {
        Some(v) => (Some(v), "max_completion_tokens"),
        None => (raw.max_tokens, "max_tokens"),
    };
    let max_tokens =
        resolve_max_tokens(max_tok_opt, max_tok_field, MaxTokensRequirement::Optional)?;
    let mut sampling = raw.sampling.into_params()?;
    let stop = match raw.stop {
        Some(sw) => sw.into_vec()?,
        None => Vec::new(),
    };
    let stream = raw.stream.unwrap_or(false);
    let include_usage = raw
        .stream_options
        .and_then(|so| so.include_usage)
        .unwrap_or(false);

    let response_format = match raw.response_format {
        Some(rf) => rf.into_response_format()?,
        None => ResponseFormat::Text,
    };

    let top_logprobs_opt = match raw.top_logprobs {
        None => None,
        Some(k) if k <= MAX_TOP_LOGPROBS as u64 => Some(k as u32),
        Some(k) => {
            return Err(ProtocolError::invalid(format!(
                "'top_logprobs' must be in 0..={MAX_TOP_LOGPROBS} (got {k})"
            )));
        }
    };
    if raw.logprobs == Some(false) && top_logprobs_opt.is_some() {
        return Err(ProtocolError::invalid(
            "'top_logprobs' cannot be specified when 'logprobs' is false",
        ));
    }
    sampling.return_logprobs = raw.logprobs.unwrap_or(false) || top_logprobs_opt.is_some();
    sampling.top_logprobs = top_logprobs_opt.unwrap_or(0);

    let effort_override = raw
        .reasoning_controls
        .reasoning_effort
        .as_ref()
        .or_else(|| {
            raw.reasoning_controls
                .reasoning
                .as_ref()
                .and_then(|r| r.effort.as_ref())
        })
        .or_else(|| {
            raw.reasoning_controls
                .chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.reasoning_effort.as_ref())
        });
    let reasoning_effort = raw
        .reasoning_controls
        .resolve(effort_override, &response_format)?;
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(ChatCompletionRequest {
        model,
        messages,
        images,
        image_sentinel_prefix,
        tools,
        max_tokens,
        sampling,
        response_format,
        allow_thinking_prefix,
        stop,
        stream,
        include_usage,
        reasoning_effort,
    })
}

// Typed Response & SSE DTOs

#[derive(Debug, Copy, Clone)]
pub(crate) struct OpenAiReplyMeta<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
}

#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct OpenAiUsageCounts {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_tokens: Option<usize>,
}

/// Readiness and its wire label are determined together.
#[derive(Debug, Copy, Clone, Serialize)]
pub(crate) enum HealthStatus {
    #[serde(rename = "ok")]
    Ok,
    #[serde(rename = "degraded")]
    RetryableFailure,
    #[serde(rename = "degraded")]
    RestartRequired,
    #[serde(rename = "unhealthy")]
    Unhealthy,
}

impl HealthStatus {
    pub fn from_worker(alive: bool, residency: crate::worker::ModelResidency) -> Self {
        use crate::worker::ModelState;
        if !alive {
            return Self::Unhealthy;
        }
        match residency.model_state {
            ModelState::RestartRequired => Self::RestartRequired,
            ModelState::LoadFailed => Self::RetryableFailure,
            ModelState::Ready
            | ModelState::Unloaded
            | ModelState::Loading
            | ModelState::Unloading => Self::Ok,
        }
    }

    pub fn http_status(self) -> axum::http::StatusCode {
        match self {
            Self::Ok | Self::RetryableFailure => axum::http::StatusCode::OK,
            Self::RestartRequired | Self::Unhealthy => axum::http::StatusCode::SERVICE_UNAVAILABLE,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct HealthResponse<'a> {
    #[serde(flatten)]
    pub residency: crate::worker::ModelResidency,
    pub status: HealthStatus,
    pub model: &'a str,
    pub layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_active_seqs: u32,
    pub max_draft_k: u32,
    pub dummy_weights: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelInfoResponse<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub max_model_len: u32,
    pub num_layers: u32,
}

impl<'a> ModelInfoResponse<'a> {
    pub fn new(id: &'a str, caps: &LoomModelCapabilities, created: u64) -> Self {
        Self {
            id,
            object: "model",
            created,
            owned_by: "loom",
            max_model_len: caps.max_context_len,
            num_layers: caps.num_layers,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct ModelsListResponse<'a> {
    pub object: &'static str,
    pub data: Vec<ModelInfoResponse<'a>>,
}

impl<'a> ModelsListResponse<'a> {
    pub fn single(id: &'a str, caps: &LoomModelCapabilities, created: u64) -> Self {
        Self {
            object: "list",
            data: vec![ModelInfoResponse::new(id, caps, created)],
        }
    }
}

fn finite_logprob(v: f32) -> f64 {
    if v.is_finite() {
        f64::from(v)
    } else {
        -100.0
    }
}

#[derive(Debug, Serialize)]
struct ChatTopLogprobDto<'a> {
    token: &'a str,
    logprob: f64,
    bytes: &'a [u8],
}

#[derive(Debug, Serialize)]
struct ChatTokenLogprobDto<'a> {
    token: &'a str,
    logprob: f64,
    bytes: &'a [u8],
    top_logprobs: Vec<ChatTopLogprobDto<'a>>,
}

#[derive(Debug, Serialize)]
struct ChatLogprobsDto<'a> {
    content: Vec<ChatTokenLogprobDto<'a>>,
}

fn build_chat_logprobs(items: &[TokenLogprobInfo]) -> ChatLogprobsDto<'_> {
    ChatLogprobsDto {
        content: items
            .iter()
            .map(|it| ChatTokenLogprobDto {
                token: &it.token,
                logprob: finite_logprob(it.logprob),
                bytes: &it.bytes,
                top_logprobs: it
                    .top_logprobs
                    .iter()
                    .map(|t| ChatTopLogprobDto {
                        token: &t.token,
                        logprob: finite_logprob(t.logprob),
                        bytes: &t.bytes,
                    })
                    .collect(),
            })
            .collect(),
    }
}

#[derive(Debug, Serialize)]
struct CompletionLogprobsDto<'a> {
    tokens: Vec<&'a str>,
    token_logprobs: Vec<f64>,
    top_logprobs: Vec<Option<BTreeMap<String, f64>>>,
    text_offset: Vec<usize>,
}

fn build_completion_logprobs(
    items: &[TokenLogprobInfo],
    start_offset: usize,
) -> CompletionLogprobsDto<'_> {
    let mut off = start_offset;
    let mut text_offset = Vec::with_capacity(items.len());
    for it in items {
        text_offset.push(off);
        off = off.saturating_add(it.token.chars().count());
    }
    let top_logprobs = items
        .iter()
        .map(|it| {
            if it.top_logprobs.is_empty() {
                None
            } else {
                let mut m = BTreeMap::new();
                for t in &it.top_logprobs {
                    m.insert(t.token.clone(), finite_logprob(t.logprob));
                }
                Some(m)
            }
        })
        .collect();
    CompletionLogprobsDto {
        tokens: items.iter().map(|it| it.token.as_str()).collect(),
        token_logprobs: items.iter().map(|it| finite_logprob(it.logprob)).collect(),
        top_logprobs,
        text_offset,
    }
}

#[derive(Debug, Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Debug, Serialize)]
struct CompletionTokensDetails {
    reasoning_tokens: usize,
}

#[derive(Debug, Serialize)]
struct OpenAiUsageDto {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_tokens_details: Option<CompletionTokensDetails>,
}

impl OpenAiUsageDto {
    fn from_counts(counts: OpenAiUsageCounts) -> Self {
        Self {
            prompt_tokens: counts.prompt_tokens,
            completion_tokens: counts.completion_tokens,
            total_tokens: counts.prompt_tokens + counts.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: counts.cached_prompt_tokens,
            },
            completion_tokens_details: counts.reasoning_tokens.map(|rt| CompletionTokensDetails {
                reasoning_tokens: rt,
            }),
        }
    }
}

#[derive(Debug, Serialize)]
struct CompletionChoiceDto<'a> {
    text: &'a str,
    index: usize,
    logprobs: Option<CompletionLogprobsDto<'a>>,
    finish_reason: Option<&'a str>,
}

#[derive(Debug, Serialize)]
struct CompletionResponseDto<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<CompletionChoiceDto<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OpenAiUsageDto>,
}

pub(crate) fn format_completion_response_with_logprobs(
    meta: OpenAiReplyMeta<'_>,
    text: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
    finish_reason: &str,
    usage: OpenAiUsageCounts,
) -> Result<String, serde_json::Error> {
    let dto = CompletionResponseDto {
        id: meta.id,
        object: "text_completion",
        created: meta.created,
        model: meta.model,
        choices: vec![CompletionChoiceDto {
            text,
            index: 0,
            logprobs: logprobs.map(|items| build_completion_logprobs(items, 0)),
            finish_reason: Some(finish_reason),
        }],
        usage: Some(OpenAiUsageDto::from_counts(usage)),
    };
    serde_json::to_string(&dto)
}

pub(crate) fn format_completion_sse_chunk_with_logprobs(
    meta: OpenAiReplyMeta<'_>,
    text: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
    text_offset: usize,
    finish_reason: Option<&str>,
) -> Option<String> {
    let dto = CompletionResponseDto {
        id: meta.id,
        object: "text_completion",
        created: meta.created,
        model: meta.model,
        choices: vec![CompletionChoiceDto {
            text,
            index: 0,
            logprobs: logprobs
                .filter(|items| !items.is_empty())
                .map(|items| build_completion_logprobs(items, text_offset)),
            finish_reason,
        }],
        usage: None,
    };
    encode_sse_json(&dto, "completion_sse_chunk")
}

pub(crate) fn format_completion_sse_usage_chunk(
    meta: OpenAiReplyMeta<'_>,
    usage: OpenAiUsageCounts,
) -> Option<String> {
    let dto = CompletionResponseDto {
        id: meta.id,
        object: "text_completion",
        created: meta.created,
        model: meta.model,
        choices: Vec::new(),
        usage: Some(OpenAiUsageDto::from_counts(usage)),
    };
    encode_sse_json(&dto, "completion_sse_usage")
}

#[derive(Debug, Serialize)]
struct OpenAiFunctionCallDto<'a> {
    name: &'a str,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct OpenAiToolCallDto<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiFunctionCallDto<'a>,
}

#[derive(Debug, Serialize)]
struct ChatAssistantMessageDto<'a> {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCallDto<'a>>>,
}

#[derive(Debug, Serialize)]
struct ChatChoiceDto<'a> {
    index: usize,
    message: ChatAssistantMessageDto<'a>,
    logprobs: Option<ChatLogprobsDto<'a>>,
    finish_reason: &'a str,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponseDto<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<ChatChoiceDto<'a>>,
    usage: OpenAiUsageDto,
}

pub(crate) struct ChatReplyContent<'a> {
    pub reasoning_content: &'a str,
    pub content: &'a str,
    pub tool_calls: &'a [ToolCall],
    pub logprobs: Option<&'a [TokenLogprobInfo]>,
    pub finish_reason: &'a str,
}

pub(crate) fn format_chat_completion_response_with_logprobs(
    meta: OpenAiReplyMeta<'_>,
    reply: ChatReplyContent<'_>,
    usage: OpenAiUsageCounts,
) -> Result<String, serde_json::Error> {
    let tc_dto = if reply.tool_calls.is_empty() {
        None
    } else {
        Some(
            reply
                .tool_calls
                .iter()
                .map(|tc| OpenAiToolCallDto {
                    index: None,
                    id: &tc.id,
                    kind: "function",
                    function: OpenAiFunctionCallDto {
                        name: &tc.name,
                        arguments: tc.arguments_json(),
                    },
                })
                .collect(),
        )
    };
    let content_opt = if reply.content.is_empty() && !reply.tool_calls.is_empty() {
        None
    } else {
        Some(reply.content)
    };
    let dto = ChatCompletionResponseDto {
        id: meta.id,
        object: "chat.completion",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChoiceDto {
            index: 0,
            message: ChatAssistantMessageDto {
                role: "assistant",
                reasoning_content: (!reply.reasoning_content.is_empty())
                    .then_some(reply.reasoning_content),
                content: content_opt,
                tool_calls: tc_dto,
            },
            logprobs: reply.logprobs.map(build_chat_logprobs),
            finish_reason: reply.finish_reason,
        }],
        usage: OpenAiUsageDto::from_counts(usage),
    };
    serde_json::to_string(&dto)
}

#[derive(Debug, Default, Serialize)]
struct ChatDeltaDto<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCallDto<'a>>>,
}

#[derive(Debug, Serialize)]
struct ChatChunkChoiceDto<'a> {
    index: usize,
    delta: ChatDeltaDto<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChatLogprobsDto<'a>>,
    finish_reason: Option<&'a str>,
}

#[derive(Debug, Serialize)]
struct ChatChunkResponseDto<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<ChatChunkChoiceDto<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OpenAiUsageDto>,
}

pub(crate) fn format_chat_sse_role_chunk(meta: OpenAiReplyMeta<'_>) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChunkChoiceDto {
            index: 0,
            delta: ChatDeltaDto {
                role: Some("assistant"),
                ..ChatDeltaDto::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    encode_sse_json(&dto, "chat_sse_role")
}

pub(crate) fn format_chat_sse_delta_chunk_with_logprobs(
    meta: OpenAiReplyMeta<'_>,
    content_delta: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChunkChoiceDto {
            index: 0,
            delta: ChatDeltaDto {
                content: Some(content_delta),
                ..ChatDeltaDto::default()
            },
            logprobs: logprobs
                .filter(|items| !items.is_empty())
                .map(build_chat_logprobs),
            finish_reason: None,
        }],
        usage: None,
    };
    encode_sse_json(&dto, "chat_sse_delta")
}

pub(crate) fn format_chat_sse_reasoning_delta_chunk_with_logprobs(
    meta: OpenAiReplyMeta<'_>,
    reasoning_delta: &str,
    logprobs: Option<&[TokenLogprobInfo]>,
) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChunkChoiceDto {
            index: 0,
            delta: ChatDeltaDto {
                reasoning_content: Some(reasoning_delta),
                ..ChatDeltaDto::default()
            },
            logprobs: logprobs
                .filter(|items| !items.is_empty())
                .map(build_chat_logprobs),
            finish_reason: None,
        }],
        usage: None,
    };
    encode_sse_json(&dto, "chat_sse_reasoning")
}

pub(crate) fn format_chat_sse_tool_call_delta_chunk(
    meta: OpenAiReplyMeta<'_>,
    call_index: usize,
    call: &ToolCall,
) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChunkChoiceDto {
            index: 0,
            delta: ChatDeltaDto {
                tool_calls: Some(vec![OpenAiToolCallDto {
                    index: Some(call_index),
                    id: &call.id,
                    kind: "function",
                    function: OpenAiFunctionCallDto {
                        name: &call.name,
                        arguments: call.arguments_json(),
                    },
                }]),
                ..ChatDeltaDto::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    encode_sse_json(&dto, "chat_sse_tool_call")
}

pub(crate) fn format_chat_sse_finish_chunk(
    meta: OpenAiReplyMeta<'_>,
    finish_reason: &str,
) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: vec![ChatChunkChoiceDto {
            index: 0,
            delta: ChatDeltaDto::default(),
            logprobs: None,
            finish_reason: Some(finish_reason),
        }],
        usage: None,
    };
    encode_sse_json(&dto, "chat_sse_finish")
}

pub(crate) fn format_chat_sse_usage_chunk(
    meta: OpenAiReplyMeta<'_>,
    usage: OpenAiUsageCounts,
) -> Option<String> {
    let dto = ChatChunkResponseDto {
        id: meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: meta.model,
        choices: Vec::new(),
        usage: Some(OpenAiUsageDto::from_counts(usage)),
    };
    encode_sse_json(&dto, "chat_sse_usage")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_rejects_batched_prompt_array() {
        let err = parse_completion_request(r#"{"prompt":["a","b"]}"#, "m").unwrap_err();
        assert!(err.to_string().contains("multiple strings"));
        let ok = parse_completion_request(r#"{"prompt":["only"]}"#, "m").unwrap();
        assert!(matches!(ok.prompt, CompletionPrompt::Text(s) if s == "only"));
    }

    #[test]
    fn chat_rejects_malformed_tool_and_missing_assistant_tool_name() {
        let bad_tool = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":"not-obj"}]}"#,
            "m",
        );
        assert!(bad_tool.is_err());

        let bad_call = parse_chat_completion_request(
            r#"{"messages":[{"role":"assistant","tool_calls":[{"id":"c1","function":{}}]}]}"#,
            "m",
        );
        assert!(bad_call.is_err());
    }

    #[test]
    fn accepts_nested_and_flat_function_and_custom_tools() {
        let body = r#"{
            "messages": [{"role":"user","content":"hi"}],
            "tools": [
                {"type":"function","function":{"name":"nested_fn","description":"d1","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}},
                {"name":"flat_fn","description":"d2","parameters":{"type":"object","properties":{}}},
                {"type":"function","name":"flat_typed_fn","input_schema":{"type":"object","properties":{"k":{"type":"integer"}}}},
                {"type":"custom","name":"flat_custom","description":"freeform"},
                {"type":"custom","custom":{"name":"nested_custom","description":"nested freeform","namespace":"edit"}}
            ]
        }"#;
        let req = parse_chat_completion_request(body, "m").unwrap();
        assert_eq!(req.tools.len(), 5);
        assert_eq!(req.tools[0].name, "nested_fn");
        assert_eq!(req.tools[0].kind, ToolKind::Function);
        assert_eq!(req.tools[1].name, "flat_fn");
        assert_eq!(req.tools[1].kind, ToolKind::Function);
        assert_eq!(req.tools[2].name, "flat_typed_fn");
        assert_eq!(req.tools[2].kind, ToolKind::Function);
        assert_eq!(req.tools[3].name, "flat_custom");
        assert_eq!(req.tools[3].kind, ToolKind::Custom);
        assert_eq!(req.tools[4].name, "nested_custom");
        assert_eq!(req.tools[4].kind, ToolKind::Custom);
        assert_eq!(
            req.tools[4].namespace.as_ref().map(|ns| ns.name.as_str()),
            Some("edit")
        );

        assert!(parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"custom","function":{"name":"x"}}]}"#,
            "m"
        )
        .is_err());
        assert!(parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"bogus","name":"x"}]}"#,
            "m"
        )
        .is_err());
    }

    #[test]
    fn validates_sampling_penalties_min_p_and_logprobs_formatting() {
        for bad in [
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-0.1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"min_p":1.2}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"presence_penalty":3.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"frequency_penalty":-3.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":false,"top_logprobs":2}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}"#,
        ] {
            assert!(
                parse_chat_completion_request(bad, "m").is_err(),
                "expected error for {bad}"
            );
        }

        let ok = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"top_p":0.9,"min_p":0.05,"presence_penalty":0.5,"frequency_penalty":-0.25,"repetition_penalty":1.1,"logprobs":true,"top_logprobs":2}"#,
            "m",
        )
        .unwrap();
        assert!((ok.sampling.min_p - 0.05).abs() < 1e-6);
        assert!((ok.sampling.presence_penalty - 0.5).abs() < 1e-6);
        assert!((ok.sampling.frequency_penalty - (-0.25)).abs() < 1e-6);
        assert!((ok.sampling.repetition_penalty - 1.1).abs() < 1e-6);
        assert!(ok.sampling.return_logprobs);
        assert_eq!(ok.sampling.top_logprobs, 2);

        let lps = vec![TokenLogprobInfo {
            token: "hi".to_string(),
            logprob: -0.1,
            bytes: b"hi".to_vec(),
            top_logprobs: vec![crate::worker::TopLogprobInfo {
                token: "hi".to_string(),
                logprob: -0.1,
                bytes: b"hi".to_vec(),
            }],
        }];
        let json_str = format_chat_completion_response_with_logprobs(
            OpenAiReplyMeta {
                id: "chatcmpl-1",
                created: 1700000000,
                model: "m",
            },
            ChatReplyContent {
                reasoning_content: "",
                content: "hi",
                tool_calls: &[],
                logprobs: Some(&lps),
                finish_reason: "stop",
            },
            OpenAiUsageCounts {
                prompt_tokens: 10,
                cached_prompt_tokens: 4,
                completion_tokens: 1,
                reasoning_tokens: Some(0),
            },
        )
        .unwrap();
        let v: Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(v["choices"][0]["logprobs"]["content"][0]["token"], "hi");
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        assert_eq!(
            v["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );
    }

    #[test]
    fn enforces_tool_choice_max_completion_tokens_and_response_format() {
        let base_tools = r#"[
            {"type":"function","function":{"name":"alpha","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"beta","parameters":{"type":"object"}}}
        ]"#;

        let none_req = parse_chat_completion_request(
            &format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":"none","max_tokens":100,"max_completion_tokens":25}}"#
            ),
            "m",
        )
        .unwrap();
        assert!(none_req.tools.is_empty());
        assert_eq!(none_req.max_tokens, 25);

        let one_req = parse_chat_completion_request(
            &format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":{{"type":"function","function":{{"name":"beta"}}}}}}"#
            ),
            "m",
        )
        .unwrap();
        assert_eq!(one_req.tools.len(), 1);
        assert_eq!(one_req.tools[0].name, "beta");

        let allowed_req = parse_chat_completion_request(
            &format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{base_tools},"tool_choice":{{"type":"allowed_tools","mode":"required","tools":[{{"type":"function","function":{{"name":"alpha"}}}}]}}}}"#
            ),
            "m",
        )
        .unwrap();
        assert_eq!(allowed_req.tools.len(), 1);
        assert_eq!(allowed_req.tools[0].name, "alpha");

        let rf_req = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"json"}],"response_format":{"type":"json_schema","json_schema":{"name":"out","strict":true,"schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}}"#,
            "m",
        )
        .unwrap();
        assert!(matches!(
            rf_req.response_format,
            ResponseFormat::JsonSchema { .. }
        ));
        assert_eq!(rf_req.reasoning_effort, ReasoningEffort::NoThink);
    }

    #[test]
    fn splits_hy4_qwen4_and_pipe_thought_tool_calls_across_chunks() {
        use loom_tokenizer::{ChatDelta, ChatStreamParser};

        let tools = vec![ToolDefinition {
            kind: ToolKind::Function,
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({"type":"object","properties":{"city":{"type":"string"}}}),
            namespace: None,
            defer_loading: false,
            strict: None,
        }];

        // Qwen4 XML tool call + reasoning split byte-by-byte, including malformed closing-tag edge case.
        let mut qwen = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let input = "<think>checking</think>Sure.<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>";
        let mut deltas = Vec::new();
        for ch in input.chars() {
            deltas.extend(qwen.push(&ch.to_string()));
        }
        deltas.extend(qwen.finish());
        let reasoning_joined: String = deltas
            .iter()
            .filter_map(|d| match d {
                ChatDelta::Reasoning(r) => Some(r.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            reasoning_joined.contains("checking"),
            "reasoning={reasoning_joined:?}"
        );
        assert!(deltas.iter().any(|d| matches!(
            d,
            ChatDelta::ToolCall { call, .. }
                if call.name == "get_weather" && call.arguments.get("city").and_then(Value::as_str) == Some("Paris")
        )));

        // Malformed Qwen4 tag without `>` before `</function>` must NEVER panic!
        let mut malformed = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let _ = malformed.push("<tool_call><function=foo</function></tool_call>");
        let _ = malformed.finish();

        // Pipe-thought dialect (`<|thought|>...<|/thought|>`) + JSON tool call.
        let mut pipe = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let pipe_in = "<|thought|>plan<|/thought|><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
        let mut p_deltas = Vec::new();
        for chunk in pipe_in.as_bytes().chunks(3) {
            p_deltas.extend(pipe.push(&String::from_utf8_lossy(chunk)));
        }
        p_deltas.extend(pipe.finish());
        assert!(p_deltas
            .iter()
            .any(|d| matches!(d, ChatDelta::ToolCall { call, .. } if call.name == "get_weather")));
    }

    #[test]
    fn deepseek_v41_parallel_dsml_calls_effort_thinking_alias_and_dict_only_args() {
        use loom_tokenizer::{ChatDelta, ChatStreamParser};

        // Precedence: thinking_mode > thinking > enable_thinking > reasoning_effort.
        let r_chat = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","thinking":true,"reasoning_effort":"high"}"#,
            "m",
        )
        .unwrap();
        assert_eq!(r_chat.reasoning_effort, ReasoningEffort::NoThink);

        let r_think = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":true,"reasoning_effort":"none"}"#,
            "m",
        )
        .unwrap();
        assert_eq!(r_think.reasoning_effort, ReasoningEffort::High);

        // Dict-only tool call arguments: non-object JSON string rejected.
        let bad_args = parse_chat_completion_request(
            r#"{"messages":[{"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"f","arguments":"[1,2]"}}]}]}"#,
            "m",
        );
        assert!(bad_args.is_err());

        // DeepSeek-V4.1 parallel DSML tool calls parsed across chunk boundaries.
        let tools = vec![
            ToolDefinition {
                kind: ToolKind::Function,
                name: "read_file".to_string(),
                description: None,
                parameters: serde_json::json!({"type":"object"}),
                namespace: None,
                defer_loading: false,
                strict: None,
            },
            ToolDefinition {
                kind: ToolKind::Function,
                name: "grep".to_string(),
                description: None,
                parameters: serde_json::json!({"type":"object"}),
                namespace: None,
                defer_loading: false,
                strict: None,
            },
        ];
        let dsml = "<think>two tools</think><｜DSML｜ calls>\
<｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter></｜DSML｜ invoke>\
<｜DSML｜ invoke name=\"grep\"><｜DSML｜ parameter name=\"pattern\" string=\"true\">main</｜DSML｜ parameter></｜DSML｜ invoke>\
</｜DSML｜ calls>";
        let mut parser = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let mut calls = Vec::new();
        for ch in dsml.chars() {
            for d in parser.push(&ch.to_string()) {
                if let ChatDelta::ToolCall { call, .. } = d {
                    calls.push(call);
                }
            }
        }
        for d in parser.finish() {
            if let ChatDelta::ToolCall { call, .. } = d {
                calls.push(call);
            }
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments["pattern"], "main");
    }

    #[test]
    fn completion_logprobs_text_offset_counts_unicode_chars() {
        let items = vec![
            TokenLogprobInfo {
                token: "\u{00E9}".to_string(),
                logprob: -0.1,
                bytes: "\u{00E9}".as_bytes().to_vec(),
                top_logprobs: Vec::new(),
            },
            TokenLogprobInfo {
                token: "\u{1F680}".to_string(),
                logprob: -0.2,
                bytes: "\u{1F680}".as_bytes().to_vec(),
                top_logprobs: Vec::new(),
            },
            TokenLogprobInfo {
                token: "!".to_string(),
                logprob: -0.3,
                bytes: b"!".to_vec(),
                top_logprobs: Vec::new(),
            },
        ];
        let dto = build_completion_logprobs(&items, 4);
        assert_eq!(dto.text_offset, vec![4, 5, 6]);
    }
}
