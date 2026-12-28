//! OpenAI Responses API (`/v1/responses`) typed DTO parsing, response store,
//! non-streaming JSON formatter, and monotonic-sequence SSE state machine.

use crate::protocol::wire::{
    apply_tool_choice, encode_sse_json, resolve_max_tokens, validate_tool_schema,
    MaxTokensRequirement, MessageContentWire, ObjectContentPolicy, ProtocolError,
    ReasoningControlsWire, ResponseFormatWire, SamplingWire, StopWire, ToolArgumentsWire,
    ToolChoice, ToolChoiceWire, ToolNamespaceWire,
};
use crate::vision::{strip_image_sentinels, RawImageInput};
use loom_common::SamplingParams;
use loom_scheduler::FinishReason;
use loom_tokenizer::{
    next_tool_call_id, qualify_tool_name, ChatDelta, ChatMessage, ChatRole, ReasoningEffort,
    ResponseFormat, ToolCall, ToolDefinition, ToolKind,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, RwLock};

const MAX_STORED_RESPONSES: usize = 256;
/// Global raw-image byte budget across all stored Responses entries (32 MiB).
pub const MAX_STORED_IMAGE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum raw-image bytes retained for any single stored Response turn (16 MiB).
pub const MAX_SINGLE_RESPONSE_IMAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_METADATA_PAIRS: usize = 16;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VALUE_CHARS: usize = 512;

/// Stored Responses API turn enabling `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`,
/// and `previous_response_id` multi-turn chaining (including bounded multimodal image retention).
#[derive(Debug, Clone)]
pub struct StoredResponse {
    /// Response identifier (`resp_<32hex>`).
    pub id: String,
    /// Typed response payload serialized on `GET /v1/responses/{id}`.
    pub payload: StoredResponsePayload,
    /// Conversation history accumulated through this turn (excluding dropped prior `instructions`).
    pub messages: Vec<ChatMessage>,
    /// Whether `messages[0]` was synthesized from `request.instructions` (and therefore must not
    /// be inherited by a subsequent turn via `previous_response_id`).
    pub has_instructions_system: bool,
    /// Raw multimodal images retained for subsequent `previous_response_id` replay.
    pub(crate) images: Vec<RawImageInput>,
    /// Sentinel prefix matching image placeholders inside `messages` (empty if no retained images).
    pub(crate) image_sentinel_prefix: String,
    /// `true` when this turn had images that could not be retained within store memory caps
    /// (chaining `previous_response_id` from such a turn returns HTTP 400 rather than silently dropping images).
    pub(crate) images_omitted: bool,
    /// Approximate heap bytes occupied by `images`.
    pub(crate) image_bytes: usize,
}

/// Bounded in-memory Responses API store enabling `previous_response_id` multi-turn chaining,
/// `GET /v1/responses/{id}`, and `DELETE /v1/responses/{id}`.
#[derive(Clone, Default)]
pub struct ResponseStore {
    inner: Arc<RwLock<VecDeque<StoredResponse>>>,
}

impl ResponseStore {
    /// Create an empty bounded response store.
    pub fn new() -> Self {
        Self::default()
    }

    fn recover_write(&self) -> std::sync::RwLockWriteGuard<'_, VecDeque<StoredResponse>> {
        match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("response store lock poisoned; resetting store to empty state");
                let mut guard = poisoned.into_inner();
                self.inner.clear_poison();
                guard.clear();
                guard
            }
        }
    }

    /// Insert or replace a stored response entry, enforcing the `MAX_STORED_RESPONSES` count cap
    /// via FIFO eviction and the `MAX_STORED_IMAGE_BYTES` ceiling by stripping retained images only
    /// from the oldest image-bearing entries (never evicting unrelated plain-text responses).
    pub fn insert(&self, mut entry: StoredResponse) {
        let computed_bytes: usize = entry.images.iter().fold(0usize, |acc, img| {
            acc.saturating_add(img.approx_wire_bytes())
        });
        if computed_bytes > MAX_SINGLE_RESPONSE_IMAGE_BYTES {
            strip_image_sentinels(&mut entry.messages, &entry.image_sentinel_prefix);
            entry.images.clear();
            entry.image_sentinel_prefix.clear();
            entry.images_omitted = true;
            entry.image_bytes = 0;
        } else {
            entry.image_bytes = computed_bytes;
        }

        let mut q = self.recover_write();
        q.retain(|r| r.id != entry.id);
        while q.len() >= MAX_STORED_RESPONSES {
            q.pop_front();
        }
        // Enforce the global raw-image byte cap by stripping retained images ONLY from the oldest
        // image-bearing responses — never evicting unrelated plain-text Responses entries.
        if entry.image_bytes > 0 {
            let mut total_img_bytes: usize = q
                .iter()
                .fold(0usize, |acc, r| acc.saturating_add(r.image_bytes));
            for old in q.iter_mut() {
                if total_img_bytes.saturating_add(entry.image_bytes) <= MAX_STORED_IMAGE_BYTES {
                    break;
                }
                if old.image_bytes == 0 {
                    continue;
                }
                total_img_bytes = total_img_bytes.saturating_sub(old.image_bytes);
                strip_image_sentinels(&mut old.messages, &old.image_sentinel_prefix);
                old.images.clear();
                old.image_sentinel_prefix.clear();
                old.images_omitted = true;
                old.image_bytes = 0;
            }
        }
        q.push_back(entry);
    }

    /// Fetch a stored response by ID, if present.
    pub fn get(&self, id: &str) -> Option<StoredResponse> {
        let poisoned = match self.inner.read() {
            Ok(q) => return q.iter().rev().find(|r| r.id == id).cloned(),
            Err(_) => true,
        };
        if poisoned {
            // Read guard inside the PoisonError is dropped before acquiring the write lock.
            drop(self.recover_write());
        }
        None
    }

    /// Remove a stored response by ID, returning `true` if an entry was removed.
    pub fn remove(&self, id: &str) -> bool {
        let mut q = self.recover_write();
        let before = q.len();
        q.retain(|r| r.id != id);
        q.len() < before
    }
}

/// Typed tool declaration accepted and echoed by `/v1/responses`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ResponsesToolWire {
    Function {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parameters: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<ToolNamespaceWire>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        defer_loading: Option<bool>,
    },
    Custom {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        format: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<ToolNamespaceWire>,
    },
    WebSearch {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    WebSearchPreview {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    FileSearch {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    CodeInterpreter {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    LocalShell {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

impl ResponsesToolWire {
    fn to_definition(&self) -> Result<Option<ToolDefinition>, ProtocolError> {
        match self {
            Self::Function {
                name,
                description,
                parameters,
                strict,
                namespace,
                defer_loading,
            } => {
                if name.trim().is_empty() {
                    return Err(ProtocolError::invalid(
                        "function tool 'name' must not be empty",
                    ));
                }
                let schema = validate_tool_schema(
                    parameters.clone(),
                    ToolKind::Function,
                    "function tool 'parameters'",
                )?;
                Ok(Some(ToolDefinition {
                    kind: ToolKind::Function,
                    name: name.clone(),
                    description: description.clone(),
                    parameters: schema,
                    namespace: namespace
                        .clone()
                        .and_then(ToolNamespaceWire::into_namespace),
                    defer_loading: defer_loading.unwrap_or(false),
                    strict: *strict,
                }))
            }
            Self::Custom {
                name,
                description,
                format: _,
                namespace,
            } => {
                if name.trim().is_empty() {
                    return Err(ProtocolError::invalid(
                        "custom tool 'name' must not be empty",
                    ));
                }
                let schema = validate_tool_schema(None, ToolKind::Custom, "custom tool")?;
                Ok(Some(ToolDefinition {
                    kind: ToolKind::Custom,
                    name: name.clone(),
                    description: description.clone(),
                    parameters: schema,
                    namespace: namespace
                        .clone()
                        .and_then(ToolNamespaceWire::into_namespace),
                    defer_loading: false,
                    strict: None,
                }))
            }
            Self::WebSearch { .. }
            | Self::WebSearchPreview { .. }
            | Self::FileSearch { .. }
            | Self::CodeInterpreter { .. }
            | Self::LocalShell { .. } => Ok(None),
        }
    }
}

/// Validated `/v1/responses` request.
#[derive(Debug, Clone)]
pub(crate) struct ResponsesRequest {
    pub model: String,
    pub instructions: Option<String>,
    pub has_instructions_system: bool,
    pub previous_response_id: Option<String>,
    pub store: bool,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<RawImageInput>,
    pub image_sentinel_prefix: String,
    pub tools: Vec<ToolDefinition>,
    pub tools_echo: Vec<ResponsesToolWire>,
    pub tool_choice: ToolChoice,
    pub max_output_tokens: usize,
    pub requested_max_output_tokens: Option<usize>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub stream: bool,
    pub parallel_tool_calls: bool,
    pub reasoning_effort: ReasoningEffort,
    pub reasoning_summary: Option<String>,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
    pub truncation: String,
    pub metadata: BTreeMap<String, String>,
}

/// Token usage summary serialized on Responses API payloads.
#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct ResponsesUsage {
    pub input_tokens: usize,
    pub cached_input_tokens: usize,
    pub output_tokens: usize,
    pub reasoning_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct ReasoningTextPartWire {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CustomToolInputWire {
    Text(String),
    Object(Map<String, Value>),
}

impl CustomToolInputWire {
    /// Wrap free-form custom tool text unconditionally into `{"input": raw}` so
    /// round-tripping through [`extract_custom_tool_input`] is lossless even when
    /// `raw` itself happens to be JSON text.
    fn into_arguments(self) -> Map<String, Value> {
        match self {
            Self::Text(s) => {
                let mut m = Map::new();
                m.insert("input".to_string(), Value::String(s));
                m
            }
            Self::Object(m) => m,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesTaggedItemWire {
    Message {
        role: String,
        #[serde(default)]
        content: Option<MessageContentWire>,
    },
    Reasoning {
        #[serde(default)]
        content: Option<MessageContentWire>,
        #[serde(default)]
        reasoning_content: Option<Vec<ReasoningTextPartWire>>,
        #[serde(default)]
        summary: Option<Vec<ReasoningTextPartWire>>,
    },
    FunctionCall {
        name: String,
        #[serde(default)]
        namespace: Option<ToolNamespaceWire>,
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        arguments: Option<ToolArgumentsWire>,
    },
    CustomToolCall {
        name: String,
        #[serde(default)]
        namespace: Option<ToolNamespaceWire>,
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        input: Option<CustomToolInputWire>,
    },
    FunctionCallOutput {
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        output: Option<MessageContentWire>,
    },
    CustomToolCallOutput {
        #[serde(default)]
        call_id: Option<String>,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        output: Option<MessageContentWire>,
    },
    ItemReference {},
}

#[derive(Debug, Deserialize)]
struct EasyMessageWire {
    #[serde(rename = "type", default)]
    forbidden_type: Option<serde::de::IgnoredAny>,
    role: String,
    #[serde(default)]
    content: Option<MessageContentWire>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInputItemWire {
    Text(String),
    Tagged(Box<ResponsesTaggedItemWire>),
    EasyMessage(EasyMessageWire),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInputWire {
    Text(String),
    Items(Vec<ResponsesInputItemWire>),
}

#[derive(Debug, Default, Deserialize)]
struct ResponsesTextConfigWire {
    #[serde(default)]
    format: Option<ResponseFormatWire>,
}

#[derive(Debug, Deserialize)]
struct ResponsesRequestWire {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    store: Option<bool>,
    #[serde(default)]
    truncation: Option<String>,
    #[serde(default)]
    metadata: Option<BTreeMap<String, String>>,
    input: ResponsesInputWire,
    #[serde(default)]
    tools: Option<Vec<ResponsesToolWire>>,
    #[serde(default)]
    tool_choice: Option<ToolChoiceWire>,
    #[serde(default)]
    max_output_tokens: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(flatten)]
    sampling: SamplingWire,
    #[serde(default)]
    stop: Option<StopWire>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    text: Option<ResponsesTextConfigWire>,
    #[serde(flatten)]
    reasoning_controls: ReasoningControlsWire,
}

fn validate_metadata(metadata: &BTreeMap<String, String>) -> Result<(), ProtocolError> {
    if metadata.len() > MAX_METADATA_PAIRS {
        return Err(ProtocolError::invalid(format!(
            "'metadata' supports at most {MAX_METADATA_PAIRS} key-value pairs"
        )));
    }
    for (k, v) in metadata {
        if k.chars().count() > MAX_METADATA_KEY_CHARS {
            return Err(ProtocolError::invalid(format!(
                "metadata key '{k}' exceeds {MAX_METADATA_KEY_CHARS} characters"
            )));
        }
        if v.chars().count() > MAX_METADATA_VALUE_CHARS {
            return Err(ProtocolError::invalid(format!(
                "metadata value for key '{k}' exceeds {MAX_METADATA_VALUE_CHARS} characters"
            )));
        }
    }
    Ok(())
}

fn extract_reasoning_parts(
    content: Option<MessageContentWire>,
    reasoning_content: Option<Vec<ReasoningTextPartWire>>,
    summary: Option<Vec<ReasoningTextPartWire>>,
) -> Result<String, ProtocolError> {
    if let Some(c) = content {
        let txt = c.into_text(ObjectContentPolicy::Reject, "")?;
        if !txt.is_empty() {
            return Ok(txt);
        }
    }
    for list in [reasoning_content, summary].into_iter().flatten() {
        let parts: Vec<String> = list
            .into_iter()
            .filter_map(|p| p.text.filter(|s| !s.is_empty()))
            .collect();
        if !parts.is_empty() {
            return Ok(parts.join("\n"));
        }
    }
    Ok(String::new())
}

fn append_to_or_push_assistant(
    messages: &mut Vec<ChatMessage>,
    content_append: Option<&str>,
    reasoning_append: Option<&str>,
    tool_call: Option<ToolCall>,
) {
    let can_merge = messages
        .last()
        .is_some_and(|m| m.role == ChatRole::Assistant);
    if !can_merge {
        messages.push(ChatMessage::assistant(""));
    }
    if let Some(last) = messages.last_mut() {
        if let Some(text) = content_append {
            if !text.is_empty() {
                if !last.content.is_empty() {
                    last.content.push('\n');
                }
                last.content.push_str(text);
            }
        }
        if let Some(reason) = reasoning_append {
            if !reason.is_empty() {
                match &mut last.reasoning_content {
                    Some(existing) => {
                        if !existing.is_empty() {
                            existing.push('\n');
                        }
                        existing.push_str(reason);
                    }
                    None => last.reasoning_content = Some(reason.to_string()),
                }
            }
        }
        if let Some(tc) = tool_call {
            last.tool_calls.push(tc);
        }
    }
}

fn push_message_item(
    messages: &mut Vec<ChatMessage>,
    images: &mut Vec<RawImageInput>,
    sentinel_prefix: &mut String,
    role_str: &str,
    content: Option<MessageContentWire>,
) -> Result<(), ProtocolError> {
    let chat_role = ChatRole::parse(role_str);
    let policy = if chat_role == ChatRole::Tool {
        ObjectContentPolicy::Stringify
    } else {
        ObjectContentPolicy::Reject
    };
    let text = match content {
        Some(c) if chat_role == ChatRole::User => {
            c.into_text_and_images(policy, "", images, sentinel_prefix)?
        }
        Some(c) => c.into_text(policy, "")?,
        None => String::new(),
    };
    if chat_role == ChatRole::Assistant {
        append_to_or_push_assistant(messages, Some(&text), None, None);
    } else {
        messages.push(ChatMessage {
            role: chat_role,
            content: text,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }
    Ok(())
}

pub(crate) fn parse_responses_request(
    body: &str,
    default_model: &str,
) -> Result<ResponsesRequest, ProtocolError> {
    let raw: ResponsesRequestWire = serde_json::from_str(body)?;

    let model = raw
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let instructions = raw.instructions;
    let previous_response_id = raw
        .previous_response_id
        .and_then(|s| (!s.trim().is_empty()).then(|| s.trim().to_string()));
    let store = raw.store.unwrap_or(true);
    let truncation = match raw.truncation.as_deref() {
        None | Some("disabled") => "disabled".to_string(),
        Some("auto") => "auto".to_string(),
        Some(_) => {
            return Err(ProtocolError::invalid(
                "'truncation' must be 'disabled' or 'auto'",
            ))
        }
    };
    let metadata = raw.metadata.unwrap_or_default();
    validate_metadata(&metadata)?;

    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut images: Vec<RawImageInput> = Vec::new();
    let mut image_sentinel_prefix = String::new();
    let mut has_instructions_system = false;
    if let Some(ref sys) = instructions {
        if !sys.is_empty() {
            messages.push(ChatMessage::system(sys.clone()));
            has_instructions_system = true;
        }
    }

    match raw.input {
        ResponsesInputWire::Text(s) => {
            if s.is_empty() {
                return Err(ProtocolError::invalid("'input' string must not be empty"));
            }
            messages.push(ChatMessage::user(s));
        }
        ResponsesInputWire::Items(items) => {
            if items.is_empty() {
                return Err(ProtocolError::invalid("'input' array must not be empty"));
            }
            for item in items {
                match item {
                    ResponsesInputItemWire::Text(s) => messages.push(ChatMessage::user(s)),
                    ResponsesInputItemWire::EasyMessage(msg) => {
                        if msg.forbidden_type.is_some() {
                            return Err(ProtocolError::invalid("unsupported input item 'type'"));
                        }
                        push_message_item(
                            &mut messages,
                            &mut images,
                            &mut image_sentinel_prefix,
                            &msg.role,
                            msg.content,
                        )?;
                    }
                    ResponsesInputItemWire::Tagged(tagged) => match *tagged {
                        ResponsesTaggedItemWire::Message { role, content } => {
                            push_message_item(
                                &mut messages,
                                &mut images,
                                &mut image_sentinel_prefix,
                                &role,
                                content,
                            )?;
                        }
                        ResponsesTaggedItemWire::Reasoning {
                            content,
                            reasoning_content,
                            summary,
                        } => {
                            let rtext =
                                extract_reasoning_parts(content, reasoning_content, summary)?;
                            if !rtext.is_empty() {
                                append_to_or_push_assistant(
                                    &mut messages,
                                    None,
                                    Some(&rtext),
                                    None,
                                );
                            }
                        }
                        ResponsesTaggedItemWire::FunctionCall {
                            name,
                            namespace,
                            call_id,
                            id,
                            arguments,
                        } => {
                            if name.trim().is_empty() {
                                return Err(ProtocolError::invalid(
                                    "function_call item missing non-empty 'name'",
                                ));
                            }
                            let qualified_name = qualify_tool_name(
                                &name,
                                namespace.as_ref().and_then(ToolNamespaceWire::name_str),
                            );
                            let cid = call_id.or(id).unwrap_or_default();
                            let args = match arguments {
                                Some(a) => a.into_object("function_call 'arguments'")?,
                                None => Map::new(),
                            };
                            append_to_or_push_assistant(
                                &mut messages,
                                None,
                                None,
                                Some(ToolCall {
                                    id: cid,
                                    name: qualified_name,
                                    arguments: args,
                                }),
                            );
                        }
                        ResponsesTaggedItemWire::CustomToolCall {
                            name,
                            namespace,
                            call_id,
                            id,
                            input,
                        } => {
                            if name.trim().is_empty() {
                                return Err(ProtocolError::invalid(
                                    "custom_tool_call item missing non-empty 'name'",
                                ));
                            }
                            let qualified_name = qualify_tool_name(
                                &name,
                                namespace.as_ref().and_then(ToolNamespaceWire::name_str),
                            );
                            let cid = call_id.or(id).unwrap_or_default();
                            let args = input
                                .map(CustomToolInputWire::into_arguments)
                                .unwrap_or_default();
                            append_to_or_push_assistant(
                                &mut messages,
                                None,
                                None,
                                Some(ToolCall {
                                    id: cid,
                                    name: qualified_name,
                                    arguments: args,
                                }),
                            );
                        }
                        ResponsesTaggedItemWire::FunctionCallOutput {
                            call_id,
                            id,
                            output,
                        }
                        | ResponsesTaggedItemWire::CustomToolCallOutput {
                            call_id,
                            id,
                            output,
                        } => {
                            let content = match output {
                                Some(c) => c.into_text(ObjectContentPolicy::Stringify, "")?,
                                None => String::new(),
                            };
                            messages.push(ChatMessage {
                                role: ChatRole::Tool,
                                content,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: call_id.or(id),
                            });
                        }
                        ResponsesTaggedItemWire::ItemReference {} => {
                            // Stateless server: ignore opaque item references gracefully.
                        }
                    },
                }
            }
        }
    }

    if messages.is_empty() {
        return Err(ProtocolError::invalid(
            "'input' produced no conversation messages",
        ));
    }

    let tools_echo = raw.tools.unwrap_or_default();
    let mut raw_tools = Vec::with_capacity(tools_echo.len());
    for tool in &tools_echo {
        if let Some(def) = tool.to_definition()? {
            raw_tools.push(def);
        }
    }
    let tool_choice = match raw.tool_choice {
        Some(tc) => tc.into_openai_choice()?,
        None => ToolChoice::Auto,
    };
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    let (max_tok_opt, max_tok_field) = match raw.max_output_tokens {
        Some(v) => (Some(v), "max_output_tokens"),
        None => (raw.max_tokens, "max_tokens"),
    };
    let max_output_tokens =
        resolve_max_tokens(max_tok_opt, max_tok_field, MaxTokensRequirement::Optional)?;
    let requested_max_output_tokens =
        (max_output_tokens != usize::MAX).then_some(max_output_tokens);

    let sampling = raw.sampling.into_params()?;
    let stop = match raw.stop {
        Some(sw) => sw.into_vec()?,
        None => Vec::new(),
    };
    let stream = raw.stream.unwrap_or(false);
    let parallel_tool_calls = raw.parallel_tool_calls.unwrap_or(true);
    let response_format = match raw.text.and_then(|t| t.format) {
        Some(rf) => rf.into_response_format()?,
        None => ResponseFormat::Text,
    };

    let effort_override = raw
        .reasoning_controls
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_ref())
        .or(raw.reasoning_controls.reasoning_effort.as_ref())
        .or_else(|| {
            raw.reasoning_controls
                .chat_template_kwargs
                .as_ref()
                .and_then(|kw| kw.reasoning_effort.as_ref())
        });
    let reasoning_effort = raw
        .reasoning_controls
        .resolve(effort_override, &response_format)?;
    let reasoning_summary = raw.reasoning_controls.reasoning.and_then(|r| r.summary);
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(ResponsesRequest {
        model,
        instructions,
        has_instructions_system,
        previous_response_id,
        store,
        messages,
        images,
        image_sentinel_prefix,
        tools,
        tools_echo,
        tool_choice,
        max_output_tokens,
        requested_max_output_tokens,
        sampling,
        stop,
        stream,
        parallel_tool_calls,
        reasoning_effort,
        reasoning_summary,
        response_format,
        allow_thinking_prefix,
        truncation,
        metadata,
    })
}

// Typed Response Envelope & SSE DTOs

#[derive(Debug, Clone, Serialize)]
struct InputTokensDetailsDto {
    cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
struct OutputTokensDetailsDto {
    reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesUsageDto {
    input_tokens: usize,
    input_tokens_details: InputTokensDetailsDto,
    output_tokens: usize,
    output_tokens_details: OutputTokensDetailsDto,
    total_tokens: usize,
}

impl From<ResponsesUsage> for ResponsesUsageDto {
    fn from(u: ResponsesUsage) -> Self {
        Self {
            input_tokens: u.input_tokens,
            input_tokens_details: InputTokensDetailsDto {
                cached_tokens: u.cached_input_tokens,
            },
            output_tokens: u.output_tokens,
            output_tokens_details: OutputTokensDetailsDto {
                reasoning_tokens: u.reasoning_tokens,
            },
            total_tokens: u.input_tokens + u.output_tokens,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct TypedTextPart {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct OutputTextPart {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
    annotations: Vec<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponsesOutputItem {
    Reasoning {
        id: String,
        status: &'static str,
        summary: Vec<TypedTextPart>,
        content: Vec<TypedTextPart>,
    },
    Message {
        id: String,
        status: &'static str,
        role: &'static str,
        content: Vec<OutputTextPart>,
    },
    FunctionCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        arguments: String,
    },
    CustomToolCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        input: String,
    },
}

fn make_reasoning_item(
    id: String,
    status: &'static str,
    text: &str,
    include_summary: bool,
) -> ResponsesOutputItem {
    if text.is_empty() {
        ResponsesOutputItem::Reasoning {
            id,
            status,
            summary: Vec::new(),
            content: Vec::new(),
        }
    } else {
        let summary = if include_summary {
            vec![TypedTextPart {
                kind: "summary_text",
                text: text.to_string(),
            }]
        } else {
            Vec::new()
        };
        ResponsesOutputItem::Reasoning {
            id,
            status,
            summary,
            content: vec![TypedTextPart {
                kind: "reasoning_text",
                text: text.to_string(),
            }],
        }
    }
}

fn make_message_item(id: String, status: &'static str, text: Option<&str>) -> ResponsesOutputItem {
    let content = match text {
        None => Vec::new(),
        Some(t) => vec![OutputTextPart {
            kind: "output_text",
            text: t.to_string(),
            annotations: Vec::new(),
        }],
    };
    ResponsesOutputItem::Message {
        id,
        status,
        role: "assistant",
        content,
    }
}

fn extract_custom_tool_input(call: &ToolCall) -> String {
    if call.arguments.len() == 1 {
        if let Some(Value::String(s)) = call.arguments.get("input") {
            return s.clone();
        }
    }
    call.arguments_json()
}

fn is_custom_tool(tools: &[ToolDefinition], call_name: &str) -> bool {
    tools
        .iter()
        .any(|t| t.kind == ToolKind::Custom && t.matches_name(call_name))
}

fn make_function_call_item(
    id: String,
    status: &'static str,
    call: &ToolCall,
    args: &str,
) -> ResponsesOutputItem {
    ResponsesOutputItem::FunctionCall {
        id,
        status,
        call_id: call.id.clone(),
        name: call.name.clone(),
        arguments: args.to_string(),
    }
}

fn make_custom_tool_call_item(
    id: String,
    status: &'static str,
    call: &ToolCall,
    input: &str,
) -> ResponsesOutputItem {
    ResponsesOutputItem::CustomToolCall {
        id,
        status,
        call_id: call.id.clone(),
        name: call.name.clone(),
        input: input.to_string(),
    }
}

fn reasoning_effort_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::NoThink => "none",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh | ReasoningEffort::Max => "xhigh",
        ReasoningEffort::Budget(0) => "none",
        ReasoningEffort::Budget(1..=33) => "low",
        ReasoningEffort::Budget(34..=66) => "medium",
        ReasoningEffort::Budget(_) => "high",
    }
}

#[derive(Debug, Clone, Serialize)]
struct AllowedToolRefEcho {
    #[serde(rename = "type")]
    kind: &'static str,
    name: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum ToolChoiceEcho {
    Mode(&'static str),
    Function {
        #[serde(rename = "type")]
        kind: &'static str,
        name: String,
    },
    AllowedTools {
        #[serde(rename = "type")]
        kind: &'static str,
        mode: &'static str,
        tools: Vec<AllowedToolRefEcho>,
    },
}

impl From<&ToolChoice> for ToolChoiceEcho {
    fn from(choice: &ToolChoice) -> Self {
        match choice {
            ToolChoice::Auto => Self::Mode("auto"),
            ToolChoice::None => Self::Mode("none"),
            ToolChoice::Required => Self::Mode("required"),
            ToolChoice::Function(name) => Self::Function {
                kind: "function",
                name: name.clone(),
            },
            ToolChoice::AllowedTools { required, names } => Self::AllowedTools {
                kind: "allowed_tools",
                mode: if *required { "required" } else { "auto" },
                tools: names
                    .iter()
                    .map(|n| AllowedToolRefEcho {
                        kind: "function",
                        name: n.clone(),
                    })
                    .collect(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TextFormatEcho {
    Text {},
    JsonObject {},
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
}

#[derive(Debug, Clone, Serialize)]
struct TextConfigEcho {
    format: TextFormatEcho,
}

impl From<&ResponseFormat> for TextConfigEcho {
    fn from(rf: &ResponseFormat) -> Self {
        let format = match rf {
            ResponseFormat::Text => TextFormatEcho::Text {},
            ResponseFormat::JsonObject => TextFormatEcho::JsonObject {},
            ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            } => TextFormatEcho::JsonSchema {
                name: name.clone(),
                schema: schema.clone(),
                strict: *strict,
            },
        };
        Self { format }
    }
}

#[derive(Debug, Clone, Serialize)]
struct ReasoningConfigEcho {
    effort: &'static str,
    summary: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesErrorDto {
    code: String,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
struct IncompleteDetailsDto {
    reason: &'static str,
}

/// Owned, typed OpenAI Responses payload stored in [`ResponseStore`] and serialized on wire output.
#[derive(Debug, Clone, Serialize)]
pub struct StoredResponsePayload {
    id: String,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    error: Option<ResponsesErrorDto>,
    incomplete_details: Option<IncompleteDetailsDto>,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    store: bool,
    truncation: String,
    metadata: BTreeMap<String, String>,
    reasoning: ReasoningConfigEcho,
    text: TextConfigEcho,
    tools: Vec<ResponsesToolWire>,
    tool_choice: ToolChoiceEcho,
    max_output_tokens: Option<usize>,
    model: String,
    output: Vec<ResponsesOutputItem>,
    parallel_tool_calls: bool,
    temperature: f32,
    top_p: f32,
    usage: Option<ResponsesUsageDto>,
}

#[derive(Debug, Clone)]
struct ResponseHeader {
    id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    store: bool,
    truncation: String,
    metadata: BTreeMap<String, String>,
    reasoning_effort: ReasoningEffort,
    reasoning_summary: Option<String>,
    text_config: TextConfigEcho,
    tools_echo: Vec<ResponsesToolWire>,
    tool_choice: ToolChoiceEcho,
    max_output_tokens: Option<usize>,
    parallel_tool_calls: bool,
    temperature: f32,
    top_p: f32,
}

impl ResponseHeader {
    fn from_request(id: String, created_at: u64, req: &ResponsesRequest) -> Self {
        Self {
            id,
            created_at,
            model: req.model.clone(),
            instructions: req.instructions.clone(),
            previous_response_id: req.previous_response_id.clone(),
            store: req.store,
            truncation: req.truncation.clone(),
            metadata: req.metadata.clone(),
            reasoning_effort: req.reasoning_effort,
            reasoning_summary: req.reasoning_summary.clone(),
            text_config: TextConfigEcho::from(&req.response_format),
            tools_echo: req.tools_echo.clone(),
            tool_choice: ToolChoiceEcho::from(&req.tool_choice),
            max_output_tokens: req.requested_max_output_tokens,
            parallel_tool_calls: req.parallel_tool_calls,
            temperature: req.sampling.temperature,
            top_p: req.sampling.top_p,
        }
    }

    fn include_reasoning_summary(&self) -> bool {
        self.reasoning_summary
            .as_deref()
            .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
    }

    fn payload(
        &self,
        status: &'static str,
        error: Option<ResponsesErrorDto>,
        incomplete_details: Option<IncompleteDetailsDto>,
        output: Vec<ResponsesOutputItem>,
        usage: Option<ResponsesUsage>,
    ) -> StoredResponsePayload {
        StoredResponsePayload {
            id: self.id.clone(),
            object: "response",
            created_at: self.created_at,
            status,
            error,
            incomplete_details,
            instructions: self.instructions.clone(),
            previous_response_id: self.previous_response_id.clone(),
            store: self.store,
            truncation: self.truncation.clone(),
            metadata: self.metadata.clone(),
            reasoning: ReasoningConfigEcho {
                effort: reasoning_effort_str(self.reasoning_effort),
                summary: self.reasoning_summary.clone(),
            },
            text: self.text_config.clone(),
            tools: self.tools_echo.clone(),
            tool_choice: self.tool_choice.clone(),
            max_output_tokens: self.max_output_tokens,
            model: self.model.clone(),
            output,
            parallel_tool_calls: self.parallel_tool_calls,
            temperature: self.temperature,
            top_p: self.top_p,
            usage: usage.map(ResponsesUsageDto::from),
        }
    }
}

pub(crate) struct ResponsesReplyContent<'a> {
    pub reasoning_content: &'a str,
    pub content: &'a str,
    pub tool_calls: &'a [ToolCall],
    pub finish_reason: FinishReason,
    pub usage: ResponsesUsage,
}

fn terminal_item_status(finish_reason: FinishReason) -> &'static str {
    if finish_reason == FinishReason::Stop {
        "completed"
    } else {
        "incomplete"
    }
}

pub(crate) fn build_responses_payload(
    resp_id: &str,
    created_at: u64,
    req: &ResponsesRequest,
    reply: ResponsesReplyContent<'_>,
) -> StoredResponsePayload {
    let header = ResponseHeader::from_request(resp_id.to_string(), created_at, req);
    let include_summary = header.include_reasoning_summary();
    let final_item_status = terminal_item_status(reply.finish_reason);
    let has_text = !reply.content.is_empty()
        || (reply.reasoning_content.is_empty() && reply.tool_calls.is_empty());
    let has_tools = !reply.tool_calls.is_empty();

    let mut items = Vec::new();
    if !reply.reasoning_content.is_empty() {
        let status = if !has_text && !has_tools {
            final_item_status
        } else {
            "completed"
        };
        items.push(make_reasoning_item(
            next_tool_call_id("rs"),
            status,
            reply.reasoning_content,
            include_summary,
        ));
    }
    if has_text {
        let status = if !has_tools {
            final_item_status
        } else {
            "completed"
        };
        items.push(make_message_item(
            next_tool_call_id("msg"),
            status,
            Some(reply.content),
        ));
    }
    for (idx, tc) in reply.tool_calls.iter().enumerate() {
        let status = if idx + 1 == reply.tool_calls.len() {
            final_item_status
        } else {
            "completed"
        };
        if is_custom_tool(&req.tools, &tc.name) {
            let custom_in = extract_custom_tool_input(tc);
            items.push(make_custom_tool_call_item(
                next_tool_call_id("ctc"),
                status,
                tc,
                &custom_in,
            ));
        } else {
            let args_json = tc.arguments_json();
            items.push(make_function_call_item(
                next_tool_call_id("fc"),
                status,
                tc,
                &args_json,
            ));
        }
    }

    let (status, error, incomplete_details) = match reply.finish_reason {
        FinishReason::Length => (
            "incomplete",
            None,
            Some(IncompleteDetailsDto {
                reason: "max_output_tokens",
            }),
        ),
        FinishReason::Cancelled => (
            "failed",
            Some(ResponsesErrorDto {
                code: "cancelled".to_string(),
                message: "generation cancelled".to_string(),
            }),
            None,
        ),
        FinishReason::Error => (
            "failed",
            Some(ResponsesErrorDto {
                code: "server_error".to_string(),
                message: "generation failed".to_string(),
            }),
            None,
        ),
        FinishReason::Stop => ("completed", None, None),
    };

    header.payload(status, error, incomplete_details, items, Some(reply.usage))
}

#[derive(Debug, Serialize)]
struct ResponseLifecycleEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    response: &'a StoredResponsePayload,
}

#[derive(Debug, Serialize)]
struct OutputItemEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    output_index: usize,
    item: &'a ResponsesOutputItem,
}

#[derive(Debug, Serialize)]
struct SummaryPartEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    summary_index: usize,
    part: TypedTextPart,
}

#[derive(Debug, Serialize)]
struct ContentPartEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    part: OutputTextPart,
}

#[derive(Debug, Serialize)]
struct SummaryTextDeltaEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    summary_index: usize,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct SummaryTextDoneEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    summary_index: usize,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct ContentTextDeltaEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct ContentTextDoneEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    content_index: usize,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct ToolDeltaEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    delta: &'a str,
}

#[derive(Debug, Serialize)]
struct CustomToolInputDoneEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    input: &'a str,
}

#[derive(Debug, Serialize)]
struct FunctionArgsDoneEventDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    item_id: &'a str,
    output_index: usize,
    name: &'a str,
    arguments: &'a str,
}

fn push_event<T: Serialize>(
    out: &mut Vec<(&'static str, String)>,
    name: &'static str,
    payload: &T,
) {
    if let Some(json) = encode_sse_json(payload, name) {
        out.push((name, json));
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ActiveKind {
    Reasoning,
    Message,
}

struct ActiveOutputItem {
    kind: ActiveKind,
    id: String,
    output_index: usize,
    text: String,
}

pub(crate) struct ResponsesSseEmitter {
    header: ResponseHeader,
    tools: Vec<ToolDefinition>,
    seq_num: u64,
    next_output_index: usize,
    active: Option<ActiveOutputItem>,
    completed_items: Vec<ResponsesOutputItem>,
    reasoning_accum: String,
    text_accum: String,
    tool_calls_accum: Vec<ToolCall>,
    last_payload: Option<StoredResponsePayload>,
}

impl ResponsesSseEmitter {
    pub fn new(resp_id: String, created_at: u64, req: &ResponsesRequest) -> Self {
        Self {
            header: ResponseHeader::from_request(resp_id, created_at, req),
            tools: req.tools.clone(),
            seq_num: 0,
            next_output_index: 0,
            active: None,
            completed_items: Vec::new(),
            reasoning_accum: String::new(),
            text_accum: String::new(),
            tool_calls_accum: Vec::new(),
            last_payload: None,
        }
    }

    pub fn reasoning_text(&self) -> &str {
        &self.reasoning_accum
    }

    pub fn assistant_message(&self) -> ChatMessage {
        ChatMessage {
            role: ChatRole::Assistant,
            content: self.text_accum.clone(),
            reasoning_content: (!self.reasoning_accum.is_empty())
                .then(|| self.reasoning_accum.clone()),
            tool_calls: self.tool_calls_accum.clone(),
            tool_call_id: None,
        }
    }

    pub fn take_final_payload(&mut self) -> Option<StoredResponsePayload> {
        self.last_payload.take()
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq_num;
        self.seq_num += 1;
        s
    }

    pub fn start(&mut self) -> Vec<(&'static str, String)> {
        let (s0, s1) = (self.next_seq(), self.next_seq());
        let mut out = Vec::with_capacity(2);
        let init_payload = self
            .header
            .payload("in_progress", None, None, Vec::new(), None);
        push_event(
            &mut out,
            "response.created",
            &ResponseLifecycleEventDto {
                kind: "response.created",
                sequence_number: s0,
                response: &init_payload,
            },
        );
        push_event(
            &mut out,
            "response.in_progress",
            &ResponseLifecycleEventDto {
                kind: "response.in_progress",
                sequence_number: s1,
                response: &init_payload,
            },
        );
        out
    }

    fn close_active(&mut self, item_status: &'static str, out: &mut Vec<(&'static str, String)>) {
        let Some(ActiveOutputItem {
            kind,
            id,
            output_index,
            text,
        }) = self.active.take()
        else {
            return;
        };
        let include_summary = self.header.include_reasoning_summary();
        match kind {
            ActiveKind::Reasoning => {
                let done_item =
                    make_reasoning_item(id.clone(), item_status, &text, include_summary);
                if include_summary {
                    let (s_std, s_spd) = (self.next_seq(), self.next_seq());
                    push_event(
                        out,
                        "response.reasoning_summary_text.done",
                        &SummaryTextDoneEventDto {
                            kind: "response.reasoning_summary_text.done",
                            sequence_number: s_std,
                            item_id: &id,
                            output_index,
                            summary_index: 0,
                            text: &text,
                        },
                    );
                    push_event(
                        out,
                        "response.reasoning_summary_part.done",
                        &SummaryPartEventDto {
                            kind: "response.reasoning_summary_part.done",
                            sequence_number: s_spd,
                            item_id: &id,
                            output_index,
                            summary_index: 0,
                            part: TypedTextPart {
                                kind: "summary_text",
                                text: text.clone(),
                            },
                        },
                    );
                }
                let (s_rtd, s_oid) = (self.next_seq(), self.next_seq());
                push_event(
                    out,
                    "response.reasoning_text.done",
                    &ContentTextDoneEventDto {
                        kind: "response.reasoning_text.done",
                        sequence_number: s_rtd,
                        item_id: &id,
                        output_index,
                        content_index: 0,
                        text: &text,
                    },
                );
                push_event(
                    out,
                    "response.output_item.done",
                    &OutputItemEventDto {
                        kind: "response.output_item.done",
                        sequence_number: s_oid,
                        output_index,
                        item: &done_item,
                    },
                );
                self.completed_items.push(done_item);
            }
            ActiveKind::Message => {
                let done_item = make_message_item(id.clone(), item_status, Some(&text));
                let (s_td, s_pd, s_id) = (self.next_seq(), self.next_seq(), self.next_seq());
                push_event(
                    out,
                    "response.output_text.done",
                    &ContentTextDoneEventDto {
                        kind: "response.output_text.done",
                        sequence_number: s_td,
                        item_id: &id,
                        output_index,
                        content_index: 0,
                        text: &text,
                    },
                );
                push_event(
                    out,
                    "response.content_part.done",
                    &ContentPartEventDto {
                        kind: "response.content_part.done",
                        sequence_number: s_pd,
                        item_id: &id,
                        output_index,
                        content_index: 0,
                        part: OutputTextPart {
                            kind: "output_text",
                            text: text.clone(),
                            annotations: Vec::new(),
                        },
                    },
                );
                push_event(
                    out,
                    "response.output_item.done",
                    &OutputItemEventDto {
                        kind: "response.output_item.done",
                        sequence_number: s_id,
                        output_index,
                        item: &done_item,
                    },
                );
                self.completed_items.push(done_item);
            }
        }
    }

    fn emit_text_delta(
        &mut self,
        kind: ActiveKind,
        chunk: &str,
        out: &mut Vec<(&'static str, String)>,
    ) {
        if chunk.is_empty() {
            return;
        }
        let include_summary = self.header.include_reasoning_summary();
        match kind {
            ActiveKind::Reasoning => self.reasoning_accum.push_str(chunk),
            ActiveKind::Message => self.text_accum.push_str(chunk),
        }
        if !self.active.as_ref().is_some_and(|a| a.kind == kind) {
            self.close_active("completed", out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            match kind {
                ActiveKind::Reasoning => {
                    let id = next_tool_call_id("rs");
                    let item = make_reasoning_item(id.clone(), "in_progress", "", include_summary);
                    let s_add = self.next_seq();
                    push_event(
                        out,
                        "response.output_item.added",
                        &OutputItemEventDto {
                            kind: "response.output_item.added",
                            sequence_number: s_add,
                            output_index,
                            item: &item,
                        },
                    );
                    if include_summary {
                        let s_sp = self.next_seq();
                        push_event(
                            out,
                            "response.reasoning_summary_part.added",
                            &SummaryPartEventDto {
                                kind: "response.reasoning_summary_part.added",
                                sequence_number: s_sp,
                                item_id: &id,
                                output_index,
                                summary_index: 0,
                                part: TypedTextPart {
                                    kind: "summary_text",
                                    text: String::new(),
                                },
                            },
                        );
                    }
                    self.active = Some(ActiveOutputItem {
                        kind,
                        id,
                        output_index,
                        text: String::new(),
                    });
                }
                ActiveKind::Message => {
                    let id = next_tool_call_id("msg");
                    let item = make_message_item(id.clone(), "in_progress", None);
                    let (s_add, s_part) = (self.next_seq(), self.next_seq());
                    push_event(
                        out,
                        "response.output_item.added",
                        &OutputItemEventDto {
                            kind: "response.output_item.added",
                            sequence_number: s_add,
                            output_index,
                            item: &item,
                        },
                    );
                    push_event(
                        out,
                        "response.content_part.added",
                        &ContentPartEventDto {
                            kind: "response.content_part.added",
                            sequence_number: s_part,
                            item_id: &id,
                            output_index,
                            content_index: 0,
                            part: OutputTextPart {
                                kind: "output_text",
                                text: String::new(),
                                annotations: Vec::new(),
                            },
                        },
                    );
                    self.active = Some(ActiveOutputItem {
                        kind,
                        id,
                        output_index,
                        text: String::new(),
                    });
                }
            }
        }
        if let Some(active) = &mut self.active {
            active.text.push_str(chunk);
            let (id_clone, oi) = (active.id.clone(), active.output_index);
            match kind {
                ActiveKind::Reasoning => {
                    if include_summary {
                        let s_sd = self.next_seq();
                        push_event(
                            out,
                            "response.reasoning_summary_text.delta",
                            &SummaryTextDeltaEventDto {
                                kind: "response.reasoning_summary_text.delta",
                                sequence_number: s_sd,
                                item_id: &id_clone,
                                output_index: oi,
                                summary_index: 0,
                                delta: chunk,
                            },
                        );
                    }
                    let s_rd = self.next_seq();
                    push_event(
                        out,
                        "response.reasoning_text.delta",
                        &ContentTextDeltaEventDto {
                            kind: "response.reasoning_text.delta",
                            sequence_number: s_rd,
                            item_id: &id_clone,
                            output_index: oi,
                            content_index: 0,
                            delta: chunk,
                        },
                    );
                }
                ActiveKind::Message => {
                    let s = self.next_seq();
                    push_event(
                        out,
                        "response.output_text.delta",
                        &ContentTextDeltaEventDto {
                            kind: "response.output_text.delta",
                            sequence_number: s,
                            item_id: &id_clone,
                            output_index: oi,
                            content_index: 0,
                            delta: chunk,
                        },
                    );
                }
            }
        }
    }

    pub fn push_delta(&mut self, delta: ChatDelta) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        match delta {
            ChatDelta::Reasoning(r) => self.emit_text_delta(ActiveKind::Reasoning, &r, &mut out),
            ChatDelta::Content(c) => self.emit_text_delta(ActiveKind::Message, &c, &mut out),
            ChatDelta::ToolCall { call, .. } => {
                self.close_active("completed", &mut out);
                let is_custom = is_custom_tool(&self.tools, &call.name);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                if is_custom {
                    let id = next_tool_call_id("ctc");
                    let custom_in = extract_custom_tool_input(&call);
                    let init_item =
                        make_custom_tool_call_item(id.clone(), "in_progress", &call, "");
                    let done_item =
                        make_custom_tool_call_item(id.clone(), "completed", &call, &custom_in);
                    let (s_add, s_delta, s_in_done, s_done) = (
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                    );
                    push_event(
                        &mut out,
                        "response.output_item.added",
                        &OutputItemEventDto {
                            kind: "response.output_item.added",
                            sequence_number: s_add,
                            output_index,
                            item: &init_item,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.custom_tool_call_input.delta",
                        &ToolDeltaEventDto {
                            kind: "response.custom_tool_call_input.delta",
                            sequence_number: s_delta,
                            item_id: &id,
                            output_index,
                            delta: &custom_in,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.custom_tool_call_input.done",
                        &CustomToolInputDoneEventDto {
                            kind: "response.custom_tool_call_input.done",
                            sequence_number: s_in_done,
                            item_id: &id,
                            output_index,
                            input: &custom_in,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.output_item.done",
                        &OutputItemEventDto {
                            kind: "response.output_item.done",
                            sequence_number: s_done,
                            output_index,
                            item: &done_item,
                        },
                    );
                    self.completed_items.push(done_item);
                } else {
                    let id = next_tool_call_id("fc");
                    let args_json = call.arguments_json();
                    let init_item = make_function_call_item(id.clone(), "in_progress", &call, "");
                    let done_item =
                        make_function_call_item(id.clone(), "completed", &call, &args_json);
                    let (s_add, s_delta, s_arg_done, s_done) = (
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                    );
                    push_event(
                        &mut out,
                        "response.output_item.added",
                        &OutputItemEventDto {
                            kind: "response.output_item.added",
                            sequence_number: s_add,
                            output_index,
                            item: &init_item,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.function_call_arguments.delta",
                        &ToolDeltaEventDto {
                            kind: "response.function_call_arguments.delta",
                            sequence_number: s_delta,
                            item_id: &id,
                            output_index,
                            delta: &args_json,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.function_call_arguments.done",
                        &FunctionArgsDoneEventDto {
                            kind: "response.function_call_arguments.done",
                            sequence_number: s_arg_done,
                            item_id: &id,
                            output_index,
                            name: &call.name,
                            arguments: &args_json,
                        },
                    );
                    push_event(
                        &mut out,
                        "response.output_item.done",
                        &OutputItemEventDto {
                            kind: "response.output_item.done",
                            sequence_number: s_done,
                            output_index,
                            item: &done_item,
                        },
                    );
                    self.completed_items.push(done_item);
                }
                self.tool_calls_accum.push(call);
            }
        }
        out
    }

    pub fn finish(
        &mut self,
        finish_reason: FinishReason,
        usage: ResponsesUsage,
    ) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        self.close_active(terminal_item_status(finish_reason), &mut out);
        let (event_name, status, error, incomplete_details) = match finish_reason {
            FinishReason::Length => (
                "response.incomplete",
                "incomplete",
                None,
                Some(IncompleteDetailsDto {
                    reason: "max_output_tokens",
                }),
            ),
            FinishReason::Cancelled => (
                "response.failed",
                "failed",
                Some(ResponsesErrorDto {
                    code: "cancelled".to_string(),
                    message: "generation cancelled".to_string(),
                }),
                None,
            ),
            FinishReason::Error => (
                "response.failed",
                "failed",
                Some(ResponsesErrorDto {
                    code: "server_error".to_string(),
                    message: "generation failed".to_string(),
                }),
                None,
            ),
            FinishReason::Stop => ("response.completed", "completed", None, None),
        };
        let s = self.next_seq();
        let payload = self.header.payload(
            status,
            error,
            incomplete_details,
            self.completed_items.clone(),
            Some(usage),
        );
        push_event(
            &mut out,
            event_name,
            &ResponseLifecycleEventDto {
                kind: event_name,
                sequence_number: s,
                response: &payload,
            },
        );
        self.last_payload = Some(payload);
        out
    }

    pub fn failed(&mut self, code: &str, message: &str) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        self.close_active("incomplete", &mut out);
        let s = self.next_seq();
        let payload = self.header.payload(
            "failed",
            Some(ResponsesErrorDto {
                code: code.to_string(),
                message: message.to_string(),
            }),
            None,
            self.completed_items.clone(),
            None,
        );
        push_event(
            &mut out,
            "response.failed",
            &ResponseLifecycleEventDto {
                kind: "response.failed",
                sequence_number: s,
                response: &payload,
            },
        );
        self.last_payload = Some(payload);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_rejects_non_string_metadata_and_unknown_items() {
        let bad_meta =
            parse_responses_request(r#"{"input":"hi","metadata":{"nested":{"a":1}}}"#, "m");
        assert!(bad_meta.is_err());

        let unknown_item =
            parse_responses_request(r#"{"input":[{"type":"unknown_widget","id":"x"}]}"#, "m");
        assert!(unknown_item.is_err());

        // `item_reference` alone produces no conversation messages and is rejected cleanly,
        // while `item_reference` alongside real messages is accepted and ignored.
        let ref_only = parse_responses_request(
            r#"{"input":[{"type":"item_reference","id":"item_1"}]}"#,
            "m",
        );
        assert!(ref_only.is_err());

        let with_ref = parse_responses_request(
            r#"{"input":[{"type":"item_reference","id":"item_1"},{"role":"user","content":"hi"}]}"#,
            "m",
        )
        .unwrap();
        assert_eq!(with_ref.messages.len(), 1);
        assert_eq!(with_ref.messages[0].content, "hi");
    }

    #[test]
    fn custom_tool_input_round_trips_json_looking_text_losslessly() {
        let req = parse_responses_request(
            r#"{"input":[{"type":"custom_tool_call","name":"patch","namespace":"edit","call_id":"c1","input":"{\"raw\":true}"}],"tools":[{"type":"custom","name":"patch","namespace":"edit"}]}"#,
            "m",
        )
        .unwrap();
        let tc = &req.messages[0].tool_calls[0];
        assert_eq!(tc.name, "edit::patch");
        assert!(is_custom_tool(&req.tools, &tc.name));
        assert_eq!(extract_custom_tool_input(tc), r#"{"raw":true}"#);
    }

    #[test]
    fn failed_stream_closes_active_item_as_incomplete() {
        let req = parse_responses_request(r#"{"input":"hi"}"#, "m").unwrap();
        let mut emitter = ResponsesSseEmitter::new("resp_1".to_string(), 1, &req);
        let _ = emitter.start();
        let _ = emitter.push_delta(ChatDelta::Content("partial".to_string()));
        let fail_events = emitter.failed("server_error", "shutting down");
        let names: Vec<&str> = fail_events.iter().map(|(n, _)| *n).collect();
        assert!(names.contains(&"response.output_item.done"));
        assert_eq!(names.last(), Some(&"response.failed"));
        let payload = emitter.take_final_payload().unwrap();
        assert_eq!(payload.output.len(), 1);
    }

    #[test]
    fn accepts_builtin_tools_and_skips_them_from_callable_tools() {
        let body = r#"{
            "reasoning": {"effort": "none"},
            "tools": [
                {"type": "web_search", "search_context_size": "low"},
                {"type": "web_search_preview"},
                {"type": "file_search", "vector_store_ids": ["vs_1"]},
                {"type": "code_interpreter", "container": {"type": "auto"}},
                {"type": "local_shell"},
                {"type": "custom", "name": "apply_patch", "description": "Patch files"}
            ],
            "input": [
                {"type": "item_reference", "id": "rs_prev_1"},
                {"role": "user", "content": "Patch foo.rs"},
                {"type": "custom_tool_call", "call_id": "call_patch_1", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
                {"type": "custom_tool_call_output", "call_id": "call_patch_1", "output": "ok"}
            ]
        }"#;
        let req = parse_responses_request(body, "m").unwrap();
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        assert_eq!(req.tools_echo.len(), 6);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0].name, "apply_patch");
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[1].role, ChatRole::Assistant);
        assert_eq!(req.messages[1].tool_calls[0].name, "apply_patch");
        assert_eq!(req.messages[2].role, ChatRole::Tool);
        assert_eq!(req.messages[2].content, "ok");

        // Unknown built-in type still fails with 400.
        assert!(parse_responses_request(
            r#"{"input":"hi","tools":[{"type":"totally_unknown_tool"}]}"#,
            "m"
        )
        .is_err());
    }

    #[test]
    fn parses_codex_style_responses_request_and_text_json_schema() {
        let body = r#"{
            "instructions": "You are Codex.",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking dir"}]},
                {"type": "function_call", "call_id": "fc_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "fc_1", "output": "Cargo.toml"}
            ],
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "city",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
                }
            }
        }"#;
        let req = parse_responses_request(body, "m").unwrap();
        assert!(req.has_instructions_system);
        assert_eq!(req.messages[0].role, ChatRole::System);
        assert_eq!(req.messages[1].content, "List files");
        assert_eq!(
            req.messages[2].reasoning_content.as_deref(),
            Some("Checking dir")
        );
        assert_eq!(req.messages[2].tool_calls[0].name, "shell");
        assert_eq!(req.messages[3].role, ChatRole::Tool);
        assert_eq!(req.messages[3].content, "Cargo.toml");
        assert!(matches!(
            req.response_format,
            ResponseFormat::JsonSchema { .. }
        ));
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        assert!(!req.allow_thinking_prefix);
    }

    #[test]
    fn emits_codex_sse_lifecycle_monotonic_sequence_numbers_and_custom_tool_call() {
        let req = parse_responses_request(
            r#"{
                "input": "Patch lib.rs",
                "reasoning": {"effort": "high", "summary": "auto"},
                "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                    {"type": "function", "name": "read_file", "parameters": {"type": "object"}}
                ]
            }"#,
            "m",
        )
        .unwrap();
        let mut emitter = ResponsesSseEmitter::new("resp_codex".to_string(), 1700000000, &req);
        let mut events = emitter.start();
        events.extend(emitter.push_delta(ChatDelta::Reasoning("Inspecting code".to_string())));
        events.extend(emitter.push_delta(ChatDelta::Content("Applying patch.".to_string())));
        let mut patch_args = Map::new();
        patch_args.insert(
            "input".to_string(),
            Value::String("*** Begin Patch\n*** End Patch".to_string()),
        );
        events.extend(emitter.push_delta(ChatDelta::ToolCall {
            index: 0,
            call: ToolCall {
                id: "c_patch".to_string(),
                name: "apply_patch".to_string(),
                arguments: patch_args,
            },
        }));
        let mut read_args = Map::new();
        read_args.insert("path".to_string(), Value::String("lib.rs".to_string()));
        events.extend(emitter.push_delta(ChatDelta::ToolCall {
            index: 1,
            call: ToolCall {
                id: "c_read".to_string(),
                name: "read_file".to_string(),
                arguments: read_args,
            },
        }));
        events.extend(emitter.finish(
            FinishReason::Stop,
            ResponsesUsage {
                input_tokens: 20,
                cached_input_tokens: 16,
                output_tokens: 12,
                reasoning_tokens: 4,
            },
        ));

        // Verify strict 0, 1, 2, ... monotonic sequence_number across every SSE event.
        for (expected_seq, (_, data)) in events.iter().enumerate() {
            let v: Value = serde_json::from_str(data).unwrap();
            assert_eq!(
                v["sequence_number"].as_u64(),
                Some(expected_seq as u64),
                "sequence_number mismatch on event #{expected_seq}: {data}"
            );
        }

        let names: Vec<&str> = events.iter().map(|(n, _)| *n).collect();
        assert_eq!(names[0], "response.created");
        assert_eq!(names[1], "response.in_progress");
        assert!(names.contains(&"response.reasoning_summary_text.delta"));
        assert!(names.contains(&"response.custom_tool_call_input.done"));
        assert!(names.contains(&"response.function_call_arguments.done"));
        assert_eq!(names.last(), Some(&"response.completed"));

        // Verify `name` is emitted on `response.function_call_arguments.done`.
        let fn_done: Value = events
            .iter()
            .find(|(n, _)| *n == "response.function_call_arguments.done")
            .map(|(_, d)| serde_json::from_str(d).unwrap())
            .unwrap();
        assert_eq!(fn_done["name"], "read_file");
    }

    #[test]
    fn formats_non_streaming_responses_completed_and_incomplete_and_dsml_parallel_calls() {
        let req = parse_responses_request(
            r#"{
                "input": "Run two tools",
                "tools": [
                    {"type": "function", "name": "a", "parameters": {"type": "object"}},
                    {"type": "function", "name": "b", "parameters": {"type": "object"}}
                ]
            }"#,
            "m",
        )
        .unwrap();

        let dsml = "<｜DSML｜ calls>\
<｜DSML｜ invoke name=\"a\"><｜DSML｜ parameter name=\"k\" string=\"true\">v1</｜DSML｜ parameter></｜DSML｜ invoke>\
<｜DSML｜ invoke name=\"b\"><｜DSML｜ parameter name=\"k\" string=\"true\">v2</｜DSML｜ parameter></｜DSML｜ invoke>\
</｜DSML｜ calls>";
        let mut parser =
            loom_tokenizer::ChatStreamParser::new(ReasoningEffort::NoThink, &req.tools);
        let mut calls = Vec::new();
        for d in parser.push(dsml).into_iter().chain(parser.finish()) {
            if let ChatDelta::ToolCall { call, .. } = d {
                calls.push(call);
            }
        }
        assert_eq!(calls.len(), 2);

        let completed = build_responses_payload(
            "resp_ok",
            1700000000,
            &req,
            ResponsesReplyContent {
                reasoning_content: "",
                content: "",
                tool_calls: &calls,
                finish_reason: FinishReason::Stop,
                usage: ResponsesUsage {
                    input_tokens: 10,
                    cached_input_tokens: 0,
                    output_tokens: 8,
                    reasoning_tokens: 0,
                },
            },
        );
        let c_val = serde_json::to_value(&completed).unwrap();
        assert_eq!(c_val["status"], "completed");
        assert_eq!(c_val["output"].as_array().unwrap().len(), 2);

        let incomplete = build_responses_payload(
            "resp_inc",
            1700000000,
            &req,
            ResponsesReplyContent {
                reasoning_content: "",
                content: "truncated",
                tool_calls: &[],
                finish_reason: FinishReason::Length,
                usage: ResponsesUsage {
                    input_tokens: 10,
                    cached_input_tokens: 0,
                    output_tokens: 4,
                    reasoning_tokens: 0,
                },
            },
        );
        let i_val = serde_json::to_value(&incomplete).unwrap();
        assert_eq!(i_val["status"], "incomplete");
        assert_eq!(i_val["incomplete_details"]["reason"], "max_output_tokens");
    }

    #[test]
    fn response_store_image_budget_strips_old_images_without_evicting_plain_text_entries() {
        let store = ResponseStore::new();
        let make_payload = |id: &str| {
            let req = parse_responses_request(r#"{"input":"hi"}"#, "m").unwrap();
            build_responses_payload(
                id,
                1700000000,
                &req,
                ResponsesReplyContent {
                    reasoning_content: "",
                    content: "ok",
                    tool_calls: &[],
                    finish_reason: FinishReason::Stop,
                    usage: ResponsesUsage {
                        input_tokens: 4,
                        cached_input_tokens: 0,
                        output_tokens: 1,
                        reasoning_tokens: 0,
                    },
                },
            )
        };
        let make_img_entry = |id: &str, bytes: usize| {
            let prefix = crate::vision::new_image_sentinel_prefix();
            let marker = crate::vision::format_image_sentinel(&prefix, 0);
            StoredResponse {
                id: id.to_string(),
                payload: make_payload(id),
                messages: vec![ChatMessage::user(format!("pic {marker} end"))],
                has_instructions_system: false,
                images: vec![RawImageInput::Base64 {
                    media_type: "image/png".to_string(),
                    data: "A".repeat(bytes),
                }],
                image_sentinel_prefix: prefix,
                images_omitted: false,
                image_bytes: 0,
            }
        };
        let make_text_entry = |id: &str| StoredResponse {
            id: id.to_string(),
            payload: make_payload(id),
            messages: vec![ChatMessage::user("plain text turn")],
            has_instructions_system: false,
            images: Vec::new(),
            image_sentinel_prefix: String::new(),
            images_omitted: false,
            image_bytes: 0,
        };

        // Insert text_1, img_1 (14 MiB), text_2, img_2 (14 MiB) -> 28 MiB <= 32 MiB cap.
        // Then insert img_3 (14 MiB) -> exceeds 32 MiB cap -> MUST strip ONLY img_1's image
        // attachment and NEVER evict text_1 or text_2!
        let chunk = 14 * 1024 * 1024;
        store.insert(make_text_entry("resp_text_1"));
        store.insert(make_img_entry("resp_img_1", chunk));
        store.insert(make_text_entry("resp_text_2"));
        store.insert(make_img_entry("resp_img_2", chunk));
        store.insert(make_img_entry("resp_img_3", chunk));

        assert!(
            store.get("resp_text_1").is_some(),
            "plain-text response before images must not be evicted by image byte cap"
        );
        assert!(
            store.get("resp_text_2").is_some(),
            "plain-text response between images must not be evicted by image byte cap"
        );
        let stripped = store
            .get("resp_img_1")
            .expect("resp_img_1 metadata retained");
        assert!(stripped.images.is_empty());
        assert!(stripped.images_omitted);
        assert_eq!(stripped.image_bytes, 0);
        assert_eq!(stripped.messages[0].content, "pic  end");

        let kept2 = store.get("resp_img_2").expect("resp_img_2 retained");
        assert_eq!(kept2.images.len(), 1);
        assert!(!kept2.images_omitted);
        let kept3 = store.get("resp_img_3").expect("resp_img_3 retained");
        assert_eq!(kept3.images.len(), 1);
        assert!(!kept3.images_omitted);
    }
}
