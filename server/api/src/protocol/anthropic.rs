//! Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`) typed request parsing,
//! non-streaming JSON response DTOs, and SSE event-stream emitter.

use crate::protocol::wire::{
    apply_tool_choice, encode_sse_json, resolve_max_tokens, validate_tool_schema, EffortWire,
    EmptyObject, MaxTokensRequirement, MessageContentWire, ObjectContentPolicy, ProtocolError,
    ReasoningControlsWire, ResponseFormatWire, SamplingWire, StopWire, ToolArgumentsWire,
    ToolChoice, ToolChoiceWire, ToolNamespaceWire,
};
use crate::vision::{format_image_sentinel, new_image_sentinel_prefix, RawImageInput};
use loom_common::{SamplingParams, PREFIX_BLOCK_TOKENS};
use loom_ffi::PrefixRetention;
use loom_scheduler::FinishReason;
use loom_tokenizer::{
    next_tool_call_id, ChatDelta, ChatMessage, ChatRole, ReasoningEffort, ResponseFormat, ToolCall,
    ToolDefinition, ToolKind,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Validated `/v1/messages` or `/v1/messages/count_tokens` request.
#[derive(Debug, Clone)]
pub(crate) struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<RawImageInput>,
    pub image_sentinel_prefix: String,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    pub stream: bool,
    pub reasoning_effort: ReasoningEffort,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
}

/// Token usage summary serialized on Anthropic Messages responses and SSE events.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct AnthropicUsage {
    pub input_tokens: usize,
    pub cache_creation_input_tokens: usize,
    pub cache_read_input_tokens: usize,
    pub output_tokens: usize,
}

impl AnthropicUsage {
    pub fn from_counts(
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        output_tokens: usize,
        retention: PrefixRetention,
    ) -> Self {
        let max_cacheable = prompt_tokens.saturating_sub(1);
        let cache_read = cached_prompt_tokens.min(max_cacheable);
        let hashable_blocks_tokens = (max_cacheable / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
        let cache_creation = if retention == PrefixRetention::Keep {
            hashable_blocks_tokens.saturating_sub(cache_read)
        } else {
            0
        };
        let uncached_input = prompt_tokens
            .saturating_sub(cache_read)
            .saturating_sub(cache_creation);
        Self {
            input_tokens: uncached_input,
            cache_creation_input_tokens: cache_creation,
            cache_read_input_tokens: cache_read,
            output_tokens,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicImageSourceWire {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicTypedBlockWire {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSourceWire,
    },
    Thinking {
        thinking: String,
    },
    RedactedThinking {},
    ToolUse {
        #[serde(default)]
        id: Option<String>,
        name: String,
        #[serde(default)]
        input: Option<ToolArgumentsWire>,
    },
    ToolResult {
        #[serde(default)]
        tool_use_id: Option<String>,
        #[serde(default)]
        is_error: bool,
        #[serde(default)]
        content: Option<MessageContentWire>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContentBlockWire {
    Text(String),
    Typed(Box<AnthropicTypedBlockWire>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContentWire {
    Text(String),
    Blocks(Vec<AnthropicContentBlockWire>),
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageWire {
    role: String,
    #[serde(default)]
    content: Option<AnthropicContentWire>,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolWire {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<Value>,
    #[serde(default)]
    namespace: Option<ToolNamespaceWire>,
    #[serde(default)]
    defer_loading: Option<bool>,
}

impl AnthropicToolWire {
    fn into_definition(self) -> Result<ToolDefinition, ProtocolError> {
        if self.name.trim().is_empty() {
            return Err(ProtocolError::invalid("tool 'name' must not be empty"));
        }
        let parameters =
            validate_tool_schema(self.input_schema, ToolKind::Function, "tool 'input_schema'")?;
        Ok(ToolDefinition {
            kind: ToolKind::Function,
            name: self.name,
            description: self.description,
            parameters,
            namespace: self.namespace.and_then(ToolNamespaceWire::into_namespace),
            defer_loading: self.defer_loading.unwrap_or(false),
            strict: None,
        })
    }
}

#[derive(Debug, Default, Deserialize)]
struct AnthropicOutputConfigWire {
    #[serde(default)]
    effort: Option<EffortWire>,
    #[serde(default)]
    format: Option<ResponseFormatWire>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequestWire {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<MessageContentWire>,
    messages: Vec<AnthropicMessageWire>,
    #[serde(default)]
    tools: Option<Vec<AnthropicToolWire>>,
    #[serde(default)]
    tool_choice: Option<ToolChoiceWire>,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(flatten)]
    sampling: SamplingWire,
    #[serde(default)]
    stop_sequences: Option<StopWire>,
    #[serde(default)]
    stop: Option<StopWire>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    output_config: Option<AnthropicOutputConfigWire>,
    #[serde(flatten)]
    reasoning_controls: ReasoningControlsWire,
}

pub(crate) fn parse_anthropic_messages_request(
    body: &str,
    default_model: &str,
    max_tokens_req: MaxTokensRequirement,
) -> Result<AnthropicMessagesRequest, ProtocolError> {
    let raw: AnthropicMessagesRequestWire = serde_json::from_str(body)?;

    let model = raw
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut images: Vec<RawImageInput> = Vec::new();
    let mut image_sentinel_prefix = String::new();
    if let Some(sys_wire) = raw.system {
        let sys = sys_wire.into_text(ObjectContentPolicy::Reject, "\n\n")?;
        if !sys.is_empty() {
            messages.push(ChatMessage::system(sys));
        }
    }

    if raw.messages.is_empty() {
        return Err(ProtocolError::invalid("'messages' array must not be empty"));
    }

    for msg in raw.messages {
        let role = ChatRole::parse(&msg.role);
        match msg.content {
            Some(AnthropicContentWire::Text(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            Some(AnthropicContentWire::Blocks(blocks)) => {
                if role == ChatRole::Assistant {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        match b {
                            AnthropicContentBlockWire::Text(t) => text_parts.push(t),
                            AnthropicContentBlockWire::Typed(blk) => match *blk {
                                AnthropicTypedBlockWire::Text { text } => text_parts.push(text),
                                AnthropicTypedBlockWire::Thinking { thinking } => {
                                    if !thinking.is_empty() {
                                        thinking_parts.push(thinking);
                                    }
                                }
                                AnthropicTypedBlockWire::RedactedThinking {} => {}
                                AnthropicTypedBlockWire::ToolUse { id, name, input } => {
                                    if name.trim().is_empty() {
                                        return Err(ProtocolError::invalid(
                                            "tool_use block missing non-empty 'name'",
                                        ));
                                    }
                                    let arguments = match input {
                                        Some(a) => a.into_object("tool_use 'input'")?,
                                        None => Map::new(),
                                    };
                                    tool_calls.push(ToolCall {
                                        id: id.unwrap_or_default(),
                                        name,
                                        arguments,
                                    });
                                }
                                AnthropicTypedBlockWire::ToolResult { .. } => {
                                    return Err(ProtocolError::invalid(
                                        "tool_result block is not allowed in assistant messages",
                                    ));
                                }
                                AnthropicTypedBlockWire::Image { .. } => {
                                    return Err(ProtocolError::invalid(
                                        "image block is not allowed in assistant messages",
                                    ));
                                }
                            },
                        }
                    }
                    let reasoning_content =
                        (!thinking_parts.is_empty()).then(|| thinking_parts.join("\n"));
                    messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: text_parts.join("\n"),
                        reasoning_content,
                        tool_calls,
                        tool_call_id: None,
                    });
                } else {
                    let mut content_buf = String::new();
                    let mut prev_was_text = false;
                    let mut emitted_any = false;
                    let push_text_part = |buf: &mut String, prev_text: &mut bool, s: &str| {
                        if s.is_empty() {
                            return;
                        }
                        if *prev_text {
                            buf.push('\n');
                        }
                        buf.push_str(s);
                        *prev_text = true;
                    };
                    for b in blocks {
                        match b {
                            AnthropicContentBlockWire::Text(s) => {
                                push_text_part(&mut content_buf, &mut prev_was_text, &s);
                            }
                            AnthropicContentBlockWire::Typed(blk) => match *blk {
                                AnthropicTypedBlockWire::Text { text } => {
                                    push_text_part(&mut content_buf, &mut prev_was_text, &text);
                                }
                                AnthropicTypedBlockWire::Image { source } => {
                                    if role != ChatRole::User {
                                        return Err(ProtocolError::invalid(
                                            "image content blocks are only supported in user messages",
                                        ));
                                    }
                                    if images.len() >= crate::vision::MAX_IMAGES_PER_REQUEST {
                                        return Err(ProtocolError::invalid(format!(
                                            "request exceeds maximum of {} images",
                                            crate::vision::MAX_IMAGES_PER_REQUEST
                                        )));
                                    }
                                    if image_sentinel_prefix.is_empty() {
                                        image_sentinel_prefix = new_image_sentinel_prefix();
                                    }
                                    let idx = images.len();
                                    let raw_img = match source {
                                        AnthropicImageSourceWire::Base64 { media_type, data } => {
                                            RawImageInput::Base64 { media_type, data }
                                        }
                                        AnthropicImageSourceWire::Url { url } => {
                                            RawImageInput::DataUrl(url)
                                        }
                                    };
                                    images.push(raw_img);
                                    // Match OpenAI Chat/Responses: never insert synthetic '\n' around image sentinels.
                                    content_buf.push_str(&format_image_sentinel(
                                        &image_sentinel_prefix,
                                        idx,
                                    ));
                                    prev_was_text = false;
                                }
                                AnthropicTypedBlockWire::ToolResult {
                                    tool_use_id,
                                    is_error,
                                    content,
                                } => {
                                    if !content_buf.is_empty() {
                                        messages.push(ChatMessage {
                                            role: role.clone(),
                                            content: std::mem::take(&mut content_buf),
                                            reasoning_content: None,
                                            tool_calls: Vec::new(),
                                            tool_call_id: None,
                                        });
                                    }
                                    prev_was_text = false;
                                    let raw_content = match content {
                                        Some(c) => {
                                            c.into_text(ObjectContentPolicy::Stringify, "\n")?
                                        }
                                        None => String::new(),
                                    };
                                    let content = if is_error {
                                        if raw_content.is_empty() {
                                            "[Tool Error]".to_string()
                                        } else {
                                            format!("[Tool Error] {raw_content}")
                                        }
                                    } else {
                                        raw_content
                                    };
                                    messages.push(ChatMessage {
                                        role: ChatRole::Tool,
                                        content,
                                        reasoning_content: None,
                                        tool_calls: Vec::new(),
                                        tool_call_id: tool_use_id,
                                    });
                                    emitted_any = true;
                                }
                                AnthropicTypedBlockWire::Thinking { .. }
                                | AnthropicTypedBlockWire::RedactedThinking {}
                                | AnthropicTypedBlockWire::ToolUse { .. } => {
                                    return Err(ProtocolError::invalid(
                                        "assistant-only content block is not allowed in non-assistant message",
                                    ));
                                }
                            },
                        }
                    }
                    if !content_buf.is_empty() || !emitted_any {
                        messages.push(ChatMessage {
                            role,
                            content: content_buf,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        });
                    }
                }
            }
            None => {
                messages.push(ChatMessage {
                    role,
                    content: String::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
        }
    }

    let raw_tools = match raw.tools {
        Some(arr) => arr
            .into_iter()
            .map(AnthropicToolWire::into_definition)
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let tool_choice = match raw.tool_choice {
        Some(tc) => tc.into_anthropic_choice()?,
        None => ToolChoice::Auto,
    };
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    let max_tokens = resolve_max_tokens(raw.max_tokens, "max_tokens", max_tokens_req)?;
    let sampling = raw.sampling.into_params()?;
    let stop_sequences = match raw.stop_sequences.or(raw.stop) {
        Some(sw) => sw.into_vec()?,
        None => Vec::new(),
    };
    let stream = raw.stream.unwrap_or(false);
    let output_effort = raw.output_config.as_ref().and_then(|c| c.effort.clone());
    let response_format = match raw.output_config.and_then(|c| c.format) {
        Some(rf) => rf.into_response_format()?,
        None => ResponseFormat::Text,
    };
    let effort_override = output_effort
        .as_ref()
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
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(AnthropicMessagesRequest {
        model,
        messages,
        images,
        image_sentinel_prefix,
        tools,
        max_tokens,
        sampling,
        stop_sequences,
        stream,
        reasoning_effort,
        response_format,
        allow_thinking_prefix,
    })
}

pub(crate) fn anthropic_tool_use_id(raw_id: &str) -> String {
    if raw_id.starts_with("toolu_") {
        raw_id.to_string()
    } else if let Some(rest) = raw_id.strip_prefix("call_") {
        format!("toolu_{rest}")
    } else if raw_id.is_empty() {
        next_tool_call_id("toolu")
    } else {
        format!("toolu_{raw_id}")
    }
}

/// Map a completed [`FinishReason`] to an Anthropic `stop_reason` and optional `stop_sequence`.
/// Returns `None` for `Error`/`Cancelled` so non-standard `"error"` stop reasons are never emitted.
pub(crate) fn anthropic_stop_reason(
    finish_reason: FinishReason,
    has_tool_calls: bool,
    matched_stop: Option<&str>,
) -> Option<(&'static str, Option<&str>)> {
    if matches!(finish_reason, FinishReason::Error | FinishReason::Cancelled) {
        None
    } else if has_tool_calls && finish_reason == FinishReason::Stop {
        Some(("tool_use", None))
    } else if finish_reason == FinishReason::Length {
        Some(("max_tokens", None))
    } else if let Some(s) = matched_stop {
        Some(("stop_sequence", Some(s)))
    } else {
        Some(("end_turn", None))
    }
}

// Typed Non-Streaming & SSE Response DTOs

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlockDto<'a> {
    Thinking {
        thinking: &'a str,
        signature: &'static str,
    },
    Text {
        text: &'a str,
    },
    ToolUse {
        id: String,
        name: &'a str,
        input: &'a Map<String, Value>,
    },
}

#[derive(Debug, Serialize)]
struct AnthropicMessageDto<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: &'a str,
    content: Vec<AnthropicContentBlockDto<'a>>,
    stop_reason: Option<&'a str>,
    stop_sequence: Option<&'a str>,
    usage: AnthropicUsage,
}

pub(crate) struct AnthropicMessageReply<'a> {
    pub msg_id: &'a str,
    pub model: &'a str,
    pub reasoning_content: &'a str,
    pub content: &'a str,
    pub tool_calls: &'a [ToolCall],
    pub stop_reason: &'a str,
    pub stop_sequence: Option<&'a str>,
    pub usage: AnthropicUsage,
}

pub(crate) fn format_anthropic_message_response(
    reply: AnthropicMessageReply<'_>,
) -> Result<String, serde_json::Error> {
    let mut blocks = Vec::new();
    if !reply.reasoning_content.is_empty() {
        blocks.push(AnthropicContentBlockDto::Thinking {
            thinking: reply.reasoning_content,
            signature: "",
        });
    }
    if !reply.content.is_empty()
        || (reply.reasoning_content.is_empty() && reply.tool_calls.is_empty())
    {
        blocks.push(AnthropicContentBlockDto::Text {
            text: reply.content,
        });
    }
    for tc in reply.tool_calls {
        blocks.push(AnthropicContentBlockDto::ToolUse {
            id: anthropic_tool_use_id(&tc.id),
            name: &tc.name,
            input: &tc.arguments,
        });
    }

    let dto = AnthropicMessageDto {
        id: reply.msg_id,
        kind: "message",
        role: "assistant",
        model: reply.model,
        content: blocks,
        stop_reason: Some(reply.stop_reason),
        stop_sequence: reply.stop_sequence,
        usage: reply.usage,
    };
    serde_json::to_string(&dto)
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicSseStartBlock<'a> {
    Thinking {
        thinking: &'static str,
    },
    Text {
        text: &'static str,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: EmptyObject,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum AnthropicSseBlockDelta<'a> {
    #[serde(rename = "signature_delta")]
    Signature { signature: &'static str },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: &'a str },
    #[serde(rename = "text_delta")]
    Text { text: &'a str },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: &'a str },
}

#[derive(Debug, Serialize)]
struct AnthropicMessageDeltaBody<'a> {
    stop_reason: &'a str,
    stop_sequence: Option<&'a str>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicSseEvent<'a> {
    MessageStart {
        message: AnthropicMessageDto<'a>,
    },
    ContentBlockStart {
        index: usize,
        content_block: AnthropicSseStartBlock<'a>,
    },
    ContentBlockDelta {
        index: usize,
        delta: AnthropicSseBlockDelta<'a>,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: AnthropicMessageDeltaBody<'a>,
        usage: AnthropicUsage,
    },
    MessageStop {},
}

fn push_sse_event(
    out: &mut Vec<(&'static str, String)>,
    name: &'static str,
    ev: &AnthropicSseEvent<'_>,
) {
    if let Some(payload) = encode_sse_json(ev, name) {
        out.push((name, payload));
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
}

pub(crate) struct AnthropicSseEmitter {
    msg_id: String,
    model: String,
    started: bool,
    next_block_index: usize,
    active: Option<(usize, ActiveBlockKind)>,
}

impl AnthropicSseEmitter {
    pub fn new(msg_id: String, model: String) -> Self {
        Self {
            msg_id,
            model,
            started: false,
            next_block_index: 0,
            active: None,
        }
    }

    pub fn is_started(&self) -> bool {
        self.started
    }

    pub fn start(&mut self, usage: AnthropicUsage) -> Vec<(&'static str, String)> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let start_usage = AnthropicUsage {
            output_tokens: 0,
            ..usage
        };
        let ev = AnthropicSseEvent::MessageStart {
            message: AnthropicMessageDto {
                id: &self.msg_id,
                kind: "message",
                role: "assistant",
                model: &self.model,
                content: Vec::new(),
                stop_reason: None,
                stop_sequence: None,
                usage: start_usage,
            },
        };
        let mut out = Vec::with_capacity(1);
        push_sse_event(&mut out, "message_start", &ev);
        out
    }

    fn close_active(&mut self, out: &mut Vec<(&'static str, String)>) {
        let Some((idx, kind)) = self.active.take() else {
            return;
        };
        if kind == ActiveBlockKind::Thinking {
            let sig = AnthropicSseEvent::ContentBlockDelta {
                index: idx,
                delta: AnthropicSseBlockDelta::Signature { signature: "" },
            };
            push_sse_event(out, "content_block_delta", &sig);
        }
        let stop = AnthropicSseEvent::ContentBlockStop { index: idx };
        push_sse_event(out, "content_block_stop", &stop);
    }

    fn ensure_block(
        &mut self,
        kind: ActiveBlockKind,
        out: &mut Vec<(&'static str, String)>,
    ) -> usize {
        if let Some((i, k)) = self.active {
            if k == kind {
                return i;
            }
        }
        self.close_active(out);
        let i = self.next_block_index;
        self.next_block_index += 1;
        let content_block = match kind {
            ActiveBlockKind::Thinking => AnthropicSseStartBlock::Thinking { thinking: "" },
            ActiveBlockKind::Text => AnthropicSseStartBlock::Text { text: "" },
        };
        let start = AnthropicSseEvent::ContentBlockStart {
            index: i,
            content_block,
        };
        push_sse_event(out, "content_block_start", &start);
        self.active = Some((i, kind));
        i
    }

    pub fn push_delta(&mut self, delta: ChatDelta) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        match delta {
            ChatDelta::Reasoning(r) if !r.is_empty() => {
                let idx = self.ensure_block(ActiveBlockKind::Thinking, &mut out);
                let ev = AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::Thinking { thinking: &r },
                };
                push_sse_event(&mut out, "content_block_delta", &ev);
            }
            ChatDelta::Content(c) if !c.is_empty() => {
                let idx = self.ensure_block(ActiveBlockKind::Text, &mut out);
                let ev = AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::Text { text: &c },
                };
                push_sse_event(&mut out, "content_block_delta", &ev);
            }
            ChatDelta::Reasoning(_) | ChatDelta::Content(_) => {}
            ChatDelta::ToolCall { call, .. } => {
                self.close_active(&mut out);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                let toolu_id = anthropic_tool_use_id(&call.id);
                let input_json = call.arguments_json();
                let start = AnthropicSseEvent::ContentBlockStart {
                    index: idx,
                    content_block: AnthropicSseStartBlock::ToolUse {
                        id: &toolu_id,
                        name: &call.name,
                        input: EmptyObject {},
                    },
                };
                push_sse_event(&mut out, "content_block_start", &start);
                let delta_ev = AnthropicSseEvent::ContentBlockDelta {
                    index: idx,
                    delta: AnthropicSseBlockDelta::InputJson {
                        partial_json: &input_json,
                    },
                };
                push_sse_event(&mut out, "content_block_delta", &delta_ev);
                let stop = AnthropicSseEvent::ContentBlockStop { index: idx };
                push_sse_event(&mut out, "content_block_stop", &stop);
            }
        }
        out
    }

    pub fn finish(
        &mut self,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        usage: AnthropicUsage,
    ) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start(usage));
        }
        self.close_active(&mut out);
        let msg_delta = AnthropicSseEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason,
                stop_sequence,
            },
            usage,
        };
        push_sse_event(&mut out, "message_delta", &msg_delta);
        let msg_stop = AnthropicSseEvent::MessageStop {};
        push_sse_event(&mut out, "message_stop", &msg_stop);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_requires_max_tokens_and_rejects_image_blocks() {
        assert!(parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .is_err());

        assert!(parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            "m",
            MaxTokensRequirement::Optional,
        )
        .is_ok());

        let img_tool_result = parse_anthropic_messages_request(
            r#"{"max_tokens":4,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"image","source":{"data":"AAA"}}]}]}]}"#,
            "m",
            MaxTokensRequirement::Required,
        );
        assert!(img_tool_result.is_err());
    }

    #[test]
    fn anthropic_stop_reason_returns_none_on_error_or_cancel() {
        assert_eq!(
            anthropic_stop_reason(FinishReason::Error, false, None),
            None
        );
        assert_eq!(
            anthropic_stop_reason(FinishReason::Cancelled, false, None),
            None
        );
        assert_eq!(
            anthropic_stop_reason(FinishReason::Stop, true, None),
            Some(("tool_use", None))
        );
    }

    #[test]
    fn parses_claude_code_messages_with_system_blocks_tools_tool_use_and_tool_result() {
        let body = r#"{
            "model": "loom-test",
            "max_tokens": 512,
            "system": [
                {"type": "text", "text": "You are Claude Code."},
                {"type": "text", "text": "Follow instructions."}
            ],
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
                }
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Inspect main.rs"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let me read it"},
                        {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "main.rs"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "fn main() {}"}
                    ]
                }
            ]
        }"#;
        let req =
            parse_anthropic_messages_request(body, "m", MaxTokensRequirement::Required).unwrap();
        assert_eq!(req.max_tokens, 512);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0].name, "read_file");
        assert_eq!(req.messages[0].role, ChatRole::System);
        assert!(req.messages[0].content.contains("You are Claude Code."));
        assert!(req.messages[0].content.contains("Follow instructions."));
        assert_eq!(req.messages[2].role, ChatRole::Assistant);
        assert_eq!(
            req.messages[2].reasoning_content.as_deref(),
            Some("Let me read it")
        );
        assert_eq!(req.messages[2].tool_calls.len(), 1);
        assert_eq!(req.messages[2].tool_calls[0].arguments["path"], "main.rs");
        assert_eq!(req.messages[3].role, ChatRole::Tool);
        assert_eq!(req.messages[3].tool_call_id.as_deref(), Some("toolu_01"));
        assert_eq!(req.messages[3].content, "fn main() {}");
    }

    #[test]
    fn computes_additive_anthropic_cache_usage_without_double_counting() {
        // Cold 100-token prompt with PrefixRetention::Keep and PREFIX_BLOCK_TOKENS=16:
        // max_cacheable = 99 -> 96 tokens written to prefix cache, 4 uncached input tokens.
        let cold = AnthropicUsage::from_counts(100, 0, 12, PrefixRetention::Keep);
        assert_eq!(cold.cache_read_input_tokens, 0);
        assert_eq!(cold.cache_creation_input_tokens, 96);
        assert_eq!(cold.input_tokens, 4);
        assert_eq!(
            cold.input_tokens + cold.cache_creation_input_tokens + cold.cache_read_input_tokens,
            100
        );

        // Warm hit: 64 tokens read from cache, 32 newly written, 4 uncached tail -> sum == 100.
        let warm = AnthropicUsage::from_counts(100, 64, 20, PrefixRetention::Keep);
        assert_eq!(warm.cache_read_input_tokens, 64);
        assert_eq!(warm.cache_creation_input_tokens, 32);
        assert_eq!(warm.input_tokens, 4);
        assert_eq!(
            warm.input_tokens + warm.cache_creation_input_tokens + warm.cache_read_input_tokens,
            100
        );

        // Ephemeral retention does not report cache_creation_input_tokens.
        let eph = AnthropicUsage::from_counts(100, 64, 5, PrefixRetention::Drop);
        assert_eq!(eph.cache_creation_input_tokens, 0);
        assert_eq!(eph.cache_read_input_tokens, 64);
        assert_eq!(eph.input_tokens, 36);
        assert_eq!(eph.input_tokens + eph.cache_read_input_tokens, 100);
    }

    #[test]
    fn emits_exact_anthropic_sse_events_for_thinking_text_and_tool_use() {
        let mut emitter = AnthropicSseEmitter::new("msg_1".to_string(), "loom-test".to_string());
        let start_usage = AnthropicUsage::from_counts(32, 16, 0, PrefixRetention::Keep);
        let mut events = emitter.start(start_usage);
        events.extend(emitter.push_delta(ChatDelta::Reasoning("plan".to_string())));
        events.extend(emitter.push_delta(ChatDelta::Content("Done.".to_string())));
        let mut args = Map::new();
        args.insert("path".to_string(), Value::String("src/lib.rs".to_string()));
        events.extend(emitter.push_delta(ChatDelta::ToolCall {
            index: 0,
            call: ToolCall {
                id: "call_abc".to_string(),
                name: "read_file".to_string(),
                arguments: args,
            },
        }));
        let end_usage = AnthropicUsage::from_counts(32, 16, 10, PrefixRetention::Keep);
        events.extend(emitter.finish("tool_use", None, end_usage));

        let names: Vec<&str> = events.iter().map(|(n, _)| *n).collect();
        assert_eq!(names.first(), Some(&"message_start"));
        assert_eq!(names.last(), Some(&"message_stop"));
        assert!(names.contains(&"message_delta"));
        // Verify sequential block indices 0 (thinking), 1 (text), 2 (tool_use).
        let starts: Vec<Value> = events
            .iter()
            .filter(|(n, _)| *n == "content_block_start")
            .map(|(_, data)| serde_json::from_str(data).unwrap())
            .collect();
        assert_eq!(starts.len(), 3);
        assert_eq!(starts[0]["index"], 0);
        assert_eq!(starts[0]["content_block"]["type"], "thinking");
        assert_eq!(starts[1]["index"], 1);
        assert_eq!(starts[1]["content_block"]["type"], "text");
        assert_eq!(starts[2]["index"], 2);
        assert_eq!(starts[2]["content_block"]["type"], "tool_use");
        assert!(starts[2]["content_block"]["id"]
            .as_str()
            .unwrap()
            .starts_with("toolu_"));
    }

    #[test]
    fn formats_non_streaming_anthropic_message_with_object_tool_input() {
        let mut args = Map::new();
        args.insert("city".to_string(), Value::String("London".to_string()));
        let tc = ToolCall {
            id: "call_1".to_string(),
            name: "weather".to_string(),
            arguments: args,
        };
        let raw = format_anthropic_message_response(AnthropicMessageReply {
            msg_id: "msg_42",
            model: "loom-test",
            reasoning_content: "think",
            content: "Checking",
            tool_calls: &[tc],
            stop_reason: "tool_use",
            stop_sequence: None,
            usage: AnthropicUsage::from_counts(20, 0, 5, PrefixRetention::Keep),
        })
        .unwrap();
        let v: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["stop_reason"], "tool_use");
        assert_eq!(v["content"][0]["type"], "thinking");
        assert_eq!(v["content"][1]["type"], "text");
        assert_eq!(v["content"][2]["type"], "tool_use");
        assert_eq!(v["content"][2]["input"]["city"], "London");
    }

    #[test]
    fn deepseek_v41_anthropic_thinking_alias_tool_choice_and_dict_only_input() {
        // Specific tool_choice filters tool definitions; disabled thinking sets NoThink.
        let req = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 64,
                "thinking": {"type": "disabled"},
                "tools": [
                    {"name": "alpha", "input_schema": {"type": "object"}},
                    {"name": "beta", "input_schema": {"type": "object"}}
                ],
                "tool_choice": {"type": "tool", "name": "beta"},
                "messages": [{"role": "user", "content": "run beta"}]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0].name, "beta");

        // Reject non-object tool_use input.
        let bad = parse_anthropic_messages_request(
            r#"{"max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"alpha","input":"[1,2]"}]}]}"#,
            "m",
            MaxTokensRequirement::Required,
        );
        assert!(bad.is_err());

        // DeepSeek-V4.1 parallel DSML stream emitted as multiple Anthropic tool_use blocks.
        let dsml = "<｜DSML｜ calls>\
<｜DSML｜ invoke name=\"alpha\"><｜DSML｜ parameter name=\"x\" string=\"false\">1</｜DSML｜ parameter></｜DSML｜ invoke>\
<｜DSML｜ invoke name=\"beta\"><｜DSML｜ parameter name=\"y\" string=\"true\">ok</｜DSML｜ parameter></｜DSML｜ invoke>\
</｜DSML｜ calls>";
        let mut parser =
            loom_tokenizer::ChatStreamParser::new(ReasoningEffort::NoThink, &req.tools);
        let mut emitter = AnthropicSseEmitter::new("msg_ds".to_string(), "m".to_string());
        let _ = emitter.start(AnthropicUsage::default());
        let mut events = Vec::new();
        for d in parser.push(dsml) {
            events.extend(emitter.push_delta(d));
        }
        for d in parser.finish() {
            events.extend(emitter.push_delta(d));
        }
        let tool_starts: Vec<Value> = events
            .iter()
            .filter(|(n, _)| *n == "content_block_start")
            .map(|(_, data)| serde_json::from_str(data).unwrap())
            .filter(|v: &Value| v["content_block"]["type"] == "tool_use")
            .collect();
        assert_eq!(tool_starts.len(), 2);
        assert_eq!(tool_starts[0]["content_block"]["name"], "alpha");
        assert_eq!(tool_starts[1]["content_block"]["name"], "beta");
    }

    #[test]
    fn preserves_mixed_user_text_and_tool_result_block_order() {
        let req = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 32,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                        {"type": "text", "text": "after"}
                    ]
                }]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].role, ChatRole::User);
        assert_eq!(req.messages[0].content, "before");
        assert_eq!(req.messages[1].role, ChatRole::Tool);
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("t1"));
        assert_eq!(req.messages[1].content, "ok");
        assert_eq!(req.messages[2].role, ChatRole::User);
        assert_eq!(req.messages[2].content, "after");
    }

    #[test]
    fn anthropic_image_blocks_do_not_insert_extra_newlines_around_sentinels() {
        let req = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 32,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look:"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                        {"type": "text", "text": "and"},
                        {"type": "text", "text": "describe"}
                    ]
                }]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req.images.len(), 1);
        let marker = crate::vision::format_image_sentinel(&req.image_sentinel_prefix, 0);
        assert_eq!(req.messages.len(), 1);
        assert_eq!(
            req.messages[0].content,
            format!("Look:{marker}and\ndescribe"),
            "newlines must only separate adjacent text blocks, never surround image sentinels"
        );

        // Empty text block before tool_result does NOT inject an empty User turn, and still
        // resets prev_was_text so subsequent text never gains a spurious leading newline.
        let req2 = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 32,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                        {"type": "text", "text": "after"}
                    ]
                }]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req2.messages.len(), 2);
        assert_eq!(req2.messages[0].role, ChatRole::Tool);
        assert_eq!(req2.messages[0].content, "ok");
        assert_eq!(req2.messages[1].role, ChatRole::User);
        assert_eq!(req2.messages[1].content, "after");

        // Trailing empty text block after tool_result also does not inject an empty User turn.
        let req3 = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 32,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                        {"type": "text", "text": ""}
                    ]
                }]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req3.messages.len(), 1);
        assert_eq!(req3.messages[0].role, ChatRole::Tool);

        // Consecutive empty text blocks before AND after tool_result must NOT accumulate "\n"
        // separators into spurious User turns.
        let req4 = parse_anthropic_messages_request(
            r#"{
                "max_tokens": 32,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "text", "text": ""},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                        {"type": "text", "text": ""},
                        {"type": "text", "text": ""}
                    ]
                }]
            }"#,
            "m",
            MaxTokensRequirement::Required,
        )
        .unwrap();
        assert_eq!(req4.messages.len(), 1);
        assert_eq!(req4.messages[0].role, ChatRole::Tool);
        assert_eq!(req4.messages[0].content, "ok");
    }
}
