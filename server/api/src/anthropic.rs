//! Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`) DTO parsing,
//! non-streaming JSON formatter, and exact SSE event-stream emitter for Claude Code & Anthropic SDK.

use crate::openai::{
    apply_tool_choice, next_tool_call_id, normalize_tool_definition, parse_dict_tool_arguments,
    parse_optional_max_tokens, parse_response_format, parse_stop_field, resolve_reasoning_effort,
    validate_sampling, ChatDelta, ToolChoice,
};
use loom_ffi::LOOM_PREFIX_BLOCK_TOKENS;
use loom_scheduler::FinishReason;
use loom_tokenizer::json::{json_escape, parse_json, JsonValue};
use loom_tokenizer::{ChatMessage, ChatRole, ReasoningEffort, ResponseFormat, ToolCall};

#[derive(Debug, Clone)]
pub struct AnthropicMessagesRequest {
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
    pub stop_sequences: Vec<String>,
    pub stream: bool,
    pub reasoning_effort: ReasoningEffort,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    pub cache_creation_input_tokens: usize,
    pub cache_read_input_tokens: usize,
    pub output_tokens: usize,
}

impl AnthropicUsage {
    /// Split total prompt tokens into Anthropic's three additive buckets:
    /// `input_tokens + cache_creation_input_tokens + cache_read_input_tokens == prompt_tokens`.
    pub fn from_counts(
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        output_tokens: usize,
        keep_as_prefix: bool,
    ) -> Self {
        let max_cacheable = prompt_tokens.saturating_sub(1);
        let cache_read = cached_prompt_tokens.min(max_cacheable);
        let hashable_blocks_tokens =
            (max_cacheable / LOOM_PREFIX_BLOCK_TOKENS) * LOOM_PREFIX_BLOCK_TOKENS;
        let cache_creation = if keep_as_prefix {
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

    pub fn format_json(self) -> String {
        format!(
            r#"{{"input_tokens":{},"cache_creation_input_tokens":{},"cache_read_input_tokens":{},"output_tokens":{}}}"#,
            self.input_tokens,
            self.cache_creation_input_tokens,
            self.cache_read_input_tokens,
            self.output_tokens
        )
    }
}

fn parse_anthropic_tool_choice(val: Option<&JsonValue>) -> Result<ToolChoice, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(ToolChoice::Auto),
        Some(JsonValue::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "any" | "required" => Ok(ToolChoice::Required),
            other => Err(format!("unsupported tool_choice string '{other}'")),
        },
        Some(obj @ JsonValue::Object(_)) => {
            let kind = obj
                .get("type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| "tool_choice object missing string 'type'".to_string())?;
            match kind {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "any" | "required" => Ok(ToolChoice::Required),
                "tool" | "function" => {
                    let name = obj
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .or_else(|| {
                            obj.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(JsonValue::as_str)
                        })
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            "tool_choice type='tool' missing string 'name'".to_string()
                        })?;
                    Ok(ToolChoice::Function(name.to_string()))
                }
                other => Err(format!("unsupported tool_choice type '{other}'")),
            }
        }
        Some(_) => Err("invalid 'tool_choice' field".to_string()),
    }
}

fn extract_system_prompt(val: Option<&JsonValue>) -> Result<Option<String>, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => {
            if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(s.clone()))
            }
        }
        Some(JsonValue::Array(blocks)) => {
            let mut parts = Vec::new();
            for block in blocks {
                if let Some(s) = block.as_str() {
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                } else if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                    if !t.is_empty() {
                        parts.push(t.to_string());
                    }
                }
            }
            if parts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(parts.join("\n\n")))
            }
        }
        Some(_) => Err("'system' must be a string or an array of text blocks".to_string()),
    }
}

fn extract_tool_result_content(val: Option<&JsonValue>) -> String {
    match val {
        None | Some(JsonValue::Null) => String::new(),
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(blocks)) => {
            let mut parts = Vec::new();
            for b in blocks {
                if let Some(s) = b.as_str() {
                    parts.push(s.to_string());
                } else if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                    parts.push(t.to_string());
                } else {
                    parts.push(b.to_json_string());
                }
            }
            parts.join("\n")
        }
        Some(other) => other.to_json_string(),
    }
}

fn parse_thinking_effort(
    root: &JsonValue,
    response_format: &ResponseFormat,
) -> Result<ReasoningEffort, String> {
    let effort_override = root
        .get("output_config")
        .and_then(|c| c.get("effort"))
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| {
            root.get("reasoning_effort")
                .filter(|v| !matches!(v, JsonValue::Null))
        })
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|kw| kw.get("reasoning_effort"))
                .filter(|v| !matches!(v, JsonValue::Null))
        });

    if let Some(thinking) = root.get("thinking") {
        if let Some(kind) = thinking.get("type").and_then(JsonValue::as_str) {
            match kind {
                "disabled" => return Ok(ReasoningEffort::NoThink),
                "enabled" => {
                    if let Some(budget) = thinking.get("budget_tokens").and_then(JsonValue::as_u64)
                    {
                        return Ok(match budget {
                            0 => ReasoningEffort::NoThink,
                            1..=2048 => ReasoningEffort::Low,
                            2049..=8192 => ReasoningEffort::Medium,
                            8193..=24576 => ReasoningEffort::High,
                            _ => ReasoningEffort::Max,
                        });
                    }
                    // Explicit thinking={"type":"enabled"} keeps thinking ON even if effort is "none".
                    let eff = effort_override.and_then(|v| {
                        v.as_str()
                            .and_then(ReasoningEffort::parse)
                            .or_else(|| v.as_u64().and_then(ReasoningEffort::from_budget))
                    });
                    return Ok(match eff {
                        Some(ReasoningEffort::NoThink) | None => ReasoningEffort::High,
                        Some(other) => other,
                    });
                }
                "adaptive" => {
                    return resolve_reasoning_effort(root, effort_override, &ResponseFormat::Text);
                }
                _ => {}
            }
        }
    }

    resolve_reasoning_effort(root, effort_override, response_format)
}

pub fn parse_anthropic_messages_request(
    body: &str,
    default_model: &str,
) -> Result<AnthropicMessagesRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON: {e}"))?;
    if root.as_object().is_none() {
        return Err("request body must be a JSON object".to_string());
    }

    let model = root
        .get("model")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model)
        .to_string();

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = extract_system_prompt(root.get("system"))? {
        messages.push(ChatMessage::system(sys));
    }

    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing or invalid 'messages' array".to_string())?;
    if raw_msgs.is_empty() {
        return Err("'messages' array must not be empty".to_string());
    }

    for msg in raw_msgs {
        let role_str = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "each message must have a string 'role'".to_string())?;
        let role = ChatRole::parse(role_str);

        match msg.get("content") {
            Some(JsonValue::String(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s.clone(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            Some(JsonValue::Array(blocks)) => {
                if role == ChatRole::Assistant {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        let btype = b.get("type").and_then(JsonValue::as_str).unwrap_or("text");
                        match btype {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "thinking" => {
                                if let Some(th) = b.get("thinking").and_then(JsonValue::as_str) {
                                    if !th.is_empty() {
                                        thinking_parts.push(th.to_string());
                                    }
                                }
                            }
                            "redacted_thinking" => {}
                            "tool_use" => {
                                let name =
                                    b.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
                                        "tool_use block missing string 'name'".to_string()
                                    })?;
                                let id = b
                                    .get("id")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let arguments =
                                    parse_dict_tool_arguments(b.get("input"), "tool_use 'input'")?;
                                tool_calls.push(ToolCall {
                                    id,
                                    name: name.to_string(),
                                    arguments,
                                });
                            }
                            _ => {
                                if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    let reasoning_content = if thinking_parts.is_empty() {
                        None
                    } else {
                        Some(thinking_parts.join("\n"))
                    };
                    messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: text_parts.join("\n"),
                        reasoning_content,
                        tool_calls,
                        tool_call_id: None,
                    });
                } else {
                    // User (or other) message may contain tool_result blocks and/or text blocks.
                    let mut tool_msgs = Vec::new();
                    let mut text_parts = Vec::new();
                    for b in blocks {
                        if let Some(s) = b.as_str() {
                            text_parts.push(s.to_string());
                            continue;
                        }
                        let btype = b.get("type").and_then(JsonValue::as_str).unwrap_or("text");
                        match btype {
                            "tool_result" => {
                                let tool_use_id = b
                                    .get("tool_use_id")
                                    .and_then(JsonValue::as_str)
                                    .map(str::to_string);
                                let is_error = b
                                    .get("is_error")
                                    .and_then(JsonValue::as_bool)
                                    .unwrap_or(false);
                                let raw_content = extract_tool_result_content(b.get("content"));
                                let content = if is_error {
                                    if raw_content.is_empty() {
                                        "[Tool Error]".to_string()
                                    } else {
                                        format!("[Tool Error] {raw_content}")
                                    }
                                } else {
                                    raw_content
                                };
                                tool_msgs.push(ChatMessage {
                                    role: ChatRole::Tool,
                                    content,
                                    reasoning_content: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: tool_use_id,
                                });
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            _ => {
                                if let Some(t) = b.get("text").and_then(JsonValue::as_str) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    let had_tool_results = !tool_msgs.is_empty();
                    messages.extend(tool_msgs);
                    if !text_parts.is_empty() || !had_tool_results {
                        messages.push(ChatMessage {
                            role,
                            content: text_parts.join("\n"),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        });
                    }
                }
            }
            None | Some(JsonValue::Null) => {
                messages.push(ChatMessage {
                    role,
                    content: String::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            Some(_) => {
                return Err("message 'content' must be a string or an array of blocks".to_string())
            }
        }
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
    let tool_choice = parse_anthropic_tool_choice(root.get("tool_choice"))?;
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    let max_tokens = parse_optional_max_tokens(root.get("max_tokens"), "max_tokens")?;
    let sampling = validate_sampling(&root)?;
    let stop_val = root.get("stop_sequences").or_else(|| root.get("stop"));
    let stop_sequences = parse_stop_field(stop_val)?;
    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let format_val = root.get("output_config").and_then(|c| c.get("format"));
    let response_format = parse_response_format(format_val)?;
    let reasoning_effort = parse_thinking_effort(&root, &response_format)?;
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(AnthropicMessagesRequest {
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
        stop_sequences,
        stream,
        reasoning_effort,
        response_format,
        allow_thinking_prefix,
    })
}

pub fn anthropic_tool_use_id(raw_id: &str) -> String {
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

fn tool_input_json_object(raw_args: &str) -> String {
    match parse_json(raw_args) {
        Ok(val @ JsonValue::Object(_)) => val.to_json_string(),
        _ => "{}".to_string(),
    }
}

pub fn anthropic_stop_reason(
    finish_reason: FinishReason,
    has_tool_calls: bool,
    matched_stop: Option<&str>,
) -> (&'static str, Option<&str>) {
    if matches!(finish_reason, FinishReason::Error | FinishReason::Cancelled) {
        ("error", None)
    } else if has_tool_calls && finish_reason == FinishReason::Stop {
        ("tool_use", None)
    } else if finish_reason == FinishReason::Length {
        ("max_tokens", None)
    } else if let Some(s) = matched_stop {
        ("stop_sequence", Some(s))
    } else {
        ("end_turn", None)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_anthropic_message_response(
    msg_id: &str,
    model: &str,
    reasoning_content: &str,
    content: &str,
    tool_calls: &[ToolCall],
    stop_reason: &str,
    stop_sequence: Option<&str>,
    usage: AnthropicUsage,
) -> String {
    let mut blocks = Vec::new();
    if !reasoning_content.is_empty() {
        blocks.push(format!(
            r#"{{"type":"thinking","thinking":{},"signature":""}}"#,
            json_escape(reasoning_content)
        ));
    }
    if !content.is_empty() || (reasoning_content.is_empty() && tool_calls.is_empty()) {
        blocks.push(format!(
            r#"{{"type":"text","text":{}}}"#,
            json_escape(content)
        ));
    }
    for tc in tool_calls {
        let id = anthropic_tool_use_id(&tc.id);
        let input_obj = tool_input_json_object(&tc.arguments);
        blocks.push(format!(
            r#"{{"type":"tool_use","id":{},"name":{},"input":{}}}"#,
            json_escape(&id),
            json_escape(&tc.name),
            input_obj
        ));
    }

    let stop_seq_json = match stop_sequence {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    };

    format!(
        r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[{}],"stop_reason":{},"stop_sequence":{},"usage":{}}}"#,
        json_escape(msg_id),
        json_escape(model),
        blocks.join(","),
        json_escape(stop_reason),
        stop_seq_json,
        usage.format_json()
    )
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
}

/// Pure, socket-free Anthropic Messages SSE state machine emitting exact
/// `(event_name, json_data)` frames (`message_start`, `content_block_start`,
/// `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`).
pub struct AnthropicSseEmitter {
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
        vec![(
            "message_start",
            format!(
                r#"{{"type":"message_start","message":{{"id":{},"type":"message","role":"assistant","model":{},"content":[],"stop_reason":null,"stop_sequence":null,"usage":{}}}}}"#,
                json_escape(&self.msg_id),
                json_escape(&self.model),
                start_usage.format_json()
            ),
        )]
    }

    fn close_active(&mut self, out: &mut Vec<(&'static str, String)>) {
        let Some((idx, kind)) = self.active.take() else {
            return;
        };
        if kind == ActiveBlockKind::Thinking {
            out.push((
                "content_block_delta",
                format!(
                    r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"signature_delta","signature":""}}}}"#
                ),
            ));
        }
        out.push((
            "content_block_stop",
            format!(r#"{{"type":"content_block_stop","index":{idx}}}"#),
        ));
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
        let block = match kind {
            ActiveBlockKind::Thinking => r#"{"type":"thinking","thinking":""}"#,
            ActiveBlockKind::Text => r#"{"type":"text","text":""}"#,
        };
        out.push((
            "content_block_start",
            format!(r#"{{"type":"content_block_start","index":{i},"content_block":{block}}}"#),
        ));
        self.active = Some((i, kind));
        i
    }

    pub fn push_delta(&mut self, delta: ChatDelta) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        match delta {
            ChatDelta::Reasoning(r) if !r.is_empty() => {
                let idx = self.ensure_block(ActiveBlockKind::Thinking, &mut out);
                out.push(("content_block_delta", format!(
                    r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"thinking_delta","thinking":{}}}}}"#,
                    json_escape(&r)
                )));
            }
            ChatDelta::Content(c) if !c.is_empty() => {
                let idx = self.ensure_block(ActiveBlockKind::Text, &mut out);
                out.push(("content_block_delta", format!(
                    r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"text_delta","text":{}}}}}"#,
                    json_escape(&c)
                )));
            }
            ChatDelta::Reasoning(_) | ChatDelta::Content(_) => {}
            ChatDelta::ToolCall { call, .. } => {
                self.close_active(&mut out);
                let idx = self.next_block_index;
                self.next_block_index += 1;
                let toolu_id = anthropic_tool_use_id(&call.id);
                let input_obj = tool_input_json_object(&call.arguments);
                out.push(("content_block_start", format!(
                    r#"{{"type":"content_block_start","index":{idx},"content_block":{{"type":"tool_use","id":{},"name":{},"input":{{}}}}}}"#,
                    json_escape(&toolu_id), json_escape(&call.name)
                )));
                out.push(("content_block_delta", format!(
                    r#"{{"type":"content_block_delta","index":{idx},"delta":{{"type":"input_json_delta","partial_json":{}}}}}"#,
                    json_escape(&input_obj)
                )));
                out.push((
                    "content_block_stop",
                    format!(r#"{{"type":"content_block_stop","index":{idx}}}"#),
                ));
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
        let stop_seq_json = match stop_sequence {
            Some(s) => json_escape(s),
            None => "null".to_string(),
        };
        out.push((
            "message_delta",
            format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":{},"stop_sequence":{}}},"usage":{}}}"#,
                json_escape(stop_reason),
                stop_seq_json,
                usage.format_json()
            ),
        ));
        out.push(("message_stop", r#"{"type":"message_stop"}"#.to_string()));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatStreamParser;

    #[test]
    fn parses_claude_code_messages_with_system_blocks_tools_tool_use_and_tool_result() {
        let body = r#"{
            "model": "Hy4-Flash-NVFP4",
            "max_tokens": 4096,
            "system": [
                {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Follow instructions carefully."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 10000},
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            ],
            "tool_choice": {"type": "auto"},
            "stop_sequences": ["\nHuman:"],
            "messages": [
                {"role": "user", "content": "Inspect Cargo.toml"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let's read Cargo.toml", "signature": "sig"},
                        {"type": "text", "text": "Reading Cargo.toml."},
                        {"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"path": "Cargo.toml", "limit": 20}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "[workspace]"}]},
                        {"type": "text", "text": "Now summarize it."}
                    ]
                }
            ]
        }"#;

        let req = parse_anthropic_messages_request(body, "fallback").unwrap();
        assert_eq!(req.model, "Hy4-Flash-NVFP4");
        assert_eq!(req.max_tokens, 4096);
        assert_eq!(req.reasoning_effort, ReasoningEffort::High);
        assert_eq!(req.stop_sequences, vec!["\nHuman:".to_string()]);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(
            req.tools[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str),
            Some("Read")
        );
        assert!(req.tools[0]
            .get("function")
            .and_then(|f| f.get("parameters"))
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get("path"))
            .is_some());

        // System + User + Assistant(thinking+text+tool_use) + Tool(tool_result) + User(trailing text)
        assert_eq!(req.messages.len(), 5);
        assert_eq!(req.messages[0].role, ChatRole::System);
        assert_eq!(
            req.messages[0].content,
            "You are Claude Code.\n\nFollow instructions carefully."
        );
        assert_eq!(req.messages[2].role, ChatRole::Assistant);
        assert_eq!(
            req.messages[2].reasoning_content.as_deref(),
            Some("Let's read Cargo.toml")
        );
        assert_eq!(req.messages[2].tool_calls.len(), 1);
        assert_eq!(req.messages[2].tool_calls[0].id, "toolu_01");
        assert_eq!(req.messages[3].role, ChatRole::Tool);
        assert_eq!(req.messages[3].tool_call_id.as_deref(), Some("toolu_01"));
        assert_eq!(req.messages[3].content, "[workspace]");
        assert_eq!(req.messages[4].role, ChatRole::User);
        assert_eq!(req.messages[4].content, "Now summarize it.");
    }

    #[test]
    fn computes_additive_anthropic_cache_usage_without_double_counting() {
        // Cold miss: 100 prompt tokens -> 6 full 16-token blocks (96) written to prefix cache, 4 uncached
        let cold = AnthropicUsage::from_counts(100, 0, 20, true);
        assert_eq!(cold.cache_read_input_tokens, 0);
        assert_eq!(cold.cache_creation_input_tokens, 96);
        assert_eq!(cold.input_tokens, 4);
        assert_eq!(
            cold.input_tokens + cold.cache_creation_input_tokens + cold.cache_read_input_tokens,
            100
        );

        // Warm partial hit: 100 prompt tokens, 64 read from cache -> 32 created, 4 uncached
        let warm = AnthropicUsage::from_counts(100, 64, 15, true);
        assert_eq!(warm.cache_read_input_tokens, 64);
        assert_eq!(warm.cache_creation_input_tokens, 32);
        assert_eq!(warm.input_tokens, 4);
        assert_eq!(
            warm.input_tokens + warm.cache_creation_input_tokens + warm.cache_read_input_tokens,
            100
        );

        // Full prefix hit: 100 prompt tokens, 96 cached -> 0 created, 4 uncached
        let full = AnthropicUsage::from_counts(100, 96, 10, true);
        assert_eq!(full.cache_read_input_tokens, 96);
        assert_eq!(full.cache_creation_input_tokens, 0);
        assert_eq!(full.input_tokens, 4);
        assert_eq!(
            full.input_tokens + full.cache_creation_input_tokens + full.cache_read_input_tokens,
            100
        );
    }

    #[test]
    fn emits_exact_anthropic_sse_events_for_thinking_text_and_tool_use() {
        let req = parse_anthropic_messages_request(
            r#"{
                "messages": [{"role": "user", "content": "Read lib.rs"}],
                "tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
                "stream": true
            }"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();

        let mut parser = ChatStreamParser::new(req.reasoning_effort, &req.tools);
        let mut emitter = AnthropicSseEmitter::new("msg_7".to_string(), req.model.clone());
        let init_usage = AnthropicUsage::from_counts(120, 96, 0, true);
        let mut frames = emitter.start(init_usage);

        let stream = "Check file</think>Sure.<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">lib.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for ch in stream.chars() {
            for delta in parser.push(&ch.to_string()) {
                frames.extend(emitter.push_delta(delta));
            }
        }
        for delta in parser.finish() {
            frames.extend(emitter.push_delta(delta));
        }
        let (stop_reason, stop_seq) =
            anthropic_stop_reason(FinishReason::Stop, parser.has_tool_calls(), None);
        assert_eq!(stop_reason, "tool_use");
        let final_usage = AnthropicUsage::from_counts(120, 96, 25, true);
        frames.extend(emitter.finish(stop_reason, stop_seq, final_usage));

        let names: Vec<&str> = frames.iter().map(|(n, _)| *n).collect();
        assert_eq!(names[0], "message_start");
        assert!(names.contains(&"content_block_start"));
        assert!(names.contains(&"content_block_delta"));
        assert!(names.contains(&"content_block_stop"));
        assert_eq!(names[names.len() - 2], "message_delta");
        assert_eq!(names[names.len() - 1], "message_stop");

        // Verify every frame is valid JSON and check block types & cache usage
        let mut saw_thinking = false;
        let mut saw_text = false;
        let mut saw_tool_use = false;
        let mut saw_input_json = false;
        for (ev, data) in &frames {
            let v = parse_json(data).expect("valid Anthropic SSE JSON");
            assert_eq!(v.get("type").and_then(JsonValue::as_str), Some(*ev));
            if *ev == "message_start" {
                let u = v.get("message").and_then(|m| m.get("usage")).unwrap();
                assert_eq!(
                    u.get("cache_read_input_tokens").and_then(JsonValue::as_u64),
                    Some(96)
                );
                assert_eq!(
                    u.get("cache_creation_input_tokens")
                        .and_then(JsonValue::as_u64),
                    Some(16)
                );
                assert_eq!(u.get("input_tokens").and_then(JsonValue::as_u64), Some(8));
            }
            if *ev == "content_block_start" {
                match v
                    .get("content_block")
                    .and_then(|b| b.get("type"))
                    .and_then(JsonValue::as_str)
                {
                    Some("thinking") => saw_thinking = true,
                    Some("text") => saw_text = true,
                    Some("tool_use") => saw_tool_use = true,
                    _ => {}
                }
            }
            if *ev == "content_block_delta"
                && v.get("delta")
                    .and_then(|d| d.get("type"))
                    .and_then(JsonValue::as_str)
                    == Some("input_json_delta")
            {
                let pj = v
                    .get("delta")
                    .and_then(|d| d.get("partial_json"))
                    .and_then(JsonValue::as_str)
                    .unwrap();
                let parsed_in = parse_json(pj).unwrap();
                assert_eq!(
                    parsed_in.get("path").and_then(JsonValue::as_str),
                    Some("lib.rs")
                );
                saw_input_json = true;
            }
            if *ev == "message_delta" {
                assert_eq!(
                    v.get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(JsonValue::as_str),
                    Some("tool_use")
                );
                assert_eq!(
                    v.get("usage")
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(JsonValue::as_u64),
                    Some(25)
                );
            }
        }
        assert!(saw_thinking && saw_text && saw_tool_use && saw_input_json);
    }

    #[test]
    fn formats_non_streaming_anthropic_message_with_object_tool_input() {
        let calls = vec![ToolCall {
            id: "call_loom_9".to_string(),
            name: "Read".to_string(),
            arguments: r#"{"path":"main.rs","limit":50}"#.to_string(),
        }];
        let usage = AnthropicUsage::from_counts(80, 64, 18, true);
        let json_str = format_anthropic_message_response(
            "msg_9",
            "Qwen4-35B-A3B-NVFP4",
            "thinking",
            "opening",
            &calls,
            "tool_use",
            None,
            usage,
        );
        let parsed = parse_json(&json_str).unwrap();
        assert_eq!(
            parsed.get("type").and_then(JsonValue::as_str),
            Some("message")
        );
        assert_eq!(
            parsed.get("stop_reason").and_then(JsonValue::as_str),
            Some("tool_use")
        );
        let content = parsed.get("content").and_then(JsonValue::as_array).unwrap();
        assert_eq!(content.len(), 3);
        assert_eq!(
            content[0].get("type").and_then(JsonValue::as_str),
            Some("thinking")
        );
        assert_eq!(
            content[0].get("signature").and_then(JsonValue::as_str),
            Some("")
        );
        assert_eq!(
            content[1].get("type").and_then(JsonValue::as_str),
            Some("text")
        );
        assert_eq!(
            content[2].get("type").and_then(JsonValue::as_str),
            Some("tool_use")
        );
        assert_eq!(
            content[2].get("id").and_then(JsonValue::as_str),
            Some("toolu_loom_9")
        );
        assert_eq!(
            content[2]
                .get("input")
                .and_then(|i| i.get("path"))
                .and_then(JsonValue::as_str),
            Some("main.rs")
        );
    }

    #[test]
    fn handles_disabled_thinking_specific_tool_choice_and_malformed_tool_args() {
        let body = r#"{
            "messages": [{"role": "user", "content": "Run bash"}],
            "thinking": {"type": "disabled"},
            "tools": [
                {"name": "Read", "input_schema": {"type": "object"}},
                {"name": "Bash", "input_schema": {"type": "object"}}
            ],
            "tool_choice": {"type": "tool", "name": "Bash"},
            "max_tokens": 128
        }"#;
        let req = parse_anthropic_messages_request(body, "m").unwrap();
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(
            req.tools[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str),
            Some("Bash")
        );

        // Malformed tool arguments gracefully fall back to `{}` so response JSON stays valid.
        let bad_call = vec![ToolCall {
            id: "toolu_bad".to_string(),
            name: "Bash".to_string(),
            arguments: "{not json".to_string(),
        }];
        let json_str = format_anthropic_message_response(
            "msg_bad",
            "m",
            "",
            "",
            &bad_call,
            "tool_use",
            None,
            AnthropicUsage::from_counts(20, 0, 5, true),
        );
        let parsed = parse_json(&json_str).expect("valid JSON even on malformed model tool args");
        let input = parsed
            .get("content")
            .and_then(JsonValue::as_array)
            .and_then(|arr| arr.first())
            .and_then(|b| b.get("input"))
            .unwrap();
        assert_eq!(input.as_object().map(<[_]>::len), Some(0));
    }

    #[test]
    fn deepseek_v41_1214_anthropic_parallel_dsml_calls_thinking_alias_and_dict_only_input() {
        // 1. Boolean `thinking` alias alongside Anthropic effort/object options
        let req_bool_off = parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":false}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_bool_off.reasoning_effort, ReasoningEffort::NoThink);

        let req_bool_on_override = parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":true,"reasoning_effort":"none"}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_bool_on_override.reasoning_effort, ReasoningEffort::High);
        assert_eq!(
            req_bool_on_override.reasoning_effort.dsv41_budget(),
            Some(75)
        );

        let req_effort_xhigh = parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"output_config":{"effort":"xhigh"}}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_effort_xhigh.reasoning_effort, ReasoningEffort::XHigh);
        assert_eq!(req_effort_xhigh.reasoning_effort.dsv41_budget(), Some(75));

        // Adaptive thinking still respects explicit thinking_mode="chat" and rejects bogus thinking_mode
        let req_adapt_chat = parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"},"thinking_mode":"chat"}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_adapt_chat.reasoning_effort, ReasoningEffort::NoThink);
        assert!(parse_anthropic_messages_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"},"thinking_mode":"bogus"}"#,
            "DeepSeek-V4.1-Flash",
        ).is_err());

        // 2. Dict-only tool_use.input enforcement on incoming messages
        assert!(parse_anthropic_messages_request(
            r#"{"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Read","input":[1,2,3]}]}]}"#,
            "DeepSeek-V4.1-Flash"
        ).is_err());

        // 3. Parallel DSML tool calls -> Anthropic SSE emitter & non-streaming formatter
        let req = parse_anthropic_messages_request(
            r#"{
                "messages": [{"role": "user", "content": "Read both files"}],
                "tools": [{"name": "Read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
                "stream": true
            }"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        let mut parser = ChatStreamParser::new(req.reasoning_effort, &req.tools);
        let mut emitter = AnthropicSseEmitter::new("msg_par".to_string(), req.model.clone());
        let mut frames = emitter.start(AnthropicUsage::from_counts(64, 0, 0, true));
        let mut calls = Vec::new();
        let stream = "Checking two files</think>Reading.<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"Read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"Read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">b.rs</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        for ch in stream.chars() {
            for delta in parser.push(&ch.to_string()) {
                if let ChatDelta::ToolCall { ref call, .. } = delta {
                    calls.push(call.clone());
                }
                frames.extend(emitter.push_delta(delta));
            }
        }
        for delta in parser.finish() {
            if let ChatDelta::ToolCall { ref call, .. } = delta {
                calls.push(call.clone());
            }
            frames.extend(emitter.push_delta(delta));
        }
        let (stop_reason, stop_seq) =
            anthropic_stop_reason(FinishReason::Stop, parser.has_tool_calls(), None);
        assert_eq!(stop_reason, "tool_use");
        frames.extend(emitter.finish(
            stop_reason,
            stop_seq,
            AnthropicUsage::from_counts(64, 0, 20, true),
        ));

        // Expect block indices 0 (thinking), 1 (text), 2 (tool_use a.rs), 3 (tool_use b.rs)
        let mut started_blocks: Vec<(u64, String)> = Vec::new();
        for (ev, data) in &frames {
            let v = parse_json(data).expect("valid Anthropic SSE JSON");
            if *ev == "content_block_start" {
                let idx = v.get("index").and_then(JsonValue::as_u64).unwrap();
                let ty = v
                    .get("content_block")
                    .and_then(|b| b.get("type"))
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string();
                started_blocks.push((idx, ty));
            }
        }
        assert_eq!(
            started_blocks,
            vec![
                (0, "thinking".to_string()),
                (1, "text".to_string()),
                (2, "tool_use".to_string()),
                (3, "tool_use".to_string()),
            ]
        );
        assert_eq!(calls.len(), 2);

        // Non-streaming Anthropic JSON also emits both tool_use blocks with dict inputs
        let non_stream = format_anthropic_message_response(
            "msg_par",
            &req.model,
            "Checking two files",
            "Reading.",
            &calls,
            "tool_use",
            None,
            AnthropicUsage::from_counts(64, 0, 20, true),
        );
        let parsed = parse_json(&non_stream).unwrap();
        let blocks = parsed.get("content").and_then(JsonValue::as_array).unwrap();
        assert_eq!(blocks.len(), 4);
        assert_eq!(
            blocks[2]
                .get("input")
                .and_then(|i| i.get("path"))
                .and_then(JsonValue::as_str),
            Some("a.rs")
        );
        assert_eq!(
            blocks[3]
                .get("input")
                .and_then(|i| i.get("path"))
                .and_then(JsonValue::as_str),
            Some("b.rs")
        );

        // 4. Official `</think>\n\n<｜DSML｜ calls>` with empty prose must NOT open a bogus "\n\n" text block
        let mut p2 = ChatStreamParser::new(req.reasoning_effort, &req.tools);
        let mut e2 = AnthropicSseEmitter::new("msg_par2".to_string(), req.model.clone());
        let mut f2 = e2.start(AnthropicUsage::from_counts(64, 0, 0, true));
        let empty_prose = "Need a.rs and b.rs</think>\n\n<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"Read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"Read\">\n\
<｜DSML｜ parameter name=\"path\" string=\"true\">b.rs</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        for ch in empty_prose.chars() {
            for delta in p2.push(&ch.to_string()) {
                f2.extend(e2.push_delta(delta));
            }
        }
        for delta in p2.finish() {
            f2.extend(e2.push_delta(delta));
        }
        let mut b2: Vec<(u64, String)> = Vec::new();
        for (ev, data) in &f2 {
            let v = parse_json(data).expect("valid Anthropic SSE JSON");
            if *ev == "content_block_start" {
                let idx = v.get("index").and_then(JsonValue::as_u64).unwrap();
                let ty = v
                    .get("content_block")
                    .and_then(|b| b.get("type"))
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string();
                b2.push((idx, ty));
            }
        }
        assert_eq!(
            b2,
            vec![
                (0, "thinking".to_string()),
                (1, "tool_use".to_string()),
                (2, "tool_use".to_string()),
            ]
        );
    }
}
