//! OpenAI Responses API (`/v1/responses`) DTO parsing, non-streaming JSON formatter,
//! and strict monotonic-sequence SSE streaming state machine for Codex CLI & OpenAI Agents SDK.

use crate::openai::{
    apply_tool_choice, extract_message_content, next_tool_call_id, normalize_tool_definition,
    parse_dict_tool_arguments, parse_openai_tool_choice, parse_optional_max_tokens,
    parse_response_format, parse_stop_field, qualify_tool_name, resolve_reasoning_effort,
    validate_sampling, ChatDelta, ToolChoice,
};
use loom_scheduler::FinishReason;
use loom_tokenizer::json::{json_escape, parse_json, JsonValue};
use loom_tokenizer::{ChatMessage, ChatRole, ReasoningEffort, ResponseFormat, ToolCall};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

const MAX_STORED_RESPONSES: usize = 256;

#[derive(Debug, Clone)]
pub struct StoredResponse {
    pub id: String,
    pub response_json: String,
    pub messages: Vec<ChatMessage>,
}

/// Bounded in-memory Responses API store enabling `previous_response_id` multi-turn chaining,
/// `GET /v1/responses/{id}`, and `DELETE /v1/responses/{id}` while respecting `"store": false`.
#[derive(Clone, Default)]
pub struct ResponseStore {
    inner: Arc<Mutex<VecDeque<StoredResponse>>>,
}

impl ResponseStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, entry: StoredResponse) {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.retain(|r| r.id != entry.id);
        if q.len() >= MAX_STORED_RESPONSES {
            q.pop_front();
        }
        q.push_back(entry);
    }

    pub fn get(&self, id: &str) -> Option<StoredResponse> {
        let q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.iter().rev().find(|r| r.id == id).cloned()
    }

    pub fn remove(&self, id: &str) -> bool {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let before = q.len();
        q.retain(|r| r.id != id);
        q.len() < before
    }
}

#[derive(Debug, Clone)]
pub struct ResponsesRequest {
    pub model: String,
    pub instructions: Option<String>,
    pub previous_response_id: Option<String>,
    pub store: bool,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<JsonValue>,
    pub tools_echo_json: String,
    pub custom_tool_names: Vec<String>,
    #[allow(dead_code)]
    pub tool_choice: ToolChoice,
    pub max_output_tokens: usize,
    pub requested_max_output_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub stop: Vec<String>,
    pub stream: bool,
    pub parallel_tool_calls: bool,
    pub reasoning_effort: ReasoningEffort,
    pub reasoning_summary: Option<String>,
    pub response_format: ResponseFormat,
    pub allow_thinking_prefix: bool,
    pub truncation: String,
    pub metadata_json: String,
}

#[derive(Debug, Copy, Clone, Default)]
pub struct ResponsesUsage {
    pub input_tokens: usize,
    pub cached_input_tokens: usize,
    pub output_tokens: usize,
    pub reasoning_tokens: usize,
}

fn extract_tool_output_text(val: Option<&JsonValue>) -> String {
    match val {
        None | Some(JsonValue::Null) => String::new(),
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(_)) => extract_message_content(val),
        Some(other) => other.to_json_string(),
    }
}

fn extract_reasoning_item_text(item: &JsonValue) -> String {
    let mut parts = Vec::new();
    for field in ["content", "summary"] {
        if let Some(arr) = item.get(field).and_then(JsonValue::as_array) {
            for p in arr {
                if let Some(t) = p.get("text").and_then(JsonValue::as_str) {
                    if !t.is_empty() {
                        parts.push(t.to_string());
                    }
                }
            }
            if !parts.is_empty() {
                break;
            }
        }
    }
    parts.join("\n")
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

pub fn parse_responses_request(
    body: &str,
    default_model: &str,
) -> Result<ResponsesRequest, String> {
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

    let instructions = match root.get("instructions") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(_) => return Err("'instructions' must be a string".to_string()),
    };

    let previous_response_id = match root.get("previous_response_id") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(JsonValue::String(_)) => None,
        Some(_) => return Err("'previous_response_id' must be a string".to_string()),
    };

    let store = match root.get("store") {
        None | Some(JsonValue::Null) => true,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return Err("'store' must be a boolean".to_string()),
    };

    let truncation = match root.get("truncation") {
        None | Some(JsonValue::Null) => "disabled".to_string(),
        Some(JsonValue::String(s)) if s == "disabled" || s == "auto" => s.clone(),
        Some(_) => return Err("'truncation' must be 'disabled' or 'auto'".to_string()),
    };

    let metadata_json = match root.get("metadata") {
        None | Some(JsonValue::Null) => "{}".to_string(),
        Some(obj @ JsonValue::Object(_)) => obj.to_json_string(),
        Some(_) => return Err("'metadata' must be a JSON object".to_string()),
    };

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = instructions {
        if !sys.is_empty() {
            messages.push(ChatMessage::system(sys.clone()));
        }
    }

    match root.get("input") {
        Some(JsonValue::String(s)) => {
            if s.is_empty() {
                return Err("'input' string must not be empty".to_string());
            }
            messages.push(ChatMessage::user(s.clone()));
        }
        Some(JsonValue::Array(items)) => {
            if items.is_empty() {
                return Err("'input' array must not be empty".to_string());
            }
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(ChatMessage::user(s));
                    continue;
                }
                let item_type = item
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("message");
                match item_type {
                    "message" => {
                        let role_str =
                            item.get("role")
                                .and_then(JsonValue::as_str)
                                .ok_or_else(|| {
                                    "input message item missing string 'role'".to_string()
                                })?;
                        let content = extract_message_content(item.get("content"));
                        let role = ChatRole::parse(role_str);
                        if role == ChatRole::Assistant {
                            append_to_or_push_assistant(&mut messages, Some(&content), None, None);
                        } else {
                            messages.push(ChatMessage {
                                role,
                                content,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                            });
                        }
                    }
                    "reasoning" => {
                        let rtext = extract_reasoning_item_text(item);
                        append_to_or_push_assistant(&mut messages, None, Some(&rtext), None);
                    }
                    "function_call" | "custom_tool_call" => {
                        let is_custom = item_type == "custom_tool_call";
                        let raw_name = item
                            .get("name")
                            .and_then(JsonValue::as_str)
                            .ok_or_else(|| format!("{item_type} item missing string 'name'"))?;
                        let ns_val = item
                            .get("namespace")
                            .filter(|v| !matches!(v, JsonValue::Null));
                        let name = qualify_tool_name(raw_name, ns_val);
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("")
                            .to_string();
                        let raw_field = if is_custom {
                            item.get("input")
                        } else {
                            item.get("arguments")
                        };
                        let arguments = if is_custom {
                            match raw_field {
                                Some(JsonValue::String(s)) => {
                                    if parse_json(s).ok().is_some_and(|v| v.as_object().is_some()) {
                                        s.clone()
                                    } else {
                                        format!(r#"{{"input":{}}}"#, json_escape(s))
                                    }
                                }
                                Some(obj @ JsonValue::Object(_)) => obj.to_json_string(),
                                _ => "{}".to_string(),
                            }
                        } else {
                            parse_dict_tool_arguments(raw_field, "function_call 'arguments'")?
                        };
                        append_to_or_push_assistant(
                            &mut messages,
                            None,
                            None,
                            Some(ToolCall {
                                id: call_id,
                                name,
                                arguments,
                            }),
                        );
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(JsonValue::as_str)
                            .map(str::to_string);
                        messages.push(ChatMessage {
                            role: ChatRole::Tool,
                            content: extract_tool_output_text(item.get("output")),
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: call_id,
                        });
                    }
                    "item_reference" => {
                        // Stateless server: ignore opaque item references gracefully.
                    }
                    _ => {
                        // Unknown item with a role falls back to message; otherwise ignore safely.
                        if let Some(role_str) = item.get("role").and_then(JsonValue::as_str) {
                            let content = extract_message_content(item.get("content"));
                            messages.push(ChatMessage {
                                role: ChatRole::parse(role_str),
                                content,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                            });
                        }
                    }
                }
            }
        }
        _ => return Err("missing or invalid 'input' field (expected string or array)".to_string()),
    }

    if messages.is_empty() {
        return Err("'input' produced no conversation messages".to_string());
    }

    let tools_echo_json = match root.get("tools") {
        Some(arr @ JsonValue::Array(_)) => arr.to_json_string(),
        _ => "[]".to_string(),
    };
    let mut custom_tool_names: Vec<String> = Vec::new();
    let raw_tools = root
        .get("tools")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter(|t| {
                    // Only normalize function / custom tools that declare a callable name.
                    t.get("function").is_some()
                        || t.get("name").and_then(JsonValue::as_str).is_some()
                })
                .map(|t| {
                    if t.get("type").and_then(JsonValue::as_str) == Some("custom") {
                        if let Some(name) = t.get("name").and_then(JsonValue::as_str) {
                            custom_tool_names.push(name.to_string());
                        }
                    }
                    normalize_tool_definition(t)
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let tool_choice = parse_openai_tool_choice(root.get("tool_choice"))?;
    let tools = apply_tool_choice(raw_tools, &tool_choice)?;

    let (max_tok_val, max_tok_field) = match root.get("max_output_tokens") {
        Some(v) => (Some(v), "max_output_tokens"),
        None => (root.get("max_tokens"), "max_tokens"),
    };
    let max_output_tokens = parse_optional_max_tokens(max_tok_val, max_tok_field)?;
    let requested_max_output_tokens = if max_output_tokens == usize::MAX {
        None
    } else {
        Some(max_output_tokens)
    };

    let sampling = validate_sampling(&root)?;
    let stop = parse_stop_field(root.get("stop"))?;
    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let parallel_tool_calls = root
        .get("parallel_tool_calls")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    let text_format_val = match root.get("text") {
        None | Some(JsonValue::Null) => None,
        Some(obj @ JsonValue::Object(_)) => obj.get("format"),
        Some(_) => return Err("'text' must be a JSON object".to_string()),
    };
    let response_format = parse_response_format(text_format_val)?;

    let effort_val = root
        .get("reasoning")
        .and_then(|r| r.get("effort"))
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
    let reasoning_effort = resolve_reasoning_effort(&root, effort_val, &response_format)?;
    let reasoning_summary = root
        .get("reasoning")
        .and_then(|r| r.get("summary"))
        .and_then(JsonValue::as_str)
        .map(str::to_string);
    let allow_thinking_prefix =
        response_format.is_constrained() && reasoning_effort != ReasoningEffort::NoThink;

    Ok(ResponsesRequest {
        model,
        instructions,
        previous_response_id,
        store,
        messages,
        tools,
        tools_echo_json,
        custom_tool_names,
        tool_choice,
        max_output_tokens,
        requested_max_output_tokens,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        min_p: sampling.min_p,
        repetition_penalty: sampling.repetition_penalty,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        stop,
        stream,
        parallel_tool_calls,
        reasoning_effort,
        reasoning_summary,
        response_format,
        allow_thinking_prefix,
        truncation,
        metadata_json,
    })
}

fn format_usage_json(u: ResponsesUsage) -> String {
    format!(
        r#"{{"input_tokens":{},"input_tokens_details":{{"cached_tokens":{}}},"output_tokens":{},"output_tokens_details":{{"reasoning_tokens":{}}},"total_tokens":{}}}"#,
        u.input_tokens,
        u.cached_input_tokens,
        u.output_tokens,
        u.reasoning_tokens,
        u.input_tokens + u.output_tokens
    )
}

fn format_reasoning_item(id: &str, status: &str, text: &str) -> String {
    if text.is_empty() {
        format!(
            r#"{{"id":{},"type":"reasoning","status":{},"summary":[],"content":[]}}"#,
            json_escape(id),
            json_escape(status)
        )
    } else {
        let esc = json_escape(text);
        format!(
            r#"{{"id":{},"type":"reasoning","status":{},"summary":[{{"type":"summary_text","text":{}}}],"content":[{{"type":"reasoning_text","text":{}}}]}}"#,
            json_escape(id),
            json_escape(status),
            esc,
            esc
        )
    }
}

fn format_message_item(id: &str, status: &str, text: Option<&str>) -> String {
    match text {
        None => format!(
            r#"{{"id":{},"type":"message","status":{},"role":"assistant","content":[]}}"#,
            json_escape(id),
            json_escape(status)
        ),
        Some(t) => format!(
            r#"{{"id":{},"type":"message","status":{},"role":"assistant","content":[{{"type":"output_text","text":{},"annotations":[]}}]}}"#,
            json_escape(id),
            json_escape(status),
            json_escape(t)
        ),
    }
}

fn extract_custom_tool_input(raw_args: &str) -> String {
    if let Ok(JsonValue::Object(entries)) = parse_json(raw_args) {
        if entries.len() == 1 && entries[0].0 == "input" {
            if let JsonValue::String(ref s) = entries[0].1 {
                return s.clone();
            }
        }
    }
    raw_args.to_string()
}

fn format_function_call_item(id: &str, status: &str, call: &ToolCall, args: &str) -> String {
    format!(
        r#"{{"id":{},"type":"function_call","status":{},"call_id":{},"name":{},"arguments":{}}}"#,
        json_escape(id),
        json_escape(status),
        json_escape(&call.id),
        json_escape(&call.name),
        json_escape(args)
    )
}

fn format_custom_tool_call_item(id: &str, status: &str, call: &ToolCall, input: &str) -> String {
    format!(
        r#"{{"id":{},"type":"custom_tool_call","status":{},"call_id":{},"name":{},"input":{}}}"#,
        json_escape(id),
        json_escape(status),
        json_escape(&call.id),
        json_escape(&call.name),
        json_escape(input)
    )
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

fn format_tool_choice_echo(choice: &ToolChoice) -> String {
    match choice {
        ToolChoice::Auto => r#""auto""#.to_string(),
        ToolChoice::None => r#""none""#.to_string(),
        ToolChoice::Required => r#""required""#.to_string(),
        ToolChoice::Function(name) => {
            format!(r#"{{"type":"function","name":{}}}"#, json_escape(name))
        }
        ToolChoice::AllowedTools { required, names } => {
            let mode = if *required { "required" } else { "auto" };
            let items: Vec<String> = names
                .iter()
                .map(|n| format!(r#"{{"type":"function","name":{}}}"#, json_escape(n)))
                .collect();
            format!(
                r#"{{"type":"allowed_tools","mode":{},"tools":[{}]}}"#,
                json_escape(mode),
                items.join(",")
            )
        }
    }
}

fn format_text_config_echo(rf: &ResponseFormat) -> String {
    match rf {
        ResponseFormat::Text => r#"{"format":{"type":"text"}}"#.to_string(),
        ResponseFormat::JsonObject => r#"{"format":{"type":"json_object"}}"#.to_string(),
        ResponseFormat::JsonSchema { name, strict, .. } => format!(
            r#"{{"format":{{"type":"json_schema","name":{},"strict":{}}}}}"#,
            json_escape(name),
            strict
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn format_response_envelope(
    id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    error_json: &str,
    incomplete_details_json: &str,
    instructions: Option<&str>,
    previous_response_id: Option<&str>,
    store: bool,
    truncation: &str,
    metadata_json: &str,
    reasoning_effort: ReasoningEffort,
    reasoning_summary: Option<&str>,
    text_config_json: &str,
    tools_json: &str,
    tool_choice_json: &str,
    max_output_tokens: Option<usize>,
    parallel_tool_calls: bool,
    temperature: f32,
    top_p: f32,
    output_items: &[String],
    usage: Option<ResponsesUsage>,
) -> String {
    let instr_json = match instructions {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    };
    let prev_json = match previous_response_id {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    };
    let summary_json = match reasoning_summary {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    };
    let reasoning_json = format!(
        r#"{{"effort":{},"summary":{}}}"#,
        json_escape(reasoning_effort_str(reasoning_effort)),
        summary_json
    );
    let max_tok_json = match max_output_tokens {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    };
    let usage_json = match usage {
        Some(u) => format_usage_json(u),
        None => "null".to_string(),
    };
    let mut output_arr = String::from("[");
    for (idx, item) in output_items.iter().enumerate() {
        if idx > 0 {
            output_arr.push(',');
        }
        output_arr.push_str(item);
    }
    output_arr.push(']');

    format!(
        r#"{{"id":{},"object":"response","created_at":{},"status":{},"error":{},"incomplete_details":{},"instructions":{},"previous_response_id":{},"store":{},"truncation":{},"metadata":{},"reasoning":{},"text":{},"tools":{},"tool_choice":{},"max_output_tokens":{},"model":{},"output":{},"parallel_tool_calls":{},"temperature":{},"top_p":{},"usage":{}}}"#,
        json_escape(id),
        created_at,
        json_escape(status),
        error_json,
        incomplete_details_json,
        instr_json,
        prev_json,
        store,
        json_escape(truncation),
        metadata_json,
        reasoning_json,
        text_config_json,
        tools_json,
        tool_choice_json,
        max_tok_json,
        json_escape(model),
        output_arr,
        parallel_tool_calls,
        temperature,
        top_p,
        usage_json
    )
}

#[allow(clippy::too_many_arguments)]
pub fn format_responses_response(
    resp_id: &str,
    created_at: u64,
    req: &ResponsesRequest,
    reasoning_content: &str,
    content: &str,
    tool_calls: &[ToolCall],
    finish_reason: FinishReason,
    usage: ResponsesUsage,
) -> String {
    let mut items = Vec::new();
    if !reasoning_content.is_empty() {
        items.push(format_reasoning_item(
            &next_tool_call_id("rs"),
            "completed",
            reasoning_content,
        ));
    }
    if !content.is_empty() || (reasoning_content.is_empty() && tool_calls.is_empty()) {
        items.push(format_message_item(
            &next_tool_call_id("msg"),
            "completed",
            Some(content),
        ));
    }
    for tc in tool_calls {
        if req.custom_tool_names.iter().any(|n| n == &tc.name) {
            let custom_in = extract_custom_tool_input(&tc.arguments);
            items.push(format_custom_tool_call_item(
                &next_tool_call_id("ctc"),
                "completed",
                tc,
                &custom_in,
            ));
        } else {
            items.push(format_function_call_item(
                &next_tool_call_id("fc"),
                "completed",
                tc,
                &tc.arguments,
            ));
        }
    }

    let (status, error_json, incomplete_details) = match finish_reason {
        FinishReason::Length => ("incomplete", "null", r#"{"reason":"max_output_tokens"}"#),
        FinishReason::Cancelled => ("incomplete", "null", r#"{"reason":"cancelled"}"#),
        FinishReason::Error => (
            "failed",
            r#"{"code":"server_error","message":"generation failed"}"#,
            "null",
        ),
        FinishReason::Stop => ("completed", "null", "null"),
    };

    let text_cfg = format_text_config_echo(&req.response_format);
    let tc_echo = format_tool_choice_echo(&req.tool_choice);
    format_response_envelope(
        resp_id,
        created_at,
        &req.model,
        status,
        error_json,
        incomplete_details,
        req.instructions.as_deref(),
        req.previous_response_id.as_deref(),
        req.store,
        &req.truncation,
        &req.metadata_json,
        req.reasoning_effort,
        req.reasoning_summary.as_deref(),
        &text_cfg,
        &req.tools_echo_json,
        &tc_echo,
        req.requested_max_output_tokens,
        req.parallel_tool_calls,
        req.temperature,
        req.top_p,
        &items,
        Some(usage),
    )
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

/// Pure, socket-free OpenAI Responses SSE state machine emitting `(event_name, json_data)` frames
/// with strictly monotonic `sequence_number`.
pub struct ResponsesSseEmitter {
    resp_id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    store: bool,
    truncation: String,
    metadata_json: String,
    reasoning_effort: ReasoningEffort,
    reasoning_summary: Option<String>,
    text_config_json: String,
    tools_echo_json: String,
    tool_choice_json: String,
    custom_tool_names: Vec<String>,
    max_output_tokens: Option<usize>,
    parallel_tool_calls: bool,
    temperature: f32,
    top_p: f32,
    seq_num: u64,
    next_output_index: usize,
    active: Option<ActiveOutputItem>,
    completed_items: Vec<String>,
    reasoning_accum: String,
    text_accum: String,
    tool_calls_accum: Vec<ToolCall>,
    last_response_json: String,
}

impl ResponsesSseEmitter {
    pub fn new(resp_id: String, created_at: u64, req: &ResponsesRequest) -> Self {
        Self {
            resp_id,
            created_at,
            model: req.model.clone(),
            instructions: req.instructions.clone(),
            previous_response_id: req.previous_response_id.clone(),
            store: req.store,
            truncation: req.truncation.clone(),
            metadata_json: req.metadata_json.clone(),
            reasoning_effort: req.reasoning_effort,
            reasoning_summary: req.reasoning_summary.clone(),
            text_config_json: format_text_config_echo(&req.response_format),
            tools_echo_json: req.tools_echo_json.clone(),
            tool_choice_json: format_tool_choice_echo(&req.tool_choice),
            custom_tool_names: req.custom_tool_names.clone(),
            max_output_tokens: req.requested_max_output_tokens,
            parallel_tool_calls: req.parallel_tool_calls,
            temperature: req.temperature,
            top_p: req.top_p,
            seq_num: 0,
            next_output_index: 0,
            active: None,
            completed_items: Vec::new(),
            reasoning_accum: String::new(),
            text_accum: String::new(),
            tool_calls_accum: Vec::new(),
            last_response_json: String::new(),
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

    pub fn final_response_json(&self) -> &str {
        &self.last_response_json
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq_num;
        self.seq_num += 1;
        s
    }

    fn make_envelope(
        &self,
        status: &str,
        error_json: &str,
        incomplete_details_json: &str,
        output_items: &[String],
        usage: Option<ResponsesUsage>,
    ) -> String {
        format_response_envelope(
            &self.resp_id,
            self.created_at,
            &self.model,
            status,
            error_json,
            incomplete_details_json,
            self.instructions.as_deref(),
            self.previous_response_id.as_deref(),
            self.store,
            &self.truncation,
            &self.metadata_json,
            self.reasoning_effort,
            self.reasoning_summary.as_deref(),
            &self.text_config_json,
            &self.tools_echo_json,
            &self.tool_choice_json,
            self.max_output_tokens,
            self.parallel_tool_calls,
            self.temperature,
            self.top_p,
            output_items,
            usage,
        )
    }

    /// Emit `response.created` and `response.in_progress`.
    pub fn start(&mut self) -> Vec<(&'static str, String)> {
        let env = self.make_envelope("in_progress", "null", "null", &[], None);
        let (s0, s1) = (self.next_seq(), self.next_seq());
        vec![
            (
                "response.created",
                format!(r#"{{"type":"response.created","sequence_number":{s0},"response":{env}}}"#),
            ),
            (
                "response.in_progress",
                format!(
                    r#"{{"type":"response.in_progress","sequence_number":{s1},"response":{env}}}"#
                ),
            ),
        ]
    }

    fn close_active(&mut self, out: &mut Vec<(&'static str, String)>) {
        let Some(ActiveOutputItem {
            kind,
            id,
            output_index,
            text,
        }) = self.active.take()
        else {
            return;
        };
        let esc_id = json_escape(&id);
        let esc_text = json_escape(&text);
        match kind {
            ActiveKind::Reasoning => {
                let sum_part = format!(r#"{{"type":"summary_text","text":{esc_text}}}"#);
                let done_item = format_reasoning_item(&id, "completed", &text);
                let (s_std, s_spd, s_rtd, s_oid) = (
                    self.next_seq(),
                    self.next_seq(),
                    self.next_seq(),
                    self.next_seq(),
                );
                out.push(("response.reasoning_summary_text.done", format!(
                    r#"{{"type":"response.reasoning_summary_text.done","sequence_number":{s_std},"item_id":{esc_id},"output_index":{output_index},"summary_index":0,"text":{esc_text}}}"#
                )));
                out.push(("response.reasoning_summary_part.done", format!(
                    r#"{{"type":"response.reasoning_summary_part.done","sequence_number":{s_spd},"item_id":{esc_id},"output_index":{output_index},"summary_index":0,"part":{sum_part}}}"#
                )));
                out.push(("response.reasoning_text.done", format!(
                    r#"{{"type":"response.reasoning_text.done","sequence_number":{s_rtd},"item_id":{esc_id},"output_index":{output_index},"content_index":0,"text":{esc_text}}}"#
                )));
                out.push(("response.output_item.done", format!(
                    r#"{{"type":"response.output_item.done","sequence_number":{s_oid},"output_index":{output_index},"item":{done_item}}}"#
                )));
                self.completed_items.push(done_item);
            }
            ActiveKind::Message => {
                let part_json =
                    format!(r#"{{"type":"output_text","text":{esc_text},"annotations":[]}}"#);
                let done_item = format_message_item(&id, "completed", Some(&text));
                let (s_td, s_pd, s_id) = (self.next_seq(), self.next_seq(), self.next_seq());
                out.push(("response.output_text.done", format!(
                    r#"{{"type":"response.output_text.done","sequence_number":{s_td},"item_id":{esc_id},"output_index":{output_index},"content_index":0,"text":{esc_text}}}"#
                )));
                out.push(("response.content_part.done", format!(
                    r#"{{"type":"response.content_part.done","sequence_number":{s_pd},"item_id":{esc_id},"output_index":{output_index},"content_index":0,"part":{part_json}}}"#
                )));
                out.push(("response.output_item.done", format!(
                    r#"{{"type":"response.output_item.done","sequence_number":{s_id},"output_index":{output_index},"item":{done_item}}}"#
                )));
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
        match kind {
            ActiveKind::Reasoning => self.reasoning_accum.push_str(chunk),
            ActiveKind::Message => self.text_accum.push_str(chunk),
        }
        if !self.active.as_ref().is_some_and(|a| a.kind == kind) {
            self.close_active(out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            match kind {
                ActiveKind::Reasoning => {
                    let id = next_tool_call_id("rs");
                    let esc_id = json_escape(&id);
                    let item = format_reasoning_item(&id, "in_progress", "");
                    let (s_add, s_sp) = (self.next_seq(), self.next_seq());
                    out.push(("response.output_item.added", format!(
                        r#"{{"type":"response.output_item.added","sequence_number":{s_add},"output_index":{output_index},"item":{item}}}"#
                    )));
                    out.push(("response.reasoning_summary_part.added", format!(
                        r#"{{"type":"response.reasoning_summary_part.added","sequence_number":{s_sp},"item_id":{esc_id},"output_index":{output_index},"summary_index":0,"part":{{"type":"summary_text","text":""}}}}"#
                    )));
                    self.active = Some(ActiveOutputItem {
                        kind,
                        id,
                        output_index,
                        text: String::new(),
                    });
                }
                ActiveKind::Message => {
                    let id = next_tool_call_id("msg");
                    let esc_id = json_escape(&id);
                    let item = format_message_item(&id, "in_progress", None);
                    let (s_add, s_part) = (self.next_seq(), self.next_seq());
                    out.push(("response.output_item.added", format!(
                        r#"{{"type":"response.output_item.added","sequence_number":{s_add},"output_index":{output_index},"item":{item}}}"#
                    )));
                    out.push(("response.content_part.added", format!(
                        r#"{{"type":"response.content_part.added","sequence_number":{s_part},"item_id":{esc_id},"output_index":{output_index},"content_index":0,"part":{{"type":"output_text","text":"","annotations":[]}}}}"#
                    )));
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
            let esc_id = json_escape(&id_clone);
            let esc_chunk = json_escape(chunk);
            match kind {
                ActiveKind::Reasoning => {
                    let (s_sd, s_rd) = (self.next_seq(), self.next_seq());
                    out.push(("response.reasoning_summary_text.delta", format!(
                        r#"{{"type":"response.reasoning_summary_text.delta","sequence_number":{s_sd},"item_id":{esc_id},"output_index":{oi},"summary_index":0,"delta":{esc_chunk}}}"#
                    )));
                    out.push(("response.reasoning_text.delta", format!(
                        r#"{{"type":"response.reasoning_text.delta","sequence_number":{s_rd},"item_id":{esc_id},"output_index":{oi},"content_index":0,"delta":{esc_chunk}}}"#
                    )));
                }
                ActiveKind::Message => {
                    let s = self.next_seq();
                    out.push(("response.output_text.delta", format!(
                        r#"{{"type":"response.output_text.delta","sequence_number":{s},"item_id":{esc_id},"output_index":{oi},"content_index":0,"delta":{esc_chunk}}}"#
                    )));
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
                self.close_active(&mut out);
                let is_custom = self.custom_tool_names.iter().any(|n| n == &call.name);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                if is_custom {
                    let id = next_tool_call_id("ctc");
                    let custom_in = extract_custom_tool_input(&call.arguments);
                    let init_item = format_custom_tool_call_item(&id, "in_progress", &call, "");
                    let done_item =
                        format_custom_tool_call_item(&id, "completed", &call, &custom_in);
                    let (s_add, s_delta, s_in_done, s_done) = (
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                    );
                    let (esc_id, esc_in) = (json_escape(&id), json_escape(&custom_in));
                    out.push(("response.output_item.added", format!(
                        r#"{{"type":"response.output_item.added","sequence_number":{s_add},"output_index":{output_index},"item":{init_item}}}"#
                    )));
                    out.push(("response.custom_tool_call_input.delta", format!(
                        r#"{{"type":"response.custom_tool_call_input.delta","sequence_number":{s_delta},"item_id":{esc_id},"output_index":{output_index},"delta":{esc_in}}}"#
                    )));
                    out.push(("response.custom_tool_call_input.done", format!(
                        r#"{{"type":"response.custom_tool_call_input.done","sequence_number":{s_in_done},"item_id":{esc_id},"output_index":{output_index},"input":{esc_in}}}"#
                    )));
                    out.push(("response.output_item.done", format!(
                        r#"{{"type":"response.output_item.done","sequence_number":{s_done},"output_index":{output_index},"item":{done_item}}}"#
                    )));
                    self.completed_items.push(done_item);
                } else {
                    let id = next_tool_call_id("fc");
                    let init_item = format_function_call_item(&id, "in_progress", &call, "");
                    let done_item =
                        format_function_call_item(&id, "completed", &call, &call.arguments);
                    let (s_add, s_delta, s_arg_done, s_done) = (
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                        self.next_seq(),
                    );
                    let (esc_id, esc_name, esc_args) = (
                        json_escape(&id),
                        json_escape(&call.name),
                        json_escape(&call.arguments),
                    );
                    out.push(("response.output_item.added", format!(
                        r#"{{"type":"response.output_item.added","sequence_number":{s_add},"output_index":{output_index},"item":{init_item}}}"#
                    )));
                    out.push(("response.function_call_arguments.delta", format!(
                        r#"{{"type":"response.function_call_arguments.delta","sequence_number":{s_delta},"item_id":{esc_id},"output_index":{output_index},"delta":{esc_args}}}"#
                    )));
                    out.push(("response.function_call_arguments.done", format!(
                        r#"{{"type":"response.function_call_arguments.done","sequence_number":{s_arg_done},"item_id":{esc_id},"output_index":{output_index},"name":{esc_name},"arguments":{esc_args}}}"#
                    )));
                    out.push(("response.output_item.done", format!(
                        r#"{{"type":"response.output_item.done","sequence_number":{s_done},"output_index":{output_index},"item":{done_item}}}"#
                    )));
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
        self.close_active(&mut out);
        let (event_name, status, error_json, incomplete_details) = match finish_reason {
            FinishReason::Length => (
                "response.incomplete",
                "incomplete",
                "null",
                r#"{"reason":"max_output_tokens"}"#,
            ),
            FinishReason::Cancelled => (
                "response.incomplete",
                "incomplete",
                "null",
                r#"{"reason":"cancelled"}"#,
            ),
            FinishReason::Error => (
                "response.failed",
                "failed",
                r#"{"code":"server_error","message":"generation failed"}"#,
                "null",
            ),
            FinishReason::Stop => ("response.completed", "completed", "null", "null"),
        };
        let env = self.make_envelope(
            status,
            error_json,
            incomplete_details,
            &self.completed_items,
            Some(usage),
        );
        self.last_response_json = env.clone();
        let s = self.next_seq();
        out.push((
            event_name,
            format!(
                r#"{{"type":{},"sequence_number":{},"response":{}}}"#,
                json_escape(event_name),
                s,
                env
            ),
        ));
        out
    }

    pub fn failed(&mut self, code: &str, message: &str) -> (&'static str, String) {
        let err_json = format!(
            r#"{{"code":{},"message":{}}}"#,
            json_escape(code),
            json_escape(message)
        );
        let env = self.make_envelope("failed", &err_json, "null", &self.completed_items, None);
        self.last_response_json = env.clone();
        let s = self.next_seq();
        (
            "response.failed",
            format!(r#"{{"type":"response.failed","sequence_number":{s},"response":{env}}}"#),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatStreamParser;

    #[test]
    fn parses_codex_style_responses_request_with_function_calls_and_outputs() {
        let body = r#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "instructions": "You are Codex.",
            "reasoning": {"effort": "high", "summary": "auto"},
            "max_output_tokens": 512,
            "stream": true,
            "store": false,
            "tools": [
                {
                    "type": "function",
                    "name": "shell",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}}
                    }
                }
            ],
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need ls"}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Cargo.toml\nsrc"}
            ]
        }"#;
        let req = parse_responses_request(body, "default-model").unwrap();
        assert_eq!(req.model, "Qwen4-35B-A3B-NVFP4");
        assert_eq!(req.instructions.as_deref(), Some("You are Codex."));
        assert_eq!(req.reasoning_effort, ReasoningEffort::High);
        assert_eq!(req.max_output_tokens, 512);
        assert!(req.stream);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(
            req.tools[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str),
            Some("shell")
        );
        // System + User + Assistant(reasoning + function_call merged!) + Tool
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[0].role, ChatRole::System);
        assert_eq!(req.messages[1].role, ChatRole::User);
        assert_eq!(req.messages[2].role, ChatRole::Assistant);
        assert_eq!(
            req.messages[2].reasoning_content.as_deref(),
            Some("Need ls")
        );
        assert_eq!(req.messages[2].tool_calls.len(), 1);
        assert_eq!(req.messages[2].tool_calls[0].id, "call_1");
        assert_eq!(req.messages[3].role, ChatRole::Tool);
        assert_eq!(req.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(req.messages[3].content, "Cargo.toml\nsrc");
    }

    #[test]
    fn emits_exact_responses_sse_lifecycle_for_reasoning_text_and_tool_call() {
        let req = parse_responses_request(
            r#"{
                "input": "Read Cargo.toml",
                "tools": [{"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}],
                "stream": true
            }"#,
            "Qwen4-35B-A3B-NVFP4",
        )
        .unwrap();

        let mut parser = ChatStreamParser::new(req.reasoning_effort, &req.tools);
        let mut emitter = ResponsesSseEmitter::new("resp_42".to_string(), 1700000000, &req);
        let mut frames = emitter.start();

        let model_out = "Thinking...</think>Opening file.<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        for chunk in model_out.as_bytes().chunks(5) {
            let s = std::str::from_utf8(chunk).unwrap();
            for delta in parser.push(s) {
                frames.extend(emitter.push_delta(delta));
            }
        }
        for delta in parser.finish() {
            frames.extend(emitter.push_delta(delta));
        }
        frames.extend(emitter.finish(
            FinishReason::Stop,
            ResponsesUsage {
                input_tokens: 160,
                cached_input_tokens: 128,
                output_tokens: 30,
                reasoning_tokens: 6,
            },
        ));

        let names: Vec<&str> = frames.iter().map(|(n, _)| *n).collect();
        assert_eq!(names[0], "response.created");
        assert_eq!(names[1], "response.in_progress");
        assert!(names.contains(&"response.output_item.added"));
        assert!(names.contains(&"response.content_part.added"));
        assert!(names.contains(&"response.reasoning_text.delta"));
        assert!(names.contains(&"response.output_text.delta"));
        assert!(names.contains(&"response.function_call_arguments.delta"));
        assert!(names.contains(&"response.output_item.done"));
        assert_eq!(*names.last().unwrap(), "response.completed");

        // Every frame must be valid JSON with strictly monotonic sequence_number 0, 1, 2, ...
        for (expected_seq, (ev_name, data)) in frames.iter().enumerate() {
            let val = parse_json(data).expect("valid SSE JSON");
            assert_eq!(val.get("type").and_then(JsonValue::as_str), Some(*ev_name));
            assert_eq!(
                val.get("sequence_number").and_then(JsonValue::as_u64),
                Some(expected_seq as u64)
            );
        }

        // Verify final response.completed payload carries all 3 output items + cached_tokens usage
        let final_json = parse_json(&frames.last().unwrap().1).unwrap();
        let resp = final_json.get("response").unwrap();
        assert_eq!(
            resp.get("status").and_then(JsonValue::as_str),
            Some("completed")
        );
        let output = resp.get("output").and_then(JsonValue::as_array).unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(
            output[0].get("type").and_then(JsonValue::as_str),
            Some("reasoning")
        );
        assert_eq!(
            output[1].get("type").and_then(JsonValue::as_str),
            Some("message")
        );
        assert_eq!(
            output[2].get("type").and_then(JsonValue::as_str),
            Some("function_call")
        );
        assert_eq!(
            output[2].get("name").and_then(JsonValue::as_str),
            Some("read")
        );
        let usage = resp.get("usage").unwrap();
        assert_eq!(
            usage.get("input_tokens").and_then(JsonValue::as_u64),
            Some(160)
        );
        assert_eq!(
            usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(JsonValue::as_u64),
            Some(128)
        );
    }

    #[test]
    fn formats_non_streaming_responses_with_incomplete_and_completed_status() {
        let req =
            parse_responses_request(r#"{"input":"Hello","max_output_tokens":10}"#, "m").unwrap();
        let resp_str = format_responses_response(
            "resp_1",
            1700000000,
            &req,
            "plan",
            "hello world",
            &[],
            FinishReason::Length,
            ResponsesUsage {
                input_tokens: 48,
                cached_input_tokens: 32,
                output_tokens: 10,
                reasoning_tokens: 2,
            },
        );
        let parsed = parse_json(&resp_str).unwrap();
        assert_eq!(
            parsed.get("object").and_then(JsonValue::as_str),
            Some("response")
        );
        assert_eq!(
            parsed.get("status").and_then(JsonValue::as_str),
            Some("incomplete")
        );
        assert_eq!(
            parsed
                .get("incomplete_details")
                .and_then(|d| d.get("reason"))
                .and_then(JsonValue::as_str),
            Some("max_output_tokens")
        );
        assert_eq!(
            parsed
                .get("usage")
                .and_then(|u| u.get("input_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(JsonValue::as_u64),
            Some(32)
        );
    }

    #[test]
    fn handles_custom_tool_calls_builtin_tools_and_failed_sse_events() {
        let body = r#"{
            "reasoning": {"effort": "none"},
            "tools": [
                {"type": "web_search_preview"},
                {"type": "custom", "name": "apply_patch", "description": "Patch files"}
            ],
            "input": [
                {"role": "user", "content": "Patch foo.rs"},
                {"type": "custom_tool_call", "call_id": "call_patch_1", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
                {"type": "custom_tool_call_output", "call_id": "call_patch_1", "output": "ok"}
            ]
        }"#;
        let req = parse_responses_request(body, "m").unwrap();
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        // Non-callable web_search_preview filtered out; apply_patch preserved
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[1].role, ChatRole::Assistant);
        assert_eq!(req.messages[1].tool_calls[0].name, "apply_patch");
        assert_eq!(req.messages[2].role, ChatRole::Tool);
        assert_eq!(req.messages[2].content, "ok");

        let mut emitter = ResponsesSseEmitter::new("resp_err".to_string(), 1700000000, &req);
        let _ = emitter.start();
        let (ev_name, payload) = emitter.failed("server_error", "engine boom");
        assert_eq!(ev_name, "response.failed");
        let parsed = parse_json(&payload).unwrap();
        assert_eq!(
            parsed
                .get("response")
                .and_then(|r| r.get("status"))
                .and_then(JsonValue::as_str),
            Some("failed")
        );
    }

    #[test]
    fn parses_responses_text_format_json_schema() {
        let body = r#"{
            "input": "Give me a city",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "city",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": { "name": {"type": "string"} },
                        "required": ["name"],
                        "additionalProperties": false
                    }
                }
            }
        }"#;
        let req = parse_responses_request(body, "m").unwrap();
        assert_eq!(req.reasoning_effort, ReasoningEffort::NoThink);
        assert!(!req.allow_thinking_prefix);
        assert!(matches!(
            req.response_format,
            ResponseFormat::JsonSchema { .. }
        ));
    }

    #[test]
    fn emits_codex_reasoning_summary_and_custom_tool_call_sse_and_name_on_fn_done() {
        let req = parse_responses_request(
            r#"{
                "input": "Patch lib.rs",
                "reasoning": {"effort": "high", "summary": "auto"},
                "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                    {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
                ],
                "stream": true
            }"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();

        let mut emitter = ResponsesSseEmitter::new("resp_codex".to_string(), 1700000000, &req);
        let mut frames = emitter.start();
        frames.extend(emitter.push_delta(ChatDelta::Reasoning("Checking diff".to_string())));
        frames.extend(emitter.push_delta(ChatDelta::ToolCall {
            index: 0,
            call: ToolCall {
                id: "call_p1".to_string(),
                name: "apply_patch".to_string(),
                arguments: r#"{"input":"*** Begin Patch\n*** End Patch"}"#.to_string(),
            },
        }));
        frames.extend(emitter.push_delta(ChatDelta::ToolCall {
            index: 1,
            call: ToolCall {
                id: "call_s1".to_string(),
                name: "shell".to_string(),
                arguments: r#"{"cmd":"cargo test"}"#.to_string(),
            },
        }));
        frames.extend(emitter.finish(
            FinishReason::Stop,
            ResponsesUsage {
                input_tokens: 64,
                cached_input_tokens: 32,
                output_tokens: 20,
                reasoning_tokens: 4,
            },
        ));

        let names: Vec<&str> = frames.iter().map(|(n, _)| *n).collect();
        assert!(names.contains(&"response.reasoning_summary_part.added"));
        assert!(names.contains(&"response.reasoning_summary_text.delta"));
        assert!(names.contains(&"response.reasoning_summary_text.done"));
        assert!(names.contains(&"response.reasoning_summary_part.done"));
        assert!(names.contains(&"response.custom_tool_call_input.delta"));
        assert!(names.contains(&"response.custom_tool_call_input.done"));
        assert!(names.contains(&"response.function_call_arguments.done"));

        // Strict monotonic sequence numbers across every event; content_part.{added,done} NEVER emitted for reasoning items
        for (i, (ev, data)) in frames.iter().enumerate() {
            let v = parse_json(data).expect("valid JSON");
            assert_eq!(
                v.get("sequence_number").and_then(JsonValue::as_u64),
                Some(i as u64)
            );
            if *ev == "response.content_part.added" || *ev == "response.content_part.done" {
                assert_ne!(
                    v.get("part")
                        .and_then(|p| p.get("type"))
                        .and_then(JsonValue::as_str),
                    Some("reasoning_text"),
                    "reasoning items must not emit content_part with reasoning_text"
                );
            }
        }
        // Custom tool without explicit parameters exposes an 'input' string parameter to the model
        assert!(req.tools[0]
            .get("function")
            .and_then(|f| f.get("parameters"))
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get("input"))
            .is_some());
        // function_call_arguments.done includes "name": "shell"
        let fn_done = frames
            .iter()
            .find(|(n, _)| *n == "response.function_call_arguments.done")
            .unwrap();
        let fn_done_val = parse_json(&fn_done.1).unwrap();
        assert_eq!(
            fn_done_val.get("name").and_then(JsonValue::as_str),
            Some("shell")
        );

        // Final output items include custom_tool_call with unwrapped string input, and envelope includes tools array
        let final_val = parse_json(&frames.last().unwrap().1).unwrap();
        let resp_obj = final_val.get("response").unwrap();
        assert_eq!(
            resp_obj
                .get("tools")
                .and_then(JsonValue::as_array)
                .map(|a| a.len()),
            Some(2)
        );
        let out = resp_obj
            .get("output")
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(
            out[1].get("type").and_then(JsonValue::as_str),
            Some("custom_tool_call")
        );
        assert_eq!(
            out[1].get("input").and_then(JsonValue::as_str),
            Some("*** Begin Patch\n*** End Patch")
        );
        assert_eq!(
            out[2].get("type").and_then(JsonValue::as_str),
            Some("function_call")
        );
    }

    #[test]
    fn deepseek_v41_1214_responses_parallel_dsml_calls_thinking_alias_and_dict_only_args() {
        let req = parse_responses_request(
            r#"{
                "input": "Check weather in Tokyo and Paris",
                "thinking": true,
                "reasoning": {"effort": "none"},
                "tools": [
                    {"type": "function", "name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
                ],
                "stream": true
            }"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        // Explicit thinking=true overrides reasoning.effort="none" -> High (budget 75)
        assert_eq!(req.reasoning_effort, ReasoningEffort::High);
        assert_eq!(req.reasoning_effort.dsv41_budget(), Some(75));

        let req_off = parse_responses_request(
            r#"{"input": "Hi", "thinking": false}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_off.reasoning_effort, ReasoningEffort::NoThink);

        let req_xhigh = parse_responses_request(
            r#"{"input": "Hi", "reasoning": {"effort": "xhigh"}}"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(req_xhigh.reasoning_effort, ReasoningEffort::XHigh);
        assert_eq!(req_xhigh.reasoning_effort.dsv41_budget(), Some(75));

        // Dict-only function_call arguments validation
        assert!(parse_responses_request(
            r#"{"input":[{"type":"function_call","call_id":"c1","name":"weather","arguments":"[1,2]"}]}"#,
            "DeepSeek-V4.1-Flash"
        ).is_err());

        // Stream parallel DSML tool calls with official `\n\n<｜DSML｜ calls>` delimiter through
        // ChatStreamParser -> ResponsesSseEmitter (must NOT emit a bogus "\n\n" message item!).
        let mut parser = ChatStreamParser::new(req.reasoning_effort, &req.tools);
        let mut emitter = ResponsesSseEmitter::new("resp_par".to_string(), 1700000000, &req);
        let mut frames = emitter.start();
        let stream = "Need both cities</think>\n\n<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"weather\">\n\
<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"weather\">\n\
<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>";
        for ch in stream.chars() {
            for delta in parser.push(&ch.to_string()) {
                frames.extend(emitter.push_delta(delta));
            }
        }
        for delta in parser.finish() {
            frames.extend(emitter.push_delta(delta));
        }
        frames.extend(emitter.finish(
            FinishReason::Stop,
            ResponsesUsage {
                input_tokens: 40,
                cached_input_tokens: 0,
                output_tokens: 24,
                reasoning_tokens: 4,
            },
        ));

        for (seq, (_, data)) in frames.iter().enumerate() {
            let v = parse_json(data).expect("valid Responses SSE JSON");
            assert_eq!(
                v.get("sequence_number").and_then(JsonValue::as_u64),
                Some(seq as u64)
            );
        }
        let completed = parse_json(&frames.last().unwrap().1).unwrap();
        let output = completed
            .get("response")
            .and_then(|r| r.get("output"))
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(output.len(), 3); // reasoning + 2 function_calls
        assert_eq!(
            output[0].get("type").and_then(JsonValue::as_str),
            Some("reasoning")
        );
        assert_eq!(
            output[1].get("type").and_then(JsonValue::as_str),
            Some("function_call")
        );
        assert_eq!(
            output[2].get("type").and_then(JsonValue::as_str),
            Some("function_call")
        );
        let a1 = parse_json(
            output[1]
                .get("arguments")
                .and_then(JsonValue::as_str)
                .unwrap(),
        )
        .unwrap();
        let a2 = parse_json(
            output[2]
                .get("arguments")
                .and_then(JsonValue::as_str)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(a1.get("city").and_then(JsonValue::as_str), Some("Tokyo"));
        assert_eq!(a2.get("city").and_then(JsonValue::as_str), Some("Paris"));

        // Namespaced function_call input item qualifies name with object namespace
        let ns_req = parse_responses_request(
            r#"{
                "input": [
                    {"type": "function_call", "call_id": "c1", "namespace": {"name": "geo"}, "name": "weather", "arguments": "{\"city\":\"Tokyo\"}"}
                ]
            }"#,
            "DeepSeek-V4.1-Flash",
        )
        .unwrap();
        assert_eq!(ns_req.messages[0].tool_calls[0].name, "geo::weather");
    }
}
