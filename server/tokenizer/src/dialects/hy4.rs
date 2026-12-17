//! `Hy4ChatTemplate` matching `Hy4-Flash-NVFP4/chat_template.jinja`.

use crate::dialects::{
    ChatDialect, ChatMessage, ChatRole, ChatTemplateOptions, ReasoningEffort, ToolCall,
};
use crate::json::{parse_json, push_json_escaped, push_json_value, JsonValue};

pub const HY_START_TOKEN: &str = "<｜hy_start:opensource｜>";
pub const HY_MIDDLE_TOKEN: &str = "<｜hy_middle:opensource｜>";
pub const HY_END_TOKEN: &str = "<｜hy_end:opensource｜>";
pub const THINK_BEGIN_TOKEN: &str = "<think:opensource>";
pub const THINK_END_TOKEN: &str = "</think:opensource>";
pub const REASONING_MODE_TOKEN: &str = "<｜reasoning_mode:opensource｜>";
pub const TOOL_CALLS_BEGIN_TOKEN: &str = "<tool_calls:opensource>";
pub const TOOL_CALLS_END_TOKEN: &str = "</tool_calls:opensource>";
pub const TOOL_CALL_BEGIN_TOKEN: &str = "<tool_call:opensource>";
pub const TOOL_CALL_END_TOKEN: &str = "</tool_call:opensource>";
pub const ARG_KEY_BEGIN_TOKEN: &str = "<arg_key:opensource>";
pub const ARG_KEY_END_TOKEN: &str = "</arg_key:opensource>";
pub const ARG_VALUE_BEGIN_TOKEN: &str = "<arg_value:opensource>";
pub const ARG_VALUE_END_TOKEN: &str = "</arg_value:opensource>";
pub const TOOL_RESPONSE_BEGIN_TOKEN: &str = "<tool_response:opensource>";
pub const TOOL_RESPONSE_END_TOKEN: &str = "</tool_response:opensource>";

fn push_tool_to_json(out: &mut String, tool_obj: &JsonValue) {
    let inner = tool_obj.get("function").unwrap_or(tool_obj);
    let Some(entries) = inner.as_object() else {
        push_json_value(out, inner);
        return;
    };
    out.push('{');
    let mut first = true;
    for (k, v) in entries {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        push_json_escaped(out, k);
        out.push_str(": ");
        push_json_value(out, v);
    }
    out.push('}');
}

fn push_tools_prompt(out: &mut String, tools: &[JsonValue]) {
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.");
    out.push_str(
        "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    let mut first = true;
    for tool in tools {
        let inner = tool.get("function").unwrap_or(tool);
        if inner.get("defer_loading").and_then(JsonValue::as_bool) == Some(true) {
            continue;
        }
        if !first {
            out.push('\n');
        }
        first = false;
        push_tool_to_json(out, tool);
    }
    out.push_str("\n</tools>\n\n");
    out.push_str("For function call returns, you should first print ");
    out.push_str(TOOL_CALLS_BEGIN_TOKEN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(TOOL_CALL_BEGIN_TOKEN);
    out.push_str("{function-name}");
    out.push_str(ARG_KEY_BEGIN_TOKEN);
    out.push_str("{arg-key-1}");
    out.push_str(ARG_KEY_END_TOKEN);
    out.push_str(ARG_VALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-1}");
    out.push_str(ARG_VALUE_END_TOKEN);
    out.push_str(ARG_KEY_BEGIN_TOKEN);
    out.push_str("{arg-key-2}");
    out.push_str(ARG_KEY_END_TOKEN);
    out.push_str(ARG_VALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-2}");
    out.push_str(ARG_VALUE_END_TOKEN);
    out.push_str("...");
    out.push_str(TOOL_CALL_END_TOKEN);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(TOOL_CALLS_END_TOKEN);
}

fn push_assistant_tool_calls(out: &mut String, tool_calls: &[ToolCall]) {
    out.push_str(TOOL_CALLS_BEGIN_TOKEN);
    for tc in tool_calls {
        out.push_str(TOOL_CALL_BEGIN_TOKEN);
        out.push_str(&tc.name);
        if let Ok(JsonValue::Object(entries)) = parse_json(&tc.arguments) {
            for (k, v) in entries {
                out.push_str(ARG_KEY_BEGIN_TOKEN);
                out.push_str(&k);
                out.push_str(ARG_KEY_END_TOKEN);
                out.push_str(ARG_VALUE_BEGIN_TOKEN);
                match v {
                    JsonValue::String(s) => out.push_str(&s),
                    other => push_json_value(out, &other),
                }
                out.push_str(ARG_VALUE_END_TOKEN);
            }
        }
        out.push_str(TOOL_CALL_END_TOKEN);
    }
    out.push_str(TOOL_CALLS_END_TOKEN);
}

/// Formatter mirroring `Hy4-Flash-NVFP4/chat_template.jinja`.
pub struct Hy4ChatTemplate;

impl Hy4ChatTemplate {
    pub fn format(messages: &[ChatMessage], opts: &ChatTemplateOptions) -> String {
        Self::format_with_tools(messages, &[], opts)
    }

    pub fn format_with_tools(
        messages: &[ChatMessage],
        tools: &[JsonValue],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut out = String::new();
        let has_tools = !tools.is_empty();
        let preserved_thinking = opts.preserved_thinking || has_tools;

        let has_leading_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
        let last_user_index: isize = messages
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == ChatRole::User)
            .map_or(-1, |(i, _)| i as isize);

        if !has_leading_system {
            out.push_str(HY_START_TOKEN);
            out.push_str("system");
            out.push_str(HY_MIDDLE_TOKEN);
            if has_tools {
                push_tools_prompt(&mut out, tools);
            }
            out.push_str(REASONING_MODE_TOKEN);
            out.push_str("reasoning_effort:");
            out.push_str(opts.reasoning_effort.as_str());
            out.push_str(HY_END_TOKEN);
        }

        let mut i = 0usize;
        let mut last_is_assistant = false;
        let mut prev_tool_call_ids: Vec<String> = Vec::new();
        while i < messages.len() {
            let msg = &messages[i];
            match &msg.role {
                ChatRole::System => {
                    out.push_str(HY_START_TOKEN);
                    out.push_str("system");
                    out.push_str(HY_MIDDLE_TOKEN);
                    if i == 0 {
                        if has_tools {
                            push_tools_prompt(&mut out, tools);
                            if !msg.content.is_empty() {
                                out.push_str("\n\n");
                            }
                        }
                        out.push_str(&msg.content);
                        out.push_str(REASONING_MODE_TOKEN);
                        out.push_str("reasoning_effort:");
                        out.push_str(opts.reasoning_effort.as_str());
                    } else {
                        out.push_str(&msg.content);
                    }
                    out.push_str(HY_END_TOKEN);
                    last_is_assistant = false;
                    prev_tool_call_ids.clear();
                    i += 1;
                }
                ChatRole::User => {
                    out.push_str(HY_START_TOKEN);
                    out.push_str("user");
                    out.push_str(HY_MIDDLE_TOKEN);
                    out.push_str(&msg.content);
                    out.push_str(HY_END_TOKEN);
                    last_is_assistant = false;
                    prev_tool_call_ids.clear();
                    i += 1;
                }
                ChatRole::Assistant => {
                    out.push_str(HY_START_TOKEN);
                    out.push_str("assistant");
                    out.push_str(HY_MIDDLE_TOKEN);
                    out.push_str(THINK_BEGIN_TOKEN);
                    let reasoning = msg.reasoning_content.as_deref().unwrap_or("");
                    if opts.reasoning_effort != ReasoningEffort::NoThink
                        && (preserved_thinking || (i as isize) > last_user_index)
                        && !reasoning.is_empty()
                    {
                        out.push_str(reasoning);
                    }
                    out.push_str(THINK_END_TOKEN);
                    out.push_str(&msg.content);
                    if !msg.tool_calls.is_empty() {
                        let all_have_id = msg.tool_calls.iter().all(|tc| !tc.id.is_empty());
                        prev_tool_call_ids = if all_have_id {
                            msg.tool_calls.iter().map(|tc| tc.id.clone()).collect()
                        } else {
                            Vec::new()
                        };
                        push_assistant_tool_calls(&mut out, &msg.tool_calls);
                    } else {
                        prev_tool_call_ids.clear();
                    }
                    out.push_str(HY_END_TOKEN);
                    last_is_assistant = i + 1 == messages.len();
                    i += 1;
                }
                ChatRole::Tool => {
                    let start = i;
                    while i < messages.len() && messages[i].role == ChatRole::Tool {
                        i += 1;
                    }
                    let cluster = &messages[start..i];
                    out.push_str(HY_START_TOKEN);
                    out.push_str("tool");
                    out.push_str(HY_MIDDLE_TOKEN);

                    let mut ordered: Vec<&ChatMessage> = Vec::new();
                    let mut matched =
                        !prev_tool_call_ids.is_empty() && prev_tool_call_ids.len() == cluster.len();
                    if matched {
                        for id in &prev_tool_call_ids {
                            let mut hits = cluster
                                .iter()
                                .filter(|m| m.tool_call_id.as_deref() == Some(id.as_str()));
                            match (hits.next(), hits.next()) {
                                (Some(m), None) => ordered.push(m),
                                _ => {
                                    matched = false;
                                    break;
                                }
                            }
                        }
                    }

                    if matched {
                        for m in ordered {
                            out.push_str(TOOL_RESPONSE_BEGIN_TOKEN);
                            out.push_str(&m.content);
                            out.push_str(TOOL_RESPONSE_END_TOKEN);
                        }
                    } else {
                        for m in cluster {
                            out.push_str(TOOL_RESPONSE_BEGIN_TOKEN);
                            out.push_str(&m.content);
                            out.push_str(TOOL_RESPONSE_END_TOKEN);
                        }
                    }
                    out.push_str(HY_END_TOKEN);
                    last_is_assistant = false;
                    prev_tool_call_ids.clear();
                }
                ChatRole::Other(role) => {
                    out.push_str(HY_START_TOKEN);
                    out.push_str(role);
                    out.push_str(HY_MIDDLE_TOKEN);
                    out.push_str(&msg.content);
                    out.push_str(HY_END_TOKEN);
                    last_is_assistant = false;
                    prev_tool_call_ids.clear();
                    i += 1;
                }
            }
        }

        if opts.add_generation_prompt && !last_is_assistant {
            out.push_str(HY_START_TOKEN);
            out.push_str("assistant");
            out.push_str(HY_MIDDLE_TOKEN);
            out.push_str(THINK_BEGIN_TOKEN);
            if opts.reasoning_effort == ReasoningEffort::NoThink {
                out.push_str(THINK_END_TOKEN);
            }
        }

        out
    }
}

impl ChatDialect for Hy4ChatTemplate {
    fn name(&self) -> &'static str {
        "hy4"
    }

    fn think_tags(&self) -> (&'static str, &'static str) {
        (THINK_BEGIN_TOKEN, THINK_END_TOKEN)
    }

    fn format_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[JsonValue],
        opts: &ChatTemplateOptions,
    ) -> String {
        Self::format_with_tools(messages, tools, opts)
    }
}
