//! `DeepSeekV41ChatTemplate` matching official `deepseek-ai/DeepSeek-V4.1-Flash` `chat_template.jinja`.

use crate::dialects::{ChatDialect, ChatMessage, ChatRole, ChatTemplateOptions, ToolCall};
use crate::json::{parse_json, push_json_value, JsonValue};

pub const DSV41_BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const DSV41_EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const DSV41_SYSTEM_TOKEN: &str = "<｜System｜>";
pub const DSV41_USER_TOKEN: &str = "<｜User｜>";
pub const DSV41_ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const DSV41_THINK_BEGIN_TOKEN: &str = "<think>";
pub const DSV41_THINK_END_TOKEN: &str = "</think>";
pub const DSV41_DSML_CALLS_BEGIN: &str = "<｜DSML｜ calls>";
pub const DSV41_DSML_CALLS_END: &str = "</｜DSML｜ calls>";
pub const DSV41_DSML_INVOKE_BEGIN: &str = "<｜DSML｜ invoke";
pub const DSV41_DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
pub const DSV41_DSML_PARAM_BEGIN: &str = "<｜DSML｜ parameter";
pub const DSV41_DSML_PARAM_END: &str = "</｜DSML｜ parameter>";

fn qualify_dsv41_tool_name(name: &str, ns_name: Option<&str>) -> String {
    let Some(ns) = ns_name else {
        return name.to_string();
    };
    if let Some((prefix, bare)) = name.split_once("::") {
        if prefix == ns {
            return format!("{ns}::{bare}");
        }
        return name.to_string();
    }
    format!("{ns}::{name}")
}

fn push_dsv41_tool_schema(out: &mut String, tool: &JsonValue) {
    let inner = tool.get("function").unwrap_or(tool);
    let ns_val = tool
        .get("namespace")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| {
            inner
                .get("namespace")
                .filter(|v| !matches!(v, JsonValue::Null))
        });

    let Some(ns) = ns_val else {
        push_json_value(out, inner);
        return;
    };
    let Some(entries) = inner.as_object() else {
        push_json_value(out, inner);
        return;
    };

    let ns_name = ns
        .as_str()
        .or_else(|| ns.get("name").and_then(JsonValue::as_str));
    let ns_desc = ns
        .as_object()
        .and_then(|_| ns.get("description").and_then(JsonValue::as_str))
        .filter(|d| !d.is_empty());

    let mut rebuilt: Vec<(String, JsonValue)> = Vec::with_capacity(entries.len() + 1);
    let mut saw_desc = false;
    for (k, v) in entries {
        if k == "namespace" {
            continue;
        }
        if k == "name" {
            if let Some(raw_name) = v.as_str() {
                rebuilt.push((
                    k.clone(),
                    JsonValue::String(qualify_dsv41_tool_name(raw_name, ns_name)),
                ));
                continue;
            }
        }
        if k == "description" {
            if let Some(prefix_desc) = ns_desc {
                let existing = v.as_str().unwrap_or("");
                rebuilt.push((
                    k.clone(),
                    JsonValue::String(format!("{prefix_desc}\n{existing}")),
                ));
                saw_desc = true;
                continue;
            }
        }
        rebuilt.push((k.clone(), v.clone()));
    }
    if let Some(prefix_desc) = ns_desc {
        if !saw_desc {
            rebuilt.push((
                "description".to_string(),
                JsonValue::String(format!("{prefix_desc}\n")),
            ));
        }
    }
    push_json_value(out, &JsonValue::Object(rebuilt));
}

fn push_dsv41_tools_prompt(out: &mut String, tools: &[JsonValue]) {
    out.push_str("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (idx, tool) in tools.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        push_dsv41_tool_schema(out, tool);
    }
    out.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

fn push_dsv41_param(out: &mut String, key: &str, val: &JsonValue) {
    let (is_str, rendered) = match val {
        JsonValue::String(s) => (true, s.clone()),
        other => (false, other.to_json_string()),
    };
    out.push_str(DSV41_DSML_PARAM_BEGIN);
    out.push_str(" name=\"");
    out.push_str(key);
    out.push_str("\" string=\"");
    out.push_str(if is_str { "true" } else { "false" });
    out.push_str("\">");
    out.push_str(&rendered);
    out.push_str(DSV41_DSML_PARAM_END);
}

fn push_dsv41_assistant_tool_calls(out: &mut String, tool_calls: &[ToolCall]) {
    out.push_str("\n\n");
    out.push_str(DSV41_DSML_CALLS_BEGIN);
    out.push('\n');
    for (idx, tc) in tool_calls.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(DSV41_DSML_INVOKE_BEGIN);
        out.push_str(" name=\"");
        out.push_str(&tc.name);
        out.push_str("\">\n");
        let trimmed = tc.arguments.trim();
        if !trimmed.is_empty() {
            // Unwrap JSON string (tolerating up to double-encoded OpenAI argument strings)
            // and fall back to {"arguments": value} for non-object values per encoding.py.
            let mut parsed = parse_json(trimmed).ok();
            if let Some(JsonValue::String(inner)) = parsed.as_ref() {
                if let Ok(unwrapped) = parse_json(inner.trim()) {
                    parsed = Some(unwrapped);
                }
            }
            match parsed {
                Some(JsonValue::Object(entries)) => {
                    for (pidx, (k, v)) in entries.iter().enumerate() {
                        if pidx > 0 {
                            out.push('\n');
                        }
                        push_dsv41_param(out, k, v);
                    }
                }
                Some(other) => {
                    push_dsv41_param(out, "arguments", &other);
                }
                None => {
                    push_dsv41_param(out, "arguments", &JsonValue::String(tc.arguments.clone()));
                }
            }
        }
        out.push('\n');
        out.push_str(DSV41_DSML_INVOKE_END);
    }
    out.push('\n');
    out.push_str(DSV41_DSML_CALLS_END);
}

enum Dsv41UserBlock {
    Text(String),
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

enum Dsv41NormMsg {
    System {
        content: String,
        attach_tools: bool,
    },
    User {
        blocks: Vec<Dsv41UserBlock>,
    },
    Assistant {
        content: String,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
}

/// Formatter mirroring official `deepseek-ai/DeepSeek-V4.1-Flash` `chat_template.jinja`.
pub struct DeepSeekV41ChatTemplate;

impl DeepSeekV41ChatTemplate {
    pub fn format(messages: &[ChatMessage], opts: &ChatTemplateOptions) -> String {
        Self::format_with_tools(messages, &[], opts)
    }

    pub fn format_with_tools(
        messages: &[ChatMessage],
        tools: &[JsonValue],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut norm: Vec<Dsv41NormMsg> = Vec::with_capacity(messages.len() + 1);
        for msg in messages {
            match &msg.role {
                ChatRole::Tool => {
                    let tb = Dsv41UserBlock::ToolResult {
                        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                        content: msg.content.clone(),
                    };
                    if let Some(Dsv41NormMsg::User { blocks }) = norm.last_mut() {
                        blocks.push(tb);
                    } else {
                        norm.push(Dsv41NormMsg::User { blocks: vec![tb] });
                    }
                }
                ChatRole::User => {
                    let tb = Dsv41UserBlock::Text(msg.content.clone());
                    if let Some(Dsv41NormMsg::User { blocks }) = norm.last_mut() {
                        blocks.push(tb);
                    } else {
                        norm.push(Dsv41NormMsg::User { blocks: vec![tb] });
                    }
                }
                ChatRole::System => {
                    norm.push(Dsv41NormMsg::System {
                        content: msg.content.clone(),
                        attach_tools: false,
                    });
                }
                ChatRole::Assistant => {
                    norm.push(Dsv41NormMsg::Assistant {
                        content: msg.content.clone(),
                        reasoning_content: msg.reasoning_content.clone(),
                        tool_calls: msg.tool_calls.clone(),
                    });
                }
                ChatRole::Other(_) => {
                    let tb = Dsv41UserBlock::Text(msg.content.clone());
                    if let Some(Dsv41NormMsg::User { blocks }) = norm.last_mut() {
                        blocks.push(tb);
                    } else {
                        norm.push(Dsv41NormMsg::User { blocks: vec![tb] });
                    }
                }
            }
        }

        let has_tools = !tools.is_empty();
        if has_tools {
            if let Some(Dsv41NormMsg::System { attach_tools, .. }) = norm.first_mut() {
                *attach_tools = true;
            } else {
                norm.insert(
                    0,
                    Dsv41NormMsg::System {
                        content: String::new(),
                        attach_tools: true,
                    },
                );
            }
        }

        let mut prev_tc_ids: Vec<String> = Vec::new();
        for m in &mut norm {
            match m {
                Dsv41NormMsg::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                    prev_tc_ids = tool_calls.iter().map(|tc| tc.id.clone()).collect();
                }
                Dsv41NormMsg::User { blocks } if !prev_tc_ids.is_empty() => {
                    let tr_count = blocks
                        .iter()
                        .filter(|b| matches!(b, Dsv41UserBlock::ToolResult { .. }))
                        .count();
                    if tr_count > 1 {
                        let mut tr_items: Vec<(usize, String, String)> =
                            Vec::with_capacity(tr_count);
                        for b in blocks.iter() {
                            if let Dsv41UserBlock::ToolResult {
                                tool_use_id,
                                content,
                            } = b
                            {
                                let order = prev_tc_ids
                                    .iter()
                                    .position(|id| !id.is_empty() && id == tool_use_id)
                                    .unwrap_or(0);
                                tr_items.push((order, tool_use_id.clone(), content.clone()));
                            }
                        }
                        tr_items.sort_by_key(|(ord, _, _)| *ord);
                        let mut tr_iter = tr_items.into_iter();
                        for b in blocks.iter_mut() {
                            if matches!(b, Dsv41UserBlock::ToolResult { .. }) {
                                if let Some((_, id, content)) = tr_iter.next() {
                                    *b = Dsv41UserBlock::ToolResult {
                                        tool_use_id: id,
                                        content,
                                    };
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Mid-conversation system messages count as user turns; user messages holding only
        // tool results do NOT start a new turn, preserving current-turn reasoning under drop_thinking.
        let mut last_user: isize = -1;
        for (idx, m) in norm.iter().enumerate() {
            let starts_turn = match m {
                Dsv41NormMsg::System { .. } => idx > 0,
                Dsv41NormMsg::User { blocks } => {
                    blocks.is_empty() || blocks.iter().any(|b| matches!(b, Dsv41UserBlock::Text(_)))
                }
                Dsv41NormMsg::Assistant { .. } => false,
            };
            if starts_turn {
                last_user = idx as isize;
            }
        }
        let effective_drop = !opts.preserved_thinking && !has_tools;
        let budget_opt = opts.reasoning_effort.dsv41_budget();
        let thinking = budget_opt.is_some();

        let mut out = String::new();
        out.push_str(DSV41_BOS_TOKEN);

        for (idx, m) in norm.iter().enumerate() {
            if idx == 0 {
                if thinking || matches!(m, Dsv41NormMsg::System { .. }) {
                    out.push_str(DSV41_SYSTEM_TOKEN);
                }
                if let Some(budget) = budget_opt {
                    out.push_str(&format!(
                        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                    ));
                }
            }

            match m {
                Dsv41NormMsg::System {
                    content,
                    attach_tools,
                } => {
                    if idx > 0 {
                        out.push_str(DSV41_SYSTEM_TOKEN);
                    }
                    out.push_str(content);
                    if *attach_tools {
                        out.push_str("\n\n");
                        push_dsv41_tools_prompt(&mut out, tools);
                    }
                }
                Dsv41NormMsg::User { blocks } => {
                    out.push_str(DSV41_USER_TOKEN);
                    for (bidx, b) in blocks.iter().enumerate() {
                        if bidx > 0 {
                            out.push_str("\n\n");
                        }
                        match b {
                            Dsv41UserBlock::Text(t) => out.push_str(t),
                            Dsv41UserBlock::ToolResult { content, .. } => {
                                out.push_str("<tool_result>");
                                out.push_str(content);
                                out.push_str("</tool_result>");
                            }
                        }
                    }
                }
                Dsv41NormMsg::Assistant {
                    content,
                    reasoning_content,
                    tool_calls,
                } => {
                    if thinking && (!effective_drop || (idx as isize) > last_user) {
                        if let Some(rc) = reasoning_content.as_deref() {
                            out.push_str(rc);
                        }
                        out.push_str(DSV41_THINK_END_TOKEN);
                    }
                    out.push_str(content);
                    if !tool_calls.is_empty() {
                        push_dsv41_assistant_tool_calls(&mut out, tool_calls);
                    }
                    out.push_str(DSV41_EOS_TOKEN);
                }
            }

            let is_last = idx + 1 == norm.len();
            let next_is_assistant =
                !is_last && matches!(norm[idx + 1], Dsv41NormMsg::Assistant { .. });
            if (is_last || next_is_assistant)
                && (matches!(m, Dsv41NormMsg::User { .. })
                    || (matches!(m, Dsv41NormMsg::System { .. }) && idx > 0))
                && (opts.add_generation_prompt || !is_last)
            {
                out.push_str(DSV41_ASSISTANT_TOKEN);
                if thinking && (!effective_drop || (idx as isize) >= last_user) {
                    out.push_str(DSV41_THINK_BEGIN_TOKEN);
                } else {
                    out.push_str(DSV41_THINK_END_TOKEN);
                }
            }
        }

        out
    }
}

impl ChatDialect for DeepSeekV41ChatTemplate {
    fn name(&self) -> &'static str {
        "deepseek_v41"
    }

    fn think_tags(&self) -> (&'static str, &'static str) {
        (DSV41_THINK_BEGIN_TOKEN, DSV41_THINK_END_TOKEN)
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
