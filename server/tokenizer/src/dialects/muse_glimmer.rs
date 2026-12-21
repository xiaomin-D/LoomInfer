//! `MuseGlimmerChatTemplate` matching `Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja`.
//!
//! Renders Meta's Muse Glimmer 1.5 conversation protocol:
//! - `<|begin_of_text|><|start|>system<|message|>...<|eot|>`
//! - `Reasoning strength: {8|32|256|512}.`
//! - `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` tool format
//! - Multi-recipient assistant turns (`to=self`, `to=commentary`, `to=<tool>`, `to=user`)
//!   delimited by `<|eom|>` (intermediate) and `<|eot|>` (turn end).

use crate::dialects::dialect::{push_py_json, to_py_json_string};
use crate::dialects::{
    ChatDialect, ChatMessage, ChatRole, ChatTemplateOptions, DialectKind, ReasoningEffort,
    ToolCall, ToolDefinition,
};
use serde_json::Value;
use std::collections::BTreeSet;

pub const MUSE_BOS_TOKEN: &str = "<|begin_of_text|>";
pub const MUSE_EOS_TOKEN: &str = "<|end_of_text|>";
pub const MUSE_START_TOKEN: &str = "<|start|>";
pub const MUSE_MESSAGE_TOKEN: &str = "<|message|>";
pub const MUSE_EOM_TOKEN: &str = "<|eom|>";
pub const MUSE_EOT_TOKEN: &str = "<|eot|>";
pub const MUSE_USER_MSG_MARKER: &str = "to=user<|message|>";
pub const MUSE_ATEM_CALLS_BEGIN: &str = "<atem:function_calls>";
pub const MUSE_ATEM_CALLS_END: &str = "</atem:function_calls>";
pub const MUSE_ATEM_INVOKE_BEGIN: &str = "<atem:invoke";
pub const MUSE_ATEM_INVOKE_END: &str = "</atem:invoke>";
pub const MUSE_ATEM_PARAM_BEGIN: &str = "<atem:parameter";
pub const MUSE_ATEM_PARAM_END: &str = "</atem:parameter>";

const MUSE_PRESERVED_TOKENS: &[&str] = &[MUSE_START_TOKEN, MUSE_MESSAGE_TOKEN, MUSE_EOM_TOKEN];
const MUSE_THINK_CLOSE_TAGS: &[&str] = &[MUSE_USER_MSG_MARKER];

/// Formatter mirroring `Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja`.
pub struct MuseGlimmerChatTemplate;

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn normalize_reasoning_wording(s: &str) -> String {
    s.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

fn render_fn_line(out: &mut String, name: &str, tool: &ToolDefinition) {
    let desc = tool.description.as_deref().unwrap_or("");
    if tool.defer_loading {
        let full_desc = if desc.is_empty() {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{desc} [deferred: use tool_search to load full schema]")
        };
        out.push_str("\n{\"name\": ");
        out.push_str(&esc(&to_py_json_string(&Value::String(name.to_string()))));
        out.push_str(", \"description\": ");
        out.push_str(&esc(&to_py_json_string(&Value::String(full_desc))));
        out.push_str(", \"defer_loading\": true}");
        return;
    }

    let params_str = match &tool.parameters {
        Value::Object(map) if map.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                .to_string()
        }
        Value::Object(map) if !map.contains_key("additionalProperties") => {
            let base = to_py_json_string(&tool.parameters);
            if let Some(prefix) = base.strip_suffix('}') {
                format!("{prefix}, \"additionalProperties\": false}}")
            } else {
                base
            }
        }
        _ => to_py_json_string(&tool.parameters),
    };
    out.push_str("\n{\"name\": ");
    out.push_str(&esc(&to_py_json_string(&Value::String(name.to_string()))));
    out.push_str(", \"description\": ");
    out.push_str(&esc(&to_py_json_string(&Value::String(desc.to_string()))));
    out.push_str(", \"parameters\": ");
    out.push_str(&esc(&params_str));
    out.push('}');
}

fn render_tool_defs(tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut meta = String::new();
    let mut fns = String::new();
    let mut saw_loose = false;
    let mut seen_namespaces: BTreeSet<&str> = BTreeSet::new();

    for tool in tools {
        if let Some(ns) = &tool.namespace {
            if seen_namespaces.insert(ns.name.as_str()) {
                let ns_desc = ns.description.as_deref().unwrap_or("");
                meta.push_str("\n{\"name\": ");
                meta.push_str(&esc(&to_py_json_string(&Value::String(ns.name.clone()))));
                meta.push_str(", \"description\": ");
                meta.push_str(&esc(&to_py_json_string(&Value::String(
                    ns_desc.to_string(),
                ))));
                meta.push('}');
            }
            let dotted = format!("{}.{}", ns.name, tool.name);
            render_fn_line(&mut fns, &dotted, tool);
        } else {
            if !saw_loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                saw_loose = true;
            }
            render_fn_line(&mut fns, &tool.name, tool);
        }
    }

    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\n");
    out.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients(tools: &[ToolDefinition]) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if !tools.is_empty() {
        let mut names: BTreeSet<String> = BTreeSet::new();
        let mut first_loose: Option<&str> = None;
        for tool in tools {
            if let Some(ns) = &tool.namespace {
                names.insert(format!("{}.*", ns.name));
            } else if first_loose.is_none() {
                first_loose = Some(tool.name.as_str());
                names.insert(format!("[func_name] (e.g., {})", tool.name));
            }
        }
        for name in names {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }

    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

/// Match Muse Glimmer's dot-qualified `ns.fn` tool wire name without loosening the
/// shared `ToolDefinition::matches_name()` contract for other dialects.
pub(crate) fn matches_muse_dot_name(tool: &ToolDefinition, target_name: &str) -> bool {
    if let Some(ns) = &tool.namespace {
        if !ns.name.is_empty() {
            if let Some(rest) = target_name
                .strip_prefix(&ns.name)
                .and_then(|s| s.strip_prefix('.'))
            {
                return rest == tool.name;
            }
        }
    }
    false
}

/// Normalize a canonical tool name (`ns::fn` or bare `fn`) into Muse Glimmer's dot-qualified
/// wire/prompt representation (`ns.fn` when namespaced, bare `fn` otherwise).
fn format_muse_tool_name(name: &str, tools: &[ToolDefinition]) -> String {
    let format_def = |tool: &ToolDefinition| match &tool.namespace {
        Some(ns) if !ns.name.is_empty() => format!("{}.{}", ns.name, tool.name),
        _ => tool.name.clone(),
    };
    if let Some(tool) = tools.iter().find(|t| t.matches_name(name)) {
        return format_def(tool);
    }
    if let Some(tool) = tools.iter().find(|t| matches_muse_dot_name(t, name)) {
        return format_def(tool);
    }
    if name.contains("::") {
        name.replace("::", ".")
    } else {
        name.to_string()
    }
}

fn render_atem_call(out: &mut String, tc: &ToolCall, tools: &[ToolDefinition]) {
    let wire_name = format_muse_tool_name(&tc.name, tools);
    out.push_str(MUSE_ATEM_CALLS_BEGIN);
    out.push_str("\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&wire_name));
    out.push_str("\">\n");
    for (k, v) in &tc.arguments {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(k));
        out.push_str("\">");
        match v {
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Null => out.push_str("null"),
            Value::Object(_) | Value::Array(_) => {
                let mut json = String::new();
                push_py_json(&mut json, v);
                out.push_str(&esc(&json));
            }
            Value::String(s) => out.push_str(&esc(s)),
            Value::Number(n) => out.push_str(&n.to_string()),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n");
    out.push_str(MUSE_ATEM_CALLS_END);
}

fn resolve_tool_name<'a>(messages: &'a [ChatMessage], msg: &'a ChatMessage) -> &'a str {
    if let Some(tcid) = msg.tool_call_id.as_deref() {
        for m in messages {
            for tc in &m.tool_calls {
                if tc.id == tcid {
                    return tc.name.as_str();
                }
            }
        }
        if !tcid.is_empty() {
            return tcid;
        }
    }
    "tool"
}

impl MuseGlimmerChatTemplate {
    pub fn format(messages: &[ChatMessage], opts: &ChatTemplateOptions) -> String {
        Self::format_with_tools(messages, &[], opts)
    }

    pub fn format_with_tools(
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut out = String::new();
        out.push_str(MUSE_BOS_TOKEN);

        let (instructions, rest) = match messages.first() {
            Some(first) if matches!(first.role, ChatRole::System) => (
                Some(normalize_reasoning_wording(&esc(&first.content))),
                &messages[1..],
            ),
            _ => (None, messages),
        };

        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .to_string(),
            "Knowledge cutoff: 2026-02-28.".to_string(),
        ];
        if let Some(instr) = instructions.as_ref().filter(|s| !s.is_empty()) {
            sys_parts.push(instr.clone());
        }
        if !tools.is_empty() {
            sys_parts.push(render_tool_defs(tools));
        }
        let has_explicit_strength = instructions
            .as_deref()
            .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
        if !has_explicit_strength {
            sys_parts.push(format!(
                "Reasoning strength: {}.",
                opts.reasoning_effort.muse_strength()
            ));
        }
        sys_parts.push(render_valid_recipients(tools));

        out.push_str(MUSE_START_TOKEN);
        out.push_str("system");
        out.push_str(MUSE_MESSAGE_TOKEN);
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str(MUSE_EOT_TOKEN);

        for (idx, msg) in rest.iter().enumerate() {
            let next_same_role = rest.get(idx + 1).is_some_and(|next| next.role == msg.role);
            let end_token = if next_same_role {
                MUSE_EOM_TOKEN
            } else {
                MUSE_EOT_TOKEN
            };
            match &msg.role {
                ChatRole::System => {
                    out.push_str(MUSE_START_TOKEN);
                    out.push_str("system");
                    out.push_str(MUSE_MESSAGE_TOKEN);
                    out.push_str(&esc(&msg.content));
                    out.push_str(MUSE_EOT_TOKEN);
                }
                ChatRole::User => {
                    out.push_str(MUSE_START_TOKEN);
                    out.push_str("user");
                    out.push_str(MUSE_MESSAGE_TOKEN);
                    out.push_str(&esc(&msg.content));
                    out.push_str(MUSE_EOT_TOKEN);
                }
                ChatRole::Tool => {
                    let tname = format_muse_tool_name(resolve_tool_name(messages, msg), tools);
                    out.push_str(MUSE_START_TOKEN);
                    out.push_str("tool ");
                    out.push_str(&esc_header(&tname));
                    out.push_str(MUSE_MESSAGE_TOKEN);
                    out.push_str("<tool_output name=\"");
                    out.push_str(&esc_attr(&tname));
                    out.push_str("\">\n");
                    out.push_str(&esc(&msg.content));
                    out.push_str("\n</tool_output>");
                    out.push_str(MUSE_EOT_TOKEN);
                }
                ChatRole::Assistant => {
                    let reasoning = msg.reasoning_content.as_deref().filter(|s| !s.is_empty());
                    if let Some(r) = reasoning {
                        out.push_str(MUSE_START_TOKEN);
                        out.push_str("assistant to=self");
                        out.push_str(MUSE_MESSAGE_TOKEN);
                        out.push_str(&esc(r));
                        out.push_str(MUSE_EOM_TOKEN);
                    }
                    let body = esc(&msg.content);
                    if !msg.tool_calls.is_empty() {
                        if !body.is_empty() {
                            out.push_str(MUSE_START_TOKEN);
                            out.push_str("assistant to=commentary");
                            out.push_str(MUSE_MESSAGE_TOKEN);
                            out.push_str(&body);
                            out.push_str(MUSE_EOM_TOKEN);
                        }
                        for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                            let wire_name = format_muse_tool_name(&tc.name, tools);
                            out.push_str(MUSE_START_TOKEN);
                            out.push_str("assistant to=");
                            out.push_str(&esc_header(&wire_name));
                            out.push_str(MUSE_MESSAGE_TOKEN);
                            render_atem_call(&mut out, tc, tools);
                            if tc_idx + 1 == msg.tool_calls.len() {
                                out.push_str(end_token);
                            } else {
                                out.push_str(MUSE_EOM_TOKEN);
                            }
                        }
                    } else if !body.is_empty() || reasoning.is_none() {
                        out.push_str(MUSE_START_TOKEN);
                        out.push_str("assistant to=user");
                        out.push_str(MUSE_MESSAGE_TOKEN);
                        out.push_str(&body);
                        out.push_str(MUSE_EOT_TOKEN);
                    }
                }
                ChatRole::Other(role) => {
                    out.push_str(MUSE_START_TOKEN);
                    out.push_str(&esc_header(role));
                    out.push_str(MUSE_MESSAGE_TOKEN);
                    out.push_str(&esc(&msg.content));
                    out.push_str(MUSE_EOT_TOKEN);
                }
            }
        }

        if opts.add_generation_prompt {
            out.push_str(MUSE_START_TOKEN);
            out.push_str("assistant");
            if opts.reasoning_effort == ReasoningEffort::NoThink && tools.is_empty() {
                out.push(' ');
                out.push_str(MUSE_USER_MSG_MARKER);
            }
        }
        out
    }
}

impl ChatDialect for MuseGlimmerChatTemplate {
    fn kind(&self) -> DialectKind {
        DialectKind::MuseGlimmer
    }

    fn name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn think_tags(&self) -> (&'static str, &'static str) {
        ("to=self<|message|>", MUSE_USER_MSG_MARKER)
    }

    fn think_close_tags(&self) -> &'static [&'static str] {
        MUSE_THINK_CLOSE_TAGS
    }

    fn requires_thinking_prefix_for_structured_tools(&self) -> bool {
        true
    }

    fn preserved_markup_tokens(&self) -> &'static [&'static str] {
        MUSE_PRESERVED_TOKENS
    }

    fn format_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &ChatTemplateOptions,
    ) -> String {
        Self::format_with_tools(messages, tools, opts)
    }
}
