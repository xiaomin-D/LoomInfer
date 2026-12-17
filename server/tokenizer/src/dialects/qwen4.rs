//! `Qwen4ChatTemplate` matching `Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja`.

use crate::dialects::{ChatDialect, ChatMessage, ChatRole, ChatTemplateOptions, ReasoningEffort};
use crate::json::{parse_json, push_json_value, JsonValue};

pub const QWEN_TOOL_CALL_BEGIN_TOKEN: &str = "<tool_call>";
pub const QWEN_TOOL_CALL_END_TOKEN: &str = "</tool_call>";

/// Formatter mirroring `Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja`.
pub struct Qwen4ChatTemplate;

impl Qwen4ChatTemplate {
    pub fn format(messages: &[ChatMessage], opts: &ChatTemplateOptions) -> String {
        Self::format_with_tools(messages, &[], opts)
    }

    pub fn format_with_tools(
        messages: &[ChatMessage],
        tools: &[JsonValue],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut out = String::new();
        let effort = match opts.reasoning_effort {
            ReasoningEffort::NoThink => "off",
            ReasoningEffort::XHigh | ReasoningEffort::Max | ReasoningEffort::Budget(88..=100) => {
                "xhigh"
            }
            ReasoningEffort::Low
            | ReasoningEffort::Medium
            | ReasoningEffort::High
            | ReasoningEffort::Budget(_) => "high",
        };
        out.push_str("<|im_start|>system\nReasoning effort is set to ");
        out.push_str(effort);
        out.push('.');
        if !tools.is_empty() {
            out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for tool in tools {
                push_json_value(&mut out, tool);
                out.push('\n');
            }
            out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        out.push_str("<|im_end|>\n");

        for msg in messages {
            match &msg.role {
                ChatRole::System => {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
                ChatRole::User => {
                    out.push_str("<|im_start|>user\n");
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
                ChatRole::Assistant => {
                    out.push_str("<|im_start|>assistant\n<think>");
                    let reasoning = msg.reasoning_content.as_deref().unwrap_or("").trim();
                    if effort == "off" && reasoning.is_empty() {
                        out.push_str("</think>");
                    } else {
                        out.push_str(reasoning);
                        out.push_str("</think>");
                    }
                    let trimmed = msg.content.trim();
                    out.push_str(trimmed);
                    if !msg.tool_calls.is_empty() {
                        for tc in &msg.tool_calls {
                            if !trimmed.is_empty() || out.ends_with("</tool_call>") {
                                out.push('\n');
                            }
                            out.push_str(QWEN_TOOL_CALL_BEGIN_TOKEN);
                            out.push_str("\n<function=");
                            out.push_str(&tc.name);
                            out.push_str(">\n");
                            if let Ok(JsonValue::Object(entries)) = parse_json(&tc.arguments) {
                                for (k, v) in entries {
                                    out.push_str("<parameter=");
                                    out.push_str(&k);
                                    out.push_str(">\n");
                                    match v {
                                        JsonValue::String(s) => out.push_str(&s),
                                        other => push_json_value(&mut out, &other),
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                            out.push_str("</function>\n");
                            out.push_str(QWEN_TOOL_CALL_END_TOKEN);
                        }
                    }
                    out.push_str("<|im_end|>\n");
                }
                ChatRole::Tool => {
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(&msg.content);
                    out.push_str("\n<|im_end|>\n");
                }
                ChatRole::Other(role) => {
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }

        if opts.add_generation_prompt {
            out.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                out.push_str("</think>");
            }
        }
        out
    }
}

impl ChatDialect for Qwen4ChatTemplate {
    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn think_tags(&self) -> (&'static str, &'static str) {
        ("<think>", "</think>")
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
