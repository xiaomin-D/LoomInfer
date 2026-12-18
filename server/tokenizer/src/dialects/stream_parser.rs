//! Streaming chat output parser separating reasoning, content, and multi-dialect tool calls.
//!
//! Supported formats:
//! - Reasoning: `<think:opensource>...</think:opensource>`, `<think>...</think>`, `<|thought|>...<|/thought|>`
//! - Hy4 tools: `<tool_calls:opensource><tool_call:opensource>...</tool_calls:opensource>`
//! - Qwen4 tools: `<tool_call><function=...>...</function></tool_call>` and JSON `<tool_call>{...}</tool_call>`
//! - DeepSeek-V4.1 tools: `<DSML calls><DSML invoke ...>...</DSML calls>` (fullwidth-bar U+FF5C tags)

use crate::dialects::{
    ReasoningEffort, ToolCall, ToolDefinition, ALL_THINK_CLOSE_TAGS, ARG_KEY_BEGIN_TOKEN,
    ARG_KEY_END_TOKEN, ARG_VALUE_BEGIN_TOKEN, ARG_VALUE_END_TOKEN, DSV41_DSML_CALLS_BEGIN,
    DSV41_DSML_CALLS_END, DSV41_DSML_INVOKE_BEGIN, DSV41_DSML_INVOKE_END, DSV41_DSML_PARAM_BEGIN,
    DSV41_DSML_PARAM_END, DSV41_THINK_BEGIN_TOKEN, QWEN_TOOL_CALL_BEGIN_TOKEN,
    QWEN_TOOL_CALL_END_TOKEN, THINK_BEGIN_TOKEN, TOOL_CALLS_BEGIN_TOKEN, TOOL_CALLS_END_TOKEN,
    TOOL_CALL_BEGIN_TOKEN, TOOL_CALL_END_TOKEN,
};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

pub const THOUGHT_BEGIN_TOKEN: &str = "<|thought|>";
pub const THOUGHT_END_TOKEN: &str = "<|/thought|>";
pub const DSV41_DSML_CALLS_DELIM: &str = "\n\n<\u{FF5C}DSML\u{FF5C} calls>";

/// Generate a monotonically increasing tool-call identifier with the given prefix.
pub fn next_tool_call_id(prefix: &str) -> String {
    let call_num = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{call_num}")
}

/// Typed streaming output emitted by [`ChatStreamParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum ChatDelta {
    /// Reasoning/thinking text emitted inside a thinking block.
    Reasoning(String),
    /// Visible assistant content text.
    Content(String),
    /// Complete parsed tool call.
    ToolCall { index: usize, call: ToolCall },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DrainMode {
    Streaming,
    EndOfStream,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ParsePhase {
    Reasoning,
    Content,
    Hy4ToolCalls,
    QwenToolCall,
    DsmlToolCalls,
}

/// Streaming parser that splits model text chunks into reasoning, content, and tool calls,
/// holding back minimal partial tag suffixes so markup never leaks across chunk boundaries.
pub struct ChatStreamParser<'a> {
    phase: ParsePhase,
    buf: String,
    tools: &'a [ToolDefinition],
    tool_index: usize,
    saw_tool_calls: bool,
    suppress_ws_after_tool: bool,
    stripped_leading_think_open: bool,
    hy4_in_group: bool,
    dsml_in_group: bool,
}

impl<'a> ChatStreamParser<'a> {
    /// Create a new streaming parser configured for `reasoning_effort` and active `tools`.
    pub fn new(reasoning_effort: ReasoningEffort, tools: &'a [ToolDefinition]) -> Self {
        Self {
            phase: if reasoning_effort == ReasoningEffort::NoThink {
                ParsePhase::Content
            } else {
                ParsePhase::Reasoning
            },
            buf: String::new(),
            tools,
            tool_index: 0,
            saw_tool_calls: false,
            suppress_ws_after_tool: false,
            stripped_leading_think_open: false,
            hy4_in_group: false,
            dsml_in_group: false,
        }
    }

    /// Return `true` if at least one tool call has been parsed so far.
    pub fn has_tool_calls(&self) -> bool {
        self.saw_tool_calls
    }

    /// Feed incremental decoded text into the parser and return ready deltas.
    pub fn push(&mut self, text: &str) -> Vec<ChatDelta> {
        self.buf.push_str(text);
        self.drain(DrainMode::Streaming)
    }

    /// Flush remaining buffered text at end-of-stream.
    pub fn finish(&mut self) -> Vec<ChatDelta> {
        self.drain(DrainMode::EndOfStream)
    }

    fn emit_content(&mut self, text: String, out: &mut Vec<ChatDelta>) {
        if text.is_empty() {
            return;
        }
        if self.suppress_ws_after_tool {
            if text.trim().is_empty() {
                return;
            }
            self.suppress_ws_after_tool = false;
        }
        out.push(ChatDelta::Content(text));
    }

    fn emit_tool_call(&mut self, call: ToolCall, out: &mut Vec<ChatDelta>) {
        let idx = self.tool_index;
        self.tool_index += 1;
        self.saw_tool_calls = true;
        self.suppress_ws_after_tool = true;
        out.push(ChatDelta::ToolCall { index: idx, call });
    }

    fn drain_wrapped_tool_calls(
        &mut self,
        mode: DrainMode,
        tags: (&str, &str, &str),
        parse_block: fn(&str, &[ToolDefinition]) -> Option<ToolCall>,
        in_group: bool,
        reset_on_eof: bool,
        out: &mut Vec<ChatDelta>,
    ) -> bool {
        let (item_begin, item_end, group_end) = tags;
        let item_end_pos = self.buf.find(item_end);
        let group_end_pos = if in_group {
            self.buf.find(group_end)
        } else {
            None
        };

        if let Some(end_pos) = item_end_pos {
            if group_end_pos.is_none_or(|close_pos| end_pos < close_pos) {
                let block = self.buf[..end_pos].to_string();
                self.buf.drain(..end_pos + item_end.len());
                if let Some(call) = parse_block(&block, self.tools) {
                    self.emit_tool_call(call, out);
                } else if !block.trim().is_empty() {
                    self.emit_content(block, out);
                }
                if !in_group {
                    self.phase = ParsePhase::Content;
                }
                return true;
            }
        }
        if let Some(close_pos) = group_end_pos {
            let leftover = self.buf[..close_pos].trim().to_string();
            self.buf.drain(..close_pos + group_end.len());
            if leftover.contains(item_begin) {
                if let Some(call) = parse_block(&leftover, self.tools) {
                    self.emit_tool_call(call, out);
                } else if !leftover.is_empty() {
                    self.emit_content(leftover, out);
                }
            }
            self.phase = ParsePhase::Content;
            return true;
        }
        if mode == DrainMode::EndOfStream {
            // Unclosed tool call truncated at EOF must not be emitted as a synthetic ToolCall.
            let leftover = std::mem::take(&mut self.buf);
            if !leftover.trim().is_empty() {
                self.emit_content(leftover, out);
            }
            if reset_on_eof {
                self.phase = ParsePhase::Content;
            }
        }
        false
    }

    fn drain(&mut self, mode: DrainMode) -> Vec<ChatDelta> {
        let eof = mode == DrainMode::EndOfStream;
        let mut out = Vec::new();
        loop {
            match self.phase {
                ParsePhase::Reasoning => {
                    if !self.stripped_leading_think_open {
                        let trimmed_start = self.buf.trim_start();
                        let ws_len = self.buf.len() - trimmed_start.len();
                        if let Some(rest) = trimmed_start
                            .strip_prefix(THINK_BEGIN_TOKEN)
                            .or_else(|| trimmed_start.strip_prefix(DSV41_THINK_BEGIN_TOKEN))
                            .or_else(|| trimmed_start.strip_prefix(THOUGHT_BEGIN_TOKEN))
                        {
                            self.buf = rest.to_string();
                            self.stripped_leading_think_open = true;
                            continue;
                        }
                        if !eof
                            && (trimmed_start.is_empty()
                                || THINK_BEGIN_TOKEN.starts_with(trimmed_start)
                                || DSV41_THINK_BEGIN_TOKEN.starts_with(trimmed_start)
                                || THOUGHT_BEGIN_TOKEN.starts_with(trimmed_start))
                            && ws_len <= 16
                        {
                            break;
                        }
                        self.stripped_leading_think_open = true;
                    }

                    let tool_tags = [
                        TOOL_CALLS_BEGIN_TOKEN,
                        TOOL_CALL_BEGIN_TOKEN,
                        QWEN_TOOL_CALL_BEGIN_TOKEN,
                        DSV41_DSML_CALLS_DELIM,
                        DSV41_DSML_CALLS_BEGIN,
                        DSV41_DSML_INVOKE_BEGIN,
                    ];
                    let close_hit = find_earliest_tag(&self.buf, ALL_THINK_CLOSE_TAGS);
                    let tool_hit = if self.tools.is_empty() {
                        None
                    } else {
                        find_earliest_tag(&self.buf, &tool_tags)
                    };
                    match (close_hit, tool_hit) {
                        (Some((cpos, _)), Some((tpos, _))) if tpos < cpos => {
                            if tpos > 0 {
                                out.push(ChatDelta::Reasoning(self.buf[..tpos].to_string()));
                            }
                            self.buf.drain(..tpos);
                            self.phase = ParsePhase::Content;
                            continue;
                        }
                        (Some((cpos, clen)), _) => {
                            if cpos > 0 {
                                out.push(ChatDelta::Reasoning(self.buf[..cpos].to_string()));
                            }
                            self.buf.drain(..cpos + clen);
                            self.phase = ParsePhase::Content;
                            continue;
                        }
                        (None, Some((tpos, _))) => {
                            if tpos > 0 {
                                out.push(ChatDelta::Reasoning(self.buf[..tpos].to_string()));
                            }
                            self.buf.drain(..tpos);
                            self.phase = ParsePhase::Content;
                            continue;
                        }
                        (None, None) => {}
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            out.push(ChatDelta::Reasoning(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }

                    let hold = if self.tools.is_empty() {
                        longest_partial_tag_suffix(&self.buf, ALL_THINK_CLOSE_TAGS)
                    } else {
                        longest_partial_tag_suffix(&self.buf, ALL_THINK_CLOSE_TAGS)
                            .max(longest_partial_tag_suffix(&self.buf, &tool_tags))
                    };
                    let safe = self.buf.len().saturating_sub(hold);
                    if safe > 0 && self.buf.is_char_boundary(safe) {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        out.push(ChatDelta::Reasoning(emit));
                    }
                    break;
                }
                ParsePhase::Content => {
                    let think_open_tags = [
                        THINK_BEGIN_TOKEN,
                        DSV41_THINK_BEGIN_TOKEN,
                        THOUGHT_BEGIN_TOKEN,
                    ];
                    let hy4_tool_tags = [TOOL_CALLS_BEGIN_TOKEN, TOOL_CALL_BEGIN_TOKEN];
                    let qwen_tool_tags = [QWEN_TOOL_CALL_BEGIN_TOKEN];
                    let dsml_tool_tags = [
                        DSV41_DSML_CALLS_DELIM,
                        DSV41_DSML_CALLS_BEGIN,
                        DSV41_DSML_INVOKE_BEGIN,
                    ];

                    let mut best: Option<(usize, usize, u8)> = None;
                    if let Some((p, l)) = find_earliest_tag(&self.buf, &think_open_tags) {
                        best = Some((p, l, 0));
                    }
                    if let Some((p, l)) = find_earliest_tag(&self.buf, ALL_THINK_CLOSE_TAGS) {
                        if best.is_none_or(|(bp, _, _)| p < bp) {
                            best = Some((p, l, 1));
                        }
                    }
                    if !self.tools.is_empty() {
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &hy4_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 2));
                            }
                        }
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &qwen_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 3));
                            }
                        }
                        if let Some((p, l)) = find_earliest_tag(&self.buf, &dsml_tool_tags) {
                            if best.is_none_or(|(bp, _, _)| p < bp) {
                                best = Some((p, l, 4));
                            }
                        }
                    }

                    if let Some((pos, tag_len, kind)) = best {
                        if pos > 0 {
                            let prefix = self.buf[..pos].to_string();
                            let entering_tool_after_tool =
                                kind >= 2 && self.saw_tool_calls && prefix.trim().is_empty();
                            if !entering_tool_after_tool {
                                self.emit_content(prefix, &mut out);
                            }
                        }
                        match kind {
                            0 => {
                                self.buf.drain(..pos + tag_len);
                                self.stripped_leading_think_open = true;
                                self.phase = ParsePhase::Reasoning;
                            }
                            1 => {
                                self.buf.drain(..pos + tag_len);
                            }
                            2 => {
                                if self.buf[pos..].starts_with(TOOL_CALLS_BEGIN_TOKEN) {
                                    self.buf.drain(..pos + TOOL_CALLS_BEGIN_TOKEN.len());
                                    self.hy4_in_group = true;
                                } else {
                                    self.buf.drain(..pos);
                                    self.hy4_in_group = false;
                                }
                                self.phase = ParsePhase::Hy4ToolCalls;
                            }
                            3 => {
                                self.buf.drain(..pos + tag_len);
                                self.phase = ParsePhase::QwenToolCall;
                            }
                            _ => {
                                if self.buf[pos..].starts_with(DSV41_DSML_CALLS_DELIM) {
                                    self.buf.drain(..pos + DSV41_DSML_CALLS_DELIM.len());
                                    self.dsml_in_group = true;
                                } else if self.buf[pos..].starts_with(DSV41_DSML_CALLS_BEGIN) {
                                    self.buf.drain(..pos + DSV41_DSML_CALLS_BEGIN.len());
                                    self.dsml_in_group = true;
                                } else {
                                    self.buf.drain(..pos);
                                    self.dsml_in_group = false;
                                }
                                self.phase = ParsePhase::DsmlToolCalls;
                            }
                        }
                        continue;
                    }

                    if eof {
                        let tail = std::mem::take(&mut self.buf);
                        self.emit_content(tail, &mut out);
                        break;
                    }

                    let hold = if self.tools.is_empty() {
                        longest_partial_tag_suffix(&self.buf, &think_open_tags)
                            .max(longest_partial_tag_suffix(&self.buf, ALL_THINK_CLOSE_TAGS))
                    } else {
                        longest_partial_tag_suffix(&self.buf, &think_open_tags)
                            .max(longest_partial_tag_suffix(&self.buf, ALL_THINK_CLOSE_TAGS))
                            .max(longest_partial_tag_suffix(
                                &self.buf,
                                &[
                                    TOOL_CALLS_BEGIN_TOKEN,
                                    TOOL_CALL_BEGIN_TOKEN,
                                    QWEN_TOOL_CALL_BEGIN_TOKEN,
                                    DSV41_DSML_CALLS_DELIM,
                                    DSV41_DSML_CALLS_BEGIN,
                                    DSV41_DSML_INVOKE_BEGIN,
                                ],
                            ))
                    };
                    let safe = self.buf.len().saturating_sub(hold);
                    if safe > 0 && self.buf.is_char_boundary(safe) {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        self.emit_content(emit, &mut out);
                    }
                    break;
                }
                ParsePhase::Hy4ToolCalls => {
                    if self.drain_wrapped_tool_calls(
                        mode,
                        (
                            TOOL_CALL_BEGIN_TOKEN,
                            TOOL_CALL_END_TOKEN,
                            TOOL_CALLS_END_TOKEN,
                        ),
                        parse_hy4_tool_call_block,
                        self.hy4_in_group,
                        false,
                        &mut out,
                    ) {
                        continue;
                    }
                    break;
                }
                ParsePhase::QwenToolCall => {
                    if let Some(end_pos) = self.buf.find(QWEN_TOOL_CALL_END_TOKEN) {
                        let block = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos + QWEN_TOOL_CALL_END_TOKEN.len());
                        if let Some(call) = parse_qwen_tool_call_block(&block, self.tools) {
                            self.emit_tool_call(call, &mut out);
                        } else if !block.trim().is_empty() {
                            self.emit_content(block, &mut out);
                        }
                        self.phase = ParsePhase::Content;
                        continue;
                    }
                    if eof {
                        // Unclosed `<tool_call>` truncated at EOF falls back to raw content.
                        let leftover = std::mem::take(&mut self.buf);
                        if !leftover.trim().is_empty() {
                            self.emit_content(leftover, &mut out);
                        }
                        self.phase = ParsePhase::Content;
                    }
                    break;
                }
                ParsePhase::DsmlToolCalls => {
                    if self.drain_wrapped_tool_calls(
                        mode,
                        (
                            DSV41_DSML_INVOKE_BEGIN,
                            DSV41_DSML_INVOKE_END,
                            DSV41_DSML_CALLS_END,
                        ),
                        parse_dsml_invoke_block,
                        self.dsml_in_group,
                        true,
                        &mut out,
                    ) {
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }
}

fn find_earliest_tag(haystack: &str, tags: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            if best.is_none_or(|(bp, _)| pos < bp) {
                best = Some((pos, tag.len()));
            }
        }
    }
    best
}

fn longest_partial_tag_suffix(haystack: &str, tags: &[&str]) -> usize {
    let bytes = haystack.as_bytes();
    let mut max_keep = 0usize;
    for &tag in tags {
        let tb = tag.as_bytes();
        let max_len = bytes.len().min(tb.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if bytes[bytes.len() - len..] == tb[..len] {
                if len > max_keep {
                    max_keep = len;
                }
                break;
            }
        }
    }
    max_keep
}

fn find_param_schema_type<'a>(
    tools: &'a [ToolDefinition],
    fn_name: &str,
    arg_key: &str,
) -> Option<&'a str> {
    for tool in tools {
        if tool.matches_name(fn_name) {
            return tool.param_schema_type(arg_key);
        }
    }
    None
}

fn coerce_typed_arg_value(
    tools: &[ToolDefinition],
    fn_name: &str,
    key: &str,
    raw_val: &str,
) -> Value {
    let expected_type = find_param_schema_type(tools, fn_name, key);
    let trimmed = raw_val.trim();
    let parse_as_json = match expected_type {
        Some("string") => false,
        Some("integer" | "number" | "boolean" | "array" | "object") => true,
        _ => {
            (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                || trimmed == "true"
                || trimmed == "false"
                || trimmed == "null"
        }
    };
    if parse_as_json {
        if let Ok(parsed_val) = serde_json::from_str::<Value>(trimmed) {
            return parsed_val;
        }
    }
    Value::String(raw_val.to_string())
}

fn parse_hy4_tool_call_block(block: &str, tools: &[ToolDefinition]) -> Option<ToolCall> {
    let body = match block.find(TOOL_CALL_BEGIN_TOKEN) {
        Some(pos) => &block[pos + TOOL_CALL_BEGIN_TOKEN.len()..],
        None => block,
    };
    let (raw_name, mut rest) = match body.find(ARG_KEY_BEGIN_TOKEN) {
        Some(pos) => (&body[..pos], &body[pos..]),
        None => (body, ""),
    };
    let name = raw_name.trim().to_string();
    if name.is_empty() {
        return None;
    }

    let mut args = Map::new();
    while let Some(ks) = rest.find(ARG_KEY_BEGIN_TOKEN) {
        let after_ks = &rest[ks + ARG_KEY_BEGIN_TOKEN.len()..];
        let Some(ke) = after_ks.find(ARG_KEY_END_TOKEN) else {
            break;
        };
        let key = after_ks[..ke].trim();
        let after_ke = &after_ks[ke + ARG_KEY_END_TOKEN.len()..];
        let Some(vs) = after_ke.find(ARG_VALUE_BEGIN_TOKEN) else {
            break;
        };
        let after_vs = &after_ke[vs + ARG_VALUE_BEGIN_TOKEN.len()..];
        let ve = after_vs.find(ARG_VALUE_END_TOKEN)?;
        let raw_val = &after_vs[..ve];
        rest = &after_vs[ve + ARG_VALUE_END_TOKEN.len()..];
        args.insert(
            key.to_string(),
            coerce_typed_arg_value(tools, &name, key, raw_val),
        );
    }

    Some(ToolCall {
        id: next_tool_call_id("call_loom"),
        name,
        arguments: args,
    })
}

/// Parse Qwen4 native tool calls in either JSON (`{"name": "...", "arguments": {...}}`)
/// or XML (`<function=name><parameter=k>v</parameter></function>`) format.
fn parse_qwen_tool_call_block(block: &str, tools: &[ToolDefinition]) -> Option<ToolCall> {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Try JSON first when the block starts with '{' so string values containing
    // "<function=...>" are never misparsed as XML tool calls.
    if trimmed.starts_with('{') {
        if let Ok(obj) = serde_json::from_str::<Value>(trimmed) {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                let arguments = match obj.get("arguments").or_else(|| obj.get("parameters")) {
                    Some(Value::String(s)) => match serde_json::from_str::<Value>(s.trim()) {
                        Ok(Value::Object(map)) => map,
                        _ => Map::new(),
                    },
                    Some(Value::Object(map)) => map.clone(),
                    _ => Map::new(),
                };
                return Some(ToolCall {
                    id: next_tool_call_id("call_loom"),
                    name: name.to_string(),
                    arguments,
                });
            }
        }
    }

    // Qwen4 XML format: <function=fn_name>\n<parameter=k>\nv\n</parameter>\n</function>
    if let Some(fstart) = trimmed.find("<function=") {
        let after_f = &trimmed[fstart + "<function=".len()..];
        let gt = after_f.find('>')?;
        let name = after_f[..gt].trim().to_string();
        if name.is_empty() || name.contains('<') {
            return None;
        }
        let body_after_gt = after_f.get(gt + 1..)?;
        let body_end = body_after_gt.find("</function>")?;
        let mut rest = &body_after_gt[..body_end];

        let mut args = Map::new();
        while let Some(ps) = rest.find("<parameter=") {
            let after_ps = &rest[ps + "<parameter=".len()..];
            let Some(pgt) = after_ps.find('>') else {
                break;
            };
            let key = after_ps[..pgt].trim();
            if key.contains('<') {
                break;
            }
            let after_pgt = after_ps.get(pgt + 1..).unwrap_or("");
            let pe = after_pgt.find("</parameter>")?;
            let raw_val = &after_pgt[..pe];
            rest = &after_pgt[pe + "</parameter>".len()..];
            // Strip single leading/trailing formatting newline added by the Qwen4 XML template.
            let clean_val = raw_val
                .strip_prefix("\r\n")
                .or_else(|| raw_val.strip_prefix('\n'))
                .unwrap_or(raw_val);
            let clean_val = clean_val
                .strip_suffix("\r\n")
                .or_else(|| clean_val.strip_suffix('\n'))
                .unwrap_or(clean_val);

            args.insert(
                key.to_string(),
                coerce_typed_arg_value(tools, &name, key, clean_val),
            );
        }

        return Some(ToolCall {
            id: next_tool_call_id("call_loom"),
            name,
            arguments: args,
        });
    }

    None
}

fn extract_xml_attr<'a>(tag_attrs: &'a str, attr_name: &str) -> Option<&'a str> {
    let needle = format!("{attr_name}=\"");
    let mut offset = 0usize;
    while let Some(rel) = tag_attrs[offset..].find(&needle) {
        let pos = offset + rel;
        let boundary_ok = pos == 0
            || tag_attrs[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if boundary_ok {
            let start = pos + needle.len();
            let rest = &tag_attrs[start..];
            let end = rest.find('"')?;
            return Some(&rest[..end]);
        }
        offset = pos + needle.len();
    }
    None
}

/// Parse a DeepSeek-V4.1 DSML invoke block (`invoke name="..."` + `parameter ...` children).
fn parse_dsml_invoke_block(block: &str, tools: &[ToolDefinition]) -> Option<ToolCall> {
    let inv_pos = block.find(DSV41_DSML_INVOKE_BEGIN)?;
    let after_inv = &block[inv_pos + DSV41_DSML_INVOKE_BEGIN.len()..];
    let gt = after_inv.find('>')?;
    let inv_attrs = &after_inv[..gt];
    let name = extract_xml_attr(inv_attrs, "name")?.trim().to_string();
    if name.is_empty() {
        return None;
    }

    let mut rest = after_inv.get(gt + 1..)?;
    let mut args = Map::new();
    while let Some(ps) = rest.find(DSV41_DSML_PARAM_BEGIN) {
        let after_ps = &rest[ps + DSV41_DSML_PARAM_BEGIN.len()..];
        let Some(pgt) = after_ps.find('>') else {
            break;
        };
        let pattrs = &after_ps[..pgt];
        let after_pgt = after_ps.get(pgt + 1..).unwrap_or("");
        let pe = after_pgt.find(DSV41_DSML_PARAM_END)?;
        let raw_val = &after_pgt[..pe];
        rest = &after_pgt[pe + DSV41_DSML_PARAM_END.len()..];

        let Some(key) = extract_xml_attr(pattrs, "name") else {
            continue;
        };
        let string_attr = extract_xml_attr(pattrs, "string");
        let val = match string_attr {
            Some("true") => Value::String(raw_val.to_string()),
            Some("false") => {
                let trimmed = raw_val.trim();
                serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()))
            }
            _ => coerce_typed_arg_value(tools, &name, key, raw_val),
        };
        args.insert(key.to_string(), val);
    }

    Some(ToolCall {
        id: next_tool_call_id("call_loom"),
        name,
        arguments: args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<ToolDefinition> {
        let params: Value = serde_json::from_str(
            r#"{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}"#,
        )
        .unwrap();
        vec![ToolDefinition::function("read", None, params)]
    }

    #[test]
    fn malformed_qwen_tool_call_never_panics() {
        let tools = sample_tools();
        let malformed_cases = [
            "<tool_call><function=foo</function></tool_call>",
            "<tool_call><function=read><parameter=path</parameter></function></tool_call>",
            "<tool_call><function=></function></tool_call>",
            "<tool_call><function=read>trailing",
            "<tool_call>{bad json}</tool_call>",
        ];
        for raw in malformed_cases {
            let mut parser = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
            let mut deltas = parser.push(raw);
            deltas.extend(parser.finish());
            // Never panics; invalid XML without '>' before '</function>' falls back cleanly.
            let _ = deltas;
        }
        // Specifically verify the regression case `<function=foo</function>` emits fallback content, not a bogus tool call.
        let mut p = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let mut d = p.push("<tool_call><function=foo</function></tool_call>");
        d.extend(p.finish());
        assert!(!p.has_tool_calls());
        assert!(d.iter().any(|ev| matches!(ev, ChatDelta::Content(_))));
    }

    #[test]
    fn streaming_parser_splits_hy4_qwen4_and_dsml_tool_calls() {
        let tools = sample_tools();

        // Qwen4 XML split 1 char at a time across chunk boundaries.
        let qwen_stream = "<think>checking</think>Sure!<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>";
        let mut qp = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in qwen_stream.chars() {
            for ev in qp.push(&ch.to_string()) {
                match ev {
                    ChatDelta::Reasoning(s) => reasoning.push_str(&s),
                    ChatDelta::Content(s) => content.push_str(&s),
                    ChatDelta::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in qp.finish() {
            match ev {
                ChatDelta::Reasoning(s) => reasoning.push_str(&s),
                ChatDelta::Content(s) => content.push_str(&s),
                ChatDelta::ToolCall { call, .. } => calls.push(call),
            }
        }
        assert_eq!(reasoning, "checking");
        assert_eq!(content, "Sure!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(
            calls[0].arguments.get("path"),
            Some(&Value::String("Cargo.toml".into()))
        );
        assert_eq!(calls[0].arguments.get("limit"), Some(&Value::from(10)));

        // DSML multi-call stream
        let dsml = "<\u{FF5C}DSML\u{FF5C} calls>\n<\u{FF5C}DSML\u{FF5C} invoke name=\"read\">\n<\u{FF5C}DSML\u{FF5C} parameter name=\"path\" string=\"true\">a.rs</\u{FF5C}DSML\u{FF5C} parameter>\n<\u{FF5C}DSML\u{FF5C} parameter name=\"limit\" string=\"false\">5</\u{FF5C}DSML\u{FF5C} parameter>\n</\u{FF5C}DSML\u{FF5C} invoke>\n</\u{FF5C}DSML\u{FF5C} calls>";
        let mut dp = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let mut d_calls = Vec::new();
        for ev in dp.push(dsml).into_iter().chain(dp.finish()) {
            if let ChatDelta::ToolCall { call, .. } = ev {
                d_calls.push(call);
            }
        }
        assert_eq!(d_calls.len(), 1);
        assert_eq!(
            d_calls[0].arguments.get("path"),
            Some(&Value::String("a.rs".into()))
        );
        assert_eq!(d_calls[0].arguments.get("limit"), Some(&Value::from(5)));
    }

    #[test]
    fn qwen_json_tool_call_with_xml_substring_parses_as_json() {
        let tools = sample_tools();
        let stream = "<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"use <function=fake> here\"}}\n</tool_call>";
        let mut p = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let deltas: Vec<_> = p.push(stream).into_iter().chain(p.finish()).collect();
        let calls: Vec<_> = deltas
            .into_iter()
            .filter_map(|d| match d {
                ChatDelta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(
            calls[0].arguments.get("path"),
            Some(&Value::String("use <function=fake> here".into()))
        );
    }

    #[test]
    fn bare_hy4_tool_call_resumes_incremental_content_streaming() {
        let tools = sample_tools();
        let mut p = ChatStreamParser::new(ReasoningEffort::NoThink, &tools);
        let d1 = p.push(
            "<tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.rs</arg_value:opensource></tool_call:opensource>",
        );
        assert!(d1.iter().any(|d| matches!(d, ChatDelta::ToolCall { .. })));
        let d2 = p.push("after tool");
        assert!(
            d2.iter()
                .any(|d| matches!(d, ChatDelta::Content(s) if s == "after tool")),
            "bare Hy4 tool call must return to incremental Content streaming"
        );
    }

    #[test]
    fn leading_whitespace_before_think_tag_is_stripped() {
        let tools = sample_tools();
        let mut p = ChatStreamParser::new(ReasoningEffort::High, &tools);
        let deltas: Vec<_> = p
            .push("\n<think>abc</think>hi")
            .into_iter()
            .chain(p.finish())
            .collect();
        let reasoning: String = deltas
            .iter()
            .filter_map(|d| match d {
                ChatDelta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                ChatDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "abc");
        assert_eq!(content, "hi");
    }
}
