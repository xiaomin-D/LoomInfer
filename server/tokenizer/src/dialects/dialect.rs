//! Core model-agnostic chat dialect types, tool definitions, and registry.

use crate::dialects::{
    DeepSeekV41ChatTemplate, Hy4ChatTemplate, MuseGlimmerChatTemplate, Qwen4ChatTemplate,
    DSV41_THINK_END_TOKEN, THINK_END_TOKEN, THOUGHT_END_TOKEN,
};
use serde::Serialize;
use serde_json::{Map, Value};

/// Canonical closing thinking tags across standard XML/token reasoning dialects
/// (Hy4, Qwen4, DeepSeek-V4.1). Muse Glimmer uses its own dialect-specific close marker.
pub const ALL_THINK_CLOSE_TAGS: &[&str] =
    &[DSV41_THINK_END_TOKEN, THINK_END_TOKEN, THOUGHT_END_TOKEN];

/// Supported chat template dialect families.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DialectKind {
    /// Hy4-Flash chat and tool markup dialect.
    Hy4,
    /// Qwen4 ChatML and XML tool-call dialect.
    Qwen4,
    /// DeepSeek-V4.1 DSML and continuous reasoning budget dialect.
    DeepSeekV41,
    /// Meta Muse Glimmer 1.5 multi-recipient & `<atem:function_calls>` dialect.
    MuseGlimmer,
}

/// Conversation message role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatRole {
    /// System or developer instruction turn.
    System,
    /// User prompt turn.
    User,
    /// Assistant reply turn (may include reasoning and tool calls).
    Assistant,
    /// Tool execution output turn.
    Tool,
    /// Custom or non-standard role preserved verbatim where supported.
    Other(String),
}

impl ChatRole {
    /// Parse a wire role name into a [`ChatRole`].
    pub fn parse(role: &str) -> Self {
        match role {
            "system" | "developer" => Self::System,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            other => Self::Other(other.to_string()),
        }
    }

    /// Return the canonical string name for this role.
    pub fn as_str(&self) -> &str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::Other(s) => s.as_str(),
        }
    }
}

/// Kind of tool declared to a chat dialect.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum ToolKind {
    /// Standard JSON-schema function tool.
    #[default]
    Function,
    /// Free-form custom tool (OpenAI Responses API).
    Custom,
}

/// Optional namespace metadata attached to a [`ToolDefinition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolNamespace {
    /// Namespace prefix (e.g. `"search"` -> `"search::lookup"`).
    pub name: String,
    /// Optional human-readable namespace description prepended to tool descriptions.
    pub description: Option<String>,
}

/// Typed tool definition passed across the API-to-tokenizer boundary.
///
/// Only `parameters` (a dynamic JSON Schema object) and optional custom `format` remain
/// dynamic [`serde_json::Value`]; every fixed wire field is typed once at deserialization.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition {
    /// Function vs custom tool discriminator.
    pub kind: ToolKind,
    /// Bare or already-qualified tool name.
    pub name: String,
    /// Optional tool description.
    pub description: Option<String>,
    /// JSON Schema for tool parameters (`{"type":"object","properties":{...}}`).
    pub parameters: Value,
    /// Optional tool namespace metadata.
    pub namespace: Option<ToolNamespace>,
    /// Whether this tool defers loading from eager prompt injection.
    pub defer_loading: bool,
    /// Optional strict-schema flag preserved for API echo.
    pub strict: Option<bool>,
}

/// Target dialect serialization style for [`ToolDefinition::inner_schema_value`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum ToolSchemaStyle {
    /// Minimal function fields (`name`, `description`, `parameters`) for Hy4 `<tools>` blocks.
    Hy4Minimal,
    /// Full function fields with `ns::name` qualification and namespace description for DeepSeek-V4.1.
    DeepSeekQualified,
}

#[derive(Serialize)]
struct ToolNamespacePromptDto<'a> {
    name: &'a str,
    description: &'a str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ToolNamespacePromptWire<'a> {
    Name(&'a str),
    Object(ToolNamespacePromptDto<'a>),
}

#[derive(Serialize)]
struct ToolFunctionPromptDto<'a> {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

#[derive(Serialize)]
struct OpenAiToolPromptDto<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    namespace: Option<ToolNamespacePromptWire<'a>>,
    function: ToolFunctionPromptDto<'a>,
}

impl ToolDefinition {
    /// Construct a standard function tool definition with default optional metadata.
    pub fn function(
        name: impl Into<String>,
        description: Option<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: ToolKind::Function,
            name: name.into(),
            description,
            parameters,
            namespace: None,
            defer_loading: false,
            strict: None,
        }
    }

    /// Return the canonical namespace-qualified tool name (`ns::name`) using a single rule
    /// shared by prompt templates, stream parsing, and Responses custom-tool matching.
    pub fn qualified_name(&self) -> String {
        qualify_tool_name(
            &self.name,
            self.namespace.as_ref().map(|ns| ns.name.as_str()),
        )
    }

    /// Return `true` if `target_name` matches the bare name, canonical `ns::name`, or
    /// dot-qualified `ns.name` (used by Muse Glimmer's official tool prompt format).
    pub fn matches_name(&self, target_name: &str) -> bool {
        if self.name == target_name || self.qualified_name() == target_name {
            return true;
        }
        if let Some(ns) = &self.namespace {
            if !ns.name.is_empty() {
                if let Some(rest) = target_name
                    .strip_prefix(&ns.name)
                    .and_then(|s| s.strip_prefix('.'))
                {
                    return rest == self.name;
                }
            }
        }
        false
    }

    /// Look up the declared JSON Schema `"type"` string for parameter `arg_key`, if present.
    pub fn param_schema_type(&self, arg_key: &str) -> Option<&str> {
        self.parameters
            .get("properties")
            .and_then(|props| props.get(arg_key))
            .and_then(|prop| prop.get("type"))
            .and_then(Value::as_str)
    }

    fn build_function_dto(
        &self,
        name: String,
        description: Option<String>,
        include_ext: bool,
    ) -> ToolFunctionPromptDto<'_> {
        ToolFunctionPromptDto {
            name,
            description,
            parameters: &self.parameters,
            defer_loading: (include_ext && self.defer_loading).then_some(true),
            strict: include_ext.then_some(self.strict).flatten(),
        }
    }

    /// Render the inner function descriptor as a JSON value for model prompt templates.
    pub(crate) fn inner_schema_value(&self, style: ToolSchemaStyle) -> Value {
        let (name, description, include_ext) = match style {
            ToolSchemaStyle::Hy4Minimal => (self.name.clone(), self.description.clone(), false),
            ToolSchemaStyle::DeepSeekQualified => {
                if let Some(ns) = &self.namespace {
                    let desc = match ns.description.as_deref().filter(|d| !d.is_empty()) {
                        Some(ns_desc) => {
                            let existing = self.description.as_deref().unwrap_or("");
                            Some(format!("{ns_desc}\n{existing}"))
                        }
                        None => self.description.clone(),
                    };
                    (self.qualified_name(), desc, true)
                } else {
                    (self.name.clone(), self.description.clone(), true)
                }
            }
        };
        let dto = self.build_function_dto(name, description, include_ext);
        serde_json::to_value(dto).unwrap_or_else(|_| Value::Object(Map::new()))
    }

    /// Render the OpenAI-shaped function tool object (`{"type":"function","function":{...}}`).
    pub(crate) fn to_openai_prompt_value(&self) -> Value {
        let namespace = self.namespace.as_ref().map(|ns| match &ns.description {
            Some(desc) => ToolNamespacePromptWire::Object(ToolNamespacePromptDto {
                name: &ns.name,
                description: desc,
            }),
            None => ToolNamespacePromptWire::Name(&ns.name),
        });
        let dto = OpenAiToolPromptDto {
            kind: "function",
            namespace,
            function: self.build_function_dto(self.name.clone(), self.description.clone(), true),
        };
        serde_json::to_value(dto).unwrap_or_else(|_| Value::Object(Map::new()))
    }
}

/// Qualify `raw_name` with an optional namespace prefix (`prefix::raw_name`), avoiding double
/// qualification when `raw_name` already contains `"::"`.
pub fn qualify_tool_name(raw_name: &str, ns_name: Option<&str>) -> String {
    match ns_name {
        Some(prefix) if !prefix.is_empty() && !raw_name.contains("::") => {
            format!("{prefix}::{raw_name}")
        }
        _ => raw_name.to_string(),
    }
}

/// Parsed tool invocation produced by [`crate::dialects::ChatStreamParser`] or supplied in
/// assistant conversation history.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Unique call identifier (e.g. `"call_loom_1"`).
    pub id: String,
    /// Invoked tool name (bare or namespace-qualified).
    pub name: String,
    /// Typed JSON argument object (serialized only at the OpenAI wire output boundary).
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    /// Serialize `arguments` as a compact JSON object string for OpenAI wire responses.
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&Value::Object(self.arguments.clone()))
            .unwrap_or_else(|_| "{}".to_string())
    }
}

/// Single conversation message passed to a [`ChatDialect`] formatter.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    /// Message role.
    pub role: ChatRole,
    /// Plain text content.
    pub content: String,
    /// Optional reasoning/thinking trace from prior assistant turns.
    pub reasoning_content: Option<String>,
    /// Tool calls issued in an assistant turn.
    pub tool_calls: Vec<ToolCall>,
    /// Call identifier linked to a [`ChatRole::Tool`] result turn.
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Create a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Create a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Create an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Requested reasoning effort / thinking budget level.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    /// Disable reasoning / thinking output.
    NoThink,
    /// Low reasoning budget.
    Low,
    /// Medium reasoning budget.
    Medium,
    /// High reasoning budget (default).
    #[default]
    High,
    /// Extra-high reasoning budget.
    XHigh,
    /// Maximum reasoning budget.
    Max,
    /// Continuous reasoning budget in `[1, 100]` (DeepSeek-V4.1 native effort control).
    Budget(u8),
}

impl ReasoningEffort {
    /// Parse a case-insensitive effort name or numeric budget string (`"1"`..`"100"`).
    pub fn parse(s: &str) -> Option<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "no_think" | "none" | "off" => Some(Self::NoThink),
            "minimal" | "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            other => {
                let n = other.parse::<u8>().ok()?;
                if (1..=100).contains(&n) {
                    Some(Self::Budget(n))
                } else {
                    None
                }
            }
        }
    }

    /// Parse a numeric reasoning budget in `[1, 100]`.
    pub fn from_budget(n: u64) -> Option<Self> {
        if (1..=100).contains(&n) {
            Some(Self::Budget(n as u8))
        } else {
            None
        }
    }

    /// Map effort level to the coarse Hy4 template string (`"no_think"`, `"high"`, `"max"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoThink => "no_think",
            Self::XHigh | Self::Max | Self::Budget(88..=100) => "max",
            Self::Low | Self::Medium | Self::High | Self::Budget(_) => "high",
        }
    }

    /// DeepSeek-V4.1 numeric reasoning budget in `[1, 100]`, or `None` for chat (no-think) mode.
    pub fn dsv41_budget(self) -> Option<u8> {
        match self {
            Self::NoThink => None,
            Self::Low => Some(50),
            Self::Medium | Self::High | Self::XHigh => Some(75),
            Self::Max => Some(100),
            Self::Budget(b) => Some(b.clamp(1, 100)),
        }
    }

    /// Muse Glimmer 1.5 discrete `Reasoning strength` level (`8`, `32`, `256`, or `512`).
    pub fn muse_strength(self) -> u16 {
        match self {
            Self::NoThink | Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh | Self::Max => 512,
            Self::Budget(b) => match b {
                0..=20 => 8,
                21..=50 => 32,
                51..=85 => 256,
                _ => 512,
            },
        }
    }
}

/// Template rendering controls passed to [`ChatDialect::format_with_tools`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ChatTemplateOptions {
    /// Append the model's assistant generation prefix after the final message.
    pub add_generation_prompt: bool,
    /// Active reasoning effort / thinking budget.
    pub reasoning_effort: ReasoningEffort,
    /// Preserve prior-turn reasoning traces across multi-turn prompts.
    pub preserved_thinking: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::High,
            preserved_thinking: false,
        }
    }
}

impl ChatTemplateOptions {
    /// Default options with reasoning disabled (`ReasoningEffort::NoThink`).
    pub fn no_think() -> Self {
        Self {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::NoThink,
            preserved_thinking: false,
        }
    }
}

/// Pluggable chat-formatting dialect implemented by each supported model family.
pub trait ChatDialect: Sync {
    /// Return the dialect family enum tag.
    fn kind(&self) -> DialectKind;
    /// Return the canonical lowercase dialect name.
    fn name(&self) -> &'static str;
    /// Return `(open_tag, close_tag)` for this dialect's reasoning delimiters.
    fn think_tags(&self) -> (&'static str, &'static str);
    /// Return closing thinking tags recognized for this dialect during streaming
    /// and structured-output decoding.
    fn think_close_tags(&self) -> &'static [&'static str] {
        ALL_THINK_CLOSE_TAGS
    }
    /// Return `true` if this dialect always emits a pre-JSON recipient/thinking header
    /// whenever tools are declared (even under `ReasoningEffort::NoThink`).
    fn requires_thinking_prefix_for_structured_tools(&self) -> bool {
        false
    }
    /// Return special markup tokens preserved verbatim by streaming decoding.
    fn preserved_markup_tokens(&self) -> &'static [&'static str];

    /// Return `true` if `token` is a preserved dialect markup token.
    fn is_preserved_markup_token(&self, token: &str) -> bool {
        self.preserved_markup_tokens().contains(&token)
    }

    /// Render `messages` and `tools` into a model-ready prompt string.
    fn format_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &ChatTemplateOptions,
    ) -> String;
}

static HY4_DIALECT: Hy4ChatTemplate = Hy4ChatTemplate;
static QWEN4_DIALECT: Qwen4ChatTemplate = Qwen4ChatTemplate;
static DSV41_DIALECT: DeepSeekV41ChatTemplate = DeepSeekV41ChatTemplate;
static MUSE_GLIMMER_DIALECT: MuseGlimmerChatTemplate = MuseGlimmerChatTemplate;

/// Resolve a [`ChatDialect`] handler from a [`DialectKind`].
pub fn dialect_for_kind(kind: DialectKind) -> &'static dyn ChatDialect {
    match kind {
        DialectKind::Hy4 => &HY4_DIALECT,
        DialectKind::Qwen4 => &QWEN4_DIALECT,
        DialectKind::DeepSeekV41 => &DSV41_DIALECT,
        DialectKind::MuseGlimmer => &MUSE_GLIMMER_DIALECT,
    }
}

/// Resolve a [`ChatDialect`] handler from a model ID or HF architecture hint.
pub fn dialect_for_model(model_hint: &str) -> &'static dyn ChatDialect {
    let lower = model_hint.to_ascii_lowercase();
    if lower.contains("deepseek") || lower.contains("dsv4") {
        &DSV41_DIALECT
    } else if lower.contains("muse") || lower.contains("glimmer") {
        &MUSE_GLIMMER_DIALECT
    } else if lower.contains("qwen") {
        &QWEN4_DIALECT
    } else {
        &HY4_DIALECT
    }
}

/// Serialize a `serde_json::Value` with Python `json.dumps(..., ensure_ascii=False)` spacing
/// (`", "` and `": "`), matching Hugging Face Jinja `tojson` output byte-for-byte.
pub(crate) fn push_py_json(out: &mut String, val: &Value) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Ok(s) = serde_json::to_string(n) {
                out.push_str(&s);
            }
        }
        Value::String(s) => {
            if let Ok(escaped) = serde_json::to_string(s) {
                out.push_str(&escaped);
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                push_py_json(out, item);
            }
            out.push(']');
        }
        Value::Object(entries) => {
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                if let Ok(escaped) = serde_json::to_string(k) {
                    out.push_str(&escaped);
                }
                out.push_str(": ");
                push_py_json(out, v);
            }
            out.push('}');
        }
    }
}

pub(crate) fn to_py_json_string(val: &Value) -> String {
    let mut out = String::new();
    push_py_json(&mut out, val);
    out
}
