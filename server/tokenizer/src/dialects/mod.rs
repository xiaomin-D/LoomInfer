//! Modular per-model ChatDialect registry (`Hy4`, `Qwen4`, `DeepSeek-V4.1`).
//! Adding a new model dialect requires only a new submodule implementing `ChatDialect`.

pub mod deepseek_v41;
pub mod hy4;
pub mod qwen4;

use crate::json::JsonValue;

pub use deepseek_v41::{
    DeepSeekV41ChatTemplate, DSV41_ASSISTANT_TOKEN, DSV41_BOS_TOKEN, DSV41_DSML_CALLS_BEGIN,
    DSV41_DSML_CALLS_END, DSV41_DSML_INVOKE_BEGIN, DSV41_DSML_INVOKE_END, DSV41_DSML_PARAM_BEGIN,
    DSV41_DSML_PARAM_END, DSV41_EOS_TOKEN, DSV41_SYSTEM_TOKEN, DSV41_THINK_BEGIN_TOKEN,
    DSV41_THINK_END_TOKEN, DSV41_USER_TOKEN,
};
pub use hy4::{
    Hy4ChatTemplate, ARG_KEY_BEGIN_TOKEN, ARG_KEY_END_TOKEN, ARG_VALUE_BEGIN_TOKEN,
    ARG_VALUE_END_TOKEN, HY_END_TOKEN, HY_MIDDLE_TOKEN, HY_START_TOKEN, REASONING_MODE_TOKEN,
    THINK_BEGIN_TOKEN, THINK_END_TOKEN, TOOL_CALLS_BEGIN_TOKEN, TOOL_CALLS_END_TOKEN,
    TOOL_CALL_BEGIN_TOKEN, TOOL_CALL_END_TOKEN, TOOL_RESPONSE_BEGIN_TOKEN, TOOL_RESPONSE_END_TOKEN,
};
pub use qwen4::{Qwen4ChatTemplate, QWEN_TOOL_CALL_BEGIN_TOKEN, QWEN_TOOL_CALL_END_TOKEN};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
    Other(String),
}

impl ChatRole {
    pub fn parse(role: &str) -> Self {
        match role {
            "system" | "developer" => Self::System,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            other => Self::Other(other.to_string()),
        }
    }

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON object string (OpenAI format, e.g. `{"command":"ls"}`).
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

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

#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    NoThink,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
    /// Continuous reasoning budget in `[1, 100]` (DeepSeek-V4.1 native effort control).
    Budget(u8),
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "no_think" | "none" | "off" => Some(Self::NoThink),
            "minimal" | "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            other => {
                let n = other.trim().parse::<u8>().ok()?;
                if (1..=100).contains(&n) {
                    Some(Self::Budget(n))
                } else {
                    None
                }
            }
        }
    }

    pub fn from_budget(n: u64) -> Option<Self> {
        if (1..=100).contains(&n) {
            Some(Self::Budget(n as u8))
        } else {
            None
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoThink => "no_think",
            Self::XHigh | Self::Max | Self::Budget(88..=100) => "max",
            Self::Low | Self::Medium | Self::High | Self::Budget(_) => "high",
        }
    }

    /// DeepSeek-V4.1 numeric reasoning budget in `[1, 100]`, or `None` for chat (no-think) mode.
    /// Matches official `DeepSeek-V4.1-Flash-1214` `chat_template.jinja`:
    /// `{"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}`.
    pub fn dsv41_budget(self) -> Option<u8> {
        match self {
            Self::NoThink => None,
            Self::Low => Some(50),
            Self::Medium | Self::High | Self::XHigh => Some(75),
            Self::Max => Some(100),
            Self::Budget(b) => Some(b.clamp(1, 100)),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub reasoning_effort: ReasoningEffort,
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
    fn name(&self) -> &'static str;
    fn think_tags(&self) -> (&'static str, &'static str);
    fn format_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[JsonValue],
        opts: &ChatTemplateOptions,
    ) -> String;
}

static HY4_DIALECT: Hy4ChatTemplate = Hy4ChatTemplate;
static QWEN4_DIALECT: Qwen4ChatTemplate = Qwen4ChatTemplate;
static DSV41_DIALECT: DeepSeekV41ChatTemplate = DeepSeekV41ChatTemplate;

/// Resolve a `ChatDialect` handler from a model ID / HF architecture hint.
pub fn dialect_for_model(model_hint: &str) -> &'static dyn ChatDialect {
    let lower = model_hint.to_ascii_lowercase();
    if lower.contains("deepseek") || lower.contains("dsv4") {
        &DSV41_DIALECT
    } else if lower.contains("qwen") {
        &QWEN4_DIALECT
    } else {
        &HY4_DIALECT
    }
}
