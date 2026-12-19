//! Modular per-model ChatDialect registry (`Hy4`, `Qwen4`, `DeepSeek-V4.1`, `MuseGlimmer`)
//! and streaming reasoning/tool-call parser.

pub mod deepseek_v41;
pub mod dialect;
pub mod hy4;
pub mod muse_glimmer;
pub mod qwen4;
pub mod stream_parser;

pub use deepseek_v41::{
    DeepSeekV41ChatTemplate, DSV41_ASSISTANT_TOKEN, DSV41_BOS_TOKEN, DSV41_DSML_CALLS_BEGIN,
    DSV41_DSML_CALLS_END, DSV41_DSML_INVOKE_BEGIN, DSV41_DSML_INVOKE_END, DSV41_DSML_PARAM_BEGIN,
    DSV41_DSML_PARAM_END, DSV41_EOS_TOKEN, DSV41_SYSTEM_TOKEN, DSV41_THINK_BEGIN_TOKEN,
    DSV41_THINK_END_TOKEN, DSV41_USER_TOKEN,
};
pub use dialect::{
    dialect_for_kind, dialect_for_model, qualify_tool_name, ChatDialect, ChatMessage, ChatRole,
    ChatTemplateOptions, DialectKind, ReasoningEffort, ToolCall, ToolDefinition, ToolKind,
    ToolNamespace, ALL_THINK_CLOSE_TAGS,
};
pub use hy4::{
    Hy4ChatTemplate, ARG_KEY_BEGIN_TOKEN, ARG_KEY_END_TOKEN, ARG_VALUE_BEGIN_TOKEN,
    ARG_VALUE_END_TOKEN, HY_END_TOKEN, HY_MIDDLE_TOKEN, HY_START_TOKEN, REASONING_MODE_TOKEN,
    THINK_BEGIN_TOKEN, THINK_END_TOKEN, TOOL_CALLS_BEGIN_TOKEN, TOOL_CALLS_END_TOKEN,
    TOOL_CALL_BEGIN_TOKEN, TOOL_CALL_END_TOKEN, TOOL_RESPONSE_BEGIN_TOKEN, TOOL_RESPONSE_END_TOKEN,
};
pub use muse_glimmer::{
    MuseGlimmerChatTemplate, MUSE_ATEM_CALLS_BEGIN, MUSE_ATEM_CALLS_END, MUSE_ATEM_INVOKE_BEGIN,
    MUSE_ATEM_INVOKE_END, MUSE_ATEM_PARAM_BEGIN, MUSE_ATEM_PARAM_END, MUSE_BOS_TOKEN,
    MUSE_EOM_TOKEN, MUSE_EOS_TOKEN, MUSE_EOT_TOKEN, MUSE_MESSAGE_TOKEN, MUSE_START_TOKEN,
    MUSE_USER_MSG_MARKER,
};
pub use qwen4::{Qwen4ChatTemplate, QWEN_TOOL_CALL_BEGIN_TOKEN, QWEN_TOOL_CALL_END_TOKEN};
pub use stream_parser::{
    next_tool_call_id, ChatDelta, ChatStreamParser, DSV41_DSML_CALLS_DELIM, THOUGHT_BEGIN_TOKEN,
    THOUGHT_END_TOKEN,
};
