//! Wire protocol parsers, response DTOs, and SSE emitters for OpenAI, Responses, and Anthropic APIs.

pub mod anthropic;
pub mod openai;
pub mod responses;
pub mod wire;

pub use wire::{
    format_anthropic_error_json, format_api_error_json, format_openai_error_json,
    generate_random_response_id, next_request_seq, unix_timestamp_secs, ProtocolError,
};
