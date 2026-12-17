//! Pure-Rust Hugging Face ByteLevel BPE Tokenizer + `Hy4ChatTemplate` +
//! Engram N-gram multi-head hash precomputation + Prefix Block Hash.

pub mod bpe;
pub mod chat_template;
pub mod dialects;
pub mod json;
pub mod structured;

pub use bpe::{AddedToken, StreamingDecoder, Tokenizer, TokenizerError};
pub use dialects::{
    dialect_for_model, ChatDialect, ChatMessage, ChatRole, ChatTemplateOptions,
    DeepSeekV41ChatTemplate, Hy4ChatTemplate, Qwen4ChatTemplate, ReasoningEffort, ToolCall,
    ARG_KEY_BEGIN_TOKEN, ARG_KEY_END_TOKEN, ARG_VALUE_BEGIN_TOKEN, ARG_VALUE_END_TOKEN,
    DSV41_ASSISTANT_TOKEN, DSV41_BOS_TOKEN, DSV41_DSML_CALLS_BEGIN, DSV41_DSML_CALLS_END,
    DSV41_DSML_INVOKE_BEGIN, DSV41_DSML_INVOKE_END, DSV41_DSML_PARAM_BEGIN, DSV41_DSML_PARAM_END,
    DSV41_EOS_TOKEN, DSV41_SYSTEM_TOKEN, DSV41_THINK_BEGIN_TOKEN, DSV41_THINK_END_TOKEN,
    DSV41_USER_TOKEN, QWEN_TOOL_CALL_BEGIN_TOKEN, QWEN_TOOL_CALL_END_TOKEN, THINK_BEGIN_TOKEN,
    THINK_END_TOKEN, TOOL_CALLS_BEGIN_TOKEN, TOOL_CALLS_END_TOKEN, TOOL_CALL_BEGIN_TOKEN,
    TOOL_CALL_END_TOKEN,
};
pub use structured::{
    CompiledSchema, JsonConstrainedDecoder, ResponseFormat, SchemaVocabIndex, StructuredError,
};

/// SplitMix64 mixer for deterministic block prefix hashing and Engram multi-head hash precompute.
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Compute chained block-level rolling prefix hashes for Host Pinned KV reuse.
pub fn compute_prefix_block_hashes(tokens: &[i32], block_size: usize) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut state: u64 = 0x9e3779b97f4a7c15;
    for chunk in tokens.chunks_exact(block_size) {
        for &tok in chunk {
            state = mix64(state ^ (tok as u64));
        }
        out.push(state);
    }
    out
}

/// Precompute multi-head suffix 2-gram / 3-gram hash slots when `capabilities.has_engram == true`.
pub fn precompute_engram_hashes(norm_tokens: &[i32], num_heads: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(norm_tokens.len() * num_heads);
    for i in 0..norm_tokens.len() {
        let t0 = norm_tokens[i] as u64;
        let t1 = if i >= 1 { norm_tokens[i - 1] as u64 } else { 0 };
        let t2 = if i >= 2 { norm_tokens[i - 2] as u64 } else { 0 };
        for h in 0..num_heads {
            let seed = (h as u64 + 1).wrapping_mul(0x517cc1b727220a95);
            let combined = if h % 2 == 0 {
                mix64(seed ^ t0 ^ t1.rotate_left(17))
            } else {
                mix64(seed ^ t0 ^ t1.rotate_left(17) ^ t2.rotate_left(33))
            };
            hashes.push(combined);
        }
    }
    hashes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn build_synthetic_tokenizer() -> Tokenizer {
        // Test BOTH string-pair merges and array-pair merges, special tokens, and multi-byte UTF-8.
        let b2u = bpe::bytes_to_unicode();
        let mut vocab_entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            let ch_str = ch.to_string();
            vocab_entries.push(format!("{}: {}", json::json_escape(&ch_str), b));
        }
        // Add merged tokens: "he" (256), "ll" (257), "o" (111), "hell" (258), "hello" (259)
        vocab_entries.push(r#""he": 256"#.to_string());
        vocab_entries.push(r#""ll": 257"#.to_string());
        vocab_entries.push(r#""hell": 258"#.to_string());
        vocab_entries.push(r#""hello": 259"#.to_string());

        let tok_json = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [
                {{"id": 1000, "content": "<|bos|>", "special": true}},
                {{"id": 1001, "content": "<|eos|>", "special": true}},
                {{"id": 1002, "content": "<think>", "special": false}}
              ],
              "model": {{
                "type": "BPE",
                "vocab": {{{vocab}}},
                "merges": ["h e", ["l", "l"], "he ll", ["hell", "o"]]
              }}
            }}"#,
            vocab = vocab_entries.join(",")
        );
        Tokenizer::from_json_bytes(tok_json.as_bytes()).unwrap()
    }

    #[test]
    fn bpe_merges_and_special_tokens_work() {
        let tok = build_synthetic_tokenizer();
        let ids = tok.encode("<|bos|>hello<think>hello<|eos|>", false);
        assert_eq!(ids, vec![1000, 259, 1002, 259, 1001]);
        assert_eq!(tok.decode(&ids, false), "<|bos|>hello<think>hello<|eos|>");
        assert_eq!(tok.decode(&ids, true), "hello<think>hello");
    }

    #[test]
    fn streaming_decoder_handles_split_multibyte_utf8() {
        let tok = build_synthetic_tokenizer();
        // "你好🚀" has 3-byte + 3-byte + 4-byte UTF-8 sequences = 10 single-byte tokens.
        let text = "你好🚀!";
        let ids = tok.encode(text, false);
        assert_eq!(ids.len(), text.len());

        let mut dec = StreamingDecoder::new();
        let mut chunks = Vec::new();
        for &id in &ids {
            let s = dec.push_token(&tok, id, false);
            if !s.is_empty() {
                // Every intermediate chunk must be valid UTF-8 and never contain U+FFFD!
                assert!(
                    !s.contains('\u{FFFD}'),
                    "unexpected replacement char in {s:?}"
                );
                chunks.push(s);
            }
        }
        chunks.push(dec.flush());
        assert_eq!(chunks.concat(), text);
        // Should emit exactly 4 complete Unicode scalars: "你", "好", "🚀", "!"
        assert_eq!(chunks[0], "你");
        assert_eq!(chunks[1], "好");
        assert_eq!(chunks[2], "🚀");
        assert_eq!(chunks[3], "!");
    }

    #[test]
    fn hy4_chat_template_formats_system_user_assistant_and_no_think() {
        let msgs = vec![ChatMessage::user("Hello")];
        let no_think = Hy4ChatTemplate::format(&msgs, &ChatTemplateOptions::no_think());
        assert_eq!(
            no_think,
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"
        );

        let msgs_with_sys = vec![
            ChatMessage::system("You are concise."),
            ChatMessage::user("Hi"),
            ChatMessage::assistant("Hello!"),
            ChatMessage::user("2+2?"),
        ];
        let high = Hy4ChatTemplate::format(&msgs_with_sys, &ChatTemplateOptions::default());
        assert!(high.starts_with(
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>You are concise.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"
        ));
        assert!(high.contains(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>Hello!<｜hy_end:opensource｜>"
        ));
        assert!(high.ends_with(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
        ));
    }

    fn find_optional_model_dir(env_var: &str, folder: &str) -> Option<PathBuf> {
        if let Ok(p) = std::env::var(env_var) {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                return Some(pb);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let pb = PathBuf::from(home).join("models").join(folder);
            if pb.is_dir() {
                return Some(pb);
            }
        }
        None
    }

    #[test]
    fn real_hy4_tokenizer_parity_when_model_present() {
        let Some(model_dir) = find_optional_model_dir("LOOM_TEST_HY4_DIR", "Hy4-flash-NVFP4")
        else {
            return;
        };
        if !model_dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_model_dir(&model_dir).expect("load Hy4 tokenizer.json");
        assert_eq!(tok.bos_token_id(), Some(120_000));
        assert_eq!(tok.eos_token_id(), Some(120_025));
        assert_eq!(tok.pad_token_id(), Some(120_002));

        // Exact empirical test from prompt
        assert_eq!(
            tok.encode("The capital of France is", false),
            vec![802, 8778, 299, 12749, 341]
        );
        assert_eq!(
            tok.encode("The capital of France is", true),
            vec![120_000, 802, 8778, 299, 12749, 341]
        );
        assert_eq!(
            tok.decode(
                &[775, 65431, 2398, 198, 802, 8778, 299, 13577, 341, 775, 35587, 5251],
                false
            ),
            " [Paris].\nThe capital of Germany is [Berlin"
        );

        // Full HF tokenizers parity vectors across English, Chinese, Japanese, code, special tokens, emoji!
        let parity_cases: &[(&str, &[u32])] = &[
            (
                " [Paris].\nThe capital of Germany is [Berlin",
                &[
                    775, 65431, 33131, 802, 8778, 299, 13577, 341, 775, 35587, 5251,
                ],
            ),
            (
                "Hello, world! 1234567890",
                &[12433, 11, 3048, 0, 220, 6636, 17243, 29041, 15],
            ),
            (
                "你好，世界！今天天气真不错，2026年12月7日。",
                &[
                    17134, 298, 3913, 1855, 6685, 15346, 2063, 13137, 298, 983, 21, 768, 757, 1366,
                    22, 1077, 320,
                ],
            ),
            (
                "def foo(x: int) -> str:\n    return f'val={x+1}'\n",
                &[
                    2345, 26258, 2533, 25, 1246, 8, 4239, 882, 926, 326, 1315, 283, 6, 1514, 6391,
                    87, 10, 16, 92, 4574,
                ],
            ),
            (
                "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi!<｜hy_end:opensource｜>",
                &[120000, 3717, 120001, 10648, 0, 120025],
            ),
            (
                "   multiple   spaces\n\n\ttabs\r\nCRLF",
                &[
                    256, 4361, 256, 12326, 268, 32966, 7738, 201, 198, 6079, 39453,
                ],
            ),
            (
                "don't can't it's 'hello' \"world\" (a+b) [1,2,3] {x: 1} $100 €50",
                &[
                    22849, 1241, 565, 1241, 442, 715, 858, 18925, 6, 549, 25509, 1, 347, 64, 20297,
                    8, 775, 16, 11, 17, 11, 18, 60, 566, 87, 25, 220, 16, 92, 427, 1314, 19077,
                    1310,
                ],
            ),
            (
                "日本語ひらがなカタカナと漢字1234",
                &[
                    96698, 37720, 4604, 3008, 3072, 11835, 7456, 11835, 19135, 2625, 28591, 1435,
                    6636, 19,
                ],
            ),
            (
                "🚀🌟 Emoji test 🎉",
                &[58095, 222, 62843, 5292, 62420, 1713, 84158, 231],
            ),
            (
                ".abc _foo -bar /path/to/file.rs",
                &[
                    13, 22354, 2666, 17726, 516, 3675, 1037, 5096, 34047, 40252, 54597,
                ],
            ),
        ];

        for &(text, expected) in parity_cases {
            let ids = tok.encode(text, false);
            assert_eq!(ids.as_slice(), expected, "encode mismatch for {text:?}");
            assert_eq!(
                tok.decode(&ids, false),
                text,
                "decode mismatch for {text:?}"
            );

            // Also verify streaming token-by-token decode produces identical string with no U+FFFD!
            let mut dec = StreamingDecoder::new();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&dec.push_token(&tok, id, false));
            }
            streamed.push_str(&dec.flush());
            assert_eq!(streamed, text, "streaming decode mismatch for {text:?}");
        }

        // Chat template encode check
        let chat = Hy4ChatTemplate::format(
            &[ChatMessage::user("Hello")],
            &ChatTemplateOptions::no_think(),
        );
        assert_eq!(
            tok.encode(&chat, false),
            vec![
                120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121,
                120025, 120000, 3717, 120001, 12433, 120025, 120000, 611, 10372, 120001, 120029,
                120030
            ]
        );
    }

    #[test]
    fn real_qwen4_tokenizer_roundtrip_when_model_present() {
        let Some(model_dir) = find_optional_model_dir("LOOM_TEST_QWEN4_DIR", "Qwen4-35B-A3B-NVFP4")
        else {
            return;
        };
        if !model_dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .exists()
        {
            return;
        }
        let tok = Tokenizer::from_model_dir(&model_dir).expect("load Qwen4 tokenizer.json");
        assert!(tok.is_qwen_chatml());
        assert_eq!(tok.eos_token_id(), Some(248_046));
        assert_eq!(tok.eot_token_id(), Some(248_046));
        let stops = tok.stop_token_ids();
        assert!(stops.contains(&248_046) && stops.contains(&248_044));
        let cases = [
            "The capital of France is",
            "你好，请用一句话介绍一下你自己。",
            "def quicksort(a):\n    return a if len(a) <= 1 else quicksort([x for x in a[1:] if x < a[0]])\n",
            "Don't panic! It's 2026 🚀",
        ];
        for text in cases {
            let ids = tok.encode(text, false);
            assert!(!ids.is_empty());
            assert_eq!(
                tok.decode(&ids, false),
                text,
                "Qwen4 round-trip mismatch for {text:?}"
            );
        }
        let chat = Qwen4ChatTemplate::format(
            &[ChatMessage::user("你好")],
            &ChatTemplateOptions::no_think(),
        );
        let chat_ids = tok.encode(&chat, false);
        assert_eq!(chat_ids[0], 248_045); // <|im_start|>
        assert!(chat_ids.contains(&248_046)); // <|im_end|>
        assert!(chat_ids.contains(&248_068)); // <think>
        assert!(chat_ids.contains(&248_069)); // </think>
        assert_eq!(tok.decode(&chat_ids, false), chat);
    }

    #[test]
    fn deepseek_v41_chat_template_formats_thinking_chat_budget_and_dsml_tools() {
        // 1. Default thinking mode (high -> budget 75)
        let msgs = vec![ChatMessage::user("Hello")];
        let prompt_high = DeepSeekV41ChatTemplate::format(&msgs, &ChatTemplateOptions::default());
        assert_eq!(
            prompt_high,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hello<｜Assistant｜><think>"
        );

        // 2. Numeric continuous reasoning_effort (e.g., 42)
        let opts_42 = ChatTemplateOptions {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::Budget(42),
            preserved_thinking: false,
        };
        let prompt_42 = DeepSeekV41ChatTemplate::format(
            &[ChatMessage::system("Be brief."), ChatMessage::user("2+2?")],
            &opts_42,
        );
        assert_eq!(
            prompt_42,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 42 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe brief.<｜User｜>2+2?<｜Assistant｜><think>"
        );

        // 3. Chat (no-think) mode -> no <｜System｜> when no system msg, generation prompt ends with </think>
        let prompt_chat = DeepSeekV41ChatTemplate::format(&msgs, &ChatTemplateOptions::no_think());
        assert_eq!(
            prompt_chat,
            "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>"
        );

        // 4. Multi-turn with tools + DSML tool_calls + <tool_result>
        let tools_json = r#"[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}}]"#;
        let tools = json::parse_json(tools_json)
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();
        let multi = vec![
            ChatMessage::user("Read README"),
            ChatMessage {
                role: ChatRole::Assistant,
                content: String::new(),
                reasoning_content: Some("Need to open README".to_string()),
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "read".to_string(),
                    arguments: r#"{"path":"README.md","limit":10}"#.to_string(),
                }],
                tool_call_id: None,
            },
            ChatMessage {
                role: ChatRole::Tool,
                content: "Loom README".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".to_string()),
            },
        ];
        let prompt_tools = DeepSeekV41ChatTemplate::format_with_tools(
            &multi,
            &tools,
            &ChatTemplateOptions::default(),
        );
        assert!(prompt_tools.contains("## Tools\n\nYou have access to a set of tools"));
        assert!(prompt_tools.contains("Need to open README</think>"));
        assert!(prompt_tools.contains("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"));
        assert!(prompt_tools.contains(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">README.md</｜DSML｜ parameter>"
        ));
        assert!(prompt_tools.contains(
            "<｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter>"
        ));
        assert!(prompt_tools
            .contains("<｜User｜><tool_result>Loom README</tool_result><｜Assistant｜><think>"));
    }

    #[test]
    fn deepseek_v41_1214_effort_mappings_drop_thinking_parallel_calls_and_namespaces() {
        // 1. Exact DeepSeek-V4.1-Flash-1214 OpenAI reasoning_effort -> budget mappings
        assert_eq!(ReasoningEffort::parse("none").unwrap().dsv41_budget(), None);
        assert_eq!(
            ReasoningEffort::parse("minimal").unwrap().dsv41_budget(),
            Some(50)
        );
        assert_eq!(
            ReasoningEffort::parse("low").unwrap().dsv41_budget(),
            Some(50)
        );
        assert_eq!(
            ReasoningEffort::parse("medium").unwrap().dsv41_budget(),
            Some(75)
        );
        assert_eq!(
            ReasoningEffort::parse("high").unwrap().dsv41_budget(),
            Some(75)
        );
        assert_eq!(
            ReasoningEffort::parse("xhigh").unwrap().dsv41_budget(),
            Some(75)
        );
        assert_eq!(
            ReasoningEffort::parse("max").unwrap().dsv41_budget(),
            Some(100)
        );
        assert_eq!(
            ReasoningEffort::from_budget(1).unwrap().dsv41_budget(),
            Some(1)
        );
        assert_eq!(
            ReasoningEffort::from_budget(100).unwrap().dsv41_budget(),
            Some(100)
        );

        // 2. Tool-result-only user turns do NOT advance last_user under drop_thinking (even without tools!)
        let msgs = vec![
            ChatMessage::user("q1"),
            ChatMessage {
                role: ChatRole::Assistant,
                content: "a1".to_string(),
                reasoning_content: Some("r1".to_string()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatMessage::user("q2"),
            ChatMessage {
                role: ChatRole::Assistant,
                content: String::new(),
                reasoning_content: Some("r2".to_string()),
                tool_calls: vec![
                    ToolCall {
                        id: "c1".to_string(),
                        name: "lookup".to_string(),
                        arguments: r#"{"query":"alpha"}"#.to_string(),
                    },
                    ToolCall {
                        id: "c2".to_string(),
                        name: "calc".to_string(),
                        arguments: r#"{"expr":"2+2","strict":true}"#.to_string(),
                    },
                ],
                tool_call_id: None,
            },
            // Out-of-order tool results should be reordered to match [c1, c2]
            ChatMessage {
                role: ChatRole::Tool,
                content: "4".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".to_string()),
            },
            ChatMessage {
                role: ChatRole::Tool,
                content: "val_alpha".to_string(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".to_string()),
            },
        ];
        let prompt = DeepSeekV41ChatTemplate::format(&msgs, &ChatTemplateOptions::default());
        assert!(prompt.contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>"));
        assert!(
            !prompt.contains("r1"),
            "completed-turn reasoning r1 must be dropped"
        );
        assert!(
            prompt.contains("<｜User｜>q2<｜Assistant｜><think>r2</think>"),
            "current-turn reasoning r2 must be preserved across tool-result-only turn"
        );
        assert!(prompt.contains(
            "<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">alpha</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"calc\">\n"
        ));
        assert!(prompt.ends_with(
            "<｜User｜><tool_result>val_alpha</tool_result>\n\n<tool_result>4</tool_result><｜Assistant｜><think>"
        ));

        // Once a real user text turn arrives, r2 is dropped too.
        let mut next_turn = msgs.clone();
        next_turn.push(ChatMessage::user("q3"));
        let next_prompt =
            DeepSeekV41ChatTemplate::format(&next_turn, &ChatTemplateOptions::default());
        assert!(
            !next_prompt.contains("r2"),
            "r2 must drop once a text user turn starts"
        );
        assert!(next_prompt.ends_with("q3<｜Assistant｜><think>"));

        // 3. Double-encoded dict tool args unwrap cleanly; tool namespaces qualify schema name & description
        let ns_tools_json = r#"[{"type":"function","namespace":{"name":"search","description":"Search tools."},"function":{"name":"lookup","description":"Look up a value","parameters":{"type":"object"}}}]"#;
        let ns_tools = json::parse_json(ns_tools_json)
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();
        let ns_msgs = vec![
            ChatMessage::user("find"),
            ChatMessage {
                role: ChatRole::Assistant,
                content: String::new(),
                reasoning_content: None,
                tool_calls: vec![ToolCall {
                    id: "c9".to_string(),
                    name: "search::lookup".to_string(),
                    arguments: r#""{\"q\":\"hello\",\"n\":3}""#.to_string(),
                }],
                tool_call_id: None,
            },
        ];
        let ns_prompt = DeepSeekV41ChatTemplate::format_with_tools(
            &ns_msgs,
            &ns_tools,
            &ChatTemplateOptions::no_think(),
        );
        assert!(ns_prompt.contains(r#""name": "search::lookup""#));
        assert!(ns_prompt.contains(r#""description": "Search tools.\nLook up a value""#));
        assert!(ns_prompt.contains(
            "<｜DSML｜ invoke name=\"search::lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hello</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>"
        ));
    }

    #[test]
    fn real_deepseek_v41_tokenizer_roundtrip_when_model_present() {
        let Some(model_dir) = find_optional_model_dir("LOOM_TEST_DSV41_DIR", "DeepSeek-V4.1-Flash")
        else {
            return;
        };
        if !model_dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = Tokenizer::from_model_dir(&model_dir).expect("load DeepSeek-V4.1 tokenizer.json");
        assert!(tok.is_deepseek_v41());
        assert!(!tok.is_qwen_chatml());
        assert_eq!(tok.bos_token_id(), Some(0));
        assert_eq!(tok.eos_token_id(), Some(1));
        assert_eq!(tok.stop_token_ids(), vec![1]);

        let cases = [
            "The capital of France is",
            "你好，请用一句话介绍一下DeepSeek-V4.1！2026年12月11日。",
            "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75\n\n<｜User｜>Hi!<｜Assistant｜><think>ok</think>Hello<｜end▁of▁sentence｜>",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ];
        for text in cases {
            let ids = tok.encode(text, false);
            assert!(!ids.is_empty());
            assert_eq!(
                tok.decode(&ids, false),
                text,
                "DSV4.1 round-trip mismatch for {text:?}"
            );
        }
        let chat = DeepSeekV41ChatTemplate::format(
            &[ChatMessage::user("Hello")],
            &ChatTemplateOptions::default(),
        );
        let chat_ids = tok.encode(&chat, false);
        assert_eq!(chat_ids[0], 0); // <｜begin▁of▁sentence｜>
        assert_eq!(chat_ids[1], 128_799); // <｜System｜>
        assert!(chat_ids.contains(&128_803)); // <｜User｜>
        assert!(chat_ids.contains(&128_804)); // <｜Assistant｜>
        assert_eq!(*chat_ids.last().unwrap(), 128_821); // <think>
    }

    #[test]
    fn chat_dialect_registry_resolves_all_models() {
        let msgs = [ChatMessage::user("Hi")];
        let opts = ChatTemplateOptions::no_think();

        let d_hy4 = dialect_for_model("Hy4-Flash-NVFP4");
        assert_eq!(d_hy4.name(), "hy4");
        assert_eq!(d_hy4.think_tags(), (THINK_BEGIN_TOKEN, THINK_END_TOKEN));
        assert!(d_hy4
            .format_with_tools(&msgs, &[], &opts)
            .contains(dialects::HY_START_TOKEN));

        let d_q4 = dialect_for_model("Qwen4-35B-A3B-NVFP4");
        assert_eq!(d_q4.name(), "qwen4");
        assert_eq!(d_q4.think_tags(), ("<think>", "</think>"));
        assert!(d_q4
            .format_with_tools(&msgs, &[], &opts)
            .contains("<|im_start|>"));

        let d_ds = dialect_for_model("DeepSeek-V4.1-Flash");
        assert_eq!(d_ds.name(), "deepseek_v41");
        assert_eq!(
            d_ds.think_tags(),
            (DSV41_THINK_BEGIN_TOKEN, DSV41_THINK_END_TOKEN)
        );
        assert!(d_ds
            .format_with_tools(&msgs, &[], &opts)
            .contains(DSV41_BOS_TOKEN));
    }

    #[test]
    fn prefix_block_hashes_share_common_prefix_and_diverge_on_edit() {
        let mut a: Vec<i32> = (10..50).collect(); // 40 tokens -> 2 full 16-token blocks
        let mut b = a.clone();
        // Modify only in the partial trailing block (index 35 >= 32)
        b[35] = 9999;
        let ha = compute_prefix_block_hashes(&a, 16);
        let hb = compute_prefix_block_hashes(&b, 16);
        assert_eq!(ha.len(), 2);
        assert_eq!(ha, hb);

        // Modify block 1 (index 20): block 0 stays identical, block 1 diverges
        let mut c = a.clone();
        c[20] = 7777;
        let hc = compute_prefix_block_hashes(&c, 16);
        assert_eq!(ha[0], hc[0]);
        assert_ne!(ha[1], hc[1]);

        // Modify block 0 (index 3): chained rolling hash diverges for BOTH block 0 and block 1
        a[3] = 5555;
        let ha2 = compute_prefix_block_hashes(&a, 16);
        assert_ne!(ha2[0], hb[0]);
        assert_ne!(ha2[1], hb[1]);
        assert!(compute_prefix_block_hashes(&a, 0).is_empty());
    }
}
