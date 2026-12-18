//! Pure-Rust Hugging Face `tokenizer.json` ByteLevel BPE Tokenizer.
//!
//! Matches `Hy4-Flash-NVFP4`'s exact 4-stage `Sequence` pre-tokenizer,
//! leftmost-longest `added_tokens` matcher, GPT-2 ByteLevel mapping,
//! ID-indexed BPE merge engine, and streaming UTF-8 incremental decoder.

use crate::json::{JsonCursor, JsonError};
use crate::structured::SchemaVocabIndex;
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(JsonError),
    Format(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "tokenizer I/O error: {e}"),
            Self::Json(e) => write!(f, "tokenizer JSON error: {e}"),
            Self::Format(msg) => write!(f, "tokenizer format error: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<JsonError> for TokenizerError {
    fn from(e: JsonError) -> Self {
        Self::Json(e)
    }
}

/// GPT-2 / Hugging Face `ByteLevel` byte -> Unicode char mapping.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut table = ['\0'; 256];
    let mut next_cp: u32 = 256;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap_or('\0');
        } else {
            table[b] = char::from_u32(next_cp).unwrap_or('\0');
            next_cp += 1;
        }
    }
    table
}

/// Inverse lookup table for GPT-2 `ByteLevel`: maps Unicode codepoints `0..=323` back to raw byte.
const INVALID_BYTE: u16 = 0xFFFF;

fn build_unicode_to_bytes(b2u: &[char; 256]) -> [u16; 324] {
    let mut inv = [INVALID_BYTE; 324];
    for (b, &ch) in b2u.iter().enumerate() {
        let cp = ch as usize;
        if cp < inv.len() {
            inv[cp] = b as u16;
        }
    }
    inv
}

/// Decode a ByteLevel-encoded string (e.g. `"ĠParis"` -> `b" Paris"`) into raw bytes.
pub fn decode_byte_level_str(s: &str, u2b: &[u16; 324]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as usize;
        if cp < u2b.len() && u2b[cp] != INVALID_BYTE {
            out.push(u2b[cp] as u8);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, usize)>,
    token: Option<(u32, bool)>,
}

/// Leftmost-longest matcher for `added_tokens` with an O(1) first-byte skip table.
struct AddedTokenMatcher {
    first_byte: [bool; 256],
    nodes: Vec<TrieNode>,
}

impl AddedTokenMatcher {
    fn new(tokens: &[AddedToken]) -> Self {
        let mut first_byte = [false; 256];
        let mut nodes = vec![TrieNode::default()];
        for tok in tokens {
            let bytes = tok.content.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            first_byte[bytes[0] as usize] = true;
            let mut cur = 0usize;
            for &b in bytes {
                if let Some(&(_, next)) = nodes[cur].children.iter().find(|&&(ch, _)| ch == b) {
                    cur = next;
                } else {
                    let next = nodes.len();
                    nodes[cur].children.push((b, next));
                    nodes.push(TrieNode::default());
                    cur = next;
                }
            }
            nodes[cur].token = Some((tok.id, tok.special));
        }
        Self { first_byte, nodes }
    }

    /// Return `(matched_byte_len, token_id)` for the longest added token at `bytes[start..]`.
    #[inline]
    fn longest_match(&self, bytes: &[u8], start: usize) -> Option<(usize, u32)> {
        let b0 = bytes[start];
        if !self.first_byte[b0 as usize] {
            return None;
        }
        let mut cur = 0usize;
        let mut best: Option<(usize, u32)> = None;
        let mut i = start;
        while i < bytes.len() {
            let b = bytes[i];
            if let Some(&(_, next)) = self.nodes[cur].children.iter().find(|&&(ch, _)| ch == b) {
                cur = next;
                i += 1;
                if let Some((id, _)) = self.nodes[cur].token {
                    best = Some((i - start, id));
                }
            } else {
                break;
            }
        }
        best
    }
}

/* ============================================================================
 * Exact 3-Stage Unicode Pre-Tokenizer Matching Hy4-Flash-NVFP4 tokenizer.json
 * ============================================================================
 * Stage 1: Split(Regex("\p{N}{1,3}"), Isolated)
 * Stage 2: Split(Regex("[一-龥぀-ゟ゠-ヿ]+"), Isolated)
 * Stage 3: Split(Regex(
 *     [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
 *   | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *   |  ?[\p{P}\p{S}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 * ), Isolated)
 */

#[inline]
fn is_cjk_stage2(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

#[inline]
fn is_unicode_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

#[inline]
fn is_unicode_format(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x00AD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
    )
}

#[inline]
fn is_unicode_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        c.is_alphabetic() && !is_unicode_mark(c)
    }
}

#[inline]
fn is_unicode_letter_or_mark(c: char) -> bool {
    is_unicode_letter(c) || is_unicode_mark(c)
}

#[inline]
fn is_unicode_punct_or_symbol(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    if c.is_alphabetic()
        || c.is_numeric()
        || c.is_whitespace()
        || c.is_control()
        || is_unicode_mark(c)
        || is_unicode_format(c)
    {
        return false;
    }
    true
}

fn pre_tokenize_hy4<'a>(input: &'a str, out: &mut Vec<&'a str>) {
    // Stage 1: Split(\p{N}{1,3}, Isolated)
    let mut stage1 = Vec::new();
    split_numbers_1_to_3(input, &mut stage1);

    // Stage 2: Split([一-龥぀-ゟ゠-ヿ]+, Isolated)
    let mut stage2 = Vec::new();
    for piece in stage1 {
        split_cjk_runs(piece, &mut stage2);
    }

    // Stage 3: Split(Hy4 main regex, Isolated)
    for piece in stage2 {
        split_stage3(piece, out);
    }
}

fn split_numbers_1_to_3<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let mut gap_start = 0usize;
    let bytes = s.as_bytes();
    while let Some(ch) = s[i..].chars().next() {
        if ch.is_numeric() {
            if gap_start < i {
                out.push(&s[gap_start..i]);
            }
            let num_start = i;
            let mut count = 0usize;
            while count < 3 {
                let Some(nc) = s[i..].chars().next() else {
                    break;
                };
                if !nc.is_numeric() {
                    break;
                }
                i += nc.len_utf8();
                count += 1;
            }
            out.push(&s[num_start..i]);
            gap_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    if gap_start < bytes.len() {
        out.push(&s[gap_start..]);
    }
}

fn split_cjk_runs<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let mut gap_start = 0usize;
    while let Some(ch) = s[i..].chars().next() {
        if is_cjk_stage2(ch) {
            if gap_start < i {
                out.push(&s[gap_start..i]);
            }
            let run_start = i;
            i += ch.len_utf8();
            while let Some(nc) = s[i..].chars().next() {
                if !is_cjk_stage2(nc) {
                    break;
                }
                i += nc.len_utf8();
            }
            out.push(&s[run_start..i]);
            gap_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    if gap_start < s.len() {
        out.push(&s[gap_start..]);
    }
}

fn match_stage3_at(s: &str, start: usize) -> Option<usize> {
    let rest = &s[start..];
    let mut chars = rest.char_indices();
    let (_, c0) = chars.next()?;
    let c0_len = c0.len_utf8();

    // Alt 1: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if c0.is_ascii_punctuation() {
        let mut end = c0_len;
        let mut matched_alpha = false;
        for (idx, ch) in rest[c0_len..].char_indices() {
            if ch.is_ascii_alphabetic() {
                matched_alpha = true;
                end = c0_len + idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if matched_alpha {
            return Some(start + end);
        }
    }

    // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    // Case 2a: optional prefix char matches c0, followed by [\p{L}\p{M}]+
    if c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !is_unicode_punct_or_symbol(c0) {
        let mut end = c0_len;
        let mut matched_lm = false;
        for (idx, ch) in rest[c0_len..].char_indices() {
            if is_unicode_letter_or_mark(ch) {
                matched_lm = true;
                end = c0_len + idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if matched_lm {
            return Some(start + end);
        }
    }
    // Case 2b: no prefix char, c0 itself starts [\p{L}\p{M}]+
    if is_unicode_letter_or_mark(c0) {
        let mut end = c0_len;
        for (idx, ch) in rest[c0_len..].char_indices() {
            if is_unicode_letter_or_mark(ch) {
                end = c0_len + idx + ch.len_utf8();
            } else {
                break;
            }
        }
        return Some(start + end);
    }

    // Alt 3:  ?[\p{P}\p{S}]+[\r\n]*
    {
        let ps_start = if c0 == ' ' { c0_len } else { 0 };
        let mut end = ps_start;
        let mut matched_ps = false;
        for (idx, ch) in rest[ps_start..].char_indices() {
            if is_unicode_punct_or_symbol(ch) {
                matched_ps = true;
                end = ps_start + idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if matched_ps {
            for ch in rest[end..].chars() {
                if ch == '\r' || ch == '\n' {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            return Some(start + end);
        }
    }

    // Alt 4: \s*[\r\n]+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end: Option<usize> = None;
        let mut ws_count = 0usize;
        let mut prev_ws_end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = idx + ch.len_utf8();
                ws_count += 1;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(ws_end);
                }
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl_end {
            return Some(start + nl_end);
        }
        // Alt 5: \s+(?!\S)
        if ws_end == rest.len() {
            return Some(start + ws_end);
        }
        if ws_count >= 2 {
            return Some(start + prev_ws_end);
        }
        // Alt 6: \s+
        return Some(start + ws_end);
    }

    None
}

fn split_stage3<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let mut gap_start = 0usize;
    while i < s.len() {
        if let Some(end) = match_stage3_at(s, i) {
            if gap_start < i {
                out.push(&s[gap_start..i]);
            }
            out.push(&s[i..end]);
            i = end;
            gap_start = end;
        } else if let Some(ch) = s[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    if gap_start < s.len() {
        out.push(&s[gap_start..]);
    }
}

/* ============================================================================
 * Exact Unicode Pre-Tokenizer Matching Qwen4-35B-A3B tokenizer-compat/tokenizer.json
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 * | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 * | \p{N}
 * |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+
 * ============================================================================ */

fn match_qwen4_at(s: &str, start: usize) -> Option<usize> {
    let rest = &s[start..];
    let mut chars = rest.chars();
    let c0 = chars.next()?;
    let b = rest.as_bytes();

    // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if b[0] == b'\'' && b.len() >= 2 {
        let b1 = b[1].to_ascii_lowercase();
        if b.len() >= 3 {
            let b2 = b[2].to_ascii_lowercase();
            if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return Some(start + 3);
            }
        }
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return Some(start + 2);
        }
    }

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if is_unicode_letter_or_mark(c0) {
        let mut end = c0.len_utf8();
        for ch in rest[end..].chars() {
            if is_unicode_letter_or_mark(ch) {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        return Some(start + end);
    }
    if c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !c0.is_numeric() {
        let after_c0 = c0.len_utf8();
        if let Some(c1) = rest[after_c0..].chars().next() {
            if is_unicode_letter_or_mark(c1) {
                let mut end = after_c0 + c1.len_utf8();
                for ch in rest[end..].chars() {
                    if is_unicode_letter_or_mark(ch) {
                        end += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some(start + end);
            }
        }
    }

    // Alt 3: \p{N}
    if c0.is_numeric() {
        return Some(start + c0.len_utf8());
    }

    // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let is_qwen_sym =
        |c: char| !c.is_whitespace() && !is_unicode_letter_or_mark(c) && !c.is_numeric();
    let sym_start = if c0 == ' ' {
        match rest[1..].chars().next() {
            Some(c1) if is_qwen_sym(c1) => Some(1usize),
            _ => None,
        }
    } else if is_qwen_sym(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(mut end) = sym_start {
        for ch in rest[end..].chars() {
            if is_qwen_sym(ch) {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        for ch in rest[end..].chars() {
            if ch == '\r' || ch == '\n' {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        return Some(start + end);
    }

    // Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end: Option<usize> = None;
        let mut ws_count = 0usize;
        let mut prev_ws_end = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = idx + ch.len_utf8();
                ws_count += 1;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(ws_end);
                }
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl_end {
            return Some(start + nl_end);
        }
        if ws_end == rest.len() {
            return Some(start + ws_end);
        }
        if ws_count >= 2 {
            return Some(start + prev_ws_end);
        }
        return Some(start + ws_end);
    }

    None
}

fn pre_tokenize_qwen4<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let mut gap_start = 0usize;
    while i < s.len() {
        if let Some(end) = match_qwen4_at(s, i) {
            if gap_start < i {
                out.push(&s[gap_start..i]);
            }
            out.push(&s[i..end]);
            i = end;
            gap_start = end;
        } else if let Some(ch) = s[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    if gap_start < s.len() {
        out.push(&s[gap_start..]);
    }
}

/// Core pure-Rust Hugging Face ByteLevel BPE Tokenizer.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_id: [Option<u32>; 256],
    byte_to_unicode: [char; 256],
    unicode_to_byte: [u16; 324],
    /// Pre-decoded raw bytes for regular BPE tokens (`id -> bytes`).
    id_to_bytes: Vec<Option<Vec<u8>>>,
    /// Added tokens (special and non-special) keyed by ID: `(content, is_special)`.
    added_by_id: HashMap<u32, (String, bool)>,
    added_matcher: AddedTokenMatcher,
    vocab_size: usize,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    eot_token_id: Option<u32>,
    schema_vocab_index: OnceLock<Arc<SchemaVocabIndex>>,
}

impl Tokenizer {
    /// Load from a Hugging Face model directory (`tokenizer.json` or `tokenizer-compat/tokenizer.json`
    /// plus optional `tokenizer_config.json`).
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let dir = model_dir.as_ref();
        let (tok_path, cfg_dir) = if dir.join("tokenizer.json").exists() {
            (dir.join("tokenizer.json"), dir.to_path_buf())
        } else {
            let compat = dir.join("tokenizer-compat");
            (compat.join("tokenizer.json"), compat)
        };
        let mut tok = Self::from_file(&tok_path)?;
        let cfg_path = cfg_dir.join("tokenizer_config.json");
        if cfg_path.exists() {
            if let Ok(cfg_str) = fs::read_to_string(&cfg_path) {
                tok.apply_tokenizer_config(&cfg_str);
            }
        }
        Ok(tok)
    }

    /// Load directly from a Hugging Face `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let bytes = fs::read(path)?;
        Self::from_json_bytes(&bytes)
    }

    /// Parse Hugging Face `tokenizer.json` using a fast zero-DOM streaming scanner.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let mut cursor = JsonCursor::new(bytes);
        cursor.expect_byte(b'{')?;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut raw_merges: Vec<(String, String)> = Vec::new();
        let mut added_tokens: Vec<AddedToken> = Vec::new();

        if cursor.peek() != Some(b'}') {
            loop {
                let key = cursor.parse_string()?;
                cursor.expect_byte(b':')?;
                match key.as_str() {
                    "added_tokens" => {
                        parse_added_tokens(&mut cursor, &mut added_tokens)?;
                    }
                    "model" => {
                        parse_model_section(&mut cursor, &mut vocab, &mut raw_merges)?;
                    }
                    _ => {
                        cursor.skip_value()?;
                    }
                }
                match cursor.peek() {
                    Some(b',') => cursor.pos += 1,
                    Some(b'}') => {
                        cursor.pos += 1;
                        break;
                    }
                    _ => return Err(cursor.err("expected ',' or '}' at top level").into()),
                }
            }
        } else {
            cursor.pos += 1;
        }
        cursor.skip_ws();

        if vocab.is_empty() {
            return Err(TokenizerError::Format(
                "tokenizer.json missing model.vocab".to_string(),
            ));
        }

        Self::from_parts(vocab, raw_merges, added_tokens)
    }

    /// Construct a `Tokenizer` directly from vocab, merges, and added tokens (ideal for tests).
    pub fn from_parts(
        vocab: HashMap<String, u32>,
        raw_merges: Vec<(String, String)>,
        added_tokens: Vec<AddedToken>,
    ) -> Result<Self, TokenizerError> {
        let byte_to_unicode = bytes_to_unicode();
        let unicode_to_byte = build_unicode_to_bytes(&byte_to_unicode);

        let mut byte_to_id = [None; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = byte_to_unicode[b].encode_utf8(&mut char_buf);
            if let Some(&id) = vocab.get(s) {
                byte_to_id[b] = Some(id);
            }
        }

        let mut merges = HashMap::with_capacity(raw_merges.len());
        let mut joined = String::new();
        for (rank, (a, b)) in raw_merges.into_iter().enumerate() {
            if let (Some(&id_a), Some(&id_b)) = (vocab.get(&a), vocab.get(&b)) {
                joined.clear();
                joined.push_str(&a);
                joined.push_str(&b);
                if let Some(&id_ab) = vocab.get(&joined) {
                    merges.entry((id_a, id_b)).or_insert((rank as u32, id_ab));
                }
            }
        }

        let max_vocab_id = vocab.values().copied().max().unwrap_or(0);
        let max_added_id = added_tokens.iter().map(|t| t.id).max().unwrap_or(0);
        let max_id = max_vocab_id.max(max_added_id) as usize;
        let vocab_size = max_id + 1;

        let mut id_to_bytes = vec![None; vocab_size];
        for (tok_str, &id) in &vocab {
            let raw = decode_byte_level_str(tok_str, &unicode_to_byte);
            id_to_bytes[id as usize] = Some(raw);
        }

        let mut added_by_id = HashMap::with_capacity(added_tokens.len());
        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut pad_token_id = None;
        let mut eot_token_id = None;
        for at in &added_tokens {
            added_by_id.insert(at.id, (at.content.clone(), at.special));
            match at.content.as_str() {
                "<｜hy_start:opensource｜>"
                | "<｜begin▁of▁sentence｜>"
                | "<|startoftext|>"
                | "<|begin_of_text|>"
                | "<s>" => {
                    bos_token_id.get_or_insert(at.id);
                }
                "<｜hy_end:opensource｜>"
                | "<｜end▁of▁sentence｜>"
                | "<|eos|>"
                | "<|endoftext|>"
                | "</s>" => {
                    eos_token_id.get_or_insert(at.id);
                }
                "<｜hy_pad:opensource｜>" | "<｜▁pad▁｜>" | "<|pad|>" => {
                    pad_token_id.get_or_insert(at.id);
                }
                "<｜hy_EOT｜>" | "<|eot_id|>" | "<|im_end|>" => {
                    eot_token_id.get_or_insert(at.id);
                }
                _ => {}
            }
        }
        let added_matcher = AddedTokenMatcher::new(&added_tokens);

        Ok(Self {
            vocab,
            merges,
            byte_to_id,
            byte_to_unicode,
            unicode_to_byte,
            id_to_bytes,
            added_by_id,
            added_matcher,
            vocab_size,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            eot_token_id,
            schema_vocab_index: OnceLock::new(),
        })
    }

    /// Minimal built-in byte-level tokenizer for `--dummy-weights` mode without a model directory.
    pub fn dummy() -> Self {
        let b2u = bytes_to_unicode();
        let mut vocab = HashMap::with_capacity(256);
        for b in 0..256u32 {
            vocab.insert(b2u[b as usize].to_string(), b);
        }
        let added = vec![
            AddedToken {
                id: 120_000,
                content: "<｜hy_start:opensource｜>".to_string(),
                special: true,
            },
            AddedToken {
                id: 120_001,
                content: "<｜hy_middle:opensource｜>".to_string(),
                special: true,
            },
            AddedToken {
                id: 120_002,
                content: "<｜hy_pad:opensource｜>".to_string(),
                special: true,
            },
            AddedToken {
                id: 120_008,
                content: "<｜hy_EOT｜>".to_string(),
                special: true,
            },
            AddedToken {
                id: 120_025,
                content: "<｜hy_end:opensource｜>".to_string(),
                special: true,
            },
            AddedToken {
                id: 120_029,
                content: "<think:opensource>".to_string(),
                special: false,
            },
            AddedToken {
                id: 120_030,
                content: "</think:opensource>".to_string(),
                special: false,
            },
            AddedToken {
                id: 120_039,
                content: "<｜reasoning_mode:opensource｜>".to_string(),
                special: true,
            },
        ];
        match Self::from_parts(vocab, Vec::new(), added) {
            Ok(tok) => tok,
            Err(_) => Self {
                vocab: HashMap::new(),
                merges: HashMap::new(),
                byte_to_id: [None; 256],
                byte_to_unicode: b2u,
                unicode_to_byte: [u16::MAX; 324],
                id_to_bytes: Vec::new(),
                added_by_id: HashMap::new(),
                added_matcher: AddedTokenMatcher::new(&[]),
                vocab_size: 0,
                bos_token_id: None,
                eos_token_id: None,
                pad_token_id: None,
                eot_token_id: None,
                schema_vocab_index: OnceLock::new(),
            },
        }
    }

    fn apply_tokenizer_config(&mut self, cfg_json: &str) {
        fn extract(v: &crate::json::JsonValue) -> Option<&str> {
            v.as_str()
                .or_else(|| v.get("content").and_then(crate::json::JsonValue::as_str))
        }
        if let Ok(val) = crate::json::parse_json(cfg_json) {
            if let Some(bos) = val.get("bos_token").and_then(extract) {
                if let Some(id) = self.token_to_id(bos) {
                    self.bos_token_id = Some(id);
                }
            }
            if let Some(eos) = val.get("eos_token").and_then(extract) {
                if let Some(id) = self.token_to_id(eos) {
                    self.eos_token_id = Some(id);
                }
            }
            if let Some(pad) = val.get("pad_token").and_then(extract) {
                if let Some(id) = self.token_to_id(pad) {
                    self.pad_token_id = Some(id);
                }
            }
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    pub fn eot_token_id(&self) -> Option<u32> {
        self.eot_token_id
    }

    pub fn is_qwen_chatml(&self) -> bool {
        self.added_by_id.values().any(|(s, _)| s == "<|im_start|>")
    }

    pub fn is_deepseek_v41(&self) -> bool {
        self.added_by_id
            .values()
            .any(|(s, _)| s == "<｜begin▁of▁sentence｜>")
            && self.added_by_id.values().any(|(s, _)| s == "<｜System｜>")
    }

    /// Standard stop token IDs for generation (EOS + EOT + <|endoftext|> if present).
    pub fn stop_token_ids(&self) -> Vec<i32> {
        let mut stops = Vec::new();
        if let Some(eos) = self.eos_token_id {
            stops.push(eos as i32);
        }
        if let Some(eot) = self.eot_token_id {
            if !stops.contains(&(eot as i32)) {
                stops.push(eot as i32);
            }
        }
        if let Some(endoftext) = self.token_to_id("<|endoftext|>") {
            if !stops.contains(&(endoftext as i32)) {
                stops.push(endoftext as i32);
            }
        }
        stops
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        for (&id, (content, _)) in &self.added_by_id {
            if content == token {
                return Some(id);
            }
        }
        self.vocab.get(token).copied()
    }

    /// Encode text into token IDs (`u32`). Set `add_bos = true` to prepend BOS token when present.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        // Split on added_tokens (leftmost-longest match) BEFORE pre-tokenization.
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < bytes.len() {
            if let Some((mlen, tid)) = self.added_matcher.longest_match(bytes, pos) {
                if seg_start < pos {
                    self.encode_regular_segment(&text[seg_start..pos], &mut out);
                }
                out.push(tid);
                pos += mlen;
                seg_start = pos;
            } else if let Some(ch) = text[pos..].chars().next() {
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if seg_start < bytes.len() {
            self.encode_regular_segment(&text[seg_start..], &mut out);
        }
        out
    }

    /// Convenience helper returning `Vec<i32>` directly for `loom-ffi` calls.
    pub fn encode_i32(&self, text: &str, add_bos: bool) -> Vec<i32> {
        self.encode(text, add_bos)
            .into_iter()
            .map(|id| id as i32)
            .collect()
    }

    fn encode_regular_segment(&self, segment: &str, out: &mut Vec<u32>) {
        let mut pieces = Vec::new();
        if self.is_qwen_chatml() {
            pre_tokenize_qwen4(segment, &mut pieces);
        } else {
            pre_tokenize_hy4(segment, &mut pieces);
        }
        for piece in pieces {
            self.encode_bpe_piece(piece.as_bytes(), out);
        }
    }

    fn encode_bpe_piece(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        if piece_bytes.is_empty() {
            return;
        }
        // Fast check: whole piece already in vocab (common for single-token words? Check via byte_to_id first).
        let mut ids: Vec<u32> = Vec::with_capacity(piece_bytes.len());
        for &b in piece_bytes {
            if let Some(id) = self.byte_to_id[b as usize] {
                ids.push(id);
            } else {
                let mut buf = [0u8; 4];
                let s = self.byte_to_unicode[b as usize].encode_utf8(&mut buf);
                if let Some(&id) = self.vocab.get(s) {
                    ids.push(id);
                }
            }
        }

        if ids.len() <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        let mut next_ids: Vec<u32> = Vec::with_capacity(ids.len());
        loop {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                        best_merged = merged;
                    }
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            next_ids.clear();
            let mut i = 0usize;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next_ids.push(best_merged);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            std::mem::swap(&mut ids, &mut next_ids);
            if ids.len() <= 1 {
                break;
            }
        }

        out.extend_from_slice(&ids);
    }

    /// Decode a slice of token IDs into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut dec = StreamingDecoder::new();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push_token(self, id, skip_special_tokens));
        }
        out.push_str(&dec.flush());
        out
    }

    /// Decode a slice of `i32` token IDs (ignoring negative IDs).
    pub fn decode_i32(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut dec = StreamingDecoder::new();
        let mut out = String::new();
        for &id in ids {
            if id >= 0 {
                out.push_str(&dec.push_token(self, id as u32, skip_special_tokens));
            }
        }
        out.push_str(&dec.flush());
        out
    }

    /// Expose raw ByteLevel mapping for diagnostics/tests.
    pub fn decode_token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes
            .get(id as usize)
            .and_then(|opt| opt.as_deref())
    }

    /// Check if `id` is an added token (`Some((content, is_special))`).
    pub fn added_token_info(&self, id: u32) -> Option<(&str, bool)> {
        self.added_by_id.get(&id).map(|(s, sp)| (s.as_str(), *sp))
    }

    /// Lazily build and cache the structured-decoding vocabulary trie (0 cost when unused).
    pub fn schema_vocab_index(&self) -> Arc<SchemaVocabIndex> {
        Arc::clone(
            self.schema_vocab_index
                .get_or_init(|| Arc::new(SchemaVocabIndex::build(self))),
        )
    }

    /// Decode a single token ID into `(display_string, raw_utf8_bytes)` for OpenAI `logprobs`.
    pub fn token_text_and_bytes(&self, id: i32) -> (String, Vec<u8>) {
        if id < 0 {
            return (String::new(), Vec::new());
        }
        let tid = id as u32;
        if let Some((content, _)) = self.added_by_id.get(&tid) {
            return (content.clone(), content.as_bytes().to_vec());
        }
        if let Some(raw) = self.decode_token_bytes(tid) {
            let text = String::from_utf8_lossy(raw).into_owned();
            return (text, raw.to_vec());
        }
        (String::new(), Vec::new())
    }

    #[allow(dead_code)]
    fn _unicode_to_byte(&self) -> &[u16; 324] {
        &self.unicode_to_byte
    }
}

/// Streaming incremental UTF-8 decoder for SSE token streaming.
///
/// Buffers incomplete multi-byte UTF-8 trailing sequences (e.g. 3-byte Chinese
/// characters or 4-byte emojis split across 2+ BPE tokens) so every emitted SSE
/// chunk is guaranteed valid UTF-8 with zero mojibake.
#[derive(Debug, Default, Clone)]
pub struct StreamingDecoder {
    pending: Vec<u8>,
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Feed one generated token ID and return any newly completed valid UTF-8 text.
    pub fn push_token(
        &mut self,
        tokenizer: &Tokenizer,
        token_id: u32,
        skip_special_tokens: bool,
    ) -> String {
        let mut emitted = String::new();
        if let Some((content, is_special)) = tokenizer.added_token_info(token_id) {
            // Flush any dangling bytes before emitting an added token boundary.
            if !self.pending.is_empty() {
                emitted.push_str(&self.flush());
            }
            if !skip_special_tokens || !is_special {
                emitted.push_str(content);
            }
            return emitted;
        }

        if let Some(raw) = tokenizer.decode_token_bytes(token_id) {
            self.pending.extend_from_slice(raw);
            self.drain_valid_utf8(&mut emitted);
        }
        emitted
    }

    /// Flush any remaining bytes at end-of-stream (using U+FFFD if truncated).
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self, out: &mut String) {
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid_str) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(valid_str);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete trailing multi-byte sequence: keep waiting for next token!
                            break;
                        }
                        Some(bad_len) => {
                            // Truly invalid byte(s): emit replacement char and advance.
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                    }
                }
            }
        }
    }
}

fn parse_added_tokens(
    cursor: &mut JsonCursor<'_>,
    out: &mut Vec<AddedToken>,
) -> Result<(), TokenizerError> {
    if cursor.peek() == Some(b'n') {
        cursor.skip_value()?;
        return Ok(());
    }
    cursor.expect_byte(b'[')?;
    if cursor.peek() == Some(b']') {
        cursor.pos += 1;
        return Ok(());
    }
    loop {
        cursor.expect_byte(b'{')?;
        let mut id: Option<u32> = None;
        let mut content: Option<String> = None;
        let mut special = false;
        if cursor.peek() != Some(b'}') {
            loop {
                let k = cursor.parse_string()?;
                cursor.expect_byte(b':')?;
                match k.as_str() {
                    "id" => id = Some(cursor.parse_u32()?),
                    "content" => content = Some(cursor.parse_string()?),
                    "special" => special = cursor.parse_bool()?,
                    _ => cursor.skip_value()?,
                }
                match cursor.peek() {
                    Some(b',') => cursor.pos += 1,
                    Some(b'}') => {
                        cursor.pos += 1;
                        break;
                    }
                    _ => return Err(cursor.err("expected ',' or '}' in added_token").into()),
                }
            }
        } else {
            cursor.pos += 1;
        }
        if let (Some(id), Some(content)) = (id, content) {
            out.push(AddedToken {
                id,
                content,
                special,
            });
        }
        match cursor.peek() {
            Some(b',') => cursor.pos += 1,
            Some(b']') => {
                cursor.pos += 1;
                return Ok(());
            }
            _ => return Err(cursor.err("expected ',' or ']' in added_tokens").into()),
        }
    }
}

fn parse_model_section(
    cursor: &mut JsonCursor<'_>,
    vocab: &mut HashMap<String, u32>,
    merges: &mut Vec<(String, String)>,
) -> Result<(), TokenizerError> {
    cursor.expect_byte(b'{')?;
    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
        return Ok(());
    }
    loop {
        let key = cursor.parse_string()?;
        cursor.expect_byte(b':')?;
        match key.as_str() {
            "vocab" => parse_vocab(cursor, vocab)?,
            "merges" => parse_merges(cursor, merges)?,
            _ => cursor.skip_value()?,
        }
        match cursor.peek() {
            Some(b',') => cursor.pos += 1,
            Some(b'}') => {
                cursor.pos += 1;
                return Ok(());
            }
            _ => return Err(cursor.err("expected ',' or '}' in model").into()),
        }
    }
}

fn parse_vocab(
    cursor: &mut JsonCursor<'_>,
    vocab: &mut HashMap<String, u32>,
) -> Result<(), TokenizerError> {
    cursor.expect_byte(b'{')?;
    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
        return Ok(());
    }
    vocab.reserve(131_072);
    loop {
        let tok = cursor.parse_string()?;
        cursor.expect_byte(b':')?;
        let id = cursor.parse_u32()?;
        vocab.insert(tok, id);
        match cursor.peek() {
            Some(b',') => cursor.pos += 1,
            Some(b'}') => {
                cursor.pos += 1;
                return Ok(());
            }
            _ => return Err(cursor.err("expected ',' or '}' in vocab").into()),
        }
    }
}

/// Supports BOTH Hugging Face `merges` formats:
/// - string pairs: `"a b"`
/// - array pairs:  `["a", "b"]`
fn parse_merges(
    cursor: &mut JsonCursor<'_>,
    merges: &mut Vec<(String, String)>,
) -> Result<(), TokenizerError> {
    cursor.expect_byte(b'[')?;
    if cursor.peek() == Some(b']') {
        cursor.pos += 1;
        return Ok(());
    }
    merges.reserve(131_072);
    loop {
        match cursor.peek() {
            Some(b'"') => {
                let s = cursor.parse_string()?;
                if let Some((a, b)) = s.split_once(' ') {
                    merges.push((a.to_string(), b.to_string()));
                }
            }
            Some(b'[') => {
                cursor.pos += 1;
                let a = cursor.parse_string()?;
                cursor.expect_byte(b',')?;
                let b = cursor.parse_string()?;
                cursor.expect_byte(b']')?;
                merges.push((a, b));
            }
            _ => {
                return Err(cursor
                    .err("expected string or [a, b] array in merges")
                    .into())
            }
        }
        match cursor.peek() {
            Some(b',') => cursor.pos += 1,
            Some(b']') => {
                cursor.pos += 1;
                return Ok(());
            }
            _ => return Err(cursor.err("expected ',' or ']' in merges").into()),
        }
    }
}
