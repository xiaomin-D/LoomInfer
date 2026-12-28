//! Hugging Face `tokenizer.json` ByteLevel BPE Tokenizer.
//!
//! Supports metadata-driven pre-tokenization (Hy4/DeepSeek 3-stage Sequence,
//! Qwen/GPT-4 contraction regex, and plain ByteLevel), leftmost-longest
//! `added_tokens` matching, O(N log N) priority-queue BPE merging, and
//! streaming UTF-8 incremental decoding.

use crate::dialects::{dialect_for_kind, ChatDialect, DialectKind};
use crate::structured::SchemaVocabIndex;
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Safety ceiling on token IDs parsed from untrusted `tokenizer.json` files.
const MAX_VOCAB_ID: usize = 4_000_000;

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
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

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Pre-tokenizer strategy resolved from `tokenizer.json` metadata.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// 3-stage sequence: 1-3 digit runs, CJK runs, and punctuation/Unicode classes (Hy4, DeepSeek-V4.1).
    SequenceCjkNumeric,
    /// Contraction-aware single-stage regex (Qwen, GPT-4 / cl100k style).
    ContractionRegex,
    /// Case-aware o200k_base regex with 1-3 digit runs and trailing `/` punctuation (Muse Glimmer 1.5).
    O200kRegex,
    /// Plain ByteLevel without regex splitting.
    ByteLevelOnly,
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

// 3-stage Unicode pre-tokenizer matching Hy4-Flash tokenizer.json:
//   Stage 1: Split(Regex("\p{N}{1,3}"), Isolated)
//   Stage 2: Split(Regex("[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+"), Isolated)
//   Stage 3: Split(Regex(
//       [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//     | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//     |  ?[\p{P}\p{S}]+[\r\n]*
//     | \s*[\r\n]+
//     | \s+(?!\S)
//     | \s+
//   ), Isolated)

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

// Exact Unicode Pre-Tokenizer Matching Qwen4-35B-A3B tokenizer-compat/tokenizer.json
// (?i:'s|'t|'re|'ve|'m|'ll|'d)
// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// | \p{N}
// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+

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

// Exact o200k_base Pre-Tokenizer matching Muse-Glimmer-1.5-30B tokenizer.json:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+

// Exact Unicode General_Category=Lt (Titlecase_Letter, all 31 codepoints in Unicode).
const UNICODE_TITLECASE_LT: &[(u32, u32)] = &[
    (0x01C5, 0x01C5),
    (0x01C8, 0x01C8),
    (0x01CB, 0x01CB),
    (0x01F2, 0x01F2),
    (0x1F88, 0x1F8F),
    (0x1F98, 0x1F9F),
    (0x1FA8, 0x1FAF),
    (0x1FBC, 0x1FBC),
    (0x1FCC, 0x1FCC),
    (0x1FFC, 0x1FFC),
];

// Letters where Rust `char::is_lowercase()` (derived Lowercase property) is true
// while Unicode General_Category is Lm/Lo rather than Ll (e.g. 'ª', 'º', 'ʰ'..'ʸ').
const UNICODE_OTHER_LOWERCASE_LETTER: &[(u32, u32)] = &[
    (0x00AA, 0x00AA),
    (0x00BA, 0x00BA),
    (0x02B0, 0x02B8),
    (0x02C0, 0x02C1),
    (0x02E0, 0x02E4),
    (0x037A, 0x037A),
    (0x10FC, 0x10FC),
    (0x1D2C, 0x1D6A),
    (0x1D78, 0x1D78),
    (0x1D9B, 0x1DBF),
    (0x2071, 0x2071),
    (0x207F, 0x207F),
    (0x2090, 0x209C),
    (0x2C7C, 0x2C7D),
    (0xA69C, 0xA69D),
    (0xA770, 0xA770),
    (0xA7F2, 0xA7F4),
    (0xA7F8, 0xA7F9),
    (0xAB5C, 0xAB5F),
    (0xAB69, 0xAB69),
    (0x10780, 0x10780),
    (0x10783, 0x10785),
    (0x10787, 0x107B0),
    (0x107B2, 0x107BA),
    (0x1E030, 0x1E06D),
];

#[inline]
fn in_cp_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_unicode_gc_ll(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_lowercase();
    }
    if !is_unicode_letter(c) {
        return false;
    }
    let cp = c as u32;
    (c.is_lowercase() && !in_cp_ranges(cp, UNICODE_OTHER_LOWERCASE_LETTER)) || cp == 0x0295
}

#[inline]
fn is_unicode_gc_lu_or_lt(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_uppercase();
    }
    is_unicode_letter(c) && (c.is_uppercase() || in_cp_ranges(c as u32, UNICODE_TITLECASE_LT))
}

#[inline]
fn is_o200k_upper_class(c: char) -> bool {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] = (\p{L} \ \p{Ll}) U \p{M}
    is_unicode_mark(c) || (is_unicode_letter(c) && !is_unicode_gc_ll(c))
}

#[inline]
fn is_o200k_lower_class(c: char) -> bool {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}] = (\p{L} \ (\p{Lu} U \p{Lt})) U \p{M}
    is_unicode_mark(c) || (is_unicode_letter(c) && !is_unicode_gc_lu_or_lt(c))
}

#[inline]
fn is_o200k_prefix(c: char) -> bool {
    c != '\r' && c != '\n' && !is_unicode_letter(c) && !c.is_numeric()
}

#[inline]
fn o200k_contraction_len(s: &str, pos: usize) -> usize {
    let b = &s.as_bytes()[pos..];
    if b.len() >= 2 && b[0] == b'\'' {
        let b1 = b[1].to_ascii_lowercase();
        if b.len() >= 3 {
            let b2 = b[2].to_ascii_lowercase();
            if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return 3;
            }
        }
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return 2;
        }
    }
    0
}

fn match_o200k_alt1_body(rest: &str, body_start: usize) -> Option<usize> {
    let sub = &rest[body_start..];
    if sub.is_empty() {
        return None;
    }
    let mut u_end = 0usize;
    let mut last_in_l_end: Option<usize> = None;
    for (idx, ch) in sub.char_indices() {
        if is_o200k_upper_class(ch) {
            let next = idx + ch.len_utf8();
            if is_o200k_lower_class(ch) {
                last_in_l_end = Some(next);
            }
            u_end = next;
        } else {
            break;
        }
    }
    let mut l_end = u_end;
    for (idx, ch) in sub[u_end..].char_indices() {
        if is_o200k_lower_class(ch) {
            l_end = u_end + idx + ch.len_utf8();
        } else {
            break;
        }
    }
    let matched_end = if l_end > u_end { l_end } else { last_in_l_end? };
    let abs_end = body_start + matched_end;
    Some(abs_end + o200k_contraction_len(rest, abs_end))
}

fn match_o200k_alt2_body(rest: &str, body_start: usize) -> Option<usize> {
    let sub = &rest[body_start..];
    let first = sub.chars().next()?;
    if !is_o200k_upper_class(first) {
        return None;
    }
    let mut u_end = first.len_utf8();
    for ch in sub[u_end..].chars() {
        if is_o200k_upper_class(ch) {
            u_end += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut l_end = u_end;
    for ch in sub[u_end..].chars() {
        if is_o200k_lower_class(ch) {
            l_end += ch.len_utf8();
        } else {
            break;
        }
    }
    let abs_end = body_start + l_end;
    Some(abs_end + o200k_contraction_len(rest, abs_end))
}

fn match_o200k_at(s: &str, start: usize) -> Option<usize> {
    let rest = &s[start..];
    let c0 = rest.chars().next()?;
    let c0_len = c0.len_utf8();

    // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
    if is_o200k_prefix(c0) {
        if let Some(end) = match_o200k_alt1_body(rest, c0_len) {
            return Some(start + end);
        }
    }
    if let Some(end) = match_o200k_alt1_body(rest, 0) {
        return Some(start + end);
    }

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
    if is_o200k_prefix(c0) {
        if let Some(end) = match_o200k_alt2_body(rest, c0_len) {
            return Some(start + end);
        }
    }
    if let Some(end) = match_o200k_alt2_body(rest, 0) {
        return Some(start + end);
    }

    // Alt 3: \p{N}{1,3}
    if c0.is_numeric() {
        let mut end = c0_len;
        let mut count = 1usize;
        while count < 3 {
            let Some(nc) = rest[end..].chars().next() else {
                break;
            };
            if !nc.is_numeric() {
                break;
            }
            end += nc.len_utf8();
            count += 1;
        }
        return Some(start + end);
    }

    // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    let is_o200k_sym = |c: char| !c.is_whitespace() && !is_unicode_letter(c) && !c.is_numeric();
    let sym_start = if c0 == ' ' {
        match rest[1..].chars().next() {
            Some(c1) if is_o200k_sym(c1) => Some(1usize),
            _ => None,
        }
    } else if is_o200k_sym(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(mut end) = sym_start {
        for ch in rest[end..].chars() {
            if is_o200k_sym(ch) {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        for ch in rest[end..].chars() {
            if ch == '\r' || ch == '\n' || ch == '/' {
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

fn pre_tokenize_o200k<'a>(s: &'a str, out: &mut Vec<&'a str>) {
    let mut i = 0usize;
    let mut gap_start = 0usize;
    while i < s.len() {
        if let Some(end) = match_o200k_at(s, i) {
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

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + serde::Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct HfTokenizerFile {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<HfPreTokenizer>,
    model: HfBpeModel,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum HfPreTokenizer {
    Split {
        #[serde(default)]
        pattern: Option<HfSplitPattern>,
    },
    ByteLevel {
        #[serde(default)]
        use_regex: Option<bool>,
    },
    Sequence {
        #[serde(default)]
        pretokenizers: Vec<HfPreTokenizer>,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct HfSplitPattern {
    #[serde(rename = "Regex", default)]
    regex: Option<String>,
}

#[derive(Deserialize)]
struct HfTokenizerConfig {
    #[serde(default)]
    bos_token: Option<HfTokenField>,
    #[serde(default)]
    eos_token: Option<HfTokenField>,
    #[serde(default)]
    pad_token: Option<HfTokenField>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfTokenField {
    Str(String),
    Obj { content: Option<String> },
    Other(serde::de::IgnoredAny),
}

impl HfTokenField {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Obj { content } => content.as_deref(),
            Self::Other(ignored) => {
                let _ = ignored;
                None
            }
        }
    }
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfBpeModel {
    #[serde(default)]
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<HfMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMerge {
    Pair(String, String),
    Joined(String),
}

fn collect_pre_tokenizer_metadata<'a>(
    pt: &'a HfPreTokenizer,
    regexes: &mut Vec<&'a str>,
    has_split: &mut bool,
    byte_level_use_regex: &mut Option<bool>,
) {
    match pt {
        HfPreTokenizer::Split { pattern } => {
            *has_split = true;
            if let Some(pat) = pattern.as_ref().and_then(|p| p.regex.as_deref()) {
                regexes.push(pat);
            }
        }
        HfPreTokenizer::ByteLevel { use_regex } => {
            // Hugging Face ByteLevel defaults `use_regex` to true (GPT-2 regex split).
            *byte_level_use_regex = Some(use_regex.unwrap_or(true));
        }
        HfPreTokenizer::Sequence { pretokenizers } => {
            for child in pretokenizers {
                collect_pre_tokenizer_metadata(child, regexes, has_split, byte_level_use_regex);
            }
        }
        HfPreTokenizer::Other => {}
    }
}

fn detect_pre_tokenizer_kind(
    pre_tokenizer: Option<&HfPreTokenizer>,
    dialect_kind: DialectKind,
) -> PreTokenizerKind {
    if let Some(pt) = pre_tokenizer {
        let mut regexes = Vec::new();
        let mut has_split = false;
        let mut byte_level_use_regex = None;
        collect_pre_tokenizer_metadata(pt, &mut regexes, &mut has_split, &mut byte_level_use_regex);
        if regexes
            .iter()
            .any(|r| r.contains(r"\p{Lu}") && r.contains(r"\p{Ll}"))
        {
            return PreTokenizerKind::O200kRegex;
        }
        if regexes
            .iter()
            .any(|r| r.contains("'s|'t|'re") || r.contains("(?i:'s|'t|'re"))
        {
            return PreTokenizerKind::ContractionRegex;
        }
        if regexes.iter().any(|r| {
            r.contains(r"\p{N}{1,3}") || r.contains("\u{4E00}-\u{9FA5}") || r.contains("4E00")
        }) {
            return PreTokenizerKind::SequenceCjkNumeric;
        }
        if !has_split {
            match byte_level_use_regex {
                Some(false) => return PreTokenizerKind::ByteLevelOnly,
                Some(true) => return PreTokenizerKind::ContractionRegex,
                None => {}
            }
        }
    }
    match dialect_kind {
        DialectKind::Qwen4 => PreTokenizerKind::ContractionRegex,
        DialectKind::MuseGlimmer => PreTokenizerKind::O200kRegex,
        DialectKind::Hy4 | DialectKind::DeepSeekV41 => PreTokenizerKind::SequenceCjkNumeric,
    }
}

fn detect_dialect_kind(added_content_to_id: &HashMap<String, u32>) -> DialectKind {
    if added_content_to_id.contains_key("<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>")
        && added_content_to_id.contains_key("<\u{FF5C}System\u{FF5C}>")
    {
        DialectKind::DeepSeekV41
    } else if added_content_to_id.contains_key("<|start|>")
        && added_content_to_id.contains_key("<|message|>")
        && added_content_to_id.contains_key("<|eot|>")
    {
        DialectKind::MuseGlimmer
    } else if added_content_to_id.contains_key("<|im_start|>") {
        DialectKind::Qwen4
    } else {
        DialectKind::Hy4
    }
}

/// Hugging Face ByteLevel BPE Tokenizer.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_id: [Option<u32>; 256],
    byte_to_unicode: [char; 256],
    /// Pre-decoded raw bytes for regular BPE tokens (`id -> bytes`).
    id_to_bytes: Vec<Option<Vec<u8>>>,
    /// Added tokens (special and non-special) keyed by ID: `(content, is_special)`.
    added_by_id: HashMap<u32, (String, bool)>,
    /// O(1) lookup from added token content string to token ID.
    added_content_to_id: HashMap<String, u32>,
    added_matcher: AddedTokenMatcher,
    vocab_size: usize,
    dialect_kind: DialectKind,
    pre_tokenizer_kind: PreTokenizerKind,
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
                let _ = tok.apply_tokenizer_config(&cfg_str);
            }
        }
        Ok(tok)
    }

    /// Load directly from a Hugging Face `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let bytes = fs::read(path)?;
        Self::from_json_bytes(&bytes)
    }

    /// Parse Hugging Face `tokenizer.json` via `serde_json`.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let parsed: HfTokenizerFile = serde_json::from_slice(bytes)?;
        if parsed.model.vocab.is_empty() {
            return Err(TokenizerError::Format(
                "tokenizer.json missing model.vocab".to_string(),
            ));
        }
        let mut raw_merges = Vec::with_capacity(parsed.model.merges.len());
        for m in parsed.model.merges {
            match m {
                HfMerge::Pair(a, b) => raw_merges.push((a, b)),
                HfMerge::Joined(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        raw_merges.push((a.to_string(), b.to_string()));
                    }
                }
            }
        }
        let added_tokens = parsed
            .added_tokens
            .into_iter()
            .map(|t| AddedToken {
                id: t.id,
                content: t.content,
                special: t.special,
            })
            .collect();

        Self::from_parts_with_pre_tokenizer(
            parsed.model.vocab,
            raw_merges,
            added_tokens,
            parsed.pre_tokenizer.as_ref(),
        )
    }

    /// Construct a `Tokenizer` directly from vocab, merges, and added tokens.
    pub fn from_parts(
        vocab: HashMap<String, u32>,
        raw_merges: Vec<(String, String)>,
        added_tokens: Vec<AddedToken>,
    ) -> Result<Self, TokenizerError> {
        Self::from_parts_with_pre_tokenizer(vocab, raw_merges, added_tokens, None)
    }

    fn from_parts_with_pre_tokenizer(
        vocab: HashMap<String, u32>,
        raw_merges: Vec<(String, String)>,
        added_tokens: Vec<AddedToken>,
        pre_tokenizer_meta: Option<&HfPreTokenizer>,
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
        if max_id >= MAX_VOCAB_ID {
            return Err(TokenizerError::Format(format!(
                "tokenizer max token id {max_id} exceeds safety ceiling ({MAX_VOCAB_ID})"
            )));
        }
        let vocab_size = max_id + 1;

        let mut id_to_bytes = vec![None; vocab_size];
        for (tok_str, &id) in &vocab {
            let raw = decode_byte_level_str(tok_str, &unicode_to_byte);
            if let Some(slot) = id_to_bytes.get_mut(id as usize) {
                *slot = Some(raw);
            }
        }

        let mut added_by_id = HashMap::with_capacity(added_tokens.len());
        let mut added_content_to_id = HashMap::with_capacity(added_tokens.len());
        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut pad_token_id = None;
        let mut eot_token_id = None;
        for at in &added_tokens {
            added_by_id.insert(at.id, (at.content.clone(), at.special));
            added_content_to_id
                .entry(at.content.clone())
                .or_insert(at.id);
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
                | "<|end_of_text|>"
                | "</s>" => {
                    eos_token_id.get_or_insert(at.id);
                }
                "<｜hy_pad:opensource｜>"
                | "<｜▁pad▁｜>"
                | "<|pad|>"
                | "<|finetune_right_pad|>" => {
                    pad_token_id.get_or_insert(at.id);
                }
                "<｜hy_EOT｜>" | "<|eot_id|>" | "<|eot|>" | "<|im_end|>" => {
                    eot_token_id.get_or_insert(at.id);
                }
                _ => {}
            }
        }
        let added_matcher = AddedTokenMatcher::new(&added_tokens);
        let dialect_kind = detect_dialect_kind(&added_content_to_id);
        let pre_tokenizer_kind = detect_pre_tokenizer_kind(pre_tokenizer_meta, dialect_kind);

        Ok(Self {
            vocab,
            merges,
            byte_to_id,
            byte_to_unicode,
            id_to_bytes,
            added_by_id,
            added_content_to_id,
            added_matcher,
            vocab_size,
            dialect_kind,
            pre_tokenizer_kind,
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
                id_to_bytes: Vec::new(),
                added_by_id: HashMap::new(),
                added_content_to_id: HashMap::new(),
                added_matcher: AddedTokenMatcher::new(&[]),
                vocab_size: 0,
                dialect_kind: DialectKind::Hy4,
                pre_tokenizer_kind: PreTokenizerKind::SequenceCjkNumeric,
                bos_token_id: None,
                eos_token_id: None,
                pad_token_id: None,
                eot_token_id: None,
                schema_vocab_index: OnceLock::new(),
            },
        }
    }

    fn apply_tokenizer_config(&mut self, cfg_json: &str) -> Result<(), TokenizerError> {
        let cfg: HfTokenizerConfig = serde_json::from_str(cfg_json)?;
        if let Some(bos) = cfg.bos_token.as_ref().and_then(HfTokenField::as_str) {
            if let Some(id) = self.token_to_id(bos) {
                self.bos_token_id = Some(id);
            }
        }
        if let Some(eos) = cfg.eos_token.as_ref().and_then(HfTokenField::as_str) {
            if let Some(id) = self.token_to_id(eos) {
                self.eos_token_id = Some(id);
            }
        }
        if let Some(pad) = cfg.pad_token.as_ref().and_then(HfTokenField::as_str) {
            if let Some(id) = self.token_to_id(pad) {
                self.pad_token_id = Some(id);
            }
        }
        Ok(())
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

    pub fn dialect_kind(&self) -> DialectKind {
        self.dialect_kind
    }

    pub fn dialect(&self) -> &'static dyn ChatDialect {
        dialect_for_kind(self.dialect_kind)
    }

    pub fn pre_tokenizer_kind(&self) -> PreTokenizerKind {
        self.pre_tokenizer_kind
    }

    pub fn is_qwen_chatml(&self) -> bool {
        self.dialect_kind == DialectKind::Qwen4
    }

    pub fn is_deepseek_v41(&self) -> bool {
        self.dialect_kind == DialectKind::DeepSeekV41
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
        self.added_content_to_id
            .get(token)
            .copied()
            .or_else(|| self.vocab.get(token).copied())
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

    /// Encode text like `encode_i32`, except any added-token match equal to
    /// `excluded_special_id` (e.g. a model's image placeholder token ID) is NOT
    /// emitted as a special control ID and instead falls through to ordinary BPE
    /// tokenization. Chat template delimiters remain recognized as special tokens.
    pub fn encode_i32_excluding_special(
        &self,
        text: &str,
        add_bos: bool,
        excluded_special_id: i32,
    ) -> Vec<i32> {
        if excluded_special_id < 0 {
            return self.encode_i32(text, add_bos);
        }
        let excluded = excluded_special_id as u32;
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if !text.is_empty() {
            let bytes = text.as_bytes();
            let mut pos = 0usize;
            let mut seg_start = 0usize;
            while pos < bytes.len() {
                if let Some((mlen, tid)) = self.added_matcher.longest_match(bytes, pos) {
                    if tid != excluded {
                        if seg_start < pos {
                            self.encode_regular_segment(&text[seg_start..pos], &mut out);
                        }
                        out.push(tid);
                        pos += mlen;
                        seg_start = pos;
                        continue;
                    } else {
                        pos += mlen;
                        continue;
                    }
                }
                if let Some(ch) = text[pos..].chars().next() {
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            if seg_start < bytes.len() {
                self.encode_regular_segment(&text[seg_start..], &mut out);
            }
        }
        out.into_iter().map(|id| id as i32).collect()
    }

    fn encode_regular_segment(&self, segment: &str, out: &mut Vec<u32>) {
        match self.pre_tokenizer_kind {
            PreTokenizerKind::ByteLevelOnly => {
                self.encode_bpe_piece(segment.as_bytes(), out);
            }
            PreTokenizerKind::ContractionRegex => {
                let mut pieces = Vec::new();
                pre_tokenize_qwen4(segment, &mut pieces);
                for piece in pieces {
                    self.encode_bpe_piece(piece.as_bytes(), out);
                }
            }
            PreTokenizerKind::O200kRegex => {
                let mut pieces = Vec::new();
                pre_tokenize_o200k(segment, &mut pieces);
                for piece in pieces {
                    self.encode_bpe_piece(piece.as_bytes(), out);
                }
            }
            PreTokenizerKind::SequenceCjkNumeric => {
                let mut pieces = Vec::new();
                pre_tokenize_hy4(segment, &mut pieces);
                for piece in pieces {
                    self.encode_bpe_piece(piece.as_bytes(), out);
                }
            }
        }
    }

    fn encode_bpe_piece(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        if piece_bytes.is_empty() {
            return;
        }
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

        if ids.len() <= 16 {
            self.merge_bpe_small(&mut ids);
            out.extend_from_slice(&ids);
        } else {
            self.merge_bpe_heap(&ids, out);
        }
    }

    /// Low-overhead greedy merge for short pieces (<= 16 bytes).
    fn merge_bpe_small(&self, ids: &mut Vec<u32>) {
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
            std::mem::swap(ids, &mut next_ids);
            if ids.len() <= 1 {
                break;
            }
        }
    }

    /// O(N log N) priority-queue + doubly-linked-list BPE merge for longer pieces.
    fn merge_bpe_heap(&self, ids: &[u32], out: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        #[derive(Clone, Copy)]
        struct Node {
            id: u32,
            prev: usize,
            next: usize,
            alive: bool,
        }

        let n = ids.len();
        let mut nodes: Vec<Node> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| Node {
                id,
                prev: if i == 0 { NONE } else { i - 1 },
                next: if i + 1 == n { NONE } else { i + 1 },
                alive: true,
            })
            .collect();

        #[derive(Clone, Copy)]
        struct Candidate {
            rank: u32,
            left: usize,
            right: usize,
            exp_l: u32,
            exp_r: u32,
            merged: u32,
        }
        impl PartialEq for Candidate {
            fn eq(&self, other: &Self) -> bool {
                self.rank == other.rank && self.left == other.left
            }
        }
        impl Eq for Candidate {}
        impl Ord for Candidate {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.rank
                    .cmp(&other.rank)
                    .then_with(|| self.left.cmp(&other.left))
            }
        }
        impl PartialOrd for Candidate {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        // Min-heap ordered by (rank, left_idx) for deterministic left-to-right tie-breaking.
        let mut heap: BinaryHeap<Reverse<Candidate>> = BinaryHeap::with_capacity(n);
        for i in 0..n.saturating_sub(1) {
            let a = nodes[i].id;
            let b = nodes[i + 1].id;
            if let Some(&(rank, merged)) = self.merges.get(&(a, b)) {
                heap.push(Reverse(Candidate {
                    rank,
                    left: i,
                    right: i + 1,
                    exp_l: a,
                    exp_r: b,
                    merged,
                }));
            }
        }

        while let Some(Reverse(c)) = heap.pop() {
            if !nodes[c.left].alive
                || nodes[c.left].next != c.right
                || nodes[c.left].id != c.exp_l
                || !nodes[c.right].alive
                || nodes[c.right].id != c.exp_r
            {
                continue;
            }

            nodes[c.left].id = c.merged;
            nodes[c.right].alive = false;
            let after = nodes[c.right].next;
            nodes[c.left].next = after;
            if after != NONE {
                nodes[after].prev = c.left;
            }

            let before = nodes[c.left].prev;
            if before != NONE {
                let prev_id = nodes[before].id;
                if let Some(&(rank, new_merged)) = self.merges.get(&(prev_id, c.merged)) {
                    heap.push(Reverse(Candidate {
                        rank,
                        left: before,
                        right: c.left,
                        exp_l: prev_id,
                        exp_r: c.merged,
                        merged: new_merged,
                    }));
                }
            }
            if after != NONE {
                let next_id = nodes[after].id;
                if let Some(&(rank, new_merged)) = self.merges.get(&(c.merged, next_id)) {
                    heap.push(Reverse(Candidate {
                        rank,
                        left: c.left,
                        right: after,
                        exp_l: c.merged,
                        exp_r: next_id,
                        merged: new_merged,
                    }));
                }
            }
        }

        let mut cur = 0usize;
        while cur != NONE {
            out.push(nodes[cur].id);
            cur = nodes[cur].next;
        }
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

    /// Lazily build and cache the structured-decoding vocabulary trie.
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
                        None => break,
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_excessive_vocab_id_without_oom() {
        let bad = r#"{"model":{"type":"BPE","vocab":{"a":999999999},"merges":[]}}"#;
        let err = Tokenizer::from_json_bytes(bad.as_bytes());
        assert!(err.is_err());
    }

    #[test]
    fn pre_tokenizer_metadata_selects_expected_strategy() {
        let qwen_json = r#"{
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"}},
                    {"type": "ByteLevel"}
                ]
            },
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
        }"#;
        let tok = Tokenizer::from_json_bytes(qwen_json.as_bytes()).unwrap();
        assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::ContractionRegex);

        let bl_no_regex = r#"{
            "added_tokens": null,
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": false},
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
        }"#;
        let tok_bl = Tokenizer::from_json_bytes(bl_no_regex.as_bytes()).unwrap();
        assert_eq!(tok_bl.pre_tokenizer_kind(), PreTokenizerKind::ByteLevelOnly);

        let bl_default_regex = r#"{
            "pre_tokenizer": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
        }"#;
        let tok_gpt2 = Tokenizer::from_json_bytes(bl_default_regex.as_bytes()).unwrap();
        assert_eq!(
            tok_gpt2.pre_tokenizer_kind(),
            PreTokenizerKind::ContractionRegex
        );

        let muse_json = r#"{
            "added_tokens": [
                {"id": 200000, "content": "<|begin_of_text|>", "special": true},
                {"id": 200001, "content": "<|end_of_text|>", "special": true},
                {"id": 200007, "content": "<|eom|>", "special": true},
                {"id": 200008, "content": "<|eot|>", "special": true},
                {"id": 200018, "content": "<|finetune_right_pad|>", "special": true},
                {"id": 200022, "content": "<|start|>", "special": true},
                {"id": 200023, "content": "<|message|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
                    {"type": "ByteLevel", "use_regex": false}
                ]
            },
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
        }"#;
        let tok_muse = Tokenizer::from_json_bytes(muse_json.as_bytes()).unwrap();
        assert_eq!(tok_muse.dialect_kind(), DialectKind::MuseGlimmer);
        assert_eq!(tok_muse.pre_tokenizer_kind(), PreTokenizerKind::O200kRegex);
        assert_eq!(tok_muse.bos_token_id(), Some(200000));
        assert_eq!(tok_muse.eos_token_id(), Some(200001));
        assert_eq!(tok_muse.eot_token_id(), Some(200008));
        assert_eq!(tok_muse.pad_token_id(), Some(200018));
        assert_eq!(tok_muse.stop_token_ids(), vec![200001, 200008]);

        let mut pieces = Vec::new();
        pre_tokenize_o200k("Don't HTMLParser 1234567 ---///\n你A好", &mut pieces);
        assert_eq!(
            pieces,
            vec![
                "Don't",
                " HTMLParser",
                " ",
                "123",
                "456",
                "7",
                " ---///\n",
                "你A好"
            ]
        );

        pieces.clear();
        pre_tokenize_o200k("你aA好", &mut pieces);
        assert_eq!(pieces, vec!["你a", "A好"]);

        pieces.clear();
        pre_tokenize_o200k("fooBarBAZQuX", &mut pieces);
        assert_eq!(pieces, vec!["foo", "Bar", "BAZQu", "X"]);

        pieces.clear();
        pre_tokenize_o200k("hello   \n  world   ", &mut pieces);
        assert_eq!(pieces, vec!["hello", "   \n", " ", " world", "   "]);

        // Exact Unicode general-category parity: Lt (ǅ, ᾈ), Lm/Lo Other_Lowercase (ʰ, ª), Ll (ʕ)
        pieces.clear();
        pre_tokenize_o200k("aǅA", &mut pieces);
        assert_eq!(pieces, vec!["a", "ǅA"]);

        pieces.clear();
        pre_tokenize_o200k("aᾈA", &mut pieces);
        assert_eq!(pieces, vec!["a", "ᾈA"]);

        pieces.clear();
        pre_tokenize_o200k("ʰAa", &mut pieces);
        assert_eq!(pieces, vec!["ʰAa"]);

        pieces.clear();
        pre_tokenize_o200k("ªAa", &mut pieces);
        assert_eq!(pieces, vec!["ªAa"]);

        pieces.clear();
        pre_tokenize_o200k("ªA", &mut pieces);
        assert_eq!(pieces, vec!["ª", "A"]);

        pieces.clear();
        pre_tokenize_o200k("ʕAa", &mut pieces);
        assert_eq!(pieces, vec!["ʕ", "Aa"]);
    }

    #[test]
    fn heap_bpe_matches_small_path_on_long_repeated_input() {
        let b2u = bytes_to_unicode();
        let mut vocab = HashMap::new();
        for (b, &ch) in b2u.iter().enumerate() {
            vocab.insert(ch.to_string(), b as u32);
        }
        vocab.insert("aa".to_string(), 256);
        vocab.insert("aaaa".to_string(), 257);
        vocab.insert("ab".to_string(), 258);
        vocab.insert("aaab".to_string(), 259);
        let merges = vec![
            ("a".to_string(), "a".to_string()),
            ("a".to_string(), "b".to_string()),
            ("aa".to_string(), "aa".to_string()),
            ("aa".to_string(), "ab".to_string()),
        ];
        let tok = Tokenizer::from_parts(vocab, merges, Vec::new()).unwrap();

        // 4,096 bytes unbroken piece exercises O(N log N) heap path.
        let long_input = "aaaaab".repeat(600);
        let mut heap_out = Vec::new();
        let ids: Vec<u32> = long_input
            .bytes()
            .map(|b| tok.byte_to_id[b as usize].unwrap())
            .collect();
        tok.merge_bpe_heap(&ids, &mut heap_out);

        let mut small_ids = ids.clone();
        tok.merge_bpe_small(&mut small_ids);
        assert_eq!(heap_out, small_ids);
    }

    #[test]
    fn encode_excluding_special_preserves_scaffolding_and_neutralizes_literal_image_pad() {
        let b2u = bytes_to_unicode();
        let mut vocab = HashMap::new();
        for (b, &ch) in b2u.iter().enumerate() {
            vocab.insert(ch.to_string(), b as u32);
        }
        let added = vec![
            AddedToken {
                id: 1000,
                content: "<|im_start|>".to_string(),
                special: true,
            },
            AddedToken {
                id: 1001,
                content: "<|im_end|>".to_string(),
                special: true,
            },
            AddedToken {
                id: 1002,
                content: "<|image_pad|>".to_string(),
                special: true,
            },
        ];
        let tok = Tokenizer::from_parts(vocab, Vec::new(), added).unwrap();
        let text = "<|im_start|>Explain <|image_pad|><|im_end|>";
        let raw = tok.encode_i32(text, false);
        assert!(raw.contains(&1002));
        let safe = tok.encode_i32_excluding_special(text, false, 1002);
        assert_eq!(safe.first().copied(), Some(1000));
        assert_eq!(safe.last().copied(), Some(1001));
        assert!(!safe.contains(&1002));
        // Decoded plain text between delimiters still reconstructs `<|image_pad|>`.
        let middle: Vec<u32> = safe[1..safe.len() - 1]
            .iter()
            .map(|&id| id as u32)
            .collect();
        assert_eq!(tok.decode(&middle, false), "Explain <|image_pad|>");
    }
}
