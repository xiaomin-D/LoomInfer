//! Incremental JSON / JSON-Schema constrained decoding engine.
//!
//! Compiles OpenAI `response_format` (`json_object` / `json_schema`) into a flat
//! schema arena and drives an exact byte-level RFC 8259 / RFC 3629 state machine
//! over a lazily-cached compact vocabulary trie (`OnceLock` on [`Tokenizer`]).
//!
//! - **Zero startup overhead** when `response_format` is absent (lazy `VocabIndex`).
//! - **Sub-millisecond per-step logit bitset generation**: fast-path `memcpy` of
//!   precomputed plain-string token bitset + prefix-pruned compact CSR byte trie
//!   + per-decoder state cache.

use crate::bpe::Tokenizer;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

fn json_escape_inner(s: &str) -> Vec<u8> {
    let escaped = serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""));
    escaped
        .as_bytes()
        .get(1..escaped.len().saturating_sub(1))
        .unwrap_or(s.as_bytes())
        .to_vec()
}

const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_ACTIVE_BRANCHES: usize = 32;
const MAX_PLAIN_TOKEN_CHARS: usize = 32;
const MAX_STATE_CACHE_ENTRIES: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredError(pub String);

impl fmt::Display for StructuredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "structured output error: {}", self.0)
    }
}

impl std::error::Error for StructuredError {}

/// OpenAI / Responses API structured output format specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
}

impl ResponseFormat {
    pub fn is_constrained(&self) -> bool {
        !matches!(self, Self::Text)
    }
}

// Compact CSR Byte Trie over Vocabulary Tokens

#[derive(Default)]
struct BuildTrieNode {
    children: Vec<(u8, usize)>,
    tokens: Vec<u32>,
}

#[derive(Clone, Copy)]
struct CompactNode {
    edge_start: u32,
    edge_len: u16,
    tok_len: u16,
    tok_start: u32,
}

struct CompactTrie {
    nodes: Vec<CompactNode>,
    edge_bytes: Vec<u8>,
    edge_targets: Vec<u32>,
    tokens: Vec<u32>,
}

impl CompactTrie {
    fn from_builder(builder: Vec<BuildTrieNode>) -> Self {
        let mut nodes = Vec::with_capacity(builder.len());
        let mut edge_bytes = Vec::new();
        let mut edge_targets = Vec::new();
        let mut tokens = Vec::new();
        for mut bn in builder {
            bn.children.sort_unstable_by_key(|&(b, _)| b);
            let edge_start = edge_bytes.len() as u32;
            let edge_len = bn.children.len().min(u16::MAX as usize) as u16;
            for (b, tgt) in bn.children.into_iter().take(edge_len as usize) {
                edge_bytes.push(b);
                edge_targets.push(tgt as u32);
            }
            let tok_start = tokens.len() as u32;
            let tok_len = bn.tokens.len().min(u16::MAX as usize) as u16;
            for tid in bn.tokens.into_iter().take(tok_len as usize) {
                tokens.push(tid);
            }
            nodes.push(CompactNode {
                edge_start,
                edge_len,
                tok_len,
                tok_start,
            });
        }
        Self {
            nodes,
            edge_bytes,
            edge_targets,
            tokens,
        }
    }

    fn insert(builder: &mut Vec<BuildTrieNode>, bytes: &[u8], token_id: u32) {
        if bytes.is_empty() {
            return;
        }
        let mut cur = 0usize;
        for &b in bytes {
            let found = builder[cur]
                .children
                .iter()
                .find(|&&(ch, _)| ch == b)
                .map(|&(_, next)| next);
            if let Some(next) = found {
                cur = next;
            } else {
                let next = builder.len();
                builder[cur].children.push((b, next));
                builder.push(BuildTrieNode::default());
                cur = next;
            }
        }
        builder[cur].tokens.push(token_id);
    }

    #[inline]
    fn node(&self, idx: u32) -> Option<CompactNode> {
        self.nodes.get(idx as usize).copied()
    }
}

/// Precomputed per-vocabulary index for fast sub-millisecond logit bitset masking.
/// Built lazily ONCE per [`Tokenizer`] via `OnceLock` on the first constrained request.
pub struct SchemaVocabIndex {
    vocab_size: usize,
    num_words: usize,
    stop_bitset: Vec<u64>,
    has_stop_tokens: bool,
    full_trie: CompactTrie,
    plain_str_bitset: Vec<u64>,
    non_plain_str_trie: CompactTrie,
    max_plain_chars: usize,
}

impl SchemaVocabIndex {
    pub fn build(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.vocab_size().max(1);
        let num_words = vocab_size.div_ceil(64);

        let mut stop_bitset = vec![0u64; num_words];
        let mut has_stop_tokens = false;
        for sid in tokenizer.stop_token_ids() {
            if sid >= 0 && (sid as usize) < vocab_size {
                set_bit(&mut stop_bitset, sid as usize);
                has_stop_tokens = true;
            }
        }
        if !has_stop_tokens {
            if let Some(eos) = tokenizer.eos_token_id() {
                if (eos as usize) < vocab_size {
                    set_bit(&mut stop_bitset, eos as usize);
                    has_stop_tokens = true;
                }
            }
        }

        let mut full_builder = vec![BuildTrieNode::default()];
        let mut non_plain_builder = vec![BuildTrieNode::default()];
        let mut plain_str_bitset = vec![0u64; num_words];
        let mut max_plain_chars = 0usize;

        for id in 0..(vocab_size as u32) {
            // Never allow stop tokens or ANY added control/chat/think/tool tokens inside JSON payloads
            // (real HF tokenizers like DeepSeek-V4.1 and Hy4 mark <|EOT|>, <think>, </think:opensource>,
            // and tool tags with `special: false`, so checking `is_special` alone leaks them into JSON!).
            if get_bit(&stop_bitset, id as usize) || tokenizer.added_token_info(id).is_some() {
                continue;
            }
            let Some(bytes) = tokenizer.decode_token_bytes(id) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }

            CompactTrie::insert(&mut full_builder, bytes, id);

            // Classify plain JSON-string tokens: complete valid UTF-8, no '"', no '\\', no < 0x20.
            let is_plain_str = if let Ok(s) = std::str::from_utf8(bytes) {
                let mut ok = true;
                for b in bytes {
                    if *b < 0x20 || *b == b'"' || *b == b'\\' {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let chars = s.chars().count();
                    if chars <= MAX_PLAIN_TOKEN_CHARS {
                        max_plain_chars = max_plain_chars.max(chars);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if is_plain_str {
                set_bit(&mut plain_str_bitset, id as usize);
            } else {
                CompactTrie::insert(&mut non_plain_builder, bytes, id);
            }
        }

        Self {
            vocab_size,
            num_words,
            stop_bitset,
            has_stop_tokens,
            full_trie: CompactTrie::from_builder(full_builder),
            plain_str_bitset,
            non_plain_str_trie: CompactTrie::from_builder(non_plain_builder),
            max_plain_chars,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_words(&self) -> usize {
        self.num_words
    }
}

#[inline]
fn set_bit(words: &mut [u64], idx: usize) {
    let w = idx >> 6;
    let b = idx & 63;
    if let Some(slot) = words.get_mut(w) {
        *slot |= 1u64 << b;
    }
}

#[inline]
fn get_bit(words: &[u64], idx: usize) -> bool {
    let w = idx >> 6;
    let b = idx & 63;
    words.get(w).is_some_and(|&word| ((word >> b) & 1) != 0)
}

// JSON Schema Arena Compiler

#[derive(Debug, Clone)]
struct PropSpec {
    /// Raw inner JSON string bytes (already JSON-escaped, without outer quotes).
    name_json: Vec<u8>,
    required: bool,
    schema: usize,
}

#[derive(Debug, Clone, Copy)]
enum AdditionalProps {
    Disallow,
    AllowAny,
    Schema(usize),
}

#[derive(Debug, Clone)]
enum SchemaNode {
    AnyJson,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: Option<usize>,
        max_len: Option<usize>,
    },
    /// Exact literal JSON token bytes (e.g. `b"\"red\""`, `b"42"`, `b"true"`, `b"null"`).
    ConstLiteral(Vec<u8>),
    Array {
        item: usize,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    Object {
        props: Vec<PropSpec>,
        additional: AdditionalProps,
    },
    Union(Vec<usize>),
}

/// Compiled flat JSON Schema arena, shareable across concurrent requests.
#[derive(Debug, Clone)]
pub struct CompiledSchema {
    nodes: Vec<SchemaNode>,
    root: usize,
    any_json_id: usize,
}

impl CompiledSchema {
    pub fn from_response_format(
        fmt: &ResponseFormat,
    ) -> Result<Option<Arc<Self>>, StructuredError> {
        match fmt {
            ResponseFormat::Text => Ok(None),
            ResponseFormat::JsonObject => {
                let mut nodes = vec![SchemaNode::AnyJson];
                let any_json_id = 0usize;
                let root = nodes.len();
                nodes.push(SchemaNode::Object {
                    props: Vec::new(),
                    additional: AdditionalProps::AllowAny,
                });
                Ok(Some(Arc::new(Self {
                    nodes,
                    root,
                    any_json_id,
                })))
            }
            ResponseFormat::JsonSchema { schema, strict, .. } => {
                let compiled = Self::compile(schema, *strict)?;
                Ok(Some(Arc::new(compiled)))
            }
        }
    }

    pub fn compile(root_schema: &Value, strict_default: bool) -> Result<Self, StructuredError> {
        let mut compiler = SchemaCompiler {
            root_doc: root_schema,
            nodes: vec![SchemaNode::AnyJson],
            any_json_id: 0,
            ref_cache: HashMap::new(),
            strict_default,
        };
        let root = compiler.compile_node(root_schema, 0)?;
        Ok(Self {
            nodes: compiler.nodes,
            root,
            any_json_id: compiler.any_json_id,
        })
    }
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    any_json_id: usize,
    ref_cache: HashMap<String, usize>,
    strict_default: bool,
}

impl<'a> SchemaCompiler<'a> {
    fn alloc(&mut self, node: SchemaNode) -> usize {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn resolve_ref(&self, ref_str: &str) -> Result<&'a Value, StructuredError> {
        if ref_str == "#" {
            return Ok(self.root_doc);
        }
        let Some(ptr) = ref_str.strip_prefix("#/") else {
            return Err(StructuredError(format!(
                "unsupported external $ref '{ref_str}'; only local '#/' refs are supported"
            )));
        };
        let mut cur = self.root_doc;
        for raw_seg in ptr.split('/') {
            let seg = raw_seg.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&seg)
                .ok_or_else(|| StructuredError(format!("unresolvable $ref '{ref_str}'")))?;
        }
        Ok(cur)
    }

    fn compile_const_value(&mut self, val: &Value) -> Result<usize, StructuredError> {
        match val {
            Value::Null => Ok(self.alloc(SchemaNode::ConstLiteral(b"null".to_vec()))),
            Value::Bool(true) => Ok(self.alloc(SchemaNode::ConstLiteral(b"true".to_vec()))),
            Value::Bool(false) => Ok(self.alloc(SchemaNode::ConstLiteral(b"false".to_vec()))),
            Value::Number(_) | Value::String(_) => {
                let s = serde_json::to_string(val).map_err(|e| StructuredError(e.to_string()))?;
                Ok(self.alloc(SchemaNode::ConstLiteral(s.into_bytes())))
            }
            Value::Object(entries) => {
                let mut props = Vec::with_capacity(entries.len());
                let mut seen = HashSet::new();
                for (k, v) in entries {
                    if !seen.insert(k.clone()) {
                        continue;
                    }
                    let sub_id = self.compile_const_value(v)?;
                    props.push(PropSpec {
                        name_json: json_escape_inner(k),
                        required: true,
                        schema: sub_id,
                    });
                }
                Ok(self.alloc(SchemaNode::Object {
                    props,
                    additional: AdditionalProps::Disallow,
                }))
            }
            Value::Array(items) => {
                if items.is_empty() {
                    Ok(self.alloc(SchemaNode::Array {
                        item: self.any_json_id,
                        min_items: Some(0),
                        max_items: Some(0),
                    }))
                } else {
                    let s =
                        serde_json::to_string(val).map_err(|e| StructuredError(e.to_string()))?;
                    Ok(self.alloc(SchemaNode::ConstLiteral(s.into_bytes())))
                }
            }
        }
    }

    fn merge_all_of_nodes(
        &mut self,
        ids: Vec<usize>,
        depth: usize,
    ) -> Result<usize, StructuredError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(StructuredError(
                "JSON schema allOf nesting depth exceeded".to_string(),
            ));
        }
        let concrete: Vec<usize> = ids
            .into_iter()
            .filter(|&id| !matches!(self.nodes.get(id), Some(SchemaNode::AnyJson)))
            .collect();
        if concrete.is_empty() {
            return Ok(self.any_json_id);
        }
        if concrete.len() == 1 {
            return Ok(concrete[0]);
        }

        // Merge multiple Object schemas (e.g. `allOf: [{$ref: Base}, {properties: {...}, required: [...]}]`).
        if concrete
            .iter()
            .all(|&id| matches!(self.nodes.get(id), Some(SchemaNode::Object { .. })))
        {
            let mut merged_props: Vec<PropSpec> = Vec::new();
            let mut merged_add = AdditionalProps::AllowAny;
            for id in concrete {
                let SchemaNode::Object { props, additional } = self.nodes[id].clone() else {
                    continue;
                };
                let add = additional;
                for p in props {
                    if let Some(existing) = merged_props
                        .iter_mut()
                        .find(|ep| ep.name_json == p.name_json)
                    {
                        existing.required |= p.required;
                        existing.schema =
                            self.merge_all_of_nodes(vec![existing.schema, p.schema], depth + 1)?;
                    } else {
                        merged_props.push(p);
                    }
                }
                merged_add = match (merged_add, add) {
                    (AdditionalProps::Disallow, _) | (_, AdditionalProps::Disallow) => {
                        AdditionalProps::Disallow
                    }
                    (AdditionalProps::Schema(a), AdditionalProps::Schema(b)) => {
                        AdditionalProps::Schema(self.merge_all_of_nodes(vec![a, b], depth + 1)?)
                    }
                    (AdditionalProps::Schema(s), AdditionalProps::AllowAny)
                    | (AdditionalProps::AllowAny, AdditionalProps::Schema(s)) => {
                        AdditionalProps::Schema(s)
                    }
                    (AdditionalProps::AllowAny, AdditionalProps::AllowAny) => {
                        AdditionalProps::AllowAny
                    }
                };
            }
            return Ok(self.alloc(SchemaNode::Object {
                props: merged_props,
                additional: merged_add,
            }));
        }

        // Merge multiple String length bounds.
        if concrete
            .iter()
            .all(|&id| matches!(self.nodes.get(id), Some(SchemaNode::String { .. })))
        {
            let mut min_len: Option<usize> = None;
            let mut max_len: Option<usize> = None;
            for id in concrete {
                if let SchemaNode::String {
                    min_len: mn,
                    max_len: mx,
                } = self.nodes[id]
                {
                    if let Some(v) = mn {
                        min_len = Some(min_len.map_or(v, |cur| cur.max(v)));
                    }
                    if let Some(v) = mx {
                        max_len = Some(max_len.map_or(v, |cur| cur.min(v)));
                    }
                }
            }
            if let (Some(mn), Some(mx)) = (min_len, max_len) {
                if mn > mx {
                    return Err(StructuredError(
                        "allOf string minLength > maxLength".to_string(),
                    ));
                }
            }
            return Ok(self.alloc(SchemaNode::String { min_len, max_len }));
        }

        // Merge multiple Array schemas.
        if concrete
            .iter()
            .all(|&id| matches!(self.nodes.get(id), Some(SchemaNode::Array { .. })))
        {
            let mut item_ids = Vec::with_capacity(concrete.len());
            let mut min_items: Option<usize> = None;
            let mut max_items: Option<usize> = None;
            for id in concrete {
                if let SchemaNode::Array {
                    item,
                    min_items: mn,
                    max_items: mx,
                } = self.nodes[id]
                {
                    item_ids.push(item);
                    if let Some(v) = mn {
                        min_items = Some(min_items.map_or(v, |cur| cur.max(v)));
                    }
                    if let Some(v) = mx {
                        max_items = Some(max_items.map_or(v, |cur| cur.min(v)));
                    }
                }
            }
            if let (Some(mn), Some(mx)) = (min_items, max_items) {
                if mn > mx {
                    return Err(StructuredError(
                        "allOf array minItems > maxItems".to_string(),
                    ));
                }
            }
            let item = self.merge_all_of_nodes(item_ids, depth + 1)?;
            return Ok(self.alloc(SchemaNode::Array {
                item,
                min_items,
                max_items,
            }));
        }

        // Prefer ConstLiteral > Integer > first concrete schema for scalar refinements.
        if let Some(&cid) = concrete
            .iter()
            .find(|&&id| matches!(self.nodes.get(id), Some(SchemaNode::ConstLiteral(_))))
        {
            return Ok(cid);
        }
        if let Some(&iid) = concrete
            .iter()
            .find(|&&id| matches!(self.nodes.get(id), Some(SchemaNode::Integer)))
        {
            return Ok(iid);
        }
        Ok(concrete[0])
    }

    fn maybe_wrap_nullable(&mut self, val: &Value, node_id: usize) -> usize {
        if val.get("nullable").and_then(Value::as_bool) != Some(true) {
            return node_id;
        }
        match self.nodes.get(node_id) {
            Some(SchemaNode::Null | SchemaNode::AnyJson) => node_id,
            _ => {
                let null_id = self.alloc(SchemaNode::Null);
                self.alloc(SchemaNode::Union(vec![node_id, null_id]))
            }
        }
    }

    fn compile_node(&mut self, val: &Value, depth: usize) -> Result<usize, StructuredError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(StructuredError(
                "JSON schema nesting depth exceeded".to_string(),
            ));
        }
        if let Some(b) = val.as_bool() {
            return if b {
                Ok(self.any_json_id)
            } else {
                Err(StructuredError(
                    "boolean 'false' root/value schema has no valid instance".to_string(),
                ))
            };
        }
        if val.as_object().is_none() {
            return Err(StructuredError(
                "JSON schema node must be an object or boolean".to_string(),
            ));
        }

        // 0. Handle allOf (universal in Pydantic v2 / OpenAI SDK `$ref` wrappers & schema composition).
        if let Some(arr) = val.get("allOf").and_then(Value::as_array) {
            if arr.is_empty() {
                return Err(StructuredError("empty 'allOf' schema".to_string()));
            }
            let mut parts = Vec::with_capacity(arr.len() + 1);
            for sub in arr {
                parts.push(self.compile_node(sub, depth + 1)?);
            }
            // Also merge sibling constraints (e.g. `properties`/`required`/`type` alongside `allOf`).
            let has_sibling = val.get("$ref").is_some()
                || val.get("const").is_some()
                || val.get("enum").is_some()
                || val.get("anyOf").is_some()
                || val.get("oneOf").is_some()
                || val.get("type").is_some()
                || val.get("properties").is_some()
                || val.get("required").is_some()
                || val.get("items").is_some();
            if has_sibling {
                let sib_id = self.compile_node_without_allof(val, depth)?;
                parts.push(sib_id);
            }
            let merged = self.merge_all_of_nodes(parts, depth + 1)?;
            return Ok(self.maybe_wrap_nullable(val, merged));
        }

        let base = self.compile_node_without_allof(val, depth)?;
        Ok(self.maybe_wrap_nullable(val, base))
    }

    fn compile_node_without_allof(
        &mut self,
        val: &Value,
        depth: usize,
    ) -> Result<usize, StructuredError> {
        // 1. Handle $ref with recursion-safe placeholder slot.
        if let Some(ref_str) = val.get("$ref").and_then(Value::as_str) {
            if let Some(&existing) = self.ref_cache.get(ref_str) {
                return Ok(existing);
            }
            let target = self.resolve_ref(ref_str)?;
            let placeholder = self.alloc(SchemaNode::AnyJson);
            self.ref_cache.insert(ref_str.to_string(), placeholder);
            let compiled = self.compile_node(target, depth + 1)?;
            let node_clone = self.nodes[compiled].clone();
            self.nodes[placeholder] = node_clone;
            return Ok(placeholder);
        }

        // 2. Handle const
        if let Some(cval) = val.get("const") {
            return self.compile_const_value(cval);
        }

        // 3. Handle enum
        if let Some(enum_arr) = val.get("enum").and_then(Value::as_array) {
            if enum_arr.is_empty() {
                return Err(StructuredError(
                    "empty 'enum' schema has no valid values".to_string(),
                ));
            }
            let mut branches = Vec::with_capacity(enum_arr.len());
            for item in enum_arr {
                branches.push(self.compile_const_value(item)?);
            }
            return if branches.len() == 1 {
                Ok(branches[0])
            } else {
                Ok(self.alloc(SchemaNode::Union(branches)))
            };
        }

        // 4. Handle anyOf / oneOf
        for kw in ["anyOf", "oneOf"] {
            if let Some(arr) = val.get(kw).and_then(Value::as_array) {
                if arr.is_empty() {
                    return Err(StructuredError(format!("empty '{kw}' schema")));
                }
                let mut branches = Vec::with_capacity(arr.len());
                for sub in arr {
                    branches.push(self.compile_node(sub, depth + 1)?);
                }
                return if branches.len() == 1 {
                    Ok(branches[0])
                } else {
                    Ok(self.alloc(SchemaNode::Union(branches)))
                };
            }
        }

        // 5. Handle type (string or array of strings, or inferred from properties/items)
        if let Some(type_val) = val.get("type") {
            if let Some(t_str) = type_val.as_str() {
                return self.compile_typed(t_str, val, depth);
            }
            if let Some(t_arr) = type_val.as_array() {
                let mut branches = Vec::with_capacity(t_arr.len());
                for tv in t_arr {
                    let Some(ts) = tv.as_str() else {
                        return Err(StructuredError(
                            "'type' array elements must be strings".to_string(),
                        ));
                    };
                    branches.push(self.compile_typed(ts, val, depth)?);
                }
                if branches.is_empty() {
                    return Err(StructuredError("empty 'type' array in schema".to_string()));
                }
                return if branches.len() == 1 {
                    Ok(branches[0])
                } else {
                    Ok(self.alloc(SchemaNode::Union(branches)))
                };
            }
            return Err(StructuredError(
                "'type' must be a string or array of strings".to_string(),
            ));
        }

        if val.get("properties").is_some()
            || val.get("required").is_some()
            || val.get("additionalProperties").is_some()
        {
            return self.compile_typed("object", val, depth);
        }
        if val.get("items").is_some() {
            return self.compile_typed("array", val, depth);
        }

        Ok(self.any_json_id)
    }

    fn json_nonneg_usize(v: &Value) -> Option<usize> {
        if let Some(u) = v.as_u64() {
            return usize::try_from(u).ok();
        }
        let f = v.as_f64()?;
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (u64::MAX as f64) {
            usize::try_from(f as u64).ok()
        } else {
            None
        }
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        val: &Value,
        depth: usize,
    ) -> Result<usize, StructuredError> {
        match ty {
            "null" => Ok(self.alloc(SchemaNode::Null)),
            "boolean" => Ok(self.alloc(SchemaNode::Bool)),
            "integer" => Ok(self.alloc(SchemaNode::Integer)),
            "number" => Ok(self.alloc(SchemaNode::Number)),
            "string" => {
                let min_len = val.get("minLength").and_then(Self::json_nonneg_usize);
                let max_len = val.get("maxLength").and_then(Self::json_nonneg_usize);
                if let (Some(mn), Some(mx)) = (min_len, max_len) {
                    if mn > mx {
                        return Err(StructuredError("string minLength > maxLength".to_string()));
                    }
                }
                Ok(self.alloc(SchemaNode::String { min_len, max_len }))
            }
            "array" => {
                let item = if let Some(it) = val.get("items") {
                    self.compile_node(it, depth + 1)?
                } else {
                    self.any_json_id
                };
                let min_items = val.get("minItems").and_then(Self::json_nonneg_usize);
                let max_items = val.get("maxItems").and_then(Self::json_nonneg_usize);
                if let (Some(mn), Some(mx)) = (min_items, max_items) {
                    if mn > mx {
                        return Err(StructuredError("array minItems > maxItems".to_string()));
                    }
                }
                Ok(self.alloc(SchemaNode::Array {
                    item,
                    min_items,
                    max_items,
                }))
            }
            "object" => {
                let mut required_set = HashSet::new();
                if let Some(req_arr) = val.get("required").and_then(Value::as_array) {
                    for rv in req_arr {
                        if let Some(rs) = rv.as_str() {
                            required_set.insert(rs.to_string());
                        }
                    }
                }

                let mut props = Vec::new();
                let mut seen_names = HashSet::new();
                if let Some(entries) = val.get("properties").and_then(Value::as_object) {
                    for (k, sub_schema) in entries {
                        if !seen_names.insert(k.clone()) {
                            continue;
                        }
                        let sub_id = self.compile_node(sub_schema, depth + 1)?;
                        props.push(PropSpec {
                            name_json: json_escape_inner(k),
                            required: required_set.contains(k.as_str()),
                            schema: sub_id,
                        });
                    }
                }

                // Any required key not listed in `properties` still becomes a required AnyJson property.
                if let Some(req_arr) = val.get("required").and_then(Value::as_array) {
                    for rv in req_arr {
                        if let Some(rs) = rv.as_str() {
                            if seen_names.insert(rs.to_string()) {
                                props.push(PropSpec {
                                    name_json: json_escape_inner(rs),
                                    required: true,
                                    schema: self.any_json_id,
                                });
                            }
                        }
                    }
                }

                let additional = match val.get("additionalProperties") {
                    Some(Value::Bool(false)) => AdditionalProps::Disallow,
                    Some(Value::Bool(true)) => AdditionalProps::AllowAny,
                    Some(sub @ Value::Object(_)) => {
                        let sid = self.compile_node(sub, depth + 1)?;
                        AdditionalProps::Schema(sid)
                    }
                    _ => {
                        if self.strict_default && !props.is_empty() {
                            AdditionalProps::Disallow
                        } else {
                            AdditionalProps::AllowAny
                        }
                    }
                };

                Ok(self.alloc(SchemaNode::Object { props, additional }))
            }
            other => Err(StructuredError(format!(
                "unsupported JSON schema type '{other}'"
            ))),
        }
    }
}

// Incremental Byte-Level JSON / JSON-Schema Parser State Machine

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum StrEsc {
    None,
    Backslash,
    Hex(u8), // remaining hex digits: 4, 3, 2, 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Utf8Expected {
    None,
    AnyCont(u8), // 1, 2, or 3 continuation bytes in 0x80..=0xBF
    E0First,     // 0xA0..=0xBF then 1 cont
    EdFirst,     // 0x80..=0x9F then 1 cont
    F0First,     // 0x90..=0xBF then 2 cont
    F4First,     // 0x80..=0x8F then 2 cont
}

impl Utf8Expected {
    /// Step one raw byte in a JSON string (already checked not '"' or '\\' when `Self::None`).
    /// Returns `Some((next_utf8, completed_scalar))`.
    #[inline]
    fn step(self, b: u8) -> Option<(Self, bool)> {
        match self {
            Self::None => {
                if b < 0x20 {
                    None
                } else if b < 0x80 {
                    Some((Self::None, true))
                } else if (0xC2..=0xDF).contains(&b) {
                    Some((Self::AnyCont(1), false))
                } else if b == 0xE0 {
                    Some((Self::E0First, false))
                } else if (0xE1..=0xEC).contains(&b) || (0xEE..=0xEF).contains(&b) {
                    Some((Self::AnyCont(2), false))
                } else if b == 0xED {
                    Some((Self::EdFirst, false))
                } else if b == 0xF0 {
                    Some((Self::F0First, false))
                } else if (0xF1..=0xF3).contains(&b) {
                    Some((Self::AnyCont(3), false))
                } else if b == 0xF4 {
                    Some((Self::F4First, false))
                } else {
                    None
                }
            }
            Self::AnyCont(rem) => {
                if (0x80..=0xBF).contains(&b) {
                    if rem <= 1 {
                        Some((Self::None, true))
                    } else {
                        Some((Self::AnyCont(rem - 1), false))
                    }
                } else {
                    None
                }
            }
            Self::E0First => {
                if (0xA0..=0xBF).contains(&b) {
                    Some((Self::AnyCont(1), false))
                } else {
                    None
                }
            }
            Self::EdFirst => {
                if (0x80..=0x9F).contains(&b) {
                    Some((Self::AnyCont(1), false))
                } else {
                    None
                }
            }
            Self::F0First => {
                if (0x90..=0xBF).contains(&b) {
                    Some((Self::AnyCont(2), false))
                } else {
                    None
                }
            }
            Self::F4First => {
                if (0x80..=0x8F).contains(&b) {
                    Some((Self::AnyCont(2), false))
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumStage {
    AfterMinus,
    AfterZero,
    InIntDigits,
    AfterDot,
    InFracDigits,
    AfterExp,
    AfterExpSign,
    InExpDigits,
}

impl NumStage {
    #[inline]
    fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::AfterZero | Self::InIntDigits | Self::InFracDigits | Self::InExpDigits
        )
    }

    #[inline]
    fn step_number_byte(self, is_int: bool, b: u8) -> Option<Self> {
        match self {
            Self::AfterMinus => match b {
                b'0' => Some(Self::AfterZero),
                b'1'..=b'9' => Some(Self::InIntDigits),
                _ => None,
            },
            Self::AfterZero => match b {
                b'.' if !is_int => Some(Self::AfterDot),
                b'e' | b'E' if !is_int => Some(Self::AfterExp),
                _ => None,
            },
            Self::InIntDigits => match b {
                b'0'..=b'9' => Some(Self::InIntDigits),
                b'.' if !is_int => Some(Self::AfterDot),
                b'e' | b'E' if !is_int => Some(Self::AfterExp),
                _ => None,
            },
            Self::AfterDot => match b {
                b'0'..=b'9' => Some(Self::InFracDigits),
                _ => None,
            },
            Self::InFracDigits => match b {
                b'0'..=b'9' => Some(Self::InFracDigits),
                b'e' | b'E' => Some(Self::AfterExp),
                _ => None,
            },
            Self::AfterExp => match b {
                b'+' | b'-' => Some(Self::AfterExpSign),
                b'0'..=b'9' => Some(Self::InExpDigits),
                _ => None,
            },
            Self::AfterExpSign | Self::InExpDigits => match b {
                b'0'..=b'9' => Some(Self::InExpDigits),
                _ => None,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ObjStage {
    AfterOpen,
    AfterValue,
    AfterComma,
    InKey {
        buf: Vec<u8>,
        esc: StrEsc,
        utf8: Utf8Expected,
        /// True when `additionalProperties == Disallow`: only unseen declared prop names allowed.
        exact_only: bool,
    },
    ExpectColon {
        val_schema: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ArrStage {
    Open,
    Value,
    Comma,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Frame {
    Object {
        schema_id: usize,
        seen_lo: u64,
        seen_hi: Vec<u64>,
        stage: ObjStage,
    },
    Array {
        schema_id: usize,
        count: usize,
        stage: ArrStage,
    },
}

impl Frame {
    #[inline]
    fn obj_is_seen(seen_lo: u64, seen_hi: &[u64], idx: usize) -> bool {
        if idx < 64 {
            ((seen_lo >> idx) & 1) != 0
        } else {
            let hi = idx - 64;
            get_bit(seen_hi, hi)
        }
    }

    #[inline]
    fn obj_mark_seen(seen_lo: &mut u64, seen_hi: &mut Vec<u64>, idx: usize) {
        if idx < 64 {
            *seen_lo |= 1u64 << idx;
        } else {
            let hi = idx - 64;
            let w = hi >> 6;
            if seen_hi.len() <= w {
                seen_hi.resize(w + 1, 0);
            }
            seen_hi[w] |= 1u64 << (hi & 63);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LeafState {
    ExpectValue(usize),
    InString {
        min_len: Option<usize>,
        max_len: Option<usize>,
        char_count: usize,
        esc: StrEsc,
        utf8: Utf8Expected,
    },
    InNumber {
        is_int: bool,
        stage: NumStage,
    },
    InLiteral {
        target: Vec<u8>,
        pos: usize,
    },
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ParserState {
    frames: Vec<Frame>,
    leaf: LeafState,
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl ParserState {
    fn root(schema: &CompiledSchema) -> Self {
        Self {
            frames: Vec::new(),
            leaf: LeafState::ExpectValue(schema.root),
        }
    }

    #[inline]
    fn is_root_complete(&self) -> bool {
        if !self.frames.is_empty() {
            return false;
        }
        match &self.leaf {
            LeafState::Done => true,
            LeafState::InNumber { stage, .. } => stage.is_accepting(),
            _ => false,
        }
    }

    /// Advance this single state by one byte `b`, appending 0..N successor states into `out`.
    fn step_byte(&self, schema: &CompiledSchema, b: u8, out: &mut Vec<ParserState>) {
        match &self.leaf {
            LeafState::ExpectValue(sid) => {
                if is_json_ws(b) {
                    out.push(self.clone());
                    return;
                }
                self.start_value(schema, *sid, b, 0, out);
            }
            LeafState::InString {
                min_len,
                max_len,
                char_count,
                esc,
                utf8,
            } => {
                if let Some((n_count, n_esc, n_utf8, closed)) =
                    step_string_byte(*min_len, *max_len, *char_count, *esc, *utf8, b)
                {
                    let mut next = self.clone();
                    if closed {
                        next.leaf = LeafState::Done;
                    } else {
                        next.leaf = LeafState::InString {
                            min_len: *min_len,
                            max_len: *max_len,
                            char_count: n_count,
                            esc: n_esc,
                            utf8: n_utf8,
                        };
                    }
                    out.push(next);
                }
            }
            LeafState::InNumber { is_int, stage } => {
                if let Some(next_stage) = stage.step_number_byte(*is_int, b) {
                    let mut next = self.clone();
                    next.leaf = LeafState::InNumber {
                        is_int: *is_int,
                        stage: next_stage,
                    };
                    out.push(next);
                } else if stage.is_accepting() && !self.frames.is_empty() {
                    // Delimiter terminates the number and is immediately consumed by the parent container!
                    let mut done_state = self.clone();
                    done_state.leaf = LeafState::Done;
                    done_state.step_container_byte(schema, b, out);
                }
            }
            LeafState::InLiteral { target, pos } => {
                if target.get(*pos) == Some(&b) {
                    let mut next = self.clone();
                    if *pos + 1 >= target.len() {
                        next.leaf = LeafState::Done;
                    } else {
                        next.leaf = LeafState::InLiteral {
                            target: target.clone(),
                            pos: *pos + 1,
                        };
                    }
                    out.push(next);
                }
            }
            LeafState::Done => {
                if !self.frames.is_empty() {
                    self.step_container_byte(schema, b, out);
                }
                // At root Done: reject further content bytes so generation terminates cleanly via EOS/stop!
            }
        }
    }

    fn start_value(
        &self,
        schema: &CompiledSchema,
        sid: usize,
        b: u8,
        union_depth: usize,
        out: &mut Vec<ParserState>,
    ) {
        if union_depth > 8 {
            return;
        }
        let Some(node) = schema.nodes.get(sid) else {
            return;
        };
        match node {
            SchemaNode::AnyJson => match b {
                b'{' if self.frames.len() < MAX_SCHEMA_DEPTH => {
                    let mut next = self.clone();
                    next.frames.push(Frame::Object {
                        schema_id: sid,
                        seen_lo: 0,
                        seen_hi: Vec::new(),
                        stage: ObjStage::AfterOpen,
                    });
                    next.leaf = LeafState::Done;
                    out.push(next);
                }
                b'[' if self.frames.len() < MAX_SCHEMA_DEPTH => {
                    let mut next = self.clone();
                    next.frames.push(Frame::Array {
                        schema_id: sid,
                        count: 0,
                        stage: ArrStage::Open,
                    });
                    next.leaf = LeafState::Done;
                    out.push(next);
                }
                b'"' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InString {
                        min_len: None,
                        max_len: None,
                        char_count: 0,
                        esc: StrEsc::None,
                        utf8: Utf8Expected::None,
                    };
                    out.push(next);
                }
                b't' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"true".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
                b'f' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"false".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
                b'n' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"null".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
                b'-' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InNumber {
                        is_int: false,
                        stage: NumStage::AfterMinus,
                    };
                    out.push(next);
                }
                b'0' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InNumber {
                        is_int: false,
                        stage: NumStage::AfterZero,
                    };
                    out.push(next);
                }
                b'1'..=b'9' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InNumber {
                        is_int: false,
                        stage: NumStage::InIntDigits,
                    };
                    out.push(next);
                }
                _ => {}
            },
            SchemaNode::Null => {
                if b == b'n' {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"null".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
            }
            SchemaNode::Bool => match b {
                b't' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"true".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
                b'f' => {
                    let mut next = self.clone();
                    next.leaf = LeafState::InLiteral {
                        target: b"false".to_vec(),
                        pos: 1,
                    };
                    out.push(next);
                }
                _ => {}
            },
            SchemaNode::Integer | SchemaNode::Number => {
                let is_int = matches!(node, SchemaNode::Integer);
                let stage = match b {
                    b'-' => Some(NumStage::AfterMinus),
                    b'0' => Some(NumStage::AfterZero),
                    b'1'..=b'9' => Some(NumStage::InIntDigits),
                    _ => None,
                };
                if let Some(stage) = stage {
                    let mut next = self.clone();
                    next.leaf = LeafState::InNumber { is_int, stage };
                    out.push(next);
                }
            }
            SchemaNode::String { min_len, max_len } => {
                if b == b'"' {
                    let mut next = self.clone();
                    next.leaf = LeafState::InString {
                        min_len: *min_len,
                        max_len: *max_len,
                        char_count: 0,
                        esc: StrEsc::None,
                        utf8: Utf8Expected::None,
                    };
                    out.push(next);
                }
            }
            SchemaNode::ConstLiteral(lit) => {
                if lit.first() == Some(&b) {
                    let mut next = self.clone();
                    if lit.len() == 1 {
                        next.leaf = LeafState::Done;
                    } else {
                        next.leaf = LeafState::InLiteral {
                            target: lit.clone(),
                            pos: 1,
                        };
                    }
                    out.push(next);
                }
            }
            SchemaNode::Array { .. } => {
                if b == b'[' && self.frames.len() < MAX_SCHEMA_DEPTH {
                    let mut next = self.clone();
                    next.frames.push(Frame::Array {
                        schema_id: sid,
                        count: 0,
                        stage: ArrStage::Open,
                    });
                    next.leaf = LeafState::Done;
                    out.push(next);
                }
            }
            SchemaNode::Object { .. } => {
                if b == b'{' && self.frames.len() < MAX_SCHEMA_DEPTH {
                    let mut next = self.clone();
                    next.frames.push(Frame::Object {
                        schema_id: sid,
                        seen_lo: 0,
                        seen_hi: Vec::new(),
                        stage: ObjStage::AfterOpen,
                    });
                    next.leaf = LeafState::Done;
                    out.push(next);
                }
            }
            SchemaNode::Union(branches) => {
                for &sub_id in branches {
                    self.start_value(schema, sub_id, b, union_depth + 1, out);
                }
            }
        }
    }

    fn step_container_byte(&self, schema: &CompiledSchema, b: u8, out: &mut Vec<ParserState>) {
        let Some(top) = self.frames.last() else {
            return;
        };
        match top {
            Frame::Array {
                schema_id,
                count,
                stage,
            } => {
                let (item_schema, min_items, max_items) = match schema.nodes.get(*schema_id) {
                    Some(SchemaNode::Array {
                        item,
                        min_items,
                        max_items,
                    }) => (*item, *min_items, *max_items),
                    _ => (schema.any_json_id, None, None),
                };
                match stage {
                    ArrStage::Open => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b']' && min_items.is_none_or(|mn| *count >= mn) {
                            let mut next = self.clone();
                            next.frames.pop();
                            next.leaf = LeafState::Done;
                            out.push(next);
                            return;
                        }
                        if max_items.is_none_or(|mx| *count < mx) {
                            let mut next = self.clone();
                            if let Some(Frame::Array { count, stage, .. }) = next.frames.last_mut()
                            {
                                *count += 1;
                                *stage = ArrStage::Value;
                            }
                            next.start_value(schema, item_schema, b, 0, out);
                        }
                    }
                    ArrStage::Value => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b']' && min_items.is_none_or(|mn| *count >= mn) {
                            let mut next = self.clone();
                            next.frames.pop();
                            next.leaf = LeafState::Done;
                            out.push(next);
                        } else if b == b',' && max_items.is_none_or(|mx| *count < mx) {
                            let mut next = self.clone();
                            if let Some(Frame::Array { stage, .. }) = next.frames.last_mut() {
                                *stage = ArrStage::Comma;
                            }
                            out.push(next);
                        }
                    }
                    ArrStage::Comma => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        let mut next = self.clone();
                        if let Some(Frame::Array { count, stage, .. }) = next.frames.last_mut() {
                            *count += 1;
                            *stage = ArrStage::Value;
                        }
                        next.start_value(schema, item_schema, b, 0, out);
                    }
                }
            }
            Frame::Object {
                schema_id,
                seen_lo,
                seen_hi,
                stage,
            } => {
                let (props, additional): (&[PropSpec], AdditionalProps) =
                    match schema.nodes.get(*schema_id) {
                        Some(SchemaNode::Object { props, additional }) => {
                            (props.as_slice(), *additional)
                        }
                        _ => (&[], AdditionalProps::AllowAny),
                    };

                let all_req_seen = || {
                    props
                        .iter()
                        .enumerate()
                        .all(|(i, p)| !p.required || Frame::obj_is_seen(*seen_lo, seen_hi, i))
                };
                let can_add_key = || match additional {
                    AdditionalProps::AllowAny | AdditionalProps::Schema(_) => true,
                    AdditionalProps::Disallow => props
                        .iter()
                        .enumerate()
                        .any(|(i, _)| !Frame::obj_is_seen(*seen_lo, seen_hi, i)),
                };
                let exact_only = matches!(additional, AdditionalProps::Disallow);

                match stage {
                    ObjStage::AfterOpen => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b'}' && all_req_seen() {
                            let mut next = self.clone();
                            next.frames.pop();
                            next.leaf = LeafState::Done;
                            out.push(next);
                        } else if b == b'"' && can_add_key() {
                            let mut next = self.clone();
                            if let Some(Frame::Object { stage, .. }) = next.frames.last_mut() {
                                *stage = ObjStage::InKey {
                                    buf: Vec::new(),
                                    esc: StrEsc::None,
                                    utf8: Utf8Expected::None,
                                    exact_only,
                                };
                            }
                            out.push(next);
                        }
                    }
                    ObjStage::AfterValue => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b'}' && all_req_seen() {
                            let mut next = self.clone();
                            next.frames.pop();
                            next.leaf = LeafState::Done;
                            out.push(next);
                        } else if b == b',' && can_add_key() {
                            let mut next = self.clone();
                            if let Some(Frame::Object { stage, .. }) = next.frames.last_mut() {
                                *stage = ObjStage::AfterComma;
                            }
                            out.push(next);
                        }
                    }
                    ObjStage::AfterComma => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b'"' && can_add_key() {
                            let mut next = self.clone();
                            if let Some(Frame::Object { stage, .. }) = next.frames.last_mut() {
                                *stage = ObjStage::InKey {
                                    buf: Vec::new(),
                                    esc: StrEsc::None,
                                    utf8: Utf8Expected::None,
                                    exact_only,
                                };
                            }
                            out.push(next);
                        }
                    }
                    ObjStage::InKey {
                        buf,
                        esc,
                        utf8,
                        exact_only,
                    } => {
                        if *exact_only {
                            if b == b'"' {
                                // Closing quote valid iff `buf` matches an unseen declared property!
                                if let Some((idx, prop)) =
                                    props.iter().enumerate().find(|(i, p)| {
                                        !Frame::obj_is_seen(*seen_lo, seen_hi, *i)
                                            && p.name_json.as_slice() == buf.as_slice()
                                    })
                                {
                                    let mut next = self.clone();
                                    if let Some(Frame::Object {
                                        seen_lo,
                                        seen_hi,
                                        stage,
                                        ..
                                    }) = next.frames.last_mut()
                                    {
                                        Frame::obj_mark_seen(seen_lo, seen_hi, idx);
                                        *stage = ObjStage::ExpectColon {
                                            val_schema: prop.schema,
                                        };
                                    }
                                    out.push(next);
                                }
                            }
                            // Continue matching iff some unseen property's `name_json` has `buf + [b]` as prefix
                            // (also handles escaped `\"` inside property names!).
                            let pos = buf.len();
                            let matches_prefix = props.iter().enumerate().any(|(i, p)| {
                                !Frame::obj_is_seen(*seen_lo, seen_hi, i)
                                    && p.name_json.len() > pos
                                    && p.name_json[pos] == b
                                    && p.name_json[..pos] == buf[..]
                            });
                            if matches_prefix {
                                let mut next = self.clone();
                                if let Some(Frame::Object {
                                    stage: ObjStage::InKey { buf, .. },
                                    ..
                                }) = next.frames.last_mut()
                                {
                                    buf.push(b);
                                }
                                out.push(next);
                            }
                        } else if let Some((_, n_esc, n_utf8, closed)) =
                            step_string_byte(None, None, 0, *esc, *utf8, b)
                        {
                            let mut next = self.clone();
                            if closed {
                                // Match declared property if present, else use additionalProperties schema!
                                let mut matched_idx = None;
                                let mut val_schema = match additional {
                                    AdditionalProps::AllowAny => schema.any_json_id,
                                    AdditionalProps::Schema(s) => s,
                                    AdditionalProps::Disallow => schema.any_json_id,
                                };
                                for (i, p) in props.iter().enumerate() {
                                    if p.name_json.as_slice() == buf.as_slice() {
                                        if Frame::obj_is_seen(*seen_lo, seen_hi, i) {
                                            return;
                                        }
                                        matched_idx = Some(i);
                                        val_schema = p.schema;
                                        break;
                                    }
                                }
                                if let Some(Frame::Object {
                                    seen_lo,
                                    seen_hi,
                                    stage,
                                    ..
                                }) = next.frames.last_mut()
                                {
                                    if let Some(idx) = matched_idx {
                                        Frame::obj_mark_seen(seen_lo, seen_hi, idx);
                                    }
                                    *stage = ObjStage::ExpectColon { val_schema };
                                }
                            } else if let Some(Frame::Object {
                                stage: ObjStage::InKey { buf, esc, utf8, .. },
                                ..
                            }) = next.frames.last_mut()
                            {
                                // Only buffer key bytes when declared properties exist to match against;
                                // in `json_object` / pure map schemas, keeping `buf` empty yields 100% cache hits!
                                if !props.is_empty() && buf.len() < 256 {
                                    buf.push(b);
                                }
                                *esc = n_esc;
                                *utf8 = n_utf8;
                            }
                            out.push(next);
                        }
                    }
                    ObjStage::ExpectColon { val_schema } => {
                        if is_json_ws(b) {
                            out.push(self.clone());
                            return;
                        }
                        if b == b':' {
                            let val_sid = *val_schema;
                            let mut next = self.clone();
                            if let Some(Frame::Object { stage, .. }) = next.frames.last_mut() {
                                *stage = ObjStage::AfterValue;
                            }
                            next.leaf = LeafState::ExpectValue(val_sid);
                            out.push(next);
                        }
                    }
                }
            }
        }
    }
}

/// Step one byte inside an RFC 8259 + RFC 3629 JSON string.
/// Returns `Some((new_char_count, new_esc, new_utf8, closed))`.
#[inline]
fn step_string_byte(
    min_len: Option<usize>,
    max_len: Option<usize>,
    char_count: usize,
    esc: StrEsc,
    utf8: Utf8Expected,
    b: u8,
) -> Option<(usize, StrEsc, Utf8Expected, bool)> {
    let norm_count = |nc: usize| -> usize {
        match (min_len, max_len) {
            (None, None) => 0,
            (Some(mn), None) => nc.min(mn),
            _ => nc,
        }
    };
    match esc {
        StrEsc::Backslash => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                let nc = char_count.saturating_add(1);
                if max_len.is_none_or(|mx| nc <= mx) {
                    Some((norm_count(nc), StrEsc::None, Utf8Expected::None, false))
                } else {
                    None
                }
            }
            b'u' => {
                if max_len.is_none_or(|mx| char_count.saturating_add(1) <= mx) {
                    Some((
                        norm_count(char_count),
                        StrEsc::Hex(4),
                        Utf8Expected::None,
                        false,
                    ))
                } else {
                    None
                }
            }
            _ => None,
        },
        StrEsc::Hex(rem) => {
            if b.is_ascii_hexdigit() {
                if rem <= 1 {
                    let nc = char_count.saturating_add(1);
                    if max_len.is_none_or(|mx| nc <= mx) {
                        Some((norm_count(nc), StrEsc::None, Utf8Expected::None, false))
                    } else {
                        None
                    }
                } else {
                    Some((
                        norm_count(char_count),
                        StrEsc::Hex(rem - 1),
                        Utf8Expected::None,
                        false,
                    ))
                }
            } else {
                None
            }
        }
        StrEsc::None => {
            if utf8 == Utf8Expected::None {
                if b == b'"' {
                    if min_len.is_none_or(|mn| char_count >= mn) {
                        return Some((
                            norm_count(char_count),
                            StrEsc::None,
                            Utf8Expected::None,
                            true,
                        ));
                    }
                    return None;
                }
                if b == b'\\' {
                    if max_len.is_none_or(|mx| char_count < mx) {
                        return Some((
                            norm_count(char_count),
                            StrEsc::Backslash,
                            Utf8Expected::None,
                            false,
                        ));
                    }
                    return None;
                }
                // Check max_len early before accepting a new char lead byte.
                if max_len.is_some_and(|mx| char_count >= mx) {
                    return None;
                }
            }
            let (next_utf8, done_char) = utf8.step(b)?;
            let nc = if done_char {
                char_count.saturating_add(1)
            } else {
                char_count
            };
            if max_len.is_none_or(|mx| nc <= mx) {
                Some((norm_count(nc), StrEsc::None, next_utf8, false))
            } else {
                None
            }
        }
    }
}

fn step_branches(schema: &CompiledSchema, branches: &[ParserState], b: u8) -> Vec<ParserState> {
    let mut next = Vec::new();
    for st in branches {
        st.step_byte(schema, b, &mut next);
    }
    if next.len() > 1 {
        let mut dedup: Vec<ParserState> = Vec::with_capacity(next.len().min(MAX_ACTIVE_BRANCHES));
        for st in next {
            if !dedup.contains(&st) {
                dedup.push(st);
                if dedup.len() >= MAX_ACTIVE_BRANCHES {
                    break;
                }
            }
        }
        dedup
    } else {
        next
    }
}

// Stateful Per-Sequence Constrained JSON / JSON-Schema Decoder

enum DecoderPhase {
    /// Free generation until a closing thinking tag for the active dialect.
    Thinking { tail: Vec<u8> },
    /// Active strict JSON-Schema token masking.
    Json,
}

pub struct JsonConstrainedDecoder {
    vocab: Arc<SchemaVocabIndex>,
    schema: Arc<CompiledSchema>,
    phase: DecoderPhase,
    branches: Vec<ParserState>,
    state_cache: HashMap<Vec<ParserState>, Vec<u64>>,
}

impl JsonConstrainedDecoder {
    pub fn new(
        vocab: Arc<SchemaVocabIndex>,
        schema: Arc<CompiledSchema>,
        allow_thinking_prefix: bool,
    ) -> Self {
        let root_state = ParserState::root(&schema);
        Self {
            vocab,
            schema,
            phase: if allow_thinking_prefix {
                DecoderPhase::Thinking { tail: Vec::new() }
            } else {
                DecoderPhase::Json
            },
            branches: vec![root_state],
            state_cache: HashMap::new(),
        }
    }

    pub fn is_in_thinking_phase(&self) -> bool {
        matches!(self.phase, DecoderPhase::Thinking { .. })
    }

    pub fn is_complete(&self) -> bool {
        matches!(self.phase, DecoderPhase::Json)
            && self.branches.iter().any(ParserState::is_root_complete)
    }

    /// Compute the allowed-token bitset for the NEXT generated token.
    ///
    /// Returns `None` while in `Thinking` passthrough phase (meaning NO logit mask
    /// should be applied — zero overhead during chain-of-thought!).
    pub fn compute_allowed_bitset(&mut self) -> Option<Vec<u64>> {
        if matches!(self.phase, DecoderPhase::Thinking { .. }) {
            return None;
        }
        if self.branches.is_empty() {
            // Unreachable in valid operation; return stop tokens to finish cleanly.
            return Some(self.vocab.stop_bitset.clone());
        }

        if let Some(cached) = self.state_cache.get(&self.branches) {
            return Some(cached.clone());
        }

        let mut bitset = vec![0u64; self.vocab.num_words];
        let any_complete = self.branches.iter().any(ParserState::is_root_complete);
        if any_complete && self.vocab.has_stop_tokens {
            for (dst, &src) in bitset.iter_mut().zip(self.vocab.stop_bitset.iter()) {
                *dst |= src;
            }
        }

        // Fast path: when every active branch is at root Done (and cannot accept any more bytes),
        // ONLY stop tokens are valid -> instant O(1) return!
        let all_root_done = self
            .branches
            .iter()
            .all(|st| st.frames.is_empty() && matches!(st.leaf, LeafState::Done));
        if all_root_done && self.vocab.has_stop_tokens {
            return Some(bitset);
        }

        // Fast path for free JSON strings AND free JSON object keys (`additionalProperties != Disallow`):
        // copy precomputed plain-string bitset (19-31 KiB = ~1 us!) and DFS only the tiny non-plain trie!
        let use_plain_str_fastpath = self.branches.len() == 1
            && match &self.branches[0].leaf {
                LeafState::InString {
                    max_len,
                    char_count,
                    esc: StrEsc::None,
                    utf8: Utf8Expected::None,
                    ..
                } => max_len
                    .is_none_or(|mx| char_count.saturating_add(self.vocab.max_plain_chars) <= mx),
                LeafState::Done => matches!(
                    self.branches[0].frames.last(),
                    Some(Frame::Object {
                        stage: ObjStage::InKey {
                            exact_only: false,
                            esc: StrEsc::None,
                            utf8: Utf8Expected::None,
                            ..
                        },
                        ..
                    })
                ),
                _ => false,
            };

        if use_plain_str_fastpath {
            for (dst, &src) in bitset.iter_mut().zip(self.vocab.plain_str_bitset.iter()) {
                *dst |= src;
            }
            self.dfs_trie(&self.vocab.non_plain_str_trie, &mut bitset);
        } else {
            self.dfs_trie(&self.vocab.full_trie, &mut bitset);
        }

        // Safety: if a pathological schema/vocab intersection ever left 0 bits set, allow stop tokens.
        if bitset.iter().all(|&w| w == 0) && self.vocab.has_stop_tokens {
            bitset.copy_from_slice(&self.vocab.stop_bitset);
        }

        let cacheable_plain_state = use_plain_str_fastpath
            && (matches!(
                &self.branches[0].leaf,
                LeafState::InString {
                    max_len: None,
                    esc: StrEsc::None,
                    utf8: Utf8Expected::None,
                    ..
                }
            ) || matches!(
                self.branches[0].frames.last(),
                Some(Frame::Object {
                    stage: ObjStage::InKey { buf, exact_only: false, .. },
                    ..
                }) if buf.is_empty()
            ));
        if self.state_cache.len() < MAX_STATE_CACHE_ENTRIES
            && (!use_plain_str_fastpath || cacheable_plain_state)
        {
            self.state_cache
                .insert(self.branches.clone(), bitset.clone());
        }
        Some(bitset)
    }

    fn dfs_trie(&self, trie: &CompactTrie, bitset: &mut [u64]) {
        if trie.nodes.is_empty() {
            return;
        }
        let mut stack: Vec<(u32, Vec<ParserState>)> = Vec::with_capacity(64);
        stack.push((0u32, self.branches.clone()));

        while let Some((node_idx, cur_branches)) = stack.pop() {
            let Some(node) = trie.node(node_idx) else {
                continue;
            };
            let es = node.edge_start as usize;
            let ee = es + node.edge_len as usize;
            for i in es..ee {
                let b = trie.edge_bytes[i];
                let child_idx = trie.edge_targets[i];
                let next_branches = step_branches(&self.schema, &cur_branches, b);
                if next_branches.is_empty() {
                    continue;
                }
                if let Some(child) = trie.node(child_idx) {
                    if child.tok_len > 0 {
                        let ts = child.tok_start as usize;
                        let te = ts + child.tok_len as usize;
                        for &tid in &trie.tokens[ts..te] {
                            set_bit(bitset, tid as usize);
                        }
                    }
                    if child.edge_len > 0 {
                        stack.push((child_idx, next_branches));
                    }
                }
            }
        }
    }

    /// Advance the decoder state after the model emits `token_id`.
    /// Returns `true` if the token was accepted (or was a valid EOS/stop after completion).
    #[must_use]
    pub fn advance_token(&mut self, tokenizer: &Tokenizer, token_id: i32) -> bool {
        if token_id < 0 {
            return false;
        }
        let tid = token_id as u32;
        match &mut self.phase {
            DecoderPhase::Thinking { tail } => {
                let close_tags = tokenizer.dialect().think_close_tags();
                if let Some((content, _)) = tokenizer.added_token_info(tid) {
                    if close_tags.contains(&content) {
                        self.phase = DecoderPhase::Json;
                        return true;
                    }
                    tail.extend_from_slice(content.as_bytes());
                } else if let Some(bytes) = tokenizer.decode_token_bytes(tid) {
                    tail.extend_from_slice(bytes);
                }
                // Match close tags anywhere in `tail` so BPE tokens like `"</think>\n{"` transition
                // immediately and feed any trailing JSON bytes into the schema parser.
                let mut found_tag: Option<(usize, usize)> = None;
                for &tag_str in close_tags {
                    let tag = tag_str.as_bytes();
                    if let Some(pos) = tail.windows(tag.len()).position(|w| w == tag) {
                        if found_tag.is_none_or(|(best, _)| pos < best) {
                            found_tag = Some((pos, tag.len()));
                        }
                    }
                }
                if let Some((pos, tag_len)) = found_tag {
                    let trailing = tail[pos + tag_len..].to_vec();
                    self.phase = DecoderPhase::Json;
                    if !trailing.is_empty() {
                        return self.advance_bytes(&trailing);
                    }
                    return true;
                }
                if tail.len() > 64 {
                    let drop_n = tail.len() - 64;
                    tail.drain(..drop_n);
                }
                true
            }
            DecoderPhase::Json => {
                if get_bit(&self.vocab.stop_bitset, tid as usize) {
                    return true;
                }
                if tokenizer.added_token_info(tid).is_some() {
                    return false;
                }
                let Some(bytes) = tokenizer.decode_token_bytes(tid) else {
                    return false;
                };
                let mut cur = self.branches.clone();
                for &b in bytes {
                    cur = step_branches(&self.schema, &cur, b);
                    if cur.is_empty() {
                        return false;
                    }
                }
                self.branches = cur;
                true
            }
        }
    }

    /// Convenience helper for testing: feed raw UTF-8/byte slice directly.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        if !matches!(self.phase, DecoderPhase::Json) {
            return false;
        }
        let mut cur = self.branches.clone();
        for &b in bytes {
            cur = step_branches(&self.schema, &cur, b);
            if cur.is_empty() {
                return false;
            }
        }
        self.branches = cur;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::bytes_to_unicode;

    fn parse_json(s: &str) -> Result<Value, serde_json::Error> {
        serde_json::from_str(s)
    }

    fn json_escape(s: &str) -> String {
        serde_json::to_string(s).unwrap()
    }

    fn make_test_tokenizer() -> Tokenizer {
        let b2u = bytes_to_unicode();
        let mut entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            let s = ch.to_string();
            entries.push(format!("{}: {}", json_escape(&s), b));
        }
        // Add realistic multi-byte BPE tokens common in JSON generation!
        let extra: &[(&str, u32)] = &[
            ("{\"", 256),
            ("\":", 257),
            ("\",", 258),
            ("\"}", 259),
            ("true", 260),
            ("false", 261),
            ("null", 262),
            ("name", 263),
            ("age", 264),
            ("tags", 265),
            ("status", 266),
            ("active", 267),
            ("pending", 268),
            ("123,", 269),
            ("42}", 270),
            ("hello", 271),
            ("\\n", 272),
            (" [", 273),
            (" ]", 274),
        ];
        for &(tok, id) in extra {
            let mut enc = String::new();
            for &b in tok.as_bytes() {
                enc.push(b2u[b as usize]);
            }
            entries.push(format!("{}: {}", json_escape(&enc), id));
        }
        let raw = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [
                {{"id": 300, "content": "<|eos|>", "special": true}},
                {{"id": 301, "content": "</think>", "special": false}}
              ],
              "model": {{
                "type": "BPE",
                "vocab": {{{vocab}}},
                "merges": []
              }}
            }}"#,
            vocab = entries.join(",")
        );
        Tokenizer::from_json_bytes(raw.as_bytes()).expect("synthetic tokenizer")
    }

    fn is_allowed(bits: &[u64], id: u32) -> bool {
        get_bit(bits, id as usize)
    }

    #[test]
    fn json_object_enforces_valid_rfc8259_structure() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        let schema = CompiledSchema::from_response_format(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let mut dec = JsonConstrainedDecoder::new(vocab, schema, false);

        // At root: '{' (123) and '{"' (256) allowed; '[' (91), 'a' (97), EOS (300) disallowed!
        let mask0 = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&mask0, b'{' as u32));
        assert!(is_allowed(&mask0, 256)); // '{"'
        assert!(!is_allowed(&mask0, b'[' as u32));
        assert!(!is_allowed(&mask0, b'a' as u32));
        assert!(!is_allowed(&mask0, 300)); // EOS forbidden before completion

        // Feed '{"' -> 'name' -> '":' -> '123,' -> '"k":true}' -> complete!
        assert!(dec.advance_token(&tok, 256)); // {"
        assert!(dec.advance_token(&tok, 263)); // name
        assert!(dec.advance_token(&tok, 257)); // ":
        assert!(dec.advance_token(&tok, 269)); // 123,
        assert!(dec.advance_bytes(b"\"ok\":true}"));
        assert!(dec.is_complete());

        // Once complete, ONLY EOS (300) is allowed!
        let mask_end = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&mask_end, 300));
        assert!(!is_allowed(&mask_end, b'a' as u32));
        assert!(!is_allowed(&mask_end, b'}' as u32));
    }

    #[test]
    fn nested_json_schema_enforces_required_enum_array_and_types() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 10},
                "age": {"type": "integer"},
                "status": {"type": "string", "enum": ["active", "pending"]},
                "tags": {
                  "type": "array",
                  "items": {"type": "string"},
                  "minItems": 1,
                  "maxItems": 2
                },
                "meta": {
                  "type": "object",
                  "properties": {
                    "score": {"type": "number"},
                    "verified": {"type": "boolean"},
                    "note": {"type": ["string", "null"]}
                  },
                  "required": ["score", "verified"],
                  "additionalProperties": false
                }
              },
              "required": ["name", "age", "status", "tags", "meta"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();

        let schema = CompiledSchema::from_response_format(&ResponseFormat::JsonSchema {
            name: "user".to_string(),
            schema: schema_json,
            strict: true,
        })
        .unwrap()
        .unwrap();
        let mut dec = JsonConstrainedDecoder::new(vocab, schema, false);

        // Open object: '}' MUST be disallowed because required keys are missing!
        assert!(dec.advance_bytes(b"{"));
        let m1 = dec.compute_allowed_bitset().unwrap();
        assert!(!is_allowed(&m1, b'}' as u32));
        assert!(is_allowed(&m1, b'"' as u32));

        // Open key: only declared property names allowed ('name', 'age', 'status', 'tags', 'meta');
        // 'hello' (271) is NOT a declared property -> MUST be disallowed!
        assert!(dec.advance_bytes(b"\""));
        let m_key = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_key, 263)); // name
        assert!(is_allowed(&m_key, 264)); // age
        assert!(is_allowed(&m_key, 265)); // tags
        assert!(is_allowed(&m_key, 266)); // status
        assert!(!is_allowed(&m_key, 271)); // hello -> forbidden!

        // Complete "name":"hello","age":42
        assert!(dec.advance_bytes(b"name\":\"hello\",\"age\":"));
        // Integer rejects '.' and '"' and 'true', allows digits and '-'!
        let m_int = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_int, b'4' as u32));
        assert!(is_allowed(&m_int, b'-' as u32));
        assert!(!is_allowed(&m_int, b'.' as u32));
        assert!(!is_allowed(&m_int, b'"' as u32));
        assert!(dec.advance_bytes(b"42"));
        // After integer digits, '.' MUST still be disallowed!
        let m_int_after = dec.compute_allowed_bitset().unwrap();
        assert!(!is_allowed(&m_int_after, b'.' as u32));
        assert!(is_allowed(&m_int_after, b',' as u32));

        // "status" enum: only "active" or "pending"!
        assert!(dec.advance_bytes(b",\"status\":\""));
        let m_enum = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_enum, 267)); // active
        assert!(is_allowed(&m_enum, 268)); // pending
        assert!(!is_allowed(&m_enum, 271)); // hello -> forbidden!
        assert!(dec.advance_bytes(b"active\""));

        // "tags" array with minItems=1, maxItems=2
        assert!(dec.advance_bytes(b",\"tags\":["));
        let m_arr0 = dec.compute_allowed_bitset().unwrap();
        assert!(!is_allowed(&m_arr0, b']' as u32)); // minItems=1 forbids empty []
        assert!(is_allowed(&m_arr0, b'"' as u32));
        assert!(dec.advance_bytes(b"\"a\",\"b\""));
        let m_arr2 = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_arr2, b']' as u32));
        assert!(!is_allowed(&m_arr2, b',' as u32)); // maxItems=2 forbids 3rd item!
        assert!(dec.advance_bytes(b"]"));

        // Duplicate key "name" must now be rejected!
        assert!(dec.advance_bytes(b",\""));
        let m_rem = dec.compute_allowed_bitset().unwrap();
        assert!(!is_allowed(&m_rem, 263)); // "name" already seen -> forbidden!
        assert!(is_allowed(&m_rem, b'm' as u32)); // "meta" still unseen -> allowed!

        // Nested "meta" with number, boolean, nullable string
        assert!(dec.advance_bytes(b"meta\":{\"score\":-3.14e+2,\"verified\":true,\"note\":null}}"));
        assert!(dec.is_complete());
        let m_done = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_done, 300));
    }

    #[test]
    fn string_escapes_utf8_and_defs_ref_work() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        let schema_json = parse_json(
            r##"{
              "$defs": {
                "Item": {
                  "type": "object",
                  "properties": {
                    "text": {"type": "string"}
                  },
                  "required": ["text"],
                  "additionalProperties": false
                }
              },
              "$ref": "#/$defs/Item"
            }"##,
        )
        .unwrap();
        let schema = CompiledSchema::compile(&schema_json, true).unwrap();
        let mut dec = JsonConstrainedDecoder::new(vocab, Arc::new(schema), false);

        // Escapes + multi-byte UTF-8 ("你好🚀") + \u0041
        let sample = "{\"text\":\"hi\\n\\\"\\\\\\u0041 你好🚀\"}";
        assert!(dec.advance_bytes(sample.as_bytes()));
        assert!(dec.is_complete());
        assert!(parse_json(sample).is_ok());

        // Reject invalid escape \q and raw newline inside string!
        let mut dec_bad = JsonConstrainedDecoder::new(
            tok.schema_vocab_index(),
            Arc::new(CompiledSchema::compile(&schema_json, true).unwrap()),
            false,
        );
        assert!(dec_bad.advance_bytes(b"{\"text\":\"abc"));
        assert!(!dec_bad.advance_bytes(b"\\q"));
        assert!(!dec_bad.advance_bytes(b"\n"));
    }

    #[test]
    fn thinking_prefix_passthrough_then_strict_json() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        let schema = CompiledSchema::from_response_format(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let mut dec = JsonConstrainedDecoder::new(vocab, schema, true);

        // In thinking phase: no mask applied!
        assert!(dec.is_in_thinking_phase());
        assert!(dec.compute_allowed_bitset().is_none());
        assert!(dec.advance_token(&tok, 271)); // "hello" free thought
        assert!(dec.is_in_thinking_phase());

        // Closing </think> (301) transitions to strict JSON mode!
        assert!(dec.advance_token(&tok, 301));
        assert!(!dec.is_in_thinking_phase());
        let mask = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&mask, b'{' as u32));
        assert!(is_allowed(&mask, b'\n' as u32));
        assert!(!is_allowed(&mask, 271)); // "hello" now forbidden before '{'
    }

    #[test]
    fn deterministic_greedy_rollout_always_produces_valid_schema_json() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {
                "ok": {"type": "boolean"},
                "count": {"type": "integer"}
              },
              "required": ["ok", "count"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec = JsonConstrainedDecoder::new(vocab, schema, false);

        // Simulate a worst-case model that always picks the first allowed non-whitespace token!
        let mut emitted = Vec::new();
        for _ in 0..128 {
            let mask = dec.compute_allowed_bitset().unwrap();
            if is_allowed(&mask, 300) {
                break;
            }
            // Pick an allowed token (preferring single-byte tokens > 32 to avoid infinite whitespace).
            let mut chosen = None;
            for id in 33u32..300 {
                if is_allowed(&mask, id) {
                    chosen = Some(id);
                    break;
                }
            }
            let tid = chosen.expect("at least one non-ws token must be allowed");
            assert!(dec.advance_token(&tok, tid as i32));
            emitted.push(tid);
        }
        assert!(dec.is_complete(), "rollout must reach valid complete JSON");
        let text = tok.decode(&emitted, true);
        let parsed = parse_json(&text).expect("emitted text must be valid JSON");
        assert!(parsed.get("ok").and_then(Value::as_bool).is_some());
        let count = parsed.get("count").expect("count field present");
        assert!(
            count.is_i64() || count.as_f64().is_some_and(|v| v.fract() == 0.0),
            "expected JSON integer for count, got {count}"
        );
    }

    #[test]
    fn non_special_added_and_stop_tokens_are_excluded_from_json_strings() {
        // Real DeepSeek-V4.1-Flash marks `<|EOT|>` and `</think>` with `"special": false`
        // in tokenizer.json added_tokens; Hy4 marks `</think:opensource>` with `"special": false`.
        // Neither may EVER leak into `plain_str_bitset` or `full_trie`!
        let b2u = bytes_to_unicode();
        let mut entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            entries.push(format!("{}: {}", json_escape(&ch.to_string()), b));
        }
        let raw = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [
                {{"id": 300, "content": "<|eos|>", "special": true}},
                {{"id": 301, "content": "</think>", "special": false}},
                {{"id": 302, "content": "<|EOT|>", "special": false}},
                {{"id": 303, "content": "</think:opensource>", "special": false}}
              ],
              "model": {{
                "type": "BPE",
                "vocab": {{{vocab}}},
                "merges": []
              }}
            }}"#,
            vocab = entries.join(",")
        );
        let tok = Tokenizer::from_json_bytes(raw.as_bytes()).expect("synthetic ds-like tokenizer");
        let vocab = tok.schema_vocab_index();
        let schema = CompiledSchema::from_response_format(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let mut dec = JsonConstrainedDecoder::new(vocab, schema, false);

        // Inside a JSON string value: non-special added tokens 301/302/303 MUST be disallowed!
        assert!(dec.advance_bytes(b"{\"k\":\"val"));
        let mask_str = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&mask_str, b'x' as u32));
        assert!(
            !is_allowed(&mask_str, 300),
            "EOS must be disallowed mid-string"
        );
        assert!(
            !is_allowed(&mask_str, 301),
            "</think> must not leak into JSON string"
        );
        assert!(
            !is_allowed(&mask_str, 302),
            "<|EOT|> must not leak into JSON string"
        );
        assert!(
            !is_allowed(&mask_str, 303),
            "</think:opensource> must not leak into JSON string"
        );
        assert!(!dec.advance_token(&tok, 301));
        assert!(!dec.advance_token(&tok, 302));
        assert!(!dec.advance_token(&tok, 303));

        // Inside an unconstrained json_object key: same guarantee AND state_cache hits on next key!
        let mut dec_k = JsonConstrainedDecoder::new(
            tok.schema_vocab_index(),
            CompiledSchema::from_response_format(&ResponseFormat::JsonObject)
                .unwrap()
                .unwrap(),
            false,
        );
        assert!(dec_k.advance_bytes(b"{\"my_k"));
        let mask_key = dec_k.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&mask_key, b'e' as u32));
        assert!(is_allowed(&mask_key, b'"' as u32));
        assert!(!is_allowed(&mask_key, 302));
        let cache_before = dec_k.state_cache.len();
        assert!(dec_k.advance_bytes(b"ey_long"));
        let _ = dec_k.compute_allowed_bitset().unwrap();
        assert_eq!(
            dec_k.state_cache.len(),
            cache_before,
            "json_object free key state must hit state_cache without growing per byte"
        );
    }

    #[test]
    fn allof_ref_nullable_and_const_object_work() {
        let tok = make_test_tokenizer();
        let vocab = tok.schema_vocab_index();
        // Pydantic-style allOf wrapping $ref + multi-branch allOf object merge + nullable + const object
        let schema_json = parse_json(
            r##"{
              "$defs": {
                "Address": {
                  "type": "object",
                  "properties": {
                    "city": {"type": "string"},
                    "zip": {"type": "integer"}
                  },
                  "required": ["city", "zip"],
                  "additionalProperties": false
                }
              },
              "type": "object",
              "properties": {
                "address": {"allOf": [{"$ref": "#/$defs/Address"}]},
                "merged": {
                  "allOf": [
                    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                    {"type": "object", "properties": {"b": {"type": "boolean"}}, "required": ["b"], "additionalProperties": false}
                  ]
                },
                "nick": {"type": "string", "nullable": true},
                "tag": {"const": {"k": 1}},
                "empty_arr": {"const": []}
              },
              "required": ["address", "merged", "nick", "tag", "empty_arr"],
              "additionalProperties": false
            }"##,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec = JsonConstrainedDecoder::new(vocab, Arc::clone(&schema), false);

        // Must reject string for "zip" (previously broken when allOf fell back to AnyJson!)
        assert!(dec.advance_bytes(b"{\"address\":{\"city\":\"Portland\",\"zip\":"));
        let m_zip = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_zip, b'9' as u32));
        assert!(
            !is_allowed(&m_zip, b'"' as u32),
            "allOf $ref integer must reject quotes"
        );
        assert!(dec.advance_bytes(b"97201}"));

        // Merged allOf object requires both "a" and "b" and disallows extra keys!
        assert!(dec.advance_bytes(b",\"merged\":{\"a\":1"));
        let m_merged = dec.compute_allowed_bitset().unwrap();
        assert!(
            !is_allowed(&m_merged, b'}' as u32),
            "missing required 'b' from second allOf branch"
        );
        assert!(dec.advance_bytes(b",\"b\":true}"));

        // OpenAPI nullable: true accepts null; const object accepts compact spacing without ': '; const [] accepts []
        assert!(dec.advance_bytes(b",\"nick\":null,\"tag\":{\"k\":1},\"empty_arr\":[]}"));
        assert!(dec.is_complete());
    }

    #[test]
    fn thinking_close_tag_with_trailing_bytes_and_escaped_exact_key_work() {
        let b2u = bytes_to_unicode();
        let mut entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            entries.push(format!("{}: {}", json_escape(&ch.to_string()), b));
        }
        // Single BPE token carrying BOTH `</think>` AND `\n{"`!
        let mut combo = String::new();
        for &b in b"</think>\n{\"" {
            combo.push(b2u[b as usize]);
        }
        entries.push(format!("{}: 256", json_escape(&combo)));
        let raw = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [{{"id": 300, "content": "<|eos|>", "special": true}}],
              "model": {{"type": "BPE", "vocab": {{{vocab}}}, "merges": []}}
            }}"#,
            vocab = entries.join(",")
        );
        let tok = Tokenizer::from_json_bytes(raw.as_bytes()).unwrap();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {"a\"b": {"type": "integer"}},
              "required": ["a\"b"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec = JsonConstrainedDecoder::new(tok.schema_vocab_index(), schema, true);

        assert!(dec.is_in_thinking_phase());
        // Token 256 emits `</think>\n{"` -> transitions to Json AND consumes `\n{"`!
        assert!(dec.advance_token(&tok, 256));
        assert!(!dec.is_in_thinking_phase());
        // Now inside key `a\"b`: must accept escaped quote `\"` and complete!
        assert!(dec.advance_bytes(b"a\\\"b\":7}"));
        assert!(dec.is_complete());
    }

    #[test]
    fn split_multibyte_utf8_min_max_length_and_depth_32_leaf() {
        let tok = make_test_tokenizer();
        // Verify multi-byte UTF-8 codepoints (2 chars = "你🚀") with minLength=2, maxLength=2
        let schema_str = parse_json(r#"{"type":"string","minLength":2,"maxLength":2}"#).unwrap();
        let mut dec = JsonConstrainedDecoder::new(
            tok.schema_vocab_index(),
            Arc::new(CompiledSchema::compile(&schema_str, true).unwrap()),
            false,
        );
        assert!(dec.advance_bytes(b"\""));
        for &byte in "你".as_bytes() {
            assert!(dec.advance_bytes(&[byte]));
        }
        // Only 1 char so far -> closing quote forbidden!
        let m1 = dec.compute_allowed_bitset().unwrap();
        assert!(!is_allowed(&m1, b'"' as u32));
        for &byte in "🚀".as_bytes() {
            assert!(dec.advance_bytes(&[byte]));
        }
        // Exactly 2 chars -> closing quote allowed, extra char forbidden!
        let m2 = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m2, b'"' as u32));
        assert!(!is_allowed(&m2, b'a' as u32));
        assert!(dec.advance_bytes(b"\""));
        assert!(dec.is_complete());

        // Verify depth-32 nested array still accepts a leaf integer inside!
        let mut s = r#"{"type":"integer"}"#.to_string();
        for _ in 0..MAX_SCHEMA_DEPTH {
            s = format!(r#"{{"type":"array","items":{s}}}"#);
        }
        let deep_json = parse_json(&s).unwrap();
        let mut deep_dec = JsonConstrainedDecoder::new(
            tok.schema_vocab_index(),
            Arc::new(CompiledSchema::compile(&deep_json, true).unwrap()),
            false,
        );
        let opens = "[".repeat(MAX_SCHEMA_DEPTH);
        let closes = "]".repeat(MAX_SCHEMA_DEPTH);
        let payload = format!("{opens}42{closes}");
        assert!(deep_dec.advance_bytes(payload.as_bytes()));
        assert!(deep_dec.is_complete());
    }

    #[test]
    fn additional_properties_subschema_and_duplicate_declared_key_rejection() {
        let tok = make_test_tokenizer();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {
                "name": {"type": "string"}
              },
              "required": ["name"],
              "additionalProperties": {"type": "integer"}
            }"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec =
            JsonConstrainedDecoder::new(tok.schema_vocab_index(), Arc::clone(&schema), false);

        // Emit declared property "name": "ok", then an extra key "score": must enforce integer!
        assert!(dec.advance_bytes(b"{\"name\":\"ok\",\"score\":"));
        let m_extra = dec.compute_allowed_bitset().unwrap();
        assert!(
            is_allowed(&m_extra, b'4' as u32),
            "additionalProperties integer must allow digits"
        );
        assert!(
            !is_allowed(&m_extra, b'"' as u32),
            "additionalProperties integer must reject string"
        );
        assert!(dec.advance_bytes(b"42"));

        // Attempting to re-emit already-seen declared key "name" must be rejected at closing quote!
        let mut dup =
            JsonConstrainedDecoder::new(tok.schema_vocab_index(), Arc::clone(&schema), false);
        assert!(dup.advance_bytes(b"{\"name\":\"ok\",\"score\":42,\"name"));
        let m_dup = dup.compute_allowed_bitset().unwrap();
        assert!(
            !is_allowed(&m_dup, b'"' as u32),
            "duplicate declared property 'name' must be rejected even when additionalProperties is enabled"
        );
        // But a longer key starting with "name" (e.g. "name2") is still a valid additional property!
        assert!(dup.advance_bytes(b"2\":99}"));
        assert!(dup.is_complete());

        assert!(dec.advance_bytes(b"}"));
        assert!(dec.is_complete());
    }

    #[test]
    fn muse_glimmer_thinking_prefix_transitions_to_strict_json() {
        let b2u = bytes_to_unicode();
        let mut entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            entries.push(format!("{}: {}", json_escape(&ch.to_string()), b));
        }
        let raw = format!(
            r#"{{
              "version": "1.0",
              "added_tokens": [
                {{"id": 300, "content": "<|begin_of_text|>", "special": true}},
                {{"id": 301, "content": "<|end_of_text|>", "special": true}},
                {{"id": 307, "content": "<|eom|>", "special": true}},
                {{"id": 308, "content": "<|eot|>", "special": true}},
                {{"id": 322, "content": "<|start|>", "special": true}},
                {{"id": 323, "content": "<|message|>", "special": true}}
              ],
              "model": {{"type": "BPE", "vocab": {{{vocab}}}, "merges": []}}
            }}"#,
            vocab = entries.join(",")
        );
        let tok = Tokenizer::from_json_bytes(raw.as_bytes()).unwrap();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {"answer": {"type": "integer"}},
              "required": ["answer"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec = JsonConstrainedDecoder::new(tok.schema_vocab_index(), schema, true);

        assert!(dec.is_in_thinking_phase());
        // Muse Glimmer emits internal thought to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>
        for &b in b"to=self" {
            assert!(dec.advance_token(&tok, i32::from(b)));
        }
        assert!(dec.advance_token(&tok, 323)); // <|message|>
        for &b in b"Compute 6*7 = 42." {
            assert!(dec.advance_token(&tok, i32::from(b)));
        }
        assert!(dec.advance_token(&tok, 307)); // <|eom|>
        assert!(dec.advance_token(&tok, 322)); // <|start|>
        for &b in b"assistant to=user" {
            assert!(dec.advance_token(&tok, i32::from(b)));
        }
        assert!(dec.is_in_thinking_phase());
        assert!(dec.advance_token(&tok, 323)); // <|message|> -> completes "to=user<|message|>"!
        assert!(!dec.is_in_thinking_phase());

        // Now strictly constrained to the schema JSON object.
        let m_root = dec.compute_allowed_bitset().unwrap();
        assert!(is_allowed(&m_root, b'{' as u32));
        assert!(!is_allowed(&m_root, b'a' as u32));
        assert!(dec.advance_bytes(b"{\"answer\":42}"));
        assert!(dec.is_complete());
    }

    #[test]
    fn non_muse_tokenizer_ignores_muse_user_marker_in_thinking_phase() {
        let tok = make_test_tokenizer();
        let schema_json = parse_json(
            r#"{
              "type": "object",
              "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"],
              "additionalProperties": false
            }"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json, true).unwrap());
        let mut dec = JsonConstrainedDecoder::new(tok.schema_vocab_index(), schema, true);
        assert!(dec.is_in_thinking_phase());
        for &b in b"discussing to=user<|message|> inside thinking" {
            assert!(dec.advance_token(&tok, i32::from(b)));
        }
        assert!(
            dec.is_in_thinking_phase(),
            "non-Muse tokenizer must not exit Thinking phase on Muse marker"
        );
        for &b in b"</think>" {
            assert!(dec.advance_token(&tok, i32::from(b)));
        }
        assert!(!dec.is_in_thinking_phase());
    }
}
