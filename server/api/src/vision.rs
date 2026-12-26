//! Multimodal image input validation, base64/data-URL decoding, `smart_resize` token accounting,
//! and prompt-injection-safe visual token splicing.

use crate::protocol::wire::{next_request_seq, ProtocolError};
use image::{ImageFormat, ImageReader, Limits};
use loom_ffi::LoomVisionConfig;
use loom_scheduler::{ByteLease, ScheduledImage};
use loom_tokenizer::{mix64, ChatMessage, Tokenizer};
use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Maximum number of images accepted in a single inference request.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Maximum decoded binary byte length per base64 image payload (32 MiB).
pub const MAX_IMAGE_ENCODED_BYTES: usize = 32 * 1024 * 1024;
/// Maximum decoded RGB8 byte budget across all images in a single request (128 MiB).
pub const MAX_TOTAL_IMAGE_RGB_BYTES: usize = 128 * 1024 * 1024;
/// Process-wide decoded + queued RGB8 image memory ceiling across all concurrent requests (256 MiB).
pub const MAX_GLOBAL_IMAGE_RGB_BYTES: usize = 256 * 1024 * 1024;
/// Maximum concurrent CPU image decoding jobs running simultaneously.
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 4;
/// Maximum cumulative ViT quadratic self-attention patch work `sum((grid_h * grid_w)^2)` per request
/// (equivalent to two full 2048x2048 images = `2 * 16384^2`).
pub const MAX_TOTAL_VIT_PATCH_WORK: u64 = 2 * 16_384 * 16_384;
/// Maximum permitted single-image width or height in pixels (decompression bomb guard).
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum decoded allocation permitted by the `image` decoder per image (128 MiB).
pub const MAX_DECODER_ALLOC_BYTES: u64 = 128 * 1024 * 1024;

const DECODE_SEMAPHORE_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ASPECT_RATIO: f64 = 200.0;
const SENTINEL_START: char = '\u{E000}';
const SENTINEL_END: char = '\u{E001}';

/// Process-wide multimodal decode concurrency and RGB8 memory admission pool.
#[derive(Clone)]
pub struct VisionAdmissionPool {
    decode_sem: Arc<Semaphore>,
    global_rgb_bytes: Arc<AtomicUsize>,
    max_global_rgb_bytes: usize,
}

impl Default for VisionAdmissionPool {
    fn default() -> Self {
        Self::new(MAX_CONCURRENT_IMAGE_DECODES, MAX_GLOBAL_IMAGE_RGB_BYTES)
    }
}

impl VisionAdmissionPool {
    pub fn new(max_concurrent_decodes: usize, max_global_rgb_bytes: usize) -> Self {
        Self {
            decode_sem: Arc::new(Semaphore::new(max_concurrent_decodes.max(1))),
            global_rgb_bytes: Arc::new(AtomicUsize::new(0)),
            max_global_rgb_bytes: max_global_rgb_bytes.max(1),
        }
    }

    pub fn active_rgb_bytes(&self) -> usize {
        self.global_rgb_bytes.load(Ordering::Acquire)
    }

    pub(crate) async fn acquire_decode_permit(&self) -> Result<OwnedSemaphorePermit, VisionError> {
        tokio::time::timeout(
            DECODE_SEMAPHORE_WAIT_TIMEOUT,
            Arc::clone(&self.decode_sem).acquire_owned(),
        )
        .await
        .map_err(|_| {
            VisionError::Overloaded(
                "image decoding concurrency limit reached; retry shortly".to_string(),
            )
        })?
        .map_err(|_| VisionError::Overloaded("image admission pool closed".to_string()))
    }

    pub fn try_reserve_bytes(&self, bytes: usize) -> Option<Arc<ByteLease>> {
        if bytes == 0 {
            return Some(Arc::new(ByteLease::new(
                Arc::clone(&self.global_rgb_bytes),
                0,
            )));
        }
        let mut cur = self.global_rgb_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.max_global_rgb_bytes {
                return None;
            }
            match self.global_rgb_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Arc::new(ByteLease::new(
                        Arc::clone(&self.global_rgb_bytes),
                        bytes,
                    )));
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Typed multimodal validation or process-wide admission overload error.
#[derive(Debug)]
pub(crate) enum VisionError {
    Invalid(ProtocolError),
    Overloaded(String),
}

impl From<ProtocolError> for VisionError {
    fn from(err: ProtocolError) -> Self {
        Self::Invalid(err)
    }
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(err) => err.fmt(f),
            Self::Overloaded(msg) => f.write_str(msg),
        }
    }
}

/// Raw multimodal image payload extracted from OpenAI, Responses, or Anthropic JSON wire inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RawImageInput {
    /// Inline `data:image/<fmt>;base64,...` data URL (remote `http(s)://` and `file://` are rejected).
    DataUrl(String),
    /// Explicit base64 image payload with declared MIME `media_type` (Anthropic `source.type="base64"`).
    Base64 { media_type: String, data: String },
}

impl RawImageInput {
    /// Approximate heap byte size of the encoded wire payload (used to bound Responses store memory).
    pub fn approx_wire_bytes(&self) -> usize {
        match self {
            Self::DataUrl(u) => u.len(),
            Self::Base64 { media_type, data } => media_type.len().saturating_add(data.len()),
        }
    }
}

/// Decoded RGB8 image ready to be spliced into prompt tokens and uploaded to the vision encoder.
#[derive(Debug, Clone)]
pub(crate) struct DecodedImage {
    pub rgb_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_tokens: u32,
    pub rgb_lease: Option<Arc<ByteLease>>,
}

fn process_sentinel_secret() -> &'static str {
    static SECRET: OnceLock<String> = OnceLock::new();
    SECRET.get_or_init(|| {
        let mut bytes = [0u8; 16];
        let got_urandom = File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut bytes))
            .is_ok();
        if !got_urandom {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let s0 = mix64(
                (nanos as u64) ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let s1 = mix64(((nanos >> 64) as u64) ^ (&bytes as *const [u8; 16] as usize as u64));
            bytes[..8].copy_from_slice(&s0.to_le_bytes());
            bytes[8..].copy_from_slice(&s1.to_le_bytes());
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    })
}

/// Generate a unique, unforgeable per-request sentinel prefix used to track image slots across
/// chat-template formatting without risking prompt injection from literal user text.
pub(crate) fn new_image_sentinel_prefix() -> String {
    let secret = process_sentinel_secret();
    let seq = next_request_seq();
    format!("{SENTINEL_START}LOOM_IMG_{secret}_{seq}_")
}

/// Format the placeholder sentinel marker for image index `idx`.
pub(crate) fn format_image_sentinel(prefix: &str, idx: usize) -> String {
    format!("{prefix}{idx}{SENTINEL_END}")
}

/// Rewrite all image sentinels with `old_prefix` in `messages` to `new_prefix`, shifting each
/// image index by `index_offset` (used when replaying multimodal history via `previous_response_id`).
pub(crate) fn remap_image_sentinels(
    messages: &mut [ChatMessage],
    old_prefix: &str,
    new_prefix: &str,
    index_offset: usize,
) -> Result<(), ProtocolError> {
    if old_prefix.is_empty() {
        return Ok(());
    }
    for msg in messages {
        if !msg.content.contains(old_prefix) {
            continue;
        }
        let mut rewritten = String::with_capacity(msg.content.len() + 16);
        let mut rest = msg.content.as_str();
        while let Some(pos) = rest.find(old_prefix) {
            rewritten.push_str(&rest[..pos]);
            let after_prefix = &rest[pos + old_prefix.len()..];
            let Some(end_rel) = after_prefix.find(SENTINEL_END) else {
                return Err(ProtocolError::invalid(
                    "malformed stored image placeholder marker",
                ));
            };
            let idx_str = &after_prefix[..end_rel];
            let idx = idx_str
                .parse::<usize>()
                .map_err(|_| ProtocolError::invalid("invalid stored image index"))?;
            let new_idx = idx
                .checked_add(index_offset)
                .ok_or_else(|| ProtocolError::invalid("stored image index overflow"))?;
            rewritten.push_str(&format_image_sentinel(new_prefix, new_idx));
            rest = &after_prefix[end_rel + SENTINEL_END.len_utf8()..];
        }
        rewritten.push_str(rest);
        msg.content = rewritten;
    }
    Ok(())
}

/// Remove all image sentinel markers from message history (e.g., before storing oversized Responses turns).
pub(crate) fn strip_image_sentinels(messages: &mut [ChatMessage], sentinel_prefix: &str) {
    if sentinel_prefix.is_empty() {
        return;
    }
    for msg in messages {
        if !msg.content.contains(sentinel_prefix) {
            continue;
        }
        let mut cleaned = String::with_capacity(msg.content.len());
        let mut rest = msg.content.as_str();
        while let Some(pos) = rest.find(sentinel_prefix) {
            cleaned.push_str(&rest[..pos]);
            let after_prefix = &rest[pos + sentinel_prefix.len()..];
            if let Some(end_rel) = after_prefix.find(SENTINEL_END) {
                rest = &after_prefix[end_rel + SENTINEL_END.len_utf8()..];
            } else {
                // Defensive: drop remainder of malformed marker prefix.
                rest = after_prefix;
            }
        }
        cleaned.push_str(rest);
        msg.content = cleaned;
    }
}

/// Strict RFC 4648 base64 decoder that ignores ASCII whitespace (`\r`, `\n`, ` `, `\t`)
/// and enforces an upper bound on decoded output bytes before allocating.
pub(crate) fn decode_base64(
    input: &str,
    max_decoded_bytes: usize,
) -> Result<Vec<u8>, ProtocolError> {
    #[inline]
    fn decode_val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let non_ws_len = input.bytes().filter(|b| !b.is_ascii_whitespace()).count();
    if non_ws_len == 0 {
        return Err(ProtocolError::invalid("base64 image payload is empty"));
    }
    if non_ws_len % 4 != 0 {
        return Err(ProtocolError::invalid(
            "invalid base64 image payload: length must be a multiple of 4",
        ));
    }
    let est_out = (non_ws_len / 4) * 3;
    if est_out.saturating_sub(2) > max_decoded_bytes {
        return Err(ProtocolError::invalid(format!(
            "base64 image payload exceeds maximum allowed size ({} MiB)",
            max_decoded_bytes / (1024 * 1024)
        )));
    }

    let mut out = Vec::with_capacity(est_out.min(max_decoded_bytes));
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut seen_pad = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if seen_pad {
            return Err(ProtocolError::invalid(
                "invalid base64 image payload: unexpected data after '=' padding",
            ));
        }
        quad[qlen] = b;
        qlen += 1;
        if qlen == 4 {
            let v0 = decode_val(quad[0]).ok_or_else(|| {
                ProtocolError::invalid("invalid base64 character in image payload")
            })?;
            let v1 = decode_val(quad[1]).ok_or_else(|| {
                ProtocolError::invalid("invalid base64 character in image payload")
            })?;
            if quad[2] == b'=' {
                if quad[3] != b'=' {
                    return Err(ProtocolError::invalid(
                        "invalid base64 padding in image payload",
                    ));
                }
                if (v1 & 0x0f) != 0 {
                    return Err(ProtocolError::invalid(
                        "invalid base64 image payload: non-canonical padding bits",
                    ));
                }
                seen_pad = true;
                if out.len() + 1 > max_decoded_bytes {
                    return Err(ProtocolError::invalid(format!(
                        "base64 image payload exceeds maximum allowed size ({} MiB)",
                        max_decoded_bytes / (1024 * 1024)
                    )));
                }
                out.push((v0 << 2) | (v1 >> 4));
            } else if quad[3] == b'=' {
                let v2 = decode_val(quad[2]).ok_or_else(|| {
                    ProtocolError::invalid("invalid base64 character in image payload")
                })?;
                if (v2 & 0x03) != 0 {
                    return Err(ProtocolError::invalid(
                        "invalid base64 image payload: non-canonical padding bits",
                    ));
                }
                seen_pad = true;
                if out.len() + 2 > max_decoded_bytes {
                    return Err(ProtocolError::invalid(format!(
                        "base64 image payload exceeds maximum allowed size ({} MiB)",
                        max_decoded_bytes / (1024 * 1024)
                    )));
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            } else {
                let v2 = decode_val(quad[2]).ok_or_else(|| {
                    ProtocolError::invalid("invalid base64 character in image payload")
                })?;
                let v3 = decode_val(quad[3]).ok_or_else(|| {
                    ProtocolError::invalid("invalid base64 character in image payload")
                })?;
                if out.len() + 3 > max_decoded_bytes {
                    return Err(ProtocolError::invalid(format!(
                        "base64 image payload exceeds maximum allowed size ({} MiB)",
                        max_decoded_bytes / (1024 * 1024)
                    )));
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
                out.push((v2 << 6) | v3);
            }
            qlen = 0;
        }
    }

    Ok(out)
}

fn parse_supported_image_mime(raw_mime: &str) -> Result<ImageFormat, ProtocolError> {
    let base_mime = raw_mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base_mime.as_str() {
        "image/png" => Ok(ImageFormat::Png),
        "image/jpeg" | "image/jpg" => Ok(ImageFormat::Jpeg),
        "image/webp" => Ok(ImageFormat::WebP),
        "image/gif" => Ok(ImageFormat::Gif),
        "image/bmp" | "image/x-ms-bmp" => Ok(ImageFormat::Bmp),
        other => Err(ProtocolError::invalid(format!(
            "unsupported image media type '{other}' (supported: image/png, image/jpeg, image/webp, image/gif, image/bmp)"
        ))),
    }
}

fn parse_data_url(url: &str) -> Result<(ImageFormat, &str), ProtocolError> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(ProtocolError::invalid("image URL must not be empty"));
    }
    let lower_prefix: String = trimmed
        .chars()
        .take(16)
        .collect::<String>()
        .to_ascii_lowercase();
    if lower_prefix.starts_with("http://") || lower_prefix.starts_with("https://") {
        return Err(ProtocolError::invalid(
            "remote HTTP(S) image URLs are not supported; pass inline base64 data URLs (data:image/<type>;base64,...)",
        ));
    }
    if lower_prefix.starts_with("file://") {
        return Err(ProtocolError::invalid(
            "local file:// image URLs are not supported; pass inline base64 data URLs (data:image/<type>;base64,...)",
        ));
    }
    if !lower_prefix.starts_with("data:") {
        return Err(ProtocolError::invalid(
            "unsupported image URL scheme; only inline base64 data URLs (data:image/<type>;base64,...) are supported",
        ));
    }
    let rest = &trimmed[5..];
    let Some((header, b64_data)) = rest.split_once(',') else {
        return Err(ProtocolError::invalid(
            "malformed image data URL: missing ',' separator",
        ));
    };
    let mut parts = header.split(';');
    let mime = parts.next().unwrap_or("").trim();
    let mut has_base64 = false;
    for param in parts {
        let p = param.trim();
        if has_base64 {
            return Err(ProtocolError::invalid(
                "malformed image data URL: unexpected parameter after ';base64'",
            ));
        }
        if p.eq_ignore_ascii_case("base64") {
            has_base64 = true;
        } else if let Some((k, v)) = p.split_once('=') {
            if k.trim().is_empty() || v.trim().is_empty() {
                return Err(ProtocolError::invalid(
                    "malformed parameter in image data URL header",
                ));
            }
        } else {
            return Err(ProtocolError::invalid(
                "malformed parameter in image data URL header",
            ));
        }
    }
    if !has_base64 {
        return Err(ProtocolError::invalid(
            "image data URL must use ';base64,' encoding",
        ));
    }
    let fmt = parse_supported_image_mime(mime)?;
    Ok((fmt, b64_data))
}

fn is_supported_image_format(fmt: ImageFormat) -> bool {
    matches!(
        fmt,
        ImageFormat::Png
            | ImageFormat::Jpeg
            | ImageFormat::WebP
            | ImageFormat::Gif
            | ImageFormat::Bmp
    )
}

/// Exact Python `round()` (round-half-to-even), matching `Hy4VisionEncoder::smart_resize`.
fn round_half_to_even(x: f64) -> i64 {
    let fl = x.floor();
    let diff = x - fl;
    if diff < 0.5 {
        fl as i64
    } else if diff > 0.5 {
        (fl as i64) + 1
    } else {
        let i = fl as i64;
        if (i & 1) == 0 {
            i
        } else {
            i + 1
        }
    }
}

/// Exact Rust mirror of `Hy4VisionEncoder::smart_resize`.
pub(crate) fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Option<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 || min_pixels == 0 || max_pixels < min_pixels {
        return None;
    }
    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    if max_dim / min_dim > MAX_ASPECT_RATIO {
        return None;
    }
    let f64_factor = factor as f64;
    let i64_factor = factor as i64;
    let i64_max_px = max_pixels as i64;
    let i64_min_px = min_pixels as i64;
    let mut h = round_half_to_even((height as f64) / f64_factor) * i64_factor;
    let mut w = round_half_to_even((width as f64) / f64_factor) * i64_factor;
    if h.saturating_mul(w) > i64_max_px {
        let scale = (((height as f64) * (width as f64)) / (max_pixels as f64)).sqrt();
        h = (((height as f64) / scale / f64_factor).floor() as i64 * i64_factor).max(i64_factor);
        w = (((width as f64) / scale / f64_factor).floor() as i64 * i64_factor).max(i64_factor);
    } else if h.saturating_mul(w) < i64_min_px {
        let scale = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h = ((height as f64) * scale / f64_factor).ceil() as i64 * i64_factor;
        w = ((width as f64) * scale / f64_factor).ceil() as i64 * i64_factor;
    }
    h = h.max(i64_factor);
    w = w.max(i64_factor);
    if h <= 0
        || w <= 0
        || h.saturating_mul(w) > i64_max_px
        || h > i32::MAX as i64
        || w > i32::MAX as i64
    {
        return None;
    }
    Some((h as u32, w as u32))
}

/// Compute visual token count and quadratic ViT attention patch work `(grid_h * grid_w)^2`.
pub(crate) fn compute_vision_geometry_stats(
    width: u32,
    height: u32,
    cfg: &LoomVisionConfig,
) -> Option<(u32, u64)> {
    if !cfg.is_enabled() || cfg.patch_size == 0 || cfg.merge_size == 0 {
        return None;
    }
    let factor = cfg.patch_size.checked_mul(cfg.merge_size)?;
    let (rh, rw) = smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels)?;
    let grid_h = rh / cfg.patch_size;
    let grid_w = rw / cfg.patch_size;
    let merged_h = grid_h / cfg.merge_size;
    let merged_w = grid_w / cfg.merge_size;
    let token_rows = merged_h;
    let token_cols = merged_w.checked_add(u32::from(cfg.use_image_newline != 0))?;
    let ntok = token_rows.checked_mul(token_cols)?;
    let num_patches = u64::from(grid_h).checked_mul(u64::from(grid_w))?;
    let patch_work = num_patches.checked_mul(num_patches)?;
    (ntok > 0 && ntok <= i32::MAX as u32).then_some((ntok, patch_work))
}

/// Compute exact visual token count matching `Hy4VisionEncoder::compute_image_geometry`.
#[cfg(test)]
pub(crate) fn compute_vision_num_tokens(
    width: u32,
    height: u32,
    cfg: &LoomVisionConfig,
) -> Option<u32> {
    compute_vision_geometry_stats(width, height, cfg).map(|(ntok, _)| ntok)
}

/// Validate header dimensions, per-request/global RGB budgets, and ViT patch-work budget BEFORE
/// allocating full pixel buffers, then decode into packed RGB8 bytes via zero-copy `into_rgb8()`.
fn decode_raw_image_bounded(
    raw: &RawImageInput,
    cfg: &LoomVisionConfig,
    remaining_rgb_budget: usize,
    remaining_vit_work: u64,
    pool: Option<&VisionAdmissionPool>,
) -> Result<(DecodedImage, u64), VisionError> {
    let (declared_fmt, b64_str) = match raw {
        RawImageInput::DataUrl(url) => parse_data_url(url)?,
        RawImageInput::Base64 { media_type, data } => {
            (parse_supported_image_mime(media_type)?, data.as_str())
        }
    };
    let encoded_bytes = decode_base64(b64_str, MAX_IMAGE_ENCODED_BYTES)?;

    // Prefer magic-byte format ONLY if it is one of our explicitly supported formats;
    // otherwise fall back to the declared MIME format.
    let resolved_fmt = ImageReader::new(Cursor::new(&encoded_bytes))
        .with_guessed_format()
        .ok()
        .and_then(|r| r.format())
        .filter(|&fmt| is_supported_image_format(fmt))
        .unwrap_or(declared_fmt);

    // 1. Header-only dimension inspection BEFORE any full-frame pixel allocation!
    let mut hdr_reader = ImageReader::with_format(Cursor::new(&encoded_bytes), resolved_fmt);
    let mut hdr_limits = Limits::default();
    hdr_limits.max_image_width = Some(MAX_IMAGE_DIM);
    hdr_limits.max_image_height = Some(MAX_IMAGE_DIM);
    hdr_limits.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    hdr_reader.limits(hdr_limits);

    let (hdr_w, hdr_h) = hdr_reader
        .into_dimensions()
        .map_err(|e| ProtocolError::invalid(format!("failed to read image dimensions: {e}")))?;
    if hdr_w == 0 || hdr_h == 0 || hdr_w > MAX_IMAGE_DIM || hdr_h > MAX_IMAGE_DIM {
        return Err(ProtocolError::invalid(format!(
            "image dimensions {hdr_w}x{hdr_h} out of supported bounds (1..={MAX_IMAGE_DIM})"
        ))
        .into());
    }
    let rgb_bytes_needed = (hdr_w as usize)
        .checked_mul(hdr_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ProtocolError::invalid("image dimensions overflow RGB buffer size"))?;
    if rgb_bytes_needed > remaining_rgb_budget {
        return Err(ProtocolError::invalid(format!(
            "total decoded image RGB memory exceeds {} MiB limit",
            MAX_TOTAL_IMAGE_RGB_BYTES / (1024 * 1024)
        ))
        .into());
    }
    let (num_tokens, patch_work) =
        compute_vision_geometry_stats(hdr_w, hdr_h, cfg).ok_or_else(|| {
            ProtocolError::invalid(format!(
                "image dimensions {hdr_w}x{hdr_h} violate model aspect-ratio or pixel budget limits"
            ))
        })?;
    if patch_work > remaining_vit_work {
        return Err(ProtocolError::invalid(
            "total image vision-encoder work exceeds per-request limit; reduce image count or resolution",
        )
        .into());
    }

    // 2. Acquire process-wide byte-weighted leases BEFORE decoding full pixels:
    //    - `rgb_lease` stays attached to the returned `DecodedImage` / `ScheduledImage` until consumed.
    //    - `transient_decode_lease` covers peak decoder + intermediate `DynamicImage` allocations
    //      capped by `decode_limits.max_alloc` and is released immediately after `into_rgb8()`.
    let decode_limit_u64 = (rgb_bytes_needed as u64)
        .saturating_mul(2)
        .clamp(64 * 1024, MAX_DECODER_ALLOC_BYTES);
    let transient_decode_bytes = decode_limit_u64 as usize;
    let rgb_lease = match pool {
        Some(p) => Some(p.try_reserve_bytes(rgb_bytes_needed).ok_or_else(|| {
            VisionError::Overloaded(
                "server image memory budget temporarily exhausted; retry shortly".to_string(),
            )
        })?),
        None => None,
    };
    let transient_decode_lease = match pool {
        Some(p) => Some(p.try_reserve_bytes(transient_decode_bytes).ok_or_else(|| {
            VisionError::Overloaded(
                "server image decode memory budget temporarily exhausted; retry shortly"
                    .to_string(),
            )
        })?),
        None => None,
    };

    // 3. Full pixel decode tightly capped to the leased allocation ceiling, reusing RGB8 buffer.
    let mut reader = ImageReader::with_format(Cursor::new(&encoded_bytes), resolved_fmt);
    let mut decode_limits = Limits::default();
    decode_limits.max_image_width = Some(hdr_w);
    decode_limits.max_image_height = Some(hdr_h);
    decode_limits.max_alloc = Some(decode_limit_u64);
    reader.limits(decode_limits);

    let dyn_img = reader
        .decode()
        .map_err(|e| ProtocolError::invalid(format!("failed to decode image: {e}")))?;
    let rgb = dyn_img.into_rgb8();
    drop(transient_decode_lease);
    let (width, height) = rgb.dimensions();
    if width != hdr_w || height != hdr_h {
        return Err(ProtocolError::invalid(format!(
            "decoded image dimensions {width}x{height} disagreed with header {hdr_w}x{hdr_h}"
        ))
        .into());
    }
    let raw_rgb = rgb.into_raw();
    if raw_rgb.len() != rgb_bytes_needed {
        return Err(ProtocolError::invalid("decoded RGB8 byte length mismatch").into());
    }
    Ok((
        DecodedImage {
            rgb_bytes: raw_rgb,
            width,
            height,
            num_tokens,
            rgb_lease,
        },
        patch_work,
    ))
}

/// Validate and decode a single raw image payload into packed RGB8 bytes + visual token count.
#[cfg(test)]
pub(crate) fn decode_raw_image(
    raw: &RawImageInput,
    cfg: &LoomVisionConfig,
) -> Result<DecodedImage, ProtocolError> {
    match decode_raw_image_bounded(
        raw,
        cfg,
        MAX_TOTAL_IMAGE_RGB_BYTES,
        MAX_TOTAL_VIT_PATCH_WORK,
        None,
    ) {
        Ok((img, _)) => Ok(img),
        Err(VisionError::Invalid(e)) => Err(e),
        Err(VisionError::Overloaded(msg)) => Err(ProtocolError::invalid(msg)),
    }
}

/// Validate and decode all images in a request, enforcing per-request count, pre-decode RGB,
/// quadratic ViT patch-work, and optional process-wide global memory budgets.
pub(crate) fn decode_all_images_with_pool(
    raw_images: &[RawImageInput],
    cfg: &LoomVisionConfig,
    pool: Option<&VisionAdmissionPool>,
) -> Result<Vec<DecodedImage>, VisionError> {
    if raw_images.len() > MAX_IMAGES_PER_REQUEST {
        return Err(ProtocolError::invalid(format!(
            "request contains {} images, exceeding maximum of {MAX_IMAGES_PER_REQUEST}",
            raw_images.len()
        ))
        .into());
    }
    let mut decoded = Vec::with_capacity(raw_images.len());
    let mut remaining_rgb = MAX_TOTAL_IMAGE_RGB_BYTES;
    let mut remaining_work = MAX_TOTAL_VIT_PATCH_WORK;
    for (idx, raw) in raw_images.iter().enumerate() {
        let (img, work) = decode_raw_image_bounded(raw, cfg, remaining_rgb, remaining_work, pool)
            .map_err(|err| match err {
            VisionError::Invalid(e) => VisionError::Invalid(ProtocolError::invalid(format!(
                "invalid image at index {idx}: {e}"
            ))),
            VisionError::Overloaded(msg) => VisionError::Overloaded(msg),
        })?;
        remaining_rgb = remaining_rgb.saturating_sub(img.rgb_bytes.len());
        remaining_work = remaining_work.saturating_sub(work);
        decoded.push(img);
    }
    Ok(decoded)
}

/// Tokenize a formatted chat prompt containing per-request image sentinels, replacing each
/// sentinel `i` with `[image_start_token_id, image_token_id * num_tokens, image_end_token_id]`
/// and computing exact `token_offset` spans for every image.
pub(crate) fn splice_vision_prompt_tokens(
    formatted_prompt: &str,
    tok: &Tokenizer,
    decoded_images: Vec<DecodedImage>,
    cfg: &LoomVisionConfig,
    sentinel_prefix: &str,
) -> Result<(Vec<i32>, Vec<ScheduledImage>), ProtocolError> {
    if decoded_images.is_empty() {
        return Ok((tok.encode_i32(formatted_prompt, false), Vec::new()));
    }
    if !cfg.is_enabled()
        || cfg.image_start_token_id < 0
        || cfg.image_end_token_id < 0
        || cfg.image_token_id < 0
    {
        return Err(ProtocolError::invalid(
            "active model does not support image inputs",
        ));
    }

    let mut prompt_tokens: Vec<i32> = Vec::new();
    let mut scheduled: Vec<ScheduledImage> = Vec::with_capacity(decoded_images.len());
    let mut rest = formatted_prompt;

    for (idx, img) in decoded_images.into_iter().enumerate() {
        let marker = format_image_sentinel(sentinel_prefix, idx);
        let Some(pos) = rest.find(&marker) else {
            return Err(ProtocolError::invalid(format!(
                "internal error: missing image placeholder marker for image {idx}"
            )));
        };
        let text_before = &rest[..pos];
        if !text_before.is_empty() {
            prompt_tokens.extend(tok.encode_i32(text_before, false));
        }
        prompt_tokens.push(cfg.image_start_token_id);
        let token_offset = u32::try_from(prompt_tokens.len()).map_err(|_| {
            ProtocolError::invalid("prompt token length overflow while placing image span")
        })?;
        prompt_tokens.resize(
            prompt_tokens.len() + img.num_tokens as usize,
            cfg.image_token_id,
        );
        prompt_tokens.push(cfg.image_end_token_id);
        scheduled.push(ScheduledImage {
            rgb_bytes: img.rgb_bytes,
            width: img.width,
            height: img.height,
            token_offset,
            num_tokens: img.num_tokens,
            rgb_lease: img.rgb_lease,
        });
        rest = &rest[pos + marker.len()..];
    }

    if rest.contains(sentinel_prefix) {
        return Err(ProtocolError::invalid(
            "internal error: unexpected extra image placeholder marker in prompt",
        ));
    }
    if !rest.is_empty() {
        prompt_tokens.extend(tok.encode_i32(rest, false));
    }

    Ok((prompt_tokens, scheduled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    fn hy4_vision_cfg() -> LoomVisionConfig {
        LoomVisionConfig {
            struct_size: std::mem::size_of::<LoomVisionConfig>() as u32,
            enabled: 1,
            patch_size: 16,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            use_image_newline: 1,
            image_start_token_id: 120_118,
            image_end_token_id: 120_119,
            image_token_id: 120_120,
        }
    }

    fn encode_b64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn make_test_png_data_url(w: u32, h: u32, mime: &str) -> String {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_fn(w, h, |x, y| Rgb([(x & 0xff) as u8, (y & 0xff) as u8, 128]));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        format!("data:{mime};base64,{}", encode_b64(&buf.into_inner()))
    }

    #[test]
    fn base64_decoder_handles_whitespace_padding_and_rejects_invalid() {
        assert_eq!(decode_base64("SGVs\r\nbG8=\n", 64).unwrap(), b"Hello");
        assert_eq!(decode_base64("TQ==", 64).unwrap(), b"M");
        assert_eq!(decode_base64("TWE=", 64).unwrap(), b"Ma");
        assert_eq!(decode_base64("TWFu", 64).unwrap(), b"Man");
        assert!(decode_base64("", 64).is_err());
        assert!(decode_base64("ABC", 64).is_err());
        assert!(decode_base64("SGVsbG8=", 4).is_err());
        assert!(decode_base64("SGVs===A", 64).is_err());
        assert!(decode_base64("SGVs*G8=", 64).is_err());
        // Non-canonical RFC 4648 padding bits must be rejected
        assert!(decode_base64("TR==", 64).is_err());
        assert!(decode_base64("TWF=", 64).is_err());
    }

    #[test]
    fn admission_pool_leases_release_on_drop_and_enforce_global_and_predecode_caps() {
        let cfg = hy4_vision_cfg();
        let url = make_test_png_data_url(64, 64, "image/png"); // 64*64*3 = 12,288 B (+ 64 KiB transient decode cap)
        let pool = VisionAdmissionPool::new(2, 84_000);
        assert_eq!(pool.active_rgb_bytes(), 0);

        let raw1 = vec![RawImageInput::DataUrl(url.clone())];
        let imgs1 = decode_all_images_with_pool(&raw1, &cfg, Some(&pool)).unwrap();
        // Transient decode lease released immediately after into_rgb8(); only retained RGB8 stays leased.
        assert_eq!(pool.active_rgb_bytes(), 12_288);

        // Second concurrent image needs 12,288 + 65,536 transient = 77,824 B on top of 12,288 B -> Overloaded
        let err = decode_all_images_with_pool(&raw1, &cfg, Some(&pool)).unwrap_err();
        assert!(matches!(err, VisionError::Overloaded(_)));

        // Dropping decoded images returns lease bytes immediately
        drop(imgs1);
        assert_eq!(pool.active_rgb_bytes(), 0);

        // Strict data-URL grammar rejects duplicate ;base64 or trailing parameters after ;base64
        let dup = url.replacen(";base64,", ";base64;base64,", 1);
        assert!(decode_raw_image(&RawImageInput::DataUrl(dup), &cfg).is_err());
        let trailing = url.replacen(";base64,", ";base64;charset=utf-8,", 1);
        assert!(decode_raw_image(&RawImageInput::DataUrl(trailing), &cfg).is_err());
    }

    #[test]
    fn smart_resize_matches_hy4_reference_cases() {
        // Exact multiple of factor=32 inside pixel budget
        assert_eq!(smart_resize(64, 64, 32, 4096, 4_194_304), Some((64, 64)));
        // Tie-to-even rounding: 48/32 = 1.5 -> 2 -> 64; 80/32 = 2.5 -> 2 -> 64; 112/32 = 3.5 -> 4 -> 128
        assert_eq!(smart_resize(48, 80, 32, 4096, 4_194_304), Some((64, 64)));
        assert_eq!(
            smart_resize(112, 112, 32, 4096, 4_194_304),
            Some((128, 128))
        );
        // Small image upscaled to >= min_pixels (4096 = 64x64)
        assert_eq!(smart_resize(16, 16, 32, 4096, 4_194_304), Some((64, 64)));
        // Huge image downscaled to <= max_pixels (4194304 = 2048x2048)
        assert_eq!(
            smart_resize(4096, 4096, 32, 4096, 4_194_304),
            Some((2048, 2048))
        );
        // Extreme aspect ratio > 200 rejected
        assert_eq!(smart_resize(10, 2001, 32, 4096, 4_194_304), None);

        let cfg = hy4_vision_cfg();
        // 64x64 -> merged 2x2, +1 newline per row -> 2 * (2 + 1) = 6 tokens
        assert_eq!(compute_vision_num_tokens(64, 64, &cfg), Some(6));
        // 224x224 -> merged 7x7, +1 newline -> 7 * 8 = 56 tokens
        assert_eq!(compute_vision_num_tokens(224, 224, &cfg), Some(56));
    }

    #[test]
    fn decode_raw_image_supports_data_urls_mime_params_and_rejects_ssrf() {
        let cfg = hy4_vision_cfg();
        let url = make_test_png_data_url(64, 64, "image/png;charset=utf-8");
        let img = decode_raw_image(&RawImageInput::DataUrl(url), &cfg).unwrap();
        assert_eq!(img.width, 64);
        assert_eq!(img.height, 64);
        assert_eq!(img.num_tokens, 6);
        assert_eq!(img.rgb_bytes.len(), 64 * 64 * 3);

        // JPEG MIME alias "image/jpg" works even if bytes are PNG (magic-byte sniffing)
        let jpg_alias = make_test_png_data_url(32, 32, "image/jpg");
        let img2 = decode_raw_image(&RawImageInput::DataUrl(jpg_alias), &cfg).unwrap();
        assert_eq!(img2.width, 32);
        assert_eq!(img2.height, 32);
        assert_eq!(img2.num_tokens, 6); // smart_resize upscales 32x32 -> 64x64

        // SSRF & unsupported schemes must be rejected cleanly
        for bad in [
            "https://example.com/cat.png",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
            "ftp://example.com/a.png",
            "data:image/svg+xml;base64,PHN2Zz4=",
            "data:text/plain;base64,SGVsbG8=",
            "data:image/png,raw_not_base64",
        ] {
            assert!(
                decode_raw_image(&RawImageInput::DataUrl(bad.to_string()), &cfg).is_err(),
                "expected rejection for URL: {bad}"
            );
        }
    }

    #[test]
    fn splice_vision_prompt_tokens_places_exact_spans_and_strips_sentinels() {
        let cfg = hy4_vision_cfg();
        let tok = Tokenizer::dummy();
        let prefix = new_image_sentinel_prefix();
        let m0 = format_image_sentinel(&prefix, 0);
        let m1 = format_image_sentinel(&prefix, 1);
        let formatted = format!("Look at {m0} and {m1} please.");
        let imgs = vec![
            DecodedImage {
                rgb_bytes: vec![0u8; 64 * 64 * 3],
                width: 64,
                height: 64,
                num_tokens: 6,
                rgb_lease: None,
            },
            DecodedImage {
                rgb_bytes: vec![0u8; 128 * 64 * 3],
                width: 128,
                height: 64,
                num_tokens: 10,
                rgb_lease: None,
            },
        ];

        let (tokens, scheduled) =
            splice_vision_prompt_tokens(&formatted, &tok, imgs, &cfg, &prefix).unwrap();
        assert_eq!(scheduled.len(), 2);
        for (i, sc) in scheduled.iter().enumerate() {
            let off = sc.token_offset as usize;
            let n = sc.num_tokens as usize;
            assert_eq!(tokens[off - 1], cfg.image_start_token_id, "img {i} start");
            assert!(
                tokens[off..off + n]
                    .iter()
                    .all(|&t| t == cfg.image_token_id),
                "img {i} pad span"
            );
            assert_eq!(tokens[off + n], cfg.image_end_token_id, "img {i} end");
        }
        assert!(scheduled[1].token_offset > scheduled[0].token_offset + scheduled[0].num_tokens);

        let mut history = vec![ChatMessage::user(formatted)];
        strip_image_sentinels(&mut history, &prefix);
        assert_eq!(history[0].content, "Look at  and  please.");
    }
}
