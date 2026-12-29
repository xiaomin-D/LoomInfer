//! Multimodal image input validation, base64/data-URL decoding, `smart_resize` token accounting,
//! and prompt-injection-safe visual token splicing.

use crate::protocol::wire::{next_request_seq, random_hex_128, ProtocolError};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use loom_ffi::LoomVisionConfig;
use loom_scheduler::{ByteLease, ScheduledImage};
use loom_tokenizer::{ChatMessage, Tokenizer};
use std::fmt;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Maximum number of images accepted in a single inference request.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;
/// Maximum decoded binary byte length per base64 image payload (32 MiB).
pub const MAX_IMAGE_ENCODED_BYTES: usize = 32 * 1024 * 1024;
/// Maximum decoded RGB8 byte budget across all images in a single request (128 MiB).
pub const MAX_TOTAL_IMAGE_RGB_BYTES: usize = 128 * 1024 * 1024;
/// Process-wide retained decoded + queued RGB8 image memory ceiling across all concurrent requests (256 MiB).
pub const MAX_GLOBAL_IMAGE_RGB_BYTES: usize = 256 * 1024 * 1024;
/// Maximum concurrent CPU image decoding jobs running simultaneously.
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 4;
/// Maximum concurrent header-only image inspections (`/v1/messages/count_tokens`), isolated from
/// `MAX_CONCURRENT_IMAGE_DECODES` so token counting never competes with active generation while
/// still bounding blocking work and memory under cancellation floods.
pub const MAX_CONCURRENT_HEADER_INSPECTIONS: usize = 4;
/// Maximum cumulative ViT quadratic self-attention patch work `sum((grid_h * grid_w)^2)` per request
/// (equivalent to two full 2048x2048 images = `2 * 16384^2`).
pub const MAX_TOTAL_VIT_PATCH_WORK: u64 = 2 * 16_384 * 16_384;
/// Maximum permitted single-image width or height in pixels (decompression bomb guard).
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Minimum per-image decoder allocation ceiling (1 MiB) so small images with ICC/EXIF metadata or
/// 16-bit RGBA channels (8 B/px) never fail spuriously.
pub const MIN_DECODER_ALLOC_BYTES: u64 = 1024 * 1024;
/// Maximum native-pixel output / decoder allocation limit per image (128 MiB).
/// Combined with bounded decode concurrency (`MAX_CONCURRENT_IMAGE_DECODES`), this caps per-image
/// decoder output and internal allocations while retained RGB8 buffers are tracked separately.
pub const MAX_DECODER_ALLOC_BYTES: u64 = 128 * 1024 * 1024;

const DECODE_SEMAPHORE_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_ASPECT_RATIO: f64 = 200.0;
const SENTINEL_START: char = '\u{E000}';
const SENTINEL_END: char = '\u{E001}';

/// Process-wide multimodal decode concurrency, isolated header-inspection concurrency, and
/// retained RGB8 memory admission pool.
#[derive(Clone)]
pub struct VisionAdmissionPool {
    decode_sem: Arc<Semaphore>,
    header_inspect_sem: Arc<Semaphore>,
    global_rgb_bytes: Arc<AtomicUsize>,
    max_global_rgb_bytes: usize,
    wait_timeout: Duration,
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
            header_inspect_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_HEADER_INSPECTIONS)),
            global_rgb_bytes: Arc::new(AtomicUsize::new(0)),
            max_global_rgb_bytes: max_global_rgb_bytes.max(1),
            wait_timeout: DECODE_SEMAPHORE_WAIT_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_wait_timeout(mut self, timeout: Duration) -> Self {
        self.wait_timeout = timeout;
        self
    }

    #[cfg(test)]
    pub(crate) fn available_decode_permits(&self) -> usize {
        self.decode_sem.available_permits()
    }

    /// Bytes currently held by retained decoded RGB8 image buffers across in-flight/queued requests.
    pub fn active_rgb_bytes(&self) -> usize {
        self.global_rgb_bytes.load(Ordering::Acquire)
    }

    async fn acquire_sem_permit(
        &self,
        sem: &Arc<Semaphore>,
        timeout_msg: &'static str,
    ) -> Result<OwnedSemaphorePermit, VisionError> {
        tokio::time::timeout(self.wait_timeout, Arc::clone(sem).acquire_owned())
            .await
            .map_err(|_| VisionError::Overloaded(timeout_msg.to_string()))?
            .map_err(|_| VisionError::Overloaded("image admission pool closed".to_string()))
    }

    pub(crate) async fn acquire_decode_permit(&self) -> Result<OwnedSemaphorePermit, VisionError> {
        self.acquire_sem_permit(
            &self.decode_sem,
            "image decoding concurrency limit reached; retry shortly",
        )
        .await
    }

    pub(crate) async fn acquire_header_inspect_permit(
        &self,
    ) -> Result<OwnedSemaphorePermit, VisionError> {
        self.acquire_sem_permit(
            &self.header_inspect_sem,
            "image header inspection concurrency limit reached; retry shortly",
        )
        .await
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

/// Typed multimodal validation, admission overload, or internal worker error.
#[derive(Debug)]
pub(crate) enum VisionError {
    Invalid(ProtocolError),
    Overloaded(String),
    Internal(String),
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
            Self::Overloaded(msg) | Self::Internal(msg) => f.write_str(msg),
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
    SECRET.get_or_init(random_hex_128)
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
    let mut h = ((height as f64) / f64_factor).round_ties_even() as i64 * i64_factor;
    let mut w = ((width as f64) / f64_factor).round_ties_even() as i64 * i64_factor;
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

fn orientation_swaps_axes(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

struct InspectedImageHeader {
    encoded_bytes: Vec<u8>,
    resolved_fmt: ImageFormat,
    raw_w: u32,
    raw_h: u32,
    oriented_w: u32,
    oriented_h: u32,
    orientation: Orientation,
    rgb_bytes_needed: usize,
    num_tokens: u32,
    patch_work: u64,
}

/// Inspect image container header, EXIF orientation, per-request RGB budget, and ViT patch-work
/// budget WITHOUT decoding full pixels or reserving `VisionAdmissionPool` memory.
fn inspect_raw_image_header(
    raw: &RawImageInput,
    cfg: &LoomVisionConfig,
    remaining_rgb_budget: usize,
    remaining_vit_work: u64,
) -> Result<InspectedImageHeader, ProtocolError> {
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

    let mut hdr_reader = ImageReader::with_format(Cursor::new(&encoded_bytes), resolved_fmt);
    let mut hdr_limits = Limits::default();
    hdr_limits.max_image_width = Some(MAX_IMAGE_DIM);
    hdr_limits.max_image_height = Some(MAX_IMAGE_DIM);
    hdr_limits.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    hdr_reader.limits(hdr_limits);

    let mut decoder = hdr_reader
        .into_decoder()
        .map_err(|e| ProtocolError::invalid(format!("failed to read image header: {e}")))?;
    let (raw_w, raw_h) = decoder.dimensions();
    if raw_w == 0 || raw_h == 0 || raw_w > MAX_IMAGE_DIM || raw_h > MAX_IMAGE_DIM {
        return Err(ProtocolError::invalid(format!(
            "image dimensions {raw_w}x{raw_h} out of supported bounds (1..={MAX_IMAGE_DIM})"
        )));
    }
    let decoder_total_bytes = decoder.total_bytes();
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    drop(decoder);
    if decoder_total_bytes > MAX_DECODER_ALLOC_BYTES {
        return Err(ProtocolError::invalid(format!(
            "decoded image buffer ({} MiB) exceeds {} MiB decoder limit",
            decoder_total_bytes / (1024 * 1024),
            MAX_DECODER_ALLOC_BYTES / (1024 * 1024)
        )));
    }
    let (oriented_w, oriented_h) = if orientation_swaps_axes(orientation) {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };
    let rgb_bytes_needed = (oriented_w as usize)
        .checked_mul(oriented_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ProtocolError::invalid("image dimensions overflow RGB buffer size"))?;
    if rgb_bytes_needed > remaining_rgb_budget {
        return Err(ProtocolError::invalid(format!(
            "total decoded image RGB memory exceeds {} MiB limit",
            MAX_TOTAL_IMAGE_RGB_BYTES / (1024 * 1024)
        )));
    }
    let (num_tokens, patch_work) =
        compute_vision_geometry_stats(oriented_w, oriented_h, cfg).ok_or_else(|| {
            ProtocolError::invalid(format!(
                "image dimensions {oriented_w}x{oriented_h} violate model aspect-ratio or pixel budget limits"
            ))
        })?;
    if patch_work > remaining_vit_work {
        return Err(ProtocolError::invalid(
            "total image vision-encoder work exceeds per-request limit; reduce image count or resolution",
        ));
    }

    Ok(InspectedImageHeader {
        encoded_bytes,
        resolved_fmt,
        raw_w,
        raw_h,
        oriented_w,
        oriented_h,
        orientation,
        rgb_bytes_needed,
        num_tokens,
        patch_work,
    })
}

/// Header-only inspection for `/v1/messages/count_tokens`: validates all images and computes exact
/// post-EXIF visual token counts without decoding pixels or consuming retained RGB8 / full-decode
/// admission capacity (callers bound concurrency via `VisionAdmissionPool::acquire_header_inspect_permit`).
pub(crate) fn inspect_all_image_token_counts(
    raw_images: &[RawImageInput],
    cfg: &LoomVisionConfig,
) -> Result<Vec<u32>, ProtocolError> {
    if raw_images.len() > MAX_IMAGES_PER_REQUEST {
        return Err(ProtocolError::invalid(format!(
            "request contains {} images, exceeding maximum of {MAX_IMAGES_PER_REQUEST}",
            raw_images.len()
        )));
    }
    let mut counts = Vec::with_capacity(raw_images.len());
    let mut remaining_rgb = MAX_TOTAL_IMAGE_RGB_BYTES;
    let mut remaining_work = MAX_TOTAL_VIT_PATCH_WORK;
    for (idx, raw) in raw_images.iter().enumerate() {
        let hdr = inspect_raw_image_header(raw, cfg, remaining_rgb, remaining_work)
            .map_err(|e| ProtocolError::invalid(format!("invalid image at index {idx}: {e}")))?;
        remaining_rgb = remaining_rgb.saturating_sub(hdr.rgb_bytes_needed);
        remaining_work = remaining_work.saturating_sub(hdr.patch_work);
        counts.push(hdr.num_tokens);
    }
    Ok(counts)
}

/// Validate header dimensions, EXIF orientation, per-request/global RGB budgets, and ViT patch-work
/// budget BEFORE allocating full pixel buffers, then decode into EXIF-oriented packed RGB8 bytes.
fn decode_raw_image_bounded(
    raw: &RawImageInput,
    cfg: &LoomVisionConfig,
    remaining_rgb_budget: usize,
    remaining_vit_work: u64,
    pool: Option<&VisionAdmissionPool>,
) -> Result<(DecodedImage, u64), VisionError> {
    // 1. Header-only dimension & EXIF orientation inspection BEFORE any full-frame pixel allocation.
    let hdr = inspect_raw_image_header(raw, cfg, remaining_rgb_budget, remaining_vit_work)?;

    // 2. Acquire retained RGB8 lease BEFORE decoding pixels (`rgb_lease` tracks retained RGB8
    //    buffers up to `MAX_GLOBAL_IMAGE_RGB_BYTES`; decode concurrency is bounded by `decode_sem`
    //    and per-image native-pixel / decoder allocations are capped at `MAX_DECODER_ALLOC_BYTES`).
    let raw_pixels = u64::from(hdr.raw_w).saturating_mul(u64::from(hdr.raw_h));
    let decode_limit_u64 = raw_pixels
        .saturating_mul(8)
        .saturating_add(MIN_DECODER_ALLOC_BYTES)
        .min(MAX_DECODER_ALLOC_BYTES);
    let rgb_lease = match pool {
        Some(p) => Some(p.try_reserve_bytes(hdr.rgb_bytes_needed).ok_or_else(|| {
            VisionError::Overloaded(
                "server image memory budget temporarily exhausted; retry shortly".to_string(),
            )
        })?),
        None => None,
    };

    // 3. Full pixel decode via `into_decoder()` + `DynamicImage::from_decoder()`.
    //    `inspect_raw_image_header` already enforced `decoder.total_bytes() <= MAX_DECODER_ALLOC_BYTES`
    //    upfront (re-checked here), so using `into_decoder()` keeps `max_alloc` bounding decoder
    //    internal buffers consistently instead of charging `decoder.total_bytes()` against the same
    //    budget (which would reject valid partial-canvas GIFs that `count_tokens` accepts).
    //    Convert to compact RGB8 (3 B/px) BEFORE applying EXIF orientation so rotated/transposed
    //    images never duplicate wider RGBA16 (8 B/px) buffers.
    let mut reader = ImageReader::with_format(Cursor::new(&hdr.encoded_bytes), hdr.resolved_fmt);
    let mut decode_limits = Limits::default();
    decode_limits.max_image_width = Some(hdr.raw_w);
    decode_limits.max_image_height = Some(hdr.raw_h);
    decode_limits.max_alloc = Some(decode_limit_u64);
    reader.limits(decode_limits);

    let decoder = reader
        .into_decoder()
        .map_err(|e| ProtocolError::invalid(format!("failed to decode image: {e}")))?;
    if decoder.total_bytes() > MAX_DECODER_ALLOC_BYTES {
        return Err(ProtocolError::invalid(format!(
            "decoded image buffer ({} MiB) exceeds {} MiB decoder limit",
            decoder.total_bytes() / (1024 * 1024),
            MAX_DECODER_ALLOC_BYTES / (1024 * 1024)
        ))
        .into());
    }
    let rgb_raw = DynamicImage::from_decoder(decoder)
        .map_err(|e| ProtocolError::invalid(format!("failed to decode image: {e}")))?
        .into_rgb8();
    let rgb = if hdr.orientation == Orientation::NoTransforms {
        rgb_raw
    } else {
        let mut dyn_rgb = DynamicImage::ImageRgb8(rgb_raw);
        dyn_rgb.apply_orientation(hdr.orientation);
        dyn_rgb.into_rgb8()
    };
    let (width, height) = rgb.dimensions();
    if width != hdr.oriented_w || height != hdr.oriented_h {
        return Err(ProtocolError::invalid(format!(
            "decoded image dimensions {width}x{height} disagreed with oriented header {}x{}",
            hdr.oriented_w, hdr.oriented_h
        ))
        .into());
    }
    let raw_rgb = rgb.into_raw();
    if raw_rgb.len() != hdr.rgb_bytes_needed {
        return Err(ProtocolError::invalid("decoded RGB8 byte length mismatch").into());
    }
    Ok((
        DecodedImage {
            rgb_bytes: raw_rgb,
            width,
            height,
            num_tokens: hdr.num_tokens,
            rgb_lease,
        },
        hdr.patch_work,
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
        Err(VisionError::Overloaded(msg)) | Err(VisionError::Internal(msg)) => {
            Err(ProtocolError::invalid(msg))
        }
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
            VisionError::Internal(msg) => VisionError::Internal(msg),
        })?;
        remaining_rgb = remaining_rgb.saturating_sub(img.rgb_bytes.len());
        remaining_work = remaining_work.saturating_sub(work);
        decoded.push(img);
    }
    Ok(decoded)
}

/// Tokenize a formatted chat prompt containing per-request image sentinels, replacing each
/// sentinel `i` with `[image_start_token_id, image_token_id * token_counts[i], image_end_token_id]`
/// and returning `(prompt_tokens, token_offsets)`. Shared between full decode and header-only
/// `/v1/messages/count_tokens`.
pub(crate) fn splice_vision_token_counts(
    formatted_prompt: &str,
    tok: &Tokenizer,
    token_counts: &[u32],
    cfg: &LoomVisionConfig,
    sentinel_prefix: &str,
) -> Result<(Vec<i32>, Vec<u32>), ProtocolError> {
    if token_counts.is_empty() {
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
    let mut token_offsets: Vec<u32> = Vec::with_capacity(token_counts.len());
    let mut rest = formatted_prompt;

    for (idx, &num_tokens) in token_counts.iter().enumerate() {
        let marker = format_image_sentinel(sentinel_prefix, idx);
        let Some(pos) = rest.find(&marker) else {
            return Err(ProtocolError::invalid(format!(
                "internal error: missing image placeholder marker for image {idx}"
            )));
        };
        let text_before = &rest[..pos];
        if !text_before.is_empty() {
            prompt_tokens.extend(tok.encode_i32_excluding_special(
                text_before,
                false,
                u32::try_from(cfg.image_token_id).ok(),
            ));
        }
        prompt_tokens.push(cfg.image_start_token_id);
        let token_offset = u32::try_from(prompt_tokens.len()).map_err(|_| {
            ProtocolError::invalid("prompt token length overflow while placing image span")
        })?;
        prompt_tokens.resize(
            prompt_tokens.len() + num_tokens as usize,
            cfg.image_token_id,
        );
        prompt_tokens.push(cfg.image_end_token_id);
        token_offsets.push(token_offset);
        rest = &rest[pos + marker.len()..];
    }

    if rest.contains(sentinel_prefix) {
        return Err(ProtocolError::invalid(
            "internal error: unexpected extra image placeholder marker in prompt",
        ));
    }
    if !rest.is_empty() {
        prompt_tokens.extend(tok.encode_i32_excluding_special(
            rest,
            false,
            u32::try_from(cfg.image_token_id).ok(),
        ));
    }

    Ok((prompt_tokens, token_offsets))
}

/// Tokenize a formatted chat prompt containing per-request image sentinels, replacing each
/// sentinel `i` with `[image_start_token_id, image_token_id * num_tokens, image_end_token_id]`
/// and attaching exact `token_offset` spans to each `ScheduledImage`.
pub(crate) fn splice_vision_prompt_tokens(
    formatted_prompt: &str,
    tok: &Tokenizer,
    decoded_images: Vec<DecodedImage>,
    cfg: &LoomVisionConfig,
    sentinel_prefix: &str,
) -> Result<(Vec<i32>, Vec<ScheduledImage>), ProtocolError> {
    let token_counts: Vec<u32> = decoded_images.iter().map(|img| img.num_tokens).collect();
    let (prompt_tokens, offsets) =
        splice_vision_token_counts(formatted_prompt, tok, &token_counts, cfg, sentinel_prefix)?;
    let scheduled = decoded_images
        .into_iter()
        .zip(offsets)
        .map(|(img, token_offset)| ScheduledImage {
            rgb_bytes: img.rgb_bytes,
            width: img.width,
            height: img.height,
            token_offset,
            num_tokens: img.num_tokens,
            rgb_lease: img.rgb_lease,
        })
        .collect();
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
    fn admission_pool_leases_release_on_drop_and_enforce_global_rgb_and_decoder_caps() {
        let cfg = hy4_vision_cfg();
        // 64x64 RGB8 = 12,288 B retained.
        let url = make_test_png_data_url(64, 64, "image/png");
        let raw1 = vec![RawImageInput::DataUrl(url.clone())];

        // Retained RGB8 cap (20,000 B) tracks retained RGB8 buffers exclusively (decode concurrency
        // is bounded separately via `decode_sem` and per-image `MAX_DECODER_ALLOC_BYTES`).
        let pool = VisionAdmissionPool::new(2, 20_000);
        assert_eq!(pool.active_rgb_bytes(), 0);

        let imgs1 = decode_all_images_with_pool(&raw1, &cfg, Some(&pool)).unwrap();
        assert_eq!(pool.active_rgb_bytes(), 12_288);

        // Second concurrent image needs 12,288 more retained RGB bytes (24,576 > 20,000) -> Overloaded
        let err = decode_all_images_with_pool(&raw1, &cfg, Some(&pool)).unwrap_err();
        assert!(matches!(err, VisionError::Overloaded(_)));

        // Dropping decoded images returns lease bytes immediately
        drop(imgs1);
        assert_eq!(pool.active_rgb_bytes(), 0);

        // Oversized 4200x4200 RGBA16 PNG header (52.9 MiB RGB8 <= 128 MiB RGB cap, but 141.1 MiB
        // decoded RGBA16 > 128 MiB MAX_DECODER_ALLOC_BYTES) must be rejected upfront before alloc.
        fn png_chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let mut crc: u32 = 0xffff_ffff;
            for &b in tag.iter().chain(data.iter()) {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xedb8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            crc = !crc;
            let mut out = Vec::with_capacity(12 + data.len());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            out.extend_from_slice(&crc.to_be_bytes());
            out
        }
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&4200u32.to_be_bytes());
        ihdr.extend_from_slice(&4200u32.to_be_bytes());
        ihdr.extend_from_slice(&[16, 6, 0, 0, 0]); // 16-bit RGBA
        let mut big_rgba16_png = b"\x89PNG\r\n\x1a\n".to_vec();
        big_rgba16_png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        // Include a minimal IDAT chunk so `PngDecoder` finishes header parsing and reaches
        // `decoder_total_bytes > MAX_DECODER_ALLOC_BYTES` instead of failing on missing image data.
        big_rgba16_png.extend_from_slice(&png_chunk(
            b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01,
            ],
        ));
        big_rgba16_png.extend_from_slice(&png_chunk(b"IEND", &[]));
        let raw_oversized = RawImageInput::Base64 {
            media_type: "image/png".to_string(),
            data: encode_b64(&big_rgba16_png),
        };
        let err_big = decode_raw_image(&raw_oversized, &cfg).unwrap_err();
        assert!(
            err_big.to_string().contains("decoder limit"),
            "expected decoder limit rejection for oversized RGBA16 PNG, got: {err_big}"
        );
        let err_count = inspect_all_image_token_counts(&[raw_oversized], &cfg).unwrap_err();
        assert!(
            err_count.to_string().contains("decoder limit"),
            "expected decoder limit rejection in count_tokens for oversized RGBA16 PNG, got: {err_count}"
        );

        // Partial-canvas GIF whose canvas fits inside 128 MiB RGBA8 (4200x4200 canvas = 67.3 MiB
        // RGBA8 / 50.5 MiB RGB8, cropped 4199x4200 first frame = 67.3 MiB internal frame buffer,
        // combined > 128 MiB) MUST succeed in BOTH `count_tokens` AND `decode_raw_image`.
        fn make_solid_partial_gif(
            canvas_w: u16,
            canvas_h: u16,
            frame_w: u16,
            frame_h: u16,
        ) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GIF89a");
            out.extend_from_slice(&canvas_w.to_le_bytes());
            out.extend_from_slice(&canvas_h.to_le_bytes());
            out.push(0x80); // global color table (2 entries)
            out.push(0x00); // background color index
            out.push(0x00); // pixel aspect ratio
            out.extend_from_slice(&[0x10, 0x20, 0x30, 0x00, 0x00, 0x00]); // 2-entry RGB GCT
                                                                          // Image Descriptor (cropped first frame at 0,0)
            out.push(0x2C);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&frame_w.to_le_bytes());
            out.extend_from_slice(&frame_h.to_le_bytes());
            out.push(0x00); // no local color table, non-interlaced
            out.push(2); // LZW minimum code size = 2 (Clear=4, EOI=5, first dict=6)

            // Pack solid color-0 pixel stream using KwKwK runs (<= 4091 px/code -> ~12 KiB total).
            let mut lzw_bytes = Vec::new();
            let mut bit_buf: u32 = 0;
            let mut bit_cnt: u32 = 0;
            let mut emit = |code: u16, width: u32| {
                bit_buf |= u32::from(code) << bit_cnt;
                bit_cnt += width;
                while bit_cnt >= 8 {
                    lzw_bytes.push((bit_buf & 0xFF) as u8);
                    bit_buf >>= 8;
                    bit_cnt -= 8;
                }
            };
            let mut remaining = usize::from(frame_w) * usize::from(frame_h);
            while remaining > 0 {
                let mut code_size: u32 = 3;
                let mut next_code: u16 = 6;
                emit(4, code_size); // Clear
                emit(0, code_size); // 1 pixel of color 0
                remaining -= 1;
                while remaining > 0 && next_code < 4096 {
                    let run_len = usize::from(next_code - 4); // KwKwK run length
                    if remaining >= run_len {
                        emit(next_code, code_size);
                        remaining -= run_len;
                        next_code += 1;
                        if next_code == (1u16 << code_size) && code_size < 12 {
                            code_size += 1;
                        }
                    } else {
                        let code = if remaining == 1 {
                            0u16
                        } else {
                            (remaining as u16) + 4
                        };
                        emit(code, code_size);
                        remaining = 0;
                    }
                }
                if remaining > 0 {
                    emit(4, code_size); // Clear before next cycle
                } else {
                    emit(5, code_size); // EOI
                }
            }
            if bit_cnt > 0 {
                lzw_bytes.push((bit_buf & 0xFF) as u8);
            }
            for chunk in lzw_bytes.chunks(255) {
                out.push(chunk.len() as u8);
                out.extend_from_slice(chunk);
            }
            out.push(0x00); // block terminator
            out.push(0x3B); // GIF trailer
            out
        }
        let partial_gif = make_solid_partial_gif(4200, 4200, 4199, 4200);
        let raw_partial_gif = RawImageInput::Base64 {
            media_type: "image/gif".to_string(),
            data: encode_b64(&partial_gif),
        };
        let gif_counts =
            inspect_all_image_token_counts(std::slice::from_ref(&raw_partial_gif), &cfg).unwrap();
        let gif_dec = decode_raw_image(&raw_partial_gif, &cfg).unwrap();
        assert_eq!((gif_dec.width, gif_dec.height), (4200, 4200));
        assert_eq!(gif_dec.num_tokens, gif_counts[0]);

        // Strict data-URL grammar rejects duplicate ;base64 or trailing parameters after ;base64
        let dup = url.replacen(";base64,", ";base64;base64,", 1);
        assert!(decode_raw_image(&RawImageInput::DataUrl(dup), &cfg).is_err());
        let trailing = url.replacen(";base64,", ";base64;charset=utf-8,", 1);
        assert!(decode_raw_image(&RawImageInput::DataUrl(trailing), &cfg).is_err());
    }

    #[test]
    fn decode_handles_rgba16_png_and_exif_rotate90_and_header_only_matches() {
        let cfg = hy4_vision_cfg();

        // 1. Valid 100x100 16-bit RGBA PNG (80,000 B raw pixels > 64 KiB) MUST decode cleanly
        //    under the 1 MiB minimum + 8 B/px decoder allocation ceiling.
        let rgba16: ImageBuffer<image::Rgba<u16>, Vec<u16>> =
            ImageBuffer::from_fn(100, 100, |x, y| {
                image::Rgba([(x * 655) as u16, (y * 655) as u16, 32768, 65535])
            });
        let mut png16_buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba16(rgba16)
            .write_to(&mut png16_buf, ImageFormat::Png)
            .unwrap();
        let raw16 = RawImageInput::Base64 {
            media_type: "image/png".to_string(),
            data: encode_b64(&png16_buf.into_inner()),
        };
        let dec16 = decode_raw_image(&raw16, &cfg).unwrap();
        assert_eq!((dec16.width, dec16.height), (100, 100));
        assert_eq!(dec16.rgb_bytes.len(), 100 * 100 * 3);

        // 2. JPEG with EXIF Orientation=6 (Rotate90 clockwise): stored 128x64 with a bright-red
        //    top-left 32x32 block over blue background becomes portrait 64x128 with red at top-right!
        let jpg_src: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(128, 64, |x, y| {
            if x < 32 && y < 32 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 0, 255])
            }
        });
        let mut jpg_buf = Cursor::new(Vec::new());
        jpg_src.write_to(&mut jpg_buf, ImageFormat::Jpeg).unwrap();
        let raw_jpg = jpg_buf.into_inner();
        assert_eq!(&raw_jpg[..2], &[0xFF, 0xD8]);
        // Minimal valid APP1 EXIF segment: Orientation (0x0112) = 6 (Rotate90 clockwise).
        let exif_app1: [u8; 36] = [
            0xFF, 0xE1, 0x00, 0x22, // APP1 marker + length 34
            0x45, 0x78, 0x69, 0x66, 0x00, 0x00, // "Exif\0\0"
            0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // TIFF LE header, IFD0 @ 8
            0x01, 0x00, // 1 IFD entry
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00,
            0x00, // Orientation=6
            0x00, 0x00, 0x00, 0x00, // next IFD = 0
        ];
        let mut oriented_jpg = Vec::with_capacity(raw_jpg.len() + exif_app1.len());
        oriented_jpg.extend_from_slice(&raw_jpg[..2]);
        oriented_jpg.extend_from_slice(&exif_app1);
        oriented_jpg.extend_from_slice(&raw_jpg[2..]);

        let raw_rot = RawImageInput::Base64 {
            media_type: "image/jpeg".to_string(),
            data: encode_b64(&oriented_jpg),
        };
        let dec_rot = decode_raw_image(&raw_rot, &cfg).unwrap();
        assert_eq!((dec_rot.width, dec_rot.height), (64, 128));
        // Portrait 64x128 -> merged 4 rows x 2 cols (+1 newline/row) = 4 * 3 = 12 tokens
        // (unrotated 128x64 would be 2 * 5 = 10 tokens!).
        assert_eq!(dec_rot.num_tokens, 12);
        // Verify top-right pixel (x=56, y=8) is red and top-left pixel (x=8, y=8) is blue.
        let tr_off = (8 * 64 + 56) * 3;
        let tl_off = (8 * 64 + 8) * 3;
        assert!(
            dec_rot.rgb_bytes[tr_off] > 200 && dec_rot.rgb_bytes[tr_off + 2] < 50,
            "expected red at top-right after Rotate90, got {:?}",
            &dec_rot.rgb_bytes[tr_off..tr_off + 3]
        );
        assert!(
            dec_rot.rgb_bytes[tl_off + 2] > 200 && dec_rot.rgb_bytes[tl_off] < 50,
            "expected blue at top-left after Rotate90, got {:?}",
            &dec_rot.rgb_bytes[tl_off..tl_off + 3]
        );

        // 3. Header-only inspection matches full decode token counts (including EXIF Rotate90!).
        let hdr_counts = inspect_all_image_token_counts(&[raw16, raw_rot], &cfg).unwrap();
        assert_eq!(hdr_counts, vec![dec16.num_tokens, dec_rot.num_tokens]);
    }

    #[test]
    fn smart_resize_matches_hy4_reference_cases() {
        // Parity matrix mirrored verbatim in `tests/test_hy4_vision.cpp::test_smart_resize_and_geometry`.
        type ResizeCase = (u32, u32, Option<(u32, u32, u32)>);
        let cfg = hy4_vision_cfg();
        let cases: &[ResizeCase] = &[
            (64, 64, Some((64, 64, 6))),
            (48, 80, Some((64, 64, 6))),
            (112, 112, Some((128, 128, 20))),
            (16, 16, Some((64, 64, 6))),
            (4096, 4096, Some((2048, 2048, 4160))),
            (224, 224, Some((224, 224, 56))),
            (128, 64, Some((128, 64, 12))),
            (64, 128, Some((64, 128, 10))),
            (10, 2001, None),
            (0, 64, None),
        ];
        for &(h, w, expected) in cases {
            let resized = smart_resize(h, w, 32, 4096, 4_194_304);
            match expected {
                Some((eh, ew, etok)) => {
                    assert_eq!(resized, Some((eh, ew)), "smart_resize({h}, {w})");
                    assert_eq!(
                        compute_vision_num_tokens(w, h, &cfg),
                        Some(etok),
                        "num_tokens({w}x{h})"
                    );
                }
                None => {
                    assert_eq!(resized, None, "expected reject for ({h}, {w})");
                }
            }
        }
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
