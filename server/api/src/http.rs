//! Zero-dependency HTTP/1.1 connection engine (Keep-Alive, Expect: 100-continue,
//! chunked transfer decoding, JSON responses, and single-write SSE streaming).

use std::io::{self, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: usize = 64 * 1024;
/// 64 MiB request body ceiling — safely accommodates 1M-token prompts (~4–16 MiB UTF-8 + JSON).
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 4 * 1024;
const BODY_IO_CHUNK_BYTES: usize = 64 * 1024;
const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization, x-api-key, x-app, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, OpenAI-Beta, X-Client-Request-Id, X-Session-Affinity, X-Codex-Beta-Features, X-Codex-Window-Id, X-Codex-Turn-Metadata, Session-Id, Thread-Id, Originator, X-Stainless-Lang, X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, X-Stainless-Retry-Count, X-Stainless-Timeout, X-Stainless-Helper-Method, Accept, Cache-Control";

#[cfg(unix)]
fn enable_tcp_keepalive(stream: &TcpStream) {
    use std::os::raw::{c_int, c_void};
    use std::os::unix::io::AsRawFd;

    #[cfg(target_os = "macos")]
    const SOL_SOCKET: c_int = 0xffff;
    #[cfg(target_os = "macos")]
    const SO_KEEPALIVE: c_int = 0x0008;

    #[cfg(target_os = "linux")]
    const SOL_SOCKET: c_int = 1;
    #[cfg(target_os = "linux")]
    const SO_KEEPALIVE: c_int = 9;

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        extern "C" {
            fn setsockopt(
                socket: c_int,
                level: c_int,
                option_name: c_int,
                option_value: *const c_void,
                option_len: u32,
            ) -> c_int;
        }
        let one: c_int = 1;
        unsafe {
            let _ = setsockopt(
                stream.as_raw_fd(),
                SOL_SOCKET,
                SO_KEEPALIVE,
                (&one as *const c_int).cast::<c_void>(),
                std::mem::size_of::<c_int>() as u32,
            );
        }
    }
}

#[cfg(not(unix))]
fn enable_tcp_keepalive(_stream: &TcpStream) {}

/// RFC 9110 §5.6.2 `tchar` check for HTTP header field names (strictly disallows whitespace before `:`).
fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// Borrowed HTTP request header view passed to pre-body validation hooks (runs BEFORE `100 Continue`
/// and BEFORE allocating/reading any request body!).
#[derive(Debug)]
pub struct HttpRequestHead<'a> {
    pub method: &'a str,
    pub path: &'a str,
    #[allow(dead_code)]
    pub query: &'a str,
    pub version: &'a str,
    pub headers: &'a [(String, String)],
    #[allow(dead_code)]
    pub keep_alive: bool,
}

impl<'a> HttpRequestHead<'a> {
    pub fn header(&self, name: &str) -> Option<&'a str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn header_count(&self, name: &str) -> usize {
        self.headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .count()
    }

    pub fn bearer_token(&self) -> Option<&'a str> {
        let auth = self.header("authorization")?.trim();
        let (scheme, token) = auth.split_once(' ')?;
        if scheme.eq_ignore_ascii_case("bearer") {
            let t = token.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
        None
    }

    pub fn x_api_key(&self) -> Option<&'a str> {
        self.header("x-api-key")
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

/// Decision returned by a pre-body header validator.
#[derive(Debug)]
pub struct PreBodyReject {
    pub status_code: u16,
    pub reason: &'static str,
    pub err_type: &'static str,
    pub message: String,
    pub path: String,
    pub cors_origin: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    #[allow(dead_code)]
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn bearer_token(&self) -> Option<&str> {
        let auth = self.header("authorization")?.trim();
        let (scheme, token) = auth.split_once(' ')?;
        if scheme.eq_ignore_ascii_case("bearer") {
            let t = token.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
        None
    }

    pub fn x_api_key(&self) -> Option<&str> {
        self.header("x-api-key")
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    pub fn body_str(&self) -> Result<&str, &'static str> {
        std::str::from_utf8(&self.body).map_err(|_| "request body is not valid UTF-8")
    }
}

#[derive(Debug)]
pub enum HttpReadError {
    Io,
    Timeout,
    BadRequest(&'static str),
    PayloadTooLarge,
    EmptyConnection,
    Rejected(PreBodyReject),
}

impl From<io::Error> for HttpReadError {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            ErrorKind::WouldBlock | ErrorKind::TimedOut => Self::Timeout,
            _ => Self::Io,
        }
    }
}

/// Persistent HTTP/1.1 TCP connection preserving unread buffer bytes across Keep-Alive requests.
pub struct HttpConn {
    stream: TcpStream,
    buf: Vec<u8>,
    sse_buf: Vec<u8>,
    active_cors_origin: Option<String>,
}

impl HttpConn {
    pub fn new(stream: TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
        enable_tcp_keepalive(&stream);
        Self {
            stream,
            buf: Vec::with_capacity(4096),
            sse_buf: Vec::with_capacity(512),
            active_cors_origin: None,
        }
    }

    /// Non-blocking check for whether the peer closed or reset the TCP connection.
    /// Used by non-streaming endpoints so abrupt client disconnects cancel in-flight GPU work!
    pub fn is_client_disconnected(&self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return false;
        }
        let mut probe = [0u8; 1];
        let disconnected = match self.stream.peek(&mut probe) {
            Ok(0) => true,
            Ok(_) => false,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                false
            }
            Err(_) => true,
        };
        let _ = self.stream.set_nonblocking(false);
        disconnected
    }

    fn format_cors_headers(&self, include_methods_without_origin: bool) -> String {
        if let Some(ref orig) = self.active_cors_origin {
            let vary = if orig == "*" { "" } else { "Vary: Origin\r\n" };
            format!(
                "Access-Control-Allow-Origin: {orig}\r\n\
                 {vary}\
                 Access-Control-Allow-Headers: {CORS_ALLOW_HEADERS}\r\n\
                 Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n"
            )
        } else if include_methods_without_origin {
            format!(
                "Access-Control-Allow-Headers: {CORS_ALLOW_HEADERS}\r\n\
                 Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n"
            )
        } else {
            String::new()
        }
    }

    fn read_with_deadline(
        &mut self,
        dst: &mut [u8],
        deadline: Instant,
    ) -> Result<usize, HttpReadError> {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(HttpReadError::Timeout);
        }
        let _ = self.stream.set_read_timeout(Some(rem));
        Ok(self.stream.read(dst)?)
    }

    /// Read the next HTTP/1.1 request from this connection using `MAX_BODY_BYTES`.
    #[allow(dead_code)]
    pub fn read_request(
        &mut self,
        header_timeout: Duration,
        body_timeout: Duration,
    ) -> Result<HttpRequest, HttpReadError> {
        self.read_request_inner(header_timeout, body_timeout, MAX_BODY_BYTES, None, None)
    }

    /// Read the next HTTP/1.1 request while polling `shutdown` and dynamically re-evaluating
    /// `idle_timeout_fn` every <= 250 ms across the entire header read (both empty Keep-Alive
    /// idle and stalled partial-header Slowloris sockets) so graceful shutdown and >75% pressure
    /// shedding react immediately.
    #[allow(dead_code)]
    pub fn read_request_interruptible<F>(
        &mut self,
        idle_timeout_fn: F,
        body_timeout: Duration,
        shutdown: &AtomicBool,
    ) -> Result<HttpRequest, HttpReadError>
    where
        F: Fn() -> Duration,
    {
        let initial = idle_timeout_fn();
        self.read_request_inner(
            initial,
            body_timeout,
            MAX_BODY_BYTES,
            Some((shutdown, &idle_timeout_fn)),
            None,
        )
    }

    /// Read the next HTTP/1.1 request with a pre-body header validation hook invoked strictly
    /// BEFORE sending `100 Continue` and BEFORE reading any request body bytes.
    pub fn read_request_interruptible_checked<F, V>(
        &mut self,
        idle_timeout_fn: F,
        body_timeout: Duration,
        shutdown: &AtomicBool,
        mut validate_head: V,
    ) -> Result<HttpRequest, HttpReadError>
    where
        F: Fn() -> Duration,
        V: FnMut(&HttpRequestHead<'_>) -> Result<Option<String>, PreBodyReject>,
    {
        let initial = idle_timeout_fn();
        self.read_request_inner(
            initial,
            body_timeout,
            MAX_BODY_BYTES,
            Some((shutdown, &idle_timeout_fn)),
            Some(&mut validate_head),
        )
    }

    /// Read the next HTTP/1.1 request enforcing a custom maximum request body size in bytes.
    #[allow(dead_code)]
    pub fn read_request_with_limit(
        &mut self,
        header_timeout: Duration,
        body_timeout: Duration,
        max_body_bytes: usize,
    ) -> Result<HttpRequest, HttpReadError> {
        self.read_request_inner(header_timeout, body_timeout, max_body_bytes, None, None)
    }

    #[allow(clippy::type_complexity)]
    fn read_request_inner(
        &mut self,
        header_timeout: Duration,
        body_timeout: Duration,
        max_body_bytes: usize,
        interrupt: Option<(&AtomicBool, &dyn Fn() -> Duration)>,
        mut validate_head: Option<
            &mut dyn FnMut(&HttpRequestHead<'_>) -> Result<Option<String>, PreBodyReject>,
        >,
    ) -> Result<HttpRequest, HttpReadError> {
        self.active_cors_origin = None;
        let header_start = Instant::now();
        let header_deadline = header_start + header_timeout;
        let mut tmp = [0u8; 4096];
        let mut scan_from = 0usize;

        let header_end = loop {
            if let Some(pos) = find_header_end(&self.buf, scan_from) {
                break pos;
            }
            if self.buf.len() >= MAX_HEADER_BYTES {
                return Err(HttpReadError::BadRequest("HTTP headers too large"));
            }
            scan_from = self.buf.len().saturating_sub(3);
            let n = if let Some((flag, timeout_fn)) = interrupt {
                if flag.load(Ordering::Relaxed) {
                    return Err(HttpReadError::EmptyConnection);
                }
                let eff_deadline = header_start + timeout_fn();
                let rem = eff_deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Err(HttpReadError::Timeout);
                }
                let slice = rem.min(Duration::from_millis(250));
                let _ = self.stream.set_read_timeout(Some(slice));
                match self.stream.read(&mut tmp) {
                    Ok(n) => n,
                    Err(ref e)
                        if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
                    {
                        if flag.load(Ordering::Relaxed) {
                            return Err(HttpReadError::EmptyConnection);
                        }
                        if Instant::now() >= header_start + timeout_fn() {
                            return Err(HttpReadError::Timeout);
                        }
                        continue;
                    }
                    Err(e) => return Err(HttpReadError::from(e)),
                }
            } else {
                self.read_with_deadline(&mut tmp, header_deadline)?
            };
            if n == 0 {
                if self.buf.is_empty() {
                    return Err(HttpReadError::EmptyConnection);
                }
                return Err(HttpReadError::BadRequest("incomplete HTTP headers"));
            }
            self.buf.extend_from_slice(&tmp[..n]);
        };

        let (
            method,
            path,
            query,
            version,
            headers,
            content_length,
            is_chunked,
            expect_100,
            keep_alive,
        ) = {
            let header_str = std::str::from_utf8(&self.buf[..header_end])
                .map_err(|_| HttpReadError::BadRequest("non-UTF-8 HTTP headers"))?;
            let mut lines = header_str.split("\r\n");
            let request_line = lines
                .next()
                .ok_or(HttpReadError::BadRequest("missing request line"))?;
            // RFC 9112 §2.2: reject bare CR or LF inside request line (request smuggling).
            if request_line.contains('\r') || request_line.contains('\n') {
                return Err(HttpReadError::BadRequest("bare CR/LF in HTTP request line"));
            }
            let req_parts: Vec<&str> = request_line.split(' ').collect();
            if req_parts.len() != 3 || req_parts.iter().any(|p| p.is_empty()) {
                return Err(HttpReadError::BadRequest("malformed HTTP request line"));
            }
            let method = req_parts[0].to_string();
            if !is_valid_header_name(&method) {
                return Err(HttpReadError::BadRequest("invalid HTTP method"));
            }
            let raw_target = req_parts[1];
            let version = req_parts[2].to_string();
            if version != "HTTP/1.1" && version != "HTTP/1.0" {
                return Err(HttpReadError::BadRequest("unsupported HTTP version"));
            }

            let (path, query) = match raw_target.split_once('?') {
                Some((p, q)) => (p.to_string(), q.to_string()),
                None => (raw_target.to_string(), String::new()),
            };

            let mut headers = Vec::new();
            let mut content_length: usize = 0;
            let mut has_content_length = false;
            let mut is_chunked = false;
            let mut has_transfer_encoding = false;
            let mut expect_100 = false;
            let mut conn_close = false;
            let mut conn_keep_alive = false;

            for line in lines {
                if line.is_empty() {
                    continue;
                }
                if line.contains('\r') || line.contains('\n') {
                    return Err(HttpReadError::BadRequest("bare CR/LF in HTTP header"));
                }
                let Some((k, v)) = line.split_once(':') else {
                    return Err(HttpReadError::BadRequest("malformed HTTP header"));
                };
                // RFC 9112 §5.1: NO whitespace allowed between field-name and colon!
                if !is_valid_header_name(k) {
                    return Err(HttpReadError::BadRequest("invalid HTTP header name"));
                }
                let key = k.to_string();
                let val = v.trim().to_string();
                if key.eq_ignore_ascii_case("content-length") {
                    if has_content_length {
                        return Err(HttpReadError::BadRequest("duplicate Content-Length header"));
                    }
                    // RFC 9112 §6.3: Content-Length must be strictly 1*DIGIT (reject '+5', '-1', etc.).
                    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(HttpReadError::BadRequest("invalid Content-Length"));
                    }
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|_| HttpReadError::BadRequest("invalid Content-Length"))?;
                    content_length = parsed;
                    has_content_length = true;
                } else if key.eq_ignore_ascii_case("transfer-encoding") {
                    if has_transfer_encoding {
                        return Err(HttpReadError::BadRequest(
                            "duplicate Transfer-Encoding header",
                        ));
                    }
                    has_transfer_encoding = true;
                    // Strictly accept ONLY canonical single `chunked` coding (reject `chunked, gzip`, etc.).
                    if !val.eq_ignore_ascii_case("chunked") {
                        return Err(HttpReadError::BadRequest(
                            "unsupported Transfer-Encoding (only canonical chunked is supported)",
                        ));
                    }
                    is_chunked = true;
                } else if key.eq_ignore_ascii_case("expect")
                    && val.eq_ignore_ascii_case("100-continue")
                {
                    expect_100 = true;
                } else if key.eq_ignore_ascii_case("connection") {
                    for tok in val.split(',').map(str::trim) {
                        if tok.eq_ignore_ascii_case("close") {
                            conn_close = true;
                        } else if tok.eq_ignore_ascii_case("keep-alive") {
                            conn_keep_alive = true;
                        }
                    }
                }
                headers.push((key, val));
            }

            if is_chunked && has_content_length {
                return Err(HttpReadError::BadRequest(
                    "conflicting Transfer-Encoding and Content-Length headers",
                ));
            }

            let keep_alive = if conn_close {
                false
            } else if version == "HTTP/1.1" {
                true
            } else {
                conn_keep_alive
            };

            (
                method,
                path,
                query,
                version,
                headers,
                content_length,
                is_chunked,
                expect_100,
                keep_alive,
            )
        };

        // Run pre-body validation (Host allowlist, CORS Origin, API-key auth, Content-Type)
        // strictly BEFORE sending `100 Continue` and BEFORE reading any body bytes!
        if let Some(ref mut validator) = validate_head {
            let head = HttpRequestHead {
                method: &method,
                path: &path,
                query: &query,
                version: &version,
                headers: &headers,
                keep_alive,
            };
            match validator(&head) {
                Ok(cors_origin) => {
                    self.active_cors_origin = cors_origin;
                }
                Err(reject) => {
                    self.active_cors_origin = reject.cors_origin.clone();
                    return Err(HttpReadError::Rejected(reject));
                }
            }
        }

        if content_length > max_body_bytes {
            return Err(HttpReadError::PayloadTooLarge);
        }

        // Consume header bytes + "\r\n\r\n" from the connection buffer.
        self.buf.drain(..header_end + 4);

        // Send 100 Continue ONLY after pre-body auth/Host/Content-Type checks succeeded!
        if expect_100 && (is_chunked || content_length > 0) {
            self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            self.stream.flush()?;
        }

        let body_deadline = Instant::now() + body_timeout;
        let body = if is_chunked {
            self.read_chunked_body(max_body_bytes, body_deadline)?
        } else if content_length > 0 {
            self.read_fixed_body(content_length, body_deadline)?
        } else {
            Vec::new()
        };

        // Reclaim oversized idle buffer capacity after large 1M-context requests on keep-alive connections.
        if self.buf.is_empty() && self.buf.capacity() > 64 * 1024 {
            self.buf = Vec::with_capacity(4096);
        }

        Ok(HttpRequest {
            method,
            path,
            query,
            version,
            headers,
            body,
            keep_alive,
        })
    }

    fn read_fixed_body(
        &mut self,
        content_length: usize,
        deadline: Instant,
    ) -> Result<Vec<u8>, HttpReadError> {
        // Reserve at most 1 MiB upfront so bogus Content-Length headers cannot trigger an OOM DoS.
        let mut body = Vec::with_capacity(content_length.min(1024 * 1024));
        let take = self.buf.len().min(content_length);
        if take > 0 {
            body.extend_from_slice(&self.buf[..take]);
            self.buf.drain(..take);
        }
        let mut tmp = vec![0u8; BODY_IO_CHUNK_BYTES];
        while body.len() < content_length {
            let remaining = content_length - body.len();
            let to_read = remaining.min(tmp.len());
            let n = self.read_with_deadline(&mut tmp[..to_read], deadline)?;
            if n == 0 {
                return Err(HttpReadError::BadRequest("truncated HTTP request body"));
            }
            body.extend_from_slice(&tmp[..n]);
        }
        Ok(body)
    }

    fn read_chunked_body(
        &mut self,
        max_body_bytes: usize,
        deadline: Instant,
    ) -> Result<Vec<u8>, HttpReadError> {
        let mut out = Vec::new();
        let mut tmp = vec![0u8; BODY_IO_CHUNK_BYTES];

        loop {
            // Read chunk-size line terminated by \r\n (bounded length).
            let line_end = loop {
                if let Some(rel) = find_crlf(&self.buf, 0) {
                    break rel;
                }
                if self.buf.len() > MAX_CHUNK_LINE_BYTES {
                    return Err(HttpReadError::BadRequest("chunk size line too long"));
                }
                let n = self.read_with_deadline(&mut tmp, deadline)?;
                if n == 0 {
                    return Err(HttpReadError::BadRequest("truncated chunked body"));
                }
                self.buf.extend_from_slice(&tmp[..n]);
            };

            let chunk_len = {
                let size_line = std::str::from_utf8(&self.buf[..line_end])
                    .map_err(|_| HttpReadError::BadRequest("invalid chunk size line"))?;
                if size_line.contains('\r') || size_line.contains('\n') {
                    return Err(HttpReadError::BadRequest("bare CR/LF in chunk size line"));
                }
                // RFC 9112 §7.1: chunk-size = 1*HEXDIG (reject leading whitespace; allow OWS only before `;`).
                let raw_size = size_line.split(';').next().unwrap_or("");
                let hex_part = raw_size.trim_end_matches([' ', '\t']);
                if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(HttpReadError::BadRequest("invalid hex chunk size"));
                }
                usize::from_str_radix(hex_part, 16)
                    .map_err(|_| HttpReadError::BadRequest("invalid hex chunk size"))?
            };
            self.buf.drain(..line_end + 2);

            if chunk_len == 0 {
                // Consume optional trailer lines terminated by an empty "\r\n" line so Keep-Alive stays aligned.
                let mut total_trailer_bytes: usize = 0;
                loop {
                    let tr_end = loop {
                        if let Some(rel) = find_crlf(&self.buf, 0) {
                            break rel;
                        }
                        if total_trailer_bytes.saturating_add(self.buf.len()) > MAX_HEADER_BYTES {
                            return Err(HttpReadError::BadRequest("chunked trailer too large"));
                        }
                        let n = self.read_with_deadline(&mut tmp, deadline)?;
                        if n == 0 {
                            return Err(HttpReadError::BadRequest("truncated chunked trailer"));
                        }
                        self.buf.extend_from_slice(&tmp[..n]);
                    };
                    if self.buf[..tr_end].iter().any(|&b| b == b'\r' || b == b'\n') {
                        return Err(HttpReadError::BadRequest("bare CR/LF in chunked trailer"));
                    }
                    total_trailer_bytes = total_trailer_bytes.saturating_add(tr_end + 2);
                    if total_trailer_bytes > MAX_HEADER_BYTES {
                        return Err(HttpReadError::BadRequest("chunked trailer too large"));
                    }
                    self.buf.drain(..tr_end + 2);
                    if tr_end == 0 {
                        break;
                    }
                }
                break;
            }

            if out.len().saturating_add(chunk_len) > max_body_bytes {
                return Err(HttpReadError::PayloadTooLarge);
            }

            // Copy chunk payload directly into `out` (avoiding keeping multi-MiB chunks in `self.buf`).
            let mut remaining = chunk_len;
            if !self.buf.is_empty() {
                let take = self.buf.len().min(remaining);
                out.extend_from_slice(&self.buf[..take]);
                self.buf.drain(..take);
                remaining -= take;
            }
            while remaining > 0 {
                let to_read = remaining.min(tmp.len());
                let n = self.read_with_deadline(&mut tmp[..to_read], deadline)?;
                if n == 0 {
                    return Err(HttpReadError::BadRequest("truncated chunk data"));
                }
                out.extend_from_slice(&tmp[..n]);
                remaining -= n;
            }

            // Verify and consume trailing CRLF after the chunk payload.
            while self.buf.len() < 2 {
                let n = self.read_with_deadline(&mut tmp, deadline)?;
                if n == 0 {
                    return Err(HttpReadError::BadRequest("truncated chunk data"));
                }
                self.buf.extend_from_slice(&tmp[..n]);
            }
            if &self.buf[..2] != b"\r\n" {
                return Err(HttpReadError::BadRequest(
                    "missing CRLF after chunk payload",
                ));
            }
            self.buf.drain(..2);
        }

        Ok(out)
    }

    pub fn write_response(
        &mut self,
        status_code: u16,
        reason: &str,
        content_type: &str,
        body: &[u8],
        keep_alive: bool,
    ) -> io::Result<()> {
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let cors = self.format_cors_headers(false);
        let header = format!(
            "HTTP/1.1 {status_code} {reason}\r\n\
             Content-Type: {content_type}\r\n\
             Content-Length: {}\r\n\
             {cors}\
             Connection: {conn_hdr}\r\n\
             \r\n",
            body.len()
        );
        self.stream.write_all(header.as_bytes())?;
        if !body.is_empty() {
            self.stream.write_all(body)?;
        }
        self.stream.flush()
    }

    pub fn write_options_response(&mut self, keep_alive: bool) -> io::Result<()> {
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let cors = self.format_cors_headers(true);
        let header = format!(
            "HTTP/1.1 204 No Content\r\n\
             Content-Type: text/plain\r\n\
             Content-Length: 0\r\n\
             {cors}\
             Connection: {conn_hdr}\r\n\
             \r\n"
        );
        self.stream.write_all(header.as_bytes())?;
        self.stream.flush()
    }

    pub fn write_head_response(
        &mut self,
        status_code: u16,
        reason: &str,
        content_type: &str,
        content_length: usize,
        keep_alive: bool,
    ) -> io::Result<()> {
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let cors = self.format_cors_headers(false);
        let header = format!(
            "HTTP/1.1 {status_code} {reason}\r\n\
             Content-Type: {content_type}\r\n\
             Content-Length: {content_length}\r\n\
             {cors}\
             Connection: {conn_hdr}\r\n\
             \r\n"
        );
        self.stream.write_all(header.as_bytes())?;
        self.stream.flush()
    }

    pub fn write_json(
        &mut self,
        status_code: u16,
        reason: &str,
        json: &str,
        keep_alive: bool,
    ) -> io::Result<()> {
        self.write_response(
            status_code,
            reason,
            "application/json",
            json.as_bytes(),
            keep_alive,
        )
    }

    pub fn write_openai_error(
        &mut self,
        status_code: u16,
        reason: &str,
        err_type: &str,
        message: &str,
        keep_alive: bool,
    ) -> io::Result<()> {
        let body = format!(
            r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#,
            loom_tokenizer::json::json_escape(message),
            loom_tokenizer::json::json_escape(err_type)
        );
        self.write_json(status_code, reason, &body, keep_alive)
    }

    pub fn write_anthropic_error(
        &mut self,
        status_code: u16,
        reason: &str,
        err_type: &str,
        message: &str,
        keep_alive: bool,
    ) -> io::Result<()> {
        let body = format!(
            r#"{{"type":"error","error":{{"type":{},"message":{}}}}}"#,
            loom_tokenizer::json::json_escape(err_type),
            loom_tokenizer::json::json_escape(message)
        );
        self.write_json(status_code, reason, &body, keep_alive)
    }

    /// Begin an HTTP/1.1 Server-Sent Events (`text/event-stream`) response.
    pub fn begin_sse_response(&mut self) -> io::Result<()> {
        let _ = self.stream.set_nodelay(true);
        let cors = self.format_cors_headers(false);
        let header = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             X-Accel-Buffering: no\r\n\
             {cors}\
             Connection: close\r\n\
             \r\n"
        );
        self.stream.write_all(header.as_bytes())?;
        self.stream.flush()
    }

    /// Write one SSE `data:` frame in a single `write_all` syscall.
    pub fn write_sse_data(&mut self, payload: &str) -> io::Result<()> {
        self.sse_buf.clear();
        self.sse_buf.reserve(payload.len() + 8);
        self.sse_buf.extend_from_slice(b"data: ");
        self.sse_buf.extend_from_slice(payload.as_bytes());
        self.sse_buf.extend_from_slice(b"\n\n");
        self.stream.write_all(&self.sse_buf)?;
        self.stream.flush()
    }

    /// Write one named SSE `event:` + `data:` frame in a single `write_all` syscall
    /// (used by OpenAI `/v1/responses` and Anthropic `/v1/messages`).
    pub fn write_sse_event(&mut self, event: &str, payload: &str) -> io::Result<()> {
        self.sse_buf.clear();
        self.sse_buf.reserve(event.len() + payload.len() + 18);
        self.sse_buf.extend_from_slice(b"event: ");
        self.sse_buf.extend_from_slice(event.as_bytes());
        self.sse_buf.extend_from_slice(b"\ndata: ");
        self.sse_buf.extend_from_slice(payload.as_bytes());
        self.sse_buf.extend_from_slice(b"\n\n");
        self.stream.write_all(&self.sse_buf)?;
        self.stream.flush()
    }

    /// Write an RFC 8895 SSE comment frame (e.g. `: keep-alive`) to probe broken pipes during long prefills.
    pub fn write_sse_comment(&mut self, comment: &str) -> io::Result<()> {
        self.sse_buf.clear();
        self.sse_buf.reserve(comment.len() + 4);
        self.sse_buf.extend_from_slice(b": ");
        self.sse_buf.extend_from_slice(comment.as_bytes());
        self.sse_buf.extend_from_slice(b"\n\n");
        self.stream.write_all(&self.sse_buf)?;
        self.stream.flush()
    }

    pub fn write_sse_error(&mut self, err_type: &str, message: &str) -> io::Result<()> {
        let payload = format!(
            r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#,
            loom_tokenizer::json::json_escape(message),
            loom_tokenizer::json::json_escape(err_type)
        );
        self.write_sse_data(&payload)
    }

    pub fn write_anthropic_sse_error(&mut self, err_type: &str, message: &str) -> io::Result<()> {
        let payload = format!(
            r#"{{"type":"error","error":{{"type":{},"message":{}}}}}"#,
            loom_tokenizer::json::json_escape(err_type),
            loom_tokenizer::json::json_escape(message)
        );
        self.write_sse_event("error", &payload)
    }

    pub fn write_sse_done(&mut self) -> io::Result<()> {
        self.stream.write_all(b"data: [DONE]\n\n")?;
        self.stream.flush()
    }
}

fn find_header_end(buf: &[u8], start: usize) -> Option<usize> {
    if buf.len() < start + 4 {
        return None;
    }
    buf[start..]
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|rel| start + rel)
}

fn find_crlf(buf: &[u8], start: usize) -> Option<usize> {
    if buf.len() < start + 2 {
        return None;
    }
    buf[start..]
        .windows(2)
        .position(|w| w == b"\r\n")
        .map(|rel| start + rel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn connected_pair() -> (HttpConn, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (HttpConn::new(server), client)
    }

    #[test]
    fn enforces_max_body_limit_for_fixed_and_chunked() {
        // 1. Fixed Content-Length exceeding limit -> PayloadTooLarge
        {
            let (mut srv, mut cli) = connected_pair();
            let raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1024\r\n\r\n";
            cli.write_all(raw).unwrap();
            let err = srv
                .read_request_with_limit(Duration::from_secs(2), Duration::from_secs(2), 512)
                .unwrap_err();
            assert!(matches!(err, HttpReadError::PayloadTooLarge));
        }

        // 2. Chunked body exceeding limit -> PayloadTooLarge
        {
            let (mut srv, mut cli) = connected_pair();
            let payload = vec![b'a'; 600];
            let req = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                payload.len(),
                std::str::from_utf8(&payload).unwrap()
            );
            cli.write_all(req.as_bytes()).unwrap();
            let err = srv
                .read_request_with_limit(Duration::from_secs(2), Duration::from_secs(2), 512)
                .unwrap_err();
            assert!(matches!(err, HttpReadError::PayloadTooLarge));
        }
    }

    #[test]
    fn rejects_conflicting_content_length_and_chunked() {
        let (mut srv, mut cli) = connected_pair();
        cli.write_all(
            b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
        )
        .unwrap();
        let err = srv
            .read_request(Duration::from_secs(2), Duration::from_secs(2))
            .unwrap_err();
        assert!(matches!(err, HttpReadError::BadRequest(_)));
    }

    #[test]
    fn reads_large_chunked_and_fixed_bodies_and_preserves_keepalive() {
        let (mut srv, mut cli) = connected_pair();
        // 2 MiB payload sent in 256 KiB chunks with chunk extensions + trailers, followed by a Keep-Alive GET.
        let total_size = 2 * 1024 * 1024usize;
        let expected_body = vec![b'x'; total_size];
        let expected_clone = expected_body.clone();
        let writer = thread::spawn(move || {
            cli.write_all(
                b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-ant-test\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
            )
            .unwrap();
            for chunk in expected_clone.chunks(256 * 1024) {
                let hdr = format!("{:x};ext=1\r\n", chunk.len());
                cli.write_all(hdr.as_bytes()).unwrap();
                cli.write_all(chunk).unwrap();
                cli.write_all(b"\r\n").unwrap();
            }
            cli.write_all(b"0\r\nX-Trailer: ok\r\n\r\n").unwrap();
            cli.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .unwrap();
            cli.flush().unwrap();
        });

        let req1 = srv
            .read_request(Duration::from_secs(5), Duration::from_secs(10))
            .unwrap();
        assert_eq!(req1.path, "/v1/messages");
        assert_eq!(req1.x_api_key(), Some("sk-ant-test"));
        assert_eq!(req1.body.len(), total_size);
        assert_eq!(req1.body, expected_body);
        assert!(req1.keep_alive);

        let req2 = srv
            .read_request(Duration::from_secs(5), Duration::from_secs(5))
            .unwrap();
        assert_eq!(req2.method, "GET");
        assert_eq!(req2.path, "/health");
        assert!(!req2.keep_alive);
        writer.join().unwrap();
    }

    #[test]
    fn writes_named_sse_event_and_comment_frames() {
        let (mut srv, mut cli) = connected_pair();
        srv.begin_sse_response().unwrap();
        srv.write_sse_comment("keep-alive").unwrap();
        srv.write_sse_event("message_start", r#"{"type":"message_start"}"#)
            .unwrap();
        drop(srv);

        let mut got = String::new();
        cli.read_to_string(&mut got).unwrap();
        assert!(got.contains("Content-Type: text/event-stream\r\n"));
        assert!(got.contains(": keep-alive\n\n"));
        assert!(got.contains("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"));
    }

    #[test]
    fn interruptible_idle_read_exits_promptly_on_shutdown() {
        let (mut srv, _cli) = connected_pair();
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        let flag_bg = std::sync::Arc::clone(&flag);
        let setter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            flag_bg.store(true, Ordering::SeqCst);
        });
        let t0 = Instant::now();
        let res = srv.read_request_interruptible(
            || Duration::from_secs(30),
            Duration::from_secs(30),
            &flag,
        );
        let elapsed = t0.elapsed();
        setter.join().unwrap();
        assert!(matches!(res, Err(HttpReadError::EmptyConnection)));
        assert!(
            elapsed < Duration::from_secs(2),
            "expected prompt shutdown wakeup (<2s), got {elapsed:?}"
        );
    }

    #[test]
    fn partial_header_slowloris_exits_promptly_on_shutdown() {
        let (mut srv, mut cli) = connected_pair();
        // Send incomplete 1-byte Slowloris header so srv.buf is non-empty, then stall.
        cli.write_all(b"G").unwrap();
        cli.flush().unwrap();
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        let flag_bg = std::sync::Arc::clone(&flag);
        let setter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            flag_bg.store(true, Ordering::SeqCst);
        });
        let t0 = Instant::now();
        let res = srv.read_request_interruptible(
            || Duration::from_secs(30),
            Duration::from_secs(30),
            &flag,
        );
        let elapsed = t0.elapsed();
        setter.join().unwrap();
        assert!(matches!(res, Err(HttpReadError::EmptyConnection)));
        assert!(
            elapsed < Duration::from_secs(2),
            "expected Slowloris partial-header shutdown wakeup (<2s), got {elapsed:?}"
        );
    }

    #[test]
    fn idle_keepalive_shrinks_timeout_dynamically_under_pressure() {
        let (mut srv, _cli) = connected_pair();
        let flag = AtomicBool::new(false);
        let pressured = std::sync::Arc::new(AtomicBool::new(false));
        let pressured_bg = std::sync::Arc::clone(&pressured);
        let setter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            pressured_bg.store(true, Ordering::SeqCst);
        });
        let t0 = Instant::now();
        let res = srv.read_request_interruptible(
            || {
                if pressured.load(Ordering::Relaxed) {
                    Duration::from_millis(200)
                } else {
                    Duration::from_secs(30)
                }
            },
            Duration::from_secs(30),
            &flag,
        );
        let elapsed = t0.elapsed();
        setter.join().unwrap();
        assert!(matches!(res, Err(HttpReadError::Timeout)));
        assert!(
            elapsed < Duration::from_secs(2),
            "expected dynamic pressure timeout shrinkage (<2s), got {elapsed:?}"
        );
    }

    #[test]
    fn rfc9112_strict_framing_rejects_smuggling_headers_and_detects_disconnect() {
        // 1. Whitespace before header colon (`Content-Length : 5`) rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length : 5\r\n\r\nhello",
            )
            .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 2. Leading '+' in Content-Length (`+5`) rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello",
            )
            .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 3. Duplicate Content-Length headers rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\nhello",
            )
            .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 4. Non-canonical Transfer-Encoding (`chunked, gzip`) rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked, gzip\r\n\r\n0\r\n\r\n",
            )
            .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 5. Bare LF inside header block rejected (RFC 9112 §2.2 request smuggling)!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\nX-Smuggled: 1\r\n\r\n")
                .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 6. Leading whitespace before hex chunk size rejected (RFC 9112 §7.1)!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n",
            )
            .unwrap();
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 7. Truncated chunked trailer (EOF before terminating CRLF) rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            cli.write_all(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n",
            )
            .unwrap();
            drop(cli);
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
        }
        // 8. Oversized cumulative chunked trailers (> 64 KiB) rejected!
        {
            let (mut srv, mut cli) = connected_pair();
            let writer = thread::spawn(move || {
                let mut payload = Vec::new();
                payload.extend_from_slice(
                    b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n",
                );
                for _ in 0..800 {
                    payload.extend_from_slice(b"X-Trailer-Pad: ");
                    payload.extend_from_slice(&[b'a'; 80]);
                    payload.extend_from_slice(b"\r\n");
                }
                payload.extend_from_slice(b"\r\n");
                let _ = cli.write_all(&payload);
            });
            assert!(matches!(
                srv.read_request(Duration::from_secs(2), Duration::from_secs(2)),
                Err(HttpReadError::BadRequest(_))
            ));
            let _ = writer.join();
        }
        // 9. Non-blocking disconnect detection sees abrupt peer close cleanly!
        {
            let (srv, cli) = connected_pair();
            assert!(!srv.is_client_disconnected());
            drop(cli);
            // Give loopback FIN a few ms to arrive.
            let mut detected = false;
            for _ in 0..20 {
                if srv.is_client_disconnected() {
                    detected = true;
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert!(
                detected,
                "expected is_client_disconnected() == true after peer drop"
            );
        }
    }
}
