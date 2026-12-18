//! Unified FFI status codes and error type for `libloom_runner`.

use std::fmt;
use std::os::raw::c_int;

/// Status codes mirroring `enum LoomStatus` in `runtime/include/loom.h`.
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum LoomStatus {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrOomVram = -2,
    ErrOomHost = -3,
    ErrIo = -4,
    ErrCuda = -5,
    ErrUnsupportedModel = -6,
    ErrCapacity = -7,
    ErrNotFound = -8,
    ErrSeqCorrupt = -9,
    ErrInternal = -10,
}

impl LoomStatus {
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            -1 => Some(Self::ErrInvalidArg),
            -2 => Some(Self::ErrOomVram),
            -3 => Some(Self::ErrOomHost),
            -4 => Some(Self::ErrIo),
            -5 => Some(Self::ErrCuda),
            -6 => Some(Self::ErrUnsupportedModel),
            -7 => Some(Self::ErrCapacity),
            -8 => Some(Self::ErrNotFound),
            -9 => Some(Self::ErrSeqCorrupt),
            -10 => Some(Self::ErrInternal),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Ok => "LOOM_OK",
            Self::ErrInvalidArg => "LOOM_ERR_INVALID_ARG",
            Self::ErrOomVram => "LOOM_ERR_OOM_VRAM",
            Self::ErrOomHost => "LOOM_ERR_OOM_HOST",
            Self::ErrIo => "LOOM_ERR_IO",
            Self::ErrCuda => "LOOM_ERR_CUDA",
            Self::ErrUnsupportedModel => "LOOM_ERR_UNSUPPORTED_MODEL",
            Self::ErrCapacity => "LOOM_ERR_CAPACITY",
            Self::ErrNotFound => "LOOM_ERR_NOT_FOUND",
            Self::ErrSeqCorrupt => "LOOM_ERR_SEQ_CORRUPT",
            Self::ErrInternal => "LOOM_ERR_INTERNAL",
        }
    }
}

/// Structured error returned by `LoomEngine` methods.
///
/// Unifies status code and `loom_last_error()` detail in a single representation so callers can
/// always match `err.status()` / `err.is(LoomStatus::...)` without losing diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoomError {
    status: Option<LoomStatus>,
    raw_code: i32,
    detail: String,
}

impl LoomError {
    pub fn new(status: LoomStatus, detail: impl Into<String>) -> Self {
        Self {
            status: Some(status),
            raw_code: status as i32,
            detail: detail.into(),
        }
    }

    pub fn invalid_arg(detail: impl Into<String>) -> Self {
        Self::new(LoomStatus::ErrInvalidArg, detail)
    }

    /// Construct a `LoomError` from a C-ABI status code, capturing `loom_last_error()` on the
    /// calling thread so diagnostics survive cross-thread propagation.
    pub fn from_ffi(code: c_int, context: &str) -> Self {
        let raw_detail = crate::last_error();
        let status = LoomStatus::from_code(code);
        let detail = if raw_detail.is_empty() {
            if status == Some(LoomStatus::ErrInvalidArg) {
                context.to_string()
            } else {
                String::new()
            }
        } else if context.is_empty()
            || raw_detail.starts_with(context)
            || status != Some(LoomStatus::ErrInvalidArg)
        {
            raw_detail
        } else {
            format!("{context}: {raw_detail}")
        };
        Self {
            status,
            raw_code: code,
            detail,
        }
    }

    pub const fn status(&self) -> Option<LoomStatus> {
        self.status
    }

    pub const fn is(&self, expected: LoomStatus) -> bool {
        match self.status {
            Some(st) => st as i32 == expected as i32,
            None => false,
        }
    }

    pub const fn status_code(&self) -> i32 {
        self.raw_code
    }

    pub fn detail(&self) -> Option<&str> {
        (!self.detail.is_empty()).then_some(self.detail.as_str())
    }
}

impl fmt::Display for LoomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status {
            Some(st) if self.detail.is_empty() => write!(f, "{} ({})", st.name(), st as i32),
            Some(st) => write!(f, "{} ({}): {}", st.name(), st as i32, self.detail),
            None if self.detail.is_empty() => write!(f, "LOOM_ERR_UNKNOWN ({})", self.raw_code),
            None => write!(f, "LOOM_ERR_UNKNOWN ({}): {}", self.raw_code, self.detail),
        }
    }
}

impl std::error::Error for LoomError {}
