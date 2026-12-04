//! Native Windows Media Foundation Transform (MFT) hardware/software video decoder
//! for Annex-B H.264 and H.265 streams.

mod color;

#[cfg(windows)]
mod aac;
#[cfg(windows)]
mod decoder;
#[cfg(windows)]
mod runtime;

#[cfg(not(windows))]
mod stub;

use std::fmt;

#[cfg(windows)]
pub use aac::MftAacDecoder;
#[cfg(windows)]
pub use decoder::MftDecoder;
#[cfg(windows)]
pub use runtime::MftRuntime;

#[cfg(not(windows))]
pub use stub::{MftAacDecoder, MftDecoder, MftRuntime};

/// Supported video bitstream codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    H264,
    H265,
}

/// Active Media Foundation decoder backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecoderBackend {
    /// Hardware-accelerated decoding backed by a shared D3D11 device (`IMFDXGIDeviceManager`).
    HardwareD3D11(String),
    /// CPU software MFT decoding.
    Software(String),
}

/// Configuration options for [`MftDecoder`].
#[derive(Debug, Clone)]
pub struct DecoderConfig {
    /// Prefer hardware D3D11 DXVA acceleration when available (falls back to software if needed).
    pub prefer_hardware: bool,
    /// Enable Media Foundation low-latency decoding (`MF_LOW_LATENCY` / `CODECAPI_AVLowLatencyMode`).
    pub low_latency: bool,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            prefer_hardware: true,
            low_latency: true,
        }
    }
}

/// A decoded video frame converted to tightly packed RGBA8 pixels.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Display width in pixels (after minimum display aperture cropping).
    pub width: u32,
    /// Display height in pixels (after minimum display aperture cropping).
    pub height: u32,
    /// Presentation timestamp in 100-nanosecond ticks.
    pub pts_100ns: i64,
    /// Tightly packed RGBA8 pixel data (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Errors produced by [`MftRuntime`] and [`MftDecoder`].
#[derive(Debug)]
pub enum MftError {
    /// Media Foundation is only supported on Windows.
    UnsupportedPlatform,
    /// No compatible MFT decoder is installed or could be initialized for the requested codec.
    NotAvailable(String),
    /// A Windows COM / Media Foundation / Direct3D11 API call failed.
    Windows(String),
    /// Invalid input parameters or malformed frame/buffer geometry.
    InvalidInput(String),
}

impl fmt::Display for MftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => {
                write!(f, "Windows Media Foundation is only supported on Windows")
            }
            Self::NotAvailable(msg) => write!(f, "MFT decoder not available: {msg}"),
            Self::Windows(msg) => write!(f, "Windows Media Foundation error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "Invalid input: {msg}"),
        }
    }
}

impl std::error::Error for MftError {}
