//! `hik-rs` — clean-room Rust implementation of the Hikvision private protocol
//! that the vendor SDK speaks on TCP/8000.
//!
//! Layout:
//!
//! * [`proto`] – packet framing, login handshake, media stream framing
//! * [`rtp`]   – RTP parsing and H.264/H.265 depacketisation
//! * [`rsa`]   – the 1024-bit RSA used by the login handshake
//! * [`md5`]   – MD5
//!
//! Everything here was derived by observing the bytes the vendor SDK puts on the
//! wire against a real device.  The vendor library is not linked and not needed
//! at runtime.

pub mod audio;
pub mod client;
pub mod md5;
pub mod mock_nvr;
pub mod mp4;
pub mod playback;
pub mod preview;
pub mod proto;
pub mod ptz;
pub mod rsa;
pub mod rtp;
pub mod session;
pub mod sha256;

pub use audio::{
    aac_lc_audio_specific_config, decode_audio_to_pcm16, decode_g711_alaw, decode_g711_ulaw,
    extract_audio_frames, is_audio_rtp_pt, AudioCodec, AudioFrame, AudioInfo,
};
pub use client::{build_stream_request, Device, MediaStream, StreamType};
pub use mock_nvr::{
    generate_h264_ipcm_frame, generate_h264_ipcm_frame_with_id, generate_h264_ipcm_from_yuv420,
    MockNvrConfig, MockNvrServer, MockPtzEvent, MockVideoPattern, MockVideoSource,
};
pub use mp4::Mp4Writer;
pub use playback::{
    next_segment_after, snap_playback_time, write_playback_stream_to_file, DownloadFormat,
    DownloadProgress, DownloadStats, HikTime, OwnedPlaybackStream, PlaybackAccessUnit, PsDemuxer,
    RecordSegment, RecordTimeSpan, CMD_FIND_FILES, CMD_GET_TIME, CMD_INQUIRY_RECORD_TIME_SPAN,
    CMD_PLAYBACK_BY_TIME, CMD_PLAYBACK_START,
};
pub use preview::{
    BoundedAuQueue, BoundedAudioQueue, ChannelKey, ConnectionPacer, DialPermit, GridLayout,
    PreviewConfig, PreviewEvent, PreviewEventCallback, PreviewManager, SlotSpec, SlotState,
    SlotTelemetry, StreamPolicy, MAX_PREVIEW_SLOTS,
};
pub use proto::channels::ChannelInfo;
pub use proto::stream::{MediaInfo, StreamEvent, StreamParser};
pub use ptz::{
    build_ptz_ability_body, build_ptz_body, build_ptz_preset_body, build_ptz_speed_body,
    parse_ptz_ability_xml, PtzCapability, PtzCommand, PtzPresetAction, CMD_GET_DECODERCFG_V30,
    CMD_GET_DEVICE_ABILITY, CMD_GET_PTZPOS, CMD_PTZ, CMD_PTZ_WITH_SPEED, CMD_STD_XML_CONFIG,
    DEVICE_ABILITY_INFO, PTZ_SPEED_MAX, PTZ_SPEED_MIN,
};
pub use rtp::{AccessUnit, AccessUnitAssembler, Codec, Depacketizer};
pub use session::{
    NvrConfig, NvrSession, OwnedMediaStream, SessionEvent, SessionEventCallback, SessionSnapshot,
    SessionState, StreamCancelHandle,
};

/// Everything that can go wrong while talking to a device.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Protocol(String),
    Auth(String),
    /// Session or stream was explicitly disconnected or cancelled by the caller.
    Disconnected(String),
    /// Device rejected a v99 command or stream because the session token/checksum
    /// is no longer valid (e.g. status `0x1e` or `0x97`) and a re-login is needed.
    SessionExpired(String),
}

impl Error {
    /// Returns `true` if this error is an authentication/credential failure
    /// (wrong password, locked account) that must NOT be retried automatically.
    pub fn is_auth(&self) -> bool {
        matches!(self, Error::Auth(_))
    }

    /// Returns `true` if this error indicates an intentional disconnect or cancel.
    pub fn is_disconnected(&self) -> bool {
        matches!(self, Error::Disconnected(_))
    }

    /// Returns `true` if the device indicated the session expired or was invalidated
    /// (`0x1e` invalid token / `0x97` invalid v99 checksum).
    pub fn is_session_expired(&self) -> bool {
        matches!(self, Error::SessionExpired(_))
    }

    /// Returns `true` if automatic reconnect/retry is appropriate for this error.
    pub fn is_retryable(&self) -> bool {
        !matches!(self, Error::Auth(_) | Error::Disconnected(_))
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Protocol(m) => write!(f, "protocol error: {m}"),
            Error::Auth(m) => write!(f, "authentication failed: {m}"),
            Error::Disconnected(m) => write!(f, "disconnected: {m}"),
            Error::SessionExpired(m) => write!(f, "session expired: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
