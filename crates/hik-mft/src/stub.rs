//! Non-Windows stub returning `MftError::UnsupportedPlatform`.

use std::sync::Arc;

use crate::{DecodedFrame, DecoderBackend, DecoderConfig, MftError, VideoCodec};

/// Process-wide Media Foundation runtime stub on non-Windows targets.
pub struct MftRuntime;

impl MftRuntime {
    pub fn global() -> Result<Arc<MftRuntime>, MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn has_d3d11(&self) -> bool {
        false
    }
}

/// Video decoder stub on non-Windows targets.
pub struct MftDecoder {
    codec: VideoCodec,
    backend: DecoderBackend,
}

impl MftDecoder {
    pub fn new(_codec: VideoCodec, _config: DecoderConfig) -> Result<Self, MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn with_runtime(
        _runtime: Arc<MftRuntime>,
        _codec: VideoCodec,
        _config: DecoderConfig,
    ) -> Result<Self, MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn backend(&self) -> &DecoderBackend {
        &self.backend
    }

    pub fn dimensions(&self) -> Option<(u32, u32)> {
        None
    }

    pub fn decode_access_unit(
        &mut self,
        _annex_b: &[u8],
        _pts_100ns: i64,
        _is_keyframe: bool,
        _out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn recycle_buffer(&mut self, _buf: Vec<u8>) {}

    pub fn drain(&mut self, _out_frames: &mut Vec<DecodedFrame>) -> Result<(), MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn flush(&mut self) -> Result<(), MftError> {
        Err(MftError::UnsupportedPlatform)
    }
}

/// AAC audio decoder stub on non-Windows targets.
pub struct MftAacDecoder;

impl MftAacDecoder {
    pub fn new(
        _sample_rate: u32,
        _channels: u16,
        _audio_specific_config: Option<&[u8]>,
    ) -> Result<Self, MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn with_runtime(
        _runtime: Arc<MftRuntime>,
        _sample_rate: u32,
        _channels: u16,
        _audio_specific_config: Option<&[u8]>,
    ) -> Result<Self, MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn input_sample_rate(&self) -> u32 {
        0
    }

    pub fn input_channels(&self) -> u16 {
        0
    }

    pub fn output_sample_rate(&self) -> u32 {
        0
    }

    pub fn output_channels(&self) -> u16 {
        0
    }

    pub fn decode_frame(
        &mut self,
        _raw_au: &[u8],
        _out_pcm: &mut Vec<i16>,
    ) -> Result<(u32, u16), MftError> {
        Err(MftError::UnsupportedPlatform)
    }

    pub fn flush(&mut self) -> Result<(), MftError> {
        Err(MftError::UnsupportedPlatform)
    }
}
