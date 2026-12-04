//! Native Windows Media Foundation Transform (MFT) AAC audio decoder.
//!
//! Uses Microsoft's built-in AAC Audio Decoder MFT (`CLSID_CMSAACDecMFT`,
//! available on Windows 7/8/10/11 without any third-party codecs or DLLs)
//! to decode raw AAC-LC access units (such as RFC 3640 RTP `AAC-hbr` frames
//! from Hikvision IP cameras) into interleaved 16-bit signed PCM.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use windows::core::GUID;
use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFMediaBuffer, IMFMediaType, IMFSample, IMFTransform, MFAudioFormat_AAC,
    MFAudioFormat_Float, MFAudioFormat_PCM, MFCreateMediaType, MFCreateMemoryBuffer,
    MFCreateSample, MFMediaType_Audio, MFShutdownObject, MFTEnumEx, MFT_CATEGORY_AUDIO_DECODER,
    MFT_ENUM_FLAG_LOCALMFT, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
    MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_OUTPUT_DATA_BUFFER,
    MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE, MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES,
    MFT_OUTPUT_STREAM_PROVIDES_SAMPLES, MFT_REGISTER_TYPE_INFO, MF_E_NOTACCEPTING,
    MF_E_NO_MORE_TYPES, MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE,
    MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, MF_MT_AAC_PAYLOAD_TYPE, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MF_MT_USER_DATA,
};
use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CLSCTX_INPROC_SERVER};

use crate::runtime::{ensure_com_initialized, MftRuntime};
use crate::MftError;

/// `CLSID_CMSAACDecMFT` (`{32D186A7-218F-4C75-8876-DD77273A8999}`).
const CLSID_CMSAAC_DEC_MFT: GUID = GUID::from_u128(0x32d186a7_218f_4c75_8876_dd77273a8999);

const MAX_OUTPUT_ITERATIONS: usize = 32;
/// Number of initial AAC frames kept for automatic sample-rate/channel calibration
/// when a camera's container header (e.g. Hikvision `IMKH`) reports a mismatched rate.
const CALIBRATION_WINDOW_FRAMES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioSampleFormat {
    Pcm16,
    Float32,
}

#[derive(Debug, Clone, Copy)]
struct AudioOutputFormat {
    sample_format: AudioSampleFormat,
    sample_rate: u32,
    channels: u16,
}

/// Native Windows Media Foundation AAC-LC audio decoder producing signed 16-bit PCM.
pub struct MftAacDecoder {
    runtime: Arc<MftRuntime>,
    transform: IMFTransform,
    activate: Option<IMFActivate>,
    input_sample_rate: u32,
    input_channels: u16,
    output_format: AudioOutputFormat,
    mft_provides_samples: bool,
    min_output_buf_bytes: u32,
    frame_index: u64,
    calibrated: bool,
    calibration_attempted: bool,
    startup_frames: Vec<Vec<u8>>,
}

impl MftAacDecoder {
    /// Creates a raw AAC-LC decoder using the process-wide [`MftRuntime`].
    ///
    /// If `audio_specific_config` is `None`, a standard 2-byte ISO/IEC 14496-3
    /// AAC-LC `AudioSpecificConfig` is synthesized from `(sample_rate, channels)`.
    pub fn new(
        sample_rate: u32,
        channels: u16,
        audio_specific_config: Option<&[u8]>,
    ) -> Result<Self, MftError> {
        let runtime = MftRuntime::global()?;
        Self::with_runtime(runtime, sample_rate, channels, audio_specific_config)
    }

    /// Creates a raw AAC-LC decoder attached to an existing [`MftRuntime`].
    pub fn with_runtime(
        runtime: Arc<MftRuntime>,
        sample_rate: u32,
        channels: u16,
        audio_specific_config: Option<&[u8]>,
    ) -> Result<Self, MftError> {
        ensure_com_initialized()?;
        if sample_rate == 0 || channels == 0 || channels > 8 {
            return Err(MftError::InvalidInput(format!(
                "invalid AAC audio parameters: sample_rate={sample_rate}, channels={channels}"
            )));
        }

        let default_asc = build_aac_lc_asc(sample_rate, channels);
        let asc = match audio_specific_config {
            Some(bytes) if !bytes.is_empty() => bytes,
            _ => &default_asc[..],
        };

        let (transform, activate) = instantiate_aac_mft()?;

        // Configure input type for raw AAC-LC frames (payload type 0).
        let input_type = build_aac_input_media_type(sample_rate, channels, asc)?;
        unsafe {
            transform.SetInputType(0, &input_type, 0).map_err(|e| {
                MftError::Windows(format!(
                    "AAC MFT SetInputType({sample_rate}Hz, {channels}ch) failed: {e}"
                ))
            })?;
        }

        let output_format = select_output_media_type(&transform, sample_rate, channels)?;
        let (mft_provides_samples, min_output_buf_bytes) = query_output_stream_info(&transform)?;

        unsafe {
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }

        Ok(Self {
            runtime,
            transform,
            activate,
            input_sample_rate: sample_rate,
            input_channels: channels,
            output_format,
            mft_provides_samples,
            min_output_buf_bytes,
            frame_index: 0,
            calibrated: false,
            calibration_attempted: false,
            startup_frames: Vec::with_capacity(CALIBRATION_WINDOW_FRAMES),
        })
    }

    /// Configured input sample rate in Hz.
    pub fn input_sample_rate(&self) -> u32 {
        self.input_sample_rate
    }

    /// Configured input channel count.
    pub fn input_channels(&self) -> u16 {
        self.input_channels
    }

    /// Decoded PCM output sample rate in Hz (updates if auto-calibrated or renegotiated).
    pub fn output_sample_rate(&self) -> u32 {
        self.output_format.sample_rate
    }

    /// Decoded PCM output channel count.
    pub fn output_channels(&self) -> u16 {
        self.output_format.channels
    }

    /// Decodes one raw AAC-LC access unit and appends interleaved `i16` PCM samples to `out_pcm`.
    ///
    /// Returns `(output_sample_rate, output_channels)` for the appended PCM samples.
    ///
    /// Some IP cameras (including certain Hikvision firmware builds) report an inaccurate
    /// sample rate in their `IMKH` container header (e.g. reporting `32000` while streaming
    /// `16000 Hz` AAC-LC). If the first 3 frames yield no decoded output with the initial
    /// configuration, this decoder automatically probes standard AAC-LC sample rates and
    /// channel counts against those startup frames and locks onto the true bitstream format.
    pub fn decode_frame(
        &mut self,
        raw_au: &[u8],
        out_pcm: &mut Vec<i16>,
    ) -> Result<(u32, u16), MftError> {
        ensure_com_initialized()?;
        if raw_au.is_empty() {
            return Ok((self.output_format.sample_rate, self.output_format.channels));
        }

        if !self.calibrated
            && !self.calibration_attempted
            && self.startup_frames.len() < CALIBRATION_WINDOW_FRAMES
        {
            self.startup_frames.push(raw_au.to_vec());
        }

        let before_len = out_pcm.len();
        self.decode_frame_inner(raw_au, out_pcm)?;

        if out_pcm.len() > before_len {
            if !self.calibrated {
                self.calibrated = true;
                self.startup_frames.clear();
            }
        } else if !self.calibrated
            && !self.calibration_attempted
            && self.startup_frames.len() >= CALIBRATION_WINDOW_FRAMES
        {
            self.calibration_attempted = true;
            self.try_auto_calibrate(out_pcm);
            self.startup_frames.clear();
        }

        Ok((self.output_format.sample_rate, self.output_format.channels))
    }

    fn decode_frame_inner(
        &mut self,
        raw_au: &[u8],
        out_pcm: &mut Vec<i16>,
    ) -> Result<(), MftError> {
        // Standard AAC-LC frame is 1024 samples per channel.
        let frame_dur_100ns = ((1024u64 * 10_000_000) / u64::from(self.input_sample_rate)) as i64;
        let pts_100ns = (self.frame_index as i64).saturating_mul(frame_dur_100ns);
        self.frame_index = self.frame_index.wrapping_add(1);

        let sample = create_input_sample(raw_au, pts_100ns, frame_dur_100ns)?;

        let input_res = unsafe { self.transform.ProcessInput(0, &sample, 0) };
        if let Err(err) = input_res {
            if err.code() == MF_E_NOTACCEPTING {
                self.drain_available_output(out_pcm)?;
                unsafe {
                    self.transform.ProcessInput(0, &sample, 0).map_err(|e| {
                        MftError::Windows(format!(
                            "AAC MFT ProcessInput retry after drain failed: {e}"
                        ))
                    })?;
                }
            } else {
                return Err(MftError::Windows(format!(
                    "AAC MFT ProcessInput failed: {err}"
                )));
            }
        }

        self.drain_available_output(out_pcm)
    }

    fn try_auto_calibrate(&mut self, out_pcm: &mut Vec<i16>) {
        // Build candidate (sample_rate, channels) pairs prioritizing half-rate
        // (common Hikvision IMKH quirk: header lists 32000 for 16000 Hz mono AAC)
        // and standard CCTV/broadcast AAC-LC sample rates.
        let mut rates = Vec::with_capacity(8);
        let half = self.input_sample_rate / 2;
        if [8000, 16000, 22050, 24000, 32000, 44100, 48000].contains(&half) {
            rates.push(half);
        }
        for &r in &[16000u32, 32000, 48000, 44100, 8000, 24000] {
            if !rates.contains(&r) {
                rates.push(r);
            }
        }

        let alt_ch = if self.input_channels == 1 { 2u16 } else { 1u16 };
        let mut candidates = Vec::with_capacity(rates.len() * 2);
        for &r in &rates {
            candidates.push((r, self.input_channels));
        }
        for &r in &rates {
            candidates.push((r, alt_ch));
        }

        let mut probe_pcm = Vec::with_capacity(4096);
        for (sr, ch) in candidates {
            if sr == self.input_sample_rate && ch == self.input_channels {
                continue;
            }
            let Ok(mut candidate) = Self::with_runtime(Arc::clone(&self.runtime), sr, ch, None)
            else {
                continue;
            };
            candidate.calibrated = true;
            candidate.calibration_attempted = true;

            probe_pcm.clear();
            let mut ok = true;
            for frame in &self.startup_frames {
                if candidate.decode_frame_inner(frame, &mut probe_pcm).is_err() {
                    ok = false;
                    break;
                }
            }
            if ok && !probe_pcm.is_empty() {
                out_pcm.extend_from_slice(&probe_pcm);
                *self = candidate;
                return;
            }
        }
    }

    /// Flushes internal AAC decoder state (e.g. on reconnect or discontinuity).
    pub fn flush(&mut self) -> Result<(), MftError> {
        ensure_com_initialized()?;
        unsafe {
            self.transform
                .ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0)
                .map_err(|e| MftError::Windows(format!("AAC MFT flush failed: {e}")))?;
        }
        self.frame_index = 0;
        Ok(())
    }

    fn drain_available_output(&mut self, out_pcm: &mut Vec<i16>) -> Result<(), MftError> {
        for _ in 0..MAX_OUTPUT_ITERATIONS {
            let alloc_sample = if self.mft_provides_samples {
                None
            } else {
                Some(create_output_sample(self.min_output_buf_bytes.max(16384))?)
            };

            let mut output_buffers = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(alloc_sample),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status: u32 = 0;

            let res = unsafe {
                self.transform
                    .ProcessOutput(0, &mut output_buffers, &mut status)
            };

            // Always drop COM pointers stored in ManuallyDrop fields.
            let produced_sample = unsafe { ManuallyDrop::take(&mut output_buffers[0].pSample) };
            let _events = unsafe { ManuallyDrop::take(&mut output_buffers[0].pEvents) };

            match res {
                Ok(()) => {
                    if let Some(sample) = produced_sample {
                        append_sample_pcm(&sample, self.output_format.sample_format, out_pcm)?;
                    }
                    if (output_buffers[0].dwStatus & MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE.0 as u32)
                        != 0
                    {
                        self.reconfigure_output()?;
                    }
                }
                Err(err) if err.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => {
                    break;
                }
                Err(err) if err.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    self.reconfigure_output()?;
                    continue;
                }
                Err(err) => {
                    return Err(MftError::Windows(format!(
                        "AAC MFT ProcessOutput failed: {err}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn reconfigure_output(&mut self) -> Result<(), MftError> {
        self.output_format = select_output_media_type(
            &self.transform,
            self.input_sample_rate,
            self.input_channels,
        )?;
        let (provides, min_bytes) = query_output_stream_info(&self.transform)?;
        self.mft_provides_samples = provides;
        self.min_output_buf_bytes = min_bytes;
        Ok(())
    }
}

impl Drop for MftAacDecoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = MFShutdownObject(&self.transform);
            if let Some(act) = &self.activate {
                let _ = act.ShutdownObject();
            }
        }
    }
}

/// Instantiates Microsoft's built-in AAC Audio Decoder MFT.
fn instantiate_aac_mft() -> Result<(IMFTransform, Option<IMFActivate>), MftError> {
    let input_info = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_AAC,
    };
    let flags = MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER;

    let mut pp_activates: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count: u32 = 0;

    let enum_res = unsafe {
        MFTEnumEx(
            MFT_CATEGORY_AUDIO_DECODER,
            flags,
            Some(&input_info),
            None,
            &mut pp_activates,
            &mut count,
        )
    };

    if enum_res.is_ok() && !pp_activates.is_null() && count > 0 {
        let mut activates = Vec::with_capacity(count as usize);
        unsafe {
            let slice = std::slice::from_raw_parts_mut(pp_activates, count as usize);
            for slot in slice.iter_mut() {
                if let Some(act) = slot.take() {
                    activates.push(act);
                }
            }
            CoTaskMemFree(Some(pp_activates as *const _));
        }

        for act in activates {
            if let Ok(transform) = unsafe { act.ActivateObject::<IMFTransform>() } {
                return Ok((transform, Some(act)));
            }
        }
    } else if !pp_activates.is_null() {
        unsafe {
            CoTaskMemFree(Some(pp_activates as *const _));
        }
    }

    // Direct CLSID fallback for Microsoft's inbox AAC decoder MFT.
    let transform: IMFTransform =
        unsafe { CoCreateInstance(&CLSID_CMSAAC_DEC_MFT, None, CLSCTX_INPROC_SERVER) }.map_err(
            |e| {
                MftError::NotAvailable(format!(
                    "no Windows Media Foundation AAC decoder MFT available (CLSID_CMSAACDecMFT failed: {e})"
                ))
            },
        )?;
    Ok((transform, None))
}

/// Builds the input `IMFMediaType` for raw AAC-LC frames (`MF_MT_AAC_PAYLOAD_TYPE = 0`).
///
/// Per Microsoft's AAC Decoder MFT specification, `MF_MT_USER_DATA` contains the
/// 12-byte tail of `HEAACWAVEINFO` (after `WAVEFORMATEX`) followed by the
/// ISO/IEC 14496-3 `AudioSpecificConfig`.
fn build_aac_input_media_type(
    sample_rate: u32,
    channels: u16,
    audio_specific_config: &[u8],
) -> Result<IMFMediaType, MftError> {
    let mt = unsafe {
        MFCreateMediaType()
            .map_err(|e| MftError::Windows(format!("MFCreateMediaType failed: {e}")))?
    };

    // 12-byte HEAACWAVEINFO tail:
    //   wPayloadType (u16 LE) = 0 (raw AAC frames)
    //   wAudioProfileLevelIndication (u16 LE) = 0x29 (AAC-LC L2)
    //   wStructType (u16 LE) = 0
    //   wReserved1 (u16 LE) = 0
    //   dwReserved2 (u32 LE) = 0
    let mut user_data = Vec::with_capacity(12 + audio_specific_config.len());
    user_data.extend_from_slice(&0u16.to_le_bytes());
    user_data.extend_from_slice(&0x0029u16.to_le_bytes());
    user_data.extend_from_slice(&0u16.to_le_bytes());
    user_data.extend_from_slice(&0u16.to_le_bytes());
    user_data.extend_from_slice(&0u32.to_le_bytes());
    user_data.extend_from_slice(audio_specific_config);

    unsafe {
        mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .map_err(|e| MftError::Windows(format!("SetGUID(MF_MT_MAJOR_TYPE) failed: {e}")))?;
        mt.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_AAC)
            .map_err(|e| MftError::Windows(format!("SetGUID(MF_MT_SUBTYPE) failed: {e}")))?;
        mt.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
            .map_err(|e| MftError::Windows(format!("SetUINT32(BITS_PER_SAMPLE) failed: {e}")))?;
        mt.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels))
            .map_err(|e| MftError::Windows(format!("SetUINT32(NUM_CHANNELS) failed: {e}")))?;
        mt.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)
            .map_err(|e| MftError::Windows(format!("SetUINT32(SAMPLES_PER_SECOND) failed: {e}")))?;
        mt.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0)
            .map_err(|e| MftError::Windows(format!("SetUINT32(AAC_PAYLOAD_TYPE) failed: {e}")))?;
        mt.SetUINT32(&MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, 0x29)
            .map_err(|e| {
                MftError::Windows(format!(
                    "SetUINT32(AAC_AUDIO_PROFILE_LEVEL_INDICATION) failed: {e}"
                ))
            })?;
        mt.SetBlob(&MF_MT_USER_DATA, &user_data)
            .map_err(|e| MftError::Windows(format!("SetBlob(MF_MT_USER_DATA) failed: {e}")))?;
    }

    Ok(mt)
}

fn select_output_media_type(
    transform: &IMFTransform,
    fallback_rate: u32,
    fallback_channels: u16,
) -> Result<AudioOutputFormat, MftError> {
    let mut best: Option<(u8, IMFMediaType, AudioOutputFormat)> = None;

    for idx in 0..64u32 {
        let mt = match unsafe { transform.GetOutputAvailableType(0, idx) } {
            Ok(mt) => mt,
            Err(err) if err.code() == MF_E_NO_MORE_TYPES => break,
            Err(err) => {
                return Err(MftError::Windows(format!(
                    "AAC MFT GetOutputAvailableType({idx}) failed: {err}"
                )));
            }
        };

        let Ok(subtype) = (unsafe { mt.GetGUID(&MF_MT_SUBTYPE) }) else {
            continue;
        };
        let bits = unsafe { mt.GetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE).unwrap_or(0) };
        let sample_rate = unsafe {
            mt.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)
                .unwrap_or(fallback_rate)
        };
        let channels = unsafe {
            mt.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)
                .unwrap_or(u32::from(fallback_channels))
        } as u16;

        let candidate = if subtype == MFAudioFormat_PCM && bits == 16 {
            Some((0u8, AudioSampleFormat::Pcm16))
        } else if subtype == MFAudioFormat_Float && bits == 32 {
            Some((1u8, AudioSampleFormat::Float32))
        } else {
            None
        };

        if let Some((prio, sample_format)) = candidate {
            let fmt = AudioOutputFormat {
                sample_format,
                sample_rate: sample_rate.max(8000),
                channels: channels.clamp(1, 8),
            };
            let take = match &best {
                None => true,
                Some((best_prio, _, _)) => prio < *best_prio,
            };
            if take {
                best = Some((prio, mt, fmt));
                if prio == 0 {
                    break;
                }
            }
        }
    }

    let (_, mt, fmt) = best.ok_or_else(|| {
        MftError::NotAvailable(
            "AAC MFT exposed neither 16-bit PCM nor 32-bit float output format".into(),
        )
    })?;

    unsafe {
        transform
            .SetOutputType(0, &mt, 0)
            .map_err(|e| MftError::Windows(format!("AAC MFT SetOutputType failed: {e}")))?;
    }

    Ok(fmt)
}

fn query_output_stream_info(transform: &IMFTransform) -> Result<(bool, u32), MftError> {
    let info = unsafe {
        transform
            .GetOutputStreamInfo(0)
            .map_err(|e| MftError::Windows(format!("AAC MFT GetOutputStreamInfo failed: {e}")))?
    };
    let provides = (info.dwFlags
        & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32)
        != 0;
    Ok((provides, info.cbSize))
}

fn create_input_sample(
    data: &[u8],
    pts_100ns: i64,
    duration_100ns: i64,
) -> Result<IMFSample, MftError> {
    let buf: IMFMediaBuffer = unsafe {
        MFCreateMemoryBuffer(data.len() as u32)
            .map_err(|e| MftError::Windows(format!("MFCreateMemoryBuffer failed: {e}")))?
    };
    unsafe {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        buf.Lock(&mut ptr, None, None)
            .map_err(|e| MftError::Windows(format!("IMFMediaBuffer::Lock failed: {e}")))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        let _ = buf.Unlock();
        buf.SetCurrentLength(data.len() as u32)
            .map_err(|e| MftError::Windows(format!("SetCurrentLength failed: {e}")))?;
    }

    let sample: IMFSample = unsafe {
        MFCreateSample().map_err(|e| MftError::Windows(format!("MFCreateSample failed: {e}")))?
    };
    unsafe {
        sample
            .AddBuffer(&buf)
            .map_err(|e| MftError::Windows(format!("IMFSample::AddBuffer failed: {e}")))?;
        let _ = sample.SetSampleTime(pts_100ns);
        let _ = sample.SetSampleDuration(duration_100ns);
    }
    Ok(sample)
}

fn create_output_sample(buf_size: u32) -> Result<IMFSample, MftError> {
    let buf = unsafe {
        MFCreateMemoryBuffer(buf_size)
            .map_err(|e| MftError::Windows(format!("MFCreateMemoryBuffer(out) failed: {e}")))?
    };
    let sample = unsafe {
        MFCreateSample()
            .map_err(|e| MftError::Windows(format!("MFCreateSample(out) failed: {e}")))?
    };
    unsafe {
        sample
            .AddBuffer(&buf)
            .map_err(|e| MftError::Windows(format!("IMFSample::AddBuffer(out) failed: {e}")))?;
    }
    Ok(sample)
}

fn append_sample_pcm(
    sample: &IMFSample,
    format: AudioSampleFormat,
    out_pcm: &mut Vec<i16>,
) -> Result<(), MftError> {
    let buf = unsafe {
        sample
            .ConvertToContiguousBuffer()
            .map_err(|e| MftError::Windows(format!("ConvertToContiguousBuffer failed: {e}")))?
    };

    let mut ptr: *mut u8 = std::ptr::null_mut();
    let mut cur_len: u32 = 0;
    unsafe {
        buf.Lock(&mut ptr, None, Some(&mut cur_len))
            .map_err(|e| MftError::Windows(format!("output IMFMediaBuffer::Lock failed: {e}")))?;
    }

    if !ptr.is_null() && cur_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(ptr, cur_len as usize) };
        match format {
            AudioSampleFormat::Pcm16 => {
                out_pcm.reserve(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    out_pcm.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            AudioSampleFormat::Float32 => {
                out_pcm.reserve(bytes.len() / 4);
                for chunk in bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let clamped = (f.clamp(-1.0, 1.0) * 32767.0).round() as i32;
                    out_pcm.push(clamped.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
                }
            }
        }
    }

    unsafe {
        let _ = buf.Unlock();
    }
    Ok(())
}

/// Builds a 2-byte ISO/IEC 14496-3 AAC-LC `AudioSpecificConfig`.
fn build_aac_lc_asc(sample_rate: u32, channels: u16) -> [u8; 2] {
    const RATES: [u32; 13] = [
        96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
    ];
    let sr_idx: u16 = RATES
        .iter()
        .position(|&r| r == sample_rate)
        .unwrap_or(5) as u16;
    let ch_cfg: u16 = channels.clamp(1, 7);
    let bits: u16 = (2u16 << 11) | (sr_idx << 7) | (ch_cfg << 3);
    bits.to_be_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_mft_initializes_and_decodes_mono_and_stereo() {
        let mut dec_mono = MftAacDecoder::new(32000, 1, None)
            .expect("Windows AAC MFT should initialize for 32 kHz mono");
        assert_eq!(dec_mono.output_sample_rate(), 32000);
        assert_eq!(dec_mono.output_channels(), 1);

        // Minimal valid AAC-LC mono silence raw_data_block (ID_SCE + max_sfb=0 + ID_END).
        let silence_mono = [0x00u8, 0x00, 0x00, 0x07];
        let mut pcm = Vec::new();
        for _ in 0..6 {
            let (sr, ch) = dec_mono
                .decode_frame(&silence_mono, &mut pcm)
                .expect("decode mono AAC-LC frame");
            assert_eq!(sr, 32000);
            assert_eq!(ch, 1);
        }
        assert!(pcm.len() >= 4096, "expected >= 4096 PCM samples, got {}", pcm.len());

        let dec_stereo = MftAacDecoder::new(48000, 2, None)
            .expect("Windows AAC MFT should initialize for 48 kHz stereo");
        assert_eq!(dec_stereo.output_sample_rate(), 48000);
        assert_eq!(dec_stereo.output_channels(), 2);
    }
}
