//! Windows Media Foundation Transform (MFT) H.264 / H.265 video decoder implementation.

use std::mem::{size_of, ManuallyDrop};
use std::sync::Arc;
use std::time::{Duration, Instant};

use windows::core::{Interface, GUID, PWSTR, VARIANT};
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_NV12,
    DXGI_FORMAT_R8G8B8A8_UNORM,
};
use windows::Win32::Media::MediaFoundation::{
    CLSID_MSH264DecoderMFT, CODECAPI_AVLowLatencyMode, ICodecAPI, IMF2DBuffer, IMF2DBuffer2,
    IMFActivate, IMFDXGIBuffer, IMFMediaBuffer, IMFMediaEventGenerator, IMFMediaType, IMFSample,
    IMFTransform, MEError, METransformDrainComplete, METransformHaveOutput, METransformNeedInput,
    MF2DBuffer_LockFlags_Read, MFCreateMediaType, MFCreateMemoryBuffer, MFCreateSample,
    MFMediaType_Video, MFSampleExtension_CleanPoint, MFShutdownObject, MFTEnumEx, MFVideoArea,
    MFVideoFormat_H264, MFVideoFormat_HEVC, MFVideoFormat_IYUV, MFVideoFormat_NV12,
    MFVideoFormat_RGB32, MFVideoFormat_YV12, MFVideoInterlace_Progressive,
    MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG, MFT_ENUM_FLAG_ASYNCMFT, MFT_ENUM_FLAG_HARDWARE,
    MFT_ENUM_FLAG_LOCALMFT, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
    MFT_FRIENDLY_NAME_Attribute, MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_START_OF_STREAM,
    MFT_MESSAGE_SET_D3D_MANAGER, MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE,
    MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES, MFT_OUTPUT_STREAM_PROVIDES_SAMPLES,
    MFT_REGISTER_TYPE_INFO, MFT_TRANSFORM_CLSID_Attribute, MF_EVENT_FLAG_NO_WAIT,
    MF_E_NOTACCEPTING, MF_E_NO_EVENTS_AVAILABLE, MF_E_NO_MORE_TYPES,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_LOW_LATENCY,
    MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_GEOMETRIC_APERTURE,
    MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_MINIMUM_DISPLAY_APERTURE,
    MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SUBTYPE, MF_SA_D3D11_AWARE, MF_TRANSFORM_ASYNC,
    MF_TRANSFORM_ASYNC_UNLOCK,
};
use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CLSCTX_INPROC_SERVER};

use crate::color::{bgra_to_rgba, iyuv_to_rgba, nv12_to_rgba, rgba_copy_crop, ColorMatrix, CropRect};
use crate::runtime::{ensure_com_initialized, MftRuntime, StagingTexture};
use crate::{DecodedFrame, DecoderBackend, DecoderConfig, MftError, VideoCodec};

const MAX_OUTPUT_ITERATIONS: usize = 64;
const MAX_RECYCLED_BUFFERS: usize = 2;
const ASYNC_INPUT_TIMEOUT: Duration = Duration::from_millis(250);
const ASYNC_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputPixelFormat {
    Nv12,
    Iyuv,
    Yv12,
    Rgb32,
}

impl OutputPixelFormat {
    fn from_subtype(guid: &GUID) -> Option<(Self, u8)> {
        if *guid == MFVideoFormat_NV12 {
            Some((Self::Nv12, 0))
        } else if *guid == MFVideoFormat_IYUV {
            Some((Self::Iyuv, 1))
        } else if *guid == MFVideoFormat_YV12 {
            Some((Self::Yv12, 2))
        } else if *guid == MFVideoFormat_RGB32 {
            Some((Self::Rgb32, 3))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OutputFormat {
    pixel_format: OutputPixelFormat,
    coded_width: u32,
    coded_height: u32,
    default_stride: i32,
    crop: CropRect,
}

impl OutputFormat {
    fn parse(media_type: &IMFMediaType, pixel_format: OutputPixelFormat) -> Self {
        let (coded_width, coded_height) = unsafe {
            match media_type.GetUINT64(&MF_MT_FRAME_SIZE) {
                Ok(packed) => ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32),
                Err(_) => (0, 0),
            }
        };

        let default_stride = unsafe {
            media_type
                .GetUINT32(&MF_MT_DEFAULT_STRIDE)
                .map(|v| v as i32)
                .unwrap_or_else(|_| match pixel_format {
                    OutputPixelFormat::Rgb32 => (coded_width.saturating_mul(4)) as i32,
                    _ => coded_width as i32,
                })
        };

        let crop = read_aperture(media_type, &MF_MT_MINIMUM_DISPLAY_APERTURE)
            .or_else(|| read_aperture(media_type, &MF_MT_GEOMETRIC_APERTURE))
            .filter(|c| {
                c.width > 0
                    && c.height > 0
                    && c.x.saturating_add(c.width) <= coded_width
                    && c.y.saturating_add(c.height) <= coded_height
            })
            .unwrap_or_else(|| CropRect::full(coded_width, coded_height));

        Self {
            pixel_format,
            coded_width,
            coded_height,
            default_stride,
            crop,
        }
    }

    fn display_dimensions(&self) -> Option<(u32, u32)> {
        if self.crop.width > 0 && self.crop.height > 0 {
            Some((self.crop.width, self.crop.height))
        } else if self.coded_width > 0 && self.coded_height > 0 {
            Some((self.coded_width, self.coded_height))
        } else {
            None
        }
    }

    fn min_cpu_buffer_bytes(&self) -> u32 {
        let stride = self.default_stride.unsigned_abs().max(self.coded_width);
        let h = self.coded_height;
        match self.pixel_format {
            OutputPixelFormat::Nv12 | OutputPixelFormat::Iyuv | OutputPixelFormat::Yv12 => {
                stride.saturating_mul(h.saturating_add(h.div_ceil(2)))
            }
            OutputPixelFormat::Rgb32 => {
                let s = self
                    .default_stride
                    .unsigned_abs()
                    .max(self.coded_width.saturating_mul(4));
                s.saturating_mul(h)
            }
        }
    }
}

fn read_aperture(media_type: &IMFMediaType, key: &GUID) -> Option<CropRect> {
    let mut raw = [0u8; size_of::<MFVideoArea>()];
    let ok = unsafe { media_type.GetBlob(key, &mut raw, None) }.is_ok();
    if !ok {
        return None;
    }
    let area: MFVideoArea = unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const MFVideoArea) };
    let x = area.OffsetX.value.max(0) as u32;
    let y = area.OffsetY.value.max(0) as u32;
    let w = area.Area.cx.max(0) as u32;
    let h = area.Area.cy.max(0) as u32;
    if w > 0 && h > 0 {
        Some(CropRect {
            x,
            y,
            width: w,
            height: h,
        })
    } else {
        None
    }
}

enum CandidateSource {
    Activate(IMFActivate),
    Clsid(GUID),
}

struct MftCandidate {
    source: CandidateSource,
    friendly_name: String,
    clsid: Option<GUID>,
    use_d3d11: bool,
    is_hw_enum: bool,
}

struct ActiveMft {
    transform: IMFTransform,
    event_gen: Option<IMFMediaEventGenerator>,
    backend: DecoderBackend,
    input_stream_id: u32,
    output_stream_id: u32,
    provides_samples: bool,
    output_buf_size: u32,
    output_format: OutputFormat,
    dimensions_known: bool,
    reusable_out_sample: Option<IMFSample>,
    pending_need_input: usize,
}

impl Drop for ActiveMft {
    fn drop(&mut self) {
        unsafe {
            let _ = MFShutdownObject(&self.transform);
        }
    }
}

/// Hardware-accelerated (D3D11 DXVA) / Software Windows Media Foundation video decoder
/// supporting H.264 and H.265 Annex-B access units.
pub struct MftDecoder {
    runtime: Arc<MftRuntime>,
    codec: VideoCodec,
    config: DecoderConfig,
    active: ActiveMft,
    staging_tex: Option<StagingTexture>,
    readback_scratch: Vec<u8>,
    buffer_pool: Vec<Vec<u8>>,
    cached_param_sets: Option<Vec<u8>>,
}

// SAFETY: `MftDecoder` owns all per-instance COM objects exclusively (`&mut self` for all
// decoding operations), uses multithreaded COM (`COINIT_MULTITHREADED`), and delegates
// shared D3D11 immediate-context operations to the mutex-guarded `MftRuntime`.
unsafe impl Send for MftDecoder {}

impl MftDecoder {
    /// Creates a new decoder using the global shared [`MftRuntime`].
    pub fn new(codec: VideoCodec, config: DecoderConfig) -> Result<Self, MftError> {
        let runtime = MftRuntime::global()?;
        Self::with_runtime(runtime, codec, config)
    }

    /// Creates a new decoder bound to an explicit [`MftRuntime`].
    pub fn with_runtime(
        runtime: Arc<MftRuntime>,
        codec: VideoCodec,
        config: DecoderConfig,
    ) -> Result<Self, MftError> {
        ensure_com_initialized()?;
        let active = create_active_mft(&runtime, codec, &config)?;
        Ok(Self {
            runtime,
            codec,
            config,
            active,
            staging_tex: None,
            readback_scratch: Vec::new(),
            buffer_pool: Vec::with_capacity(MAX_RECYCLED_BUFFERS),
            cached_param_sets: None,
        })
    }

    /// Returns the configured video codec.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Returns the currently active decoder backend (hardware D3D11 or software).
    pub fn backend(&self) -> &DecoderBackend {
        &self.active.backend
    }

    /// Returns the display (post-aperture-crop) frame dimensions once known from the stream.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        if self.active.dimensions_known {
            self.active.output_format.display_dimensions()
        } else {
            None
        }
    }

    /// Returns an RGBA buffer to this decoder's internal pool (up to 2 buffers) so
    /// subsequent decoded frames avoid heap allocations.
    pub fn recycle_buffer(&mut self, buf: Vec<u8>) {
        if self.buffer_pool.len() < MAX_RECYCLED_BUFFERS && buf.capacity() > 0 {
            self.buffer_pool.push(buf);
        }
    }

    /// Feeds one Annex-B encoded access unit (NALU sequence with `00 00 01` or `00 00 00 01`
    /// start codes) and appends zero or more decoded RGBA8 frames to `out_frames`.
    pub fn decode_access_unit(
        &mut self,
        annex_b: &[u8],
        pts_100ns: i64,
        is_keyframe: bool,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        ensure_com_initialized()?;
        if annex_b.is_empty() {
            return Ok(());
        }

        if let Some(ps) = extract_param_sets(self.codec, annex_b) {
            self.cached_param_sets = Some(ps);
        }

        let start_len = out_frames.len();
        let res = self.decode_inner(annex_b, pts_100ns, is_keyframe, out_frames);
        match res {
            Ok(()) => Ok(()),
            Err(hw_err) if matches!(self.active.backend, DecoderBackend::HardwareD3D11(_)) => {
                // Runtime hardware failure (e.g., GPU hitting concurrent NVDEC/DXVA session cap
                // on streams 9..16): transparently switch to software MFT if available.
                if self.try_fallback_to_software() {
                    out_frames.truncate(start_len);
                    let replay_has_ps = extract_param_sets(self.codec, annex_b).is_some();
                    if !replay_has_ps {
                        if let Some(ps) = self.cached_param_sets.clone() {
                            let mut combined = Vec::with_capacity(ps.len() + annex_b.len());
                            combined.extend_from_slice(&ps);
                            combined.extend_from_slice(annex_b);
                            return self.decode_inner(&combined, pts_100ns, is_keyframe, out_frames);
                        }
                    }
                    self.decode_inner(annex_b, pts_100ns, is_keyframe, out_frames)
                } else {
                    Err(hw_err)
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Drains all buffered frames from the decoder (`MFT_MESSAGE_COMMAND_DRAIN`), appends
    /// them to `out_frames`, and flushes the decoder (`MFT_MESSAGE_COMMAND_FLUSH`).
    pub fn drain(&mut self, out_frames: &mut Vec<DecodedFrame>) -> Result<(), MftError> {
        ensure_com_initialized()?;
        unsafe {
            self.active
                .transform
                .ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0)
                .map_err(|e| MftError::Windows(format!("MFT_MESSAGE_COMMAND_DRAIN failed: {e}")))?;
        }

        if self.active.event_gen.is_some() {
            self.pump_async_events(false, true, ASYNC_DRAIN_TIMEOUT, 0, out_frames)?;
        } else {
            self.drain_sync_outputs(0, out_frames)?;
        }

        self.flush()
    }

    /// Flushes internal decoder state (`MFT_MESSAGE_COMMAND_FLUSH`), e.g. on stream
    /// discontinuity or keyframe resync.
    pub fn flush(&mut self) -> Result<(), MftError> {
        ensure_com_initialized()?;
        unsafe {
            self.active
                .transform
                .ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0)
                .map_err(|e| MftError::Windows(format!("MFT_MESSAGE_COMMAND_FLUSH failed: {e}")))?;
        }
        self.active.pending_need_input = 0;

        if let Some(ev_gen) = &self.active.event_gen {
            // Drain any stale queued events after flush.
            for _ in 0..64 {
                match unsafe { ev_gen.GetEvent(MF_EVENT_FLAG_NO_WAIT) } {
                    Ok(_) => continue,
                    Err(_) => break,
                }
            }
            // Async MFTs require START_OF_STREAM again after FLUSH to resume METransformNeedInput.
            unsafe {
                let _ = self
                    .active
                    .transform
                    .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            }
        }
        Ok(())
    }

    fn try_fallback_to_software(&mut self) -> bool {
        let sw_cfg = DecoderConfig {
            prefer_hardware: false,
            low_latency: self.config.low_latency,
        };
        match create_active_mft(&self.runtime, self.codec, &sw_cfg) {
            Ok(sw_active) => {
                self.active = sw_active;
                self.staging_tex = None;
                true
            }
            Err(_) => false,
        }
    }

    fn decode_inner(
        &mut self,
        annex_b: &[u8],
        pts_100ns: i64,
        is_keyframe: bool,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        let sample = build_input_sample(annex_b, pts_100ns, is_keyframe)?;

        if self.active.event_gen.is_some() {
            self.decode_async(&sample, pts_100ns, out_frames)
        } else {
            self.decode_sync(&sample, pts_100ns, out_frames)
        }
    }

    fn decode_sync(
        &mut self,
        sample: &IMFSample,
        pts_100ns: i64,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        let in_id = self.active.input_stream_id;
        let first_try = unsafe { self.active.transform.ProcessInput(in_id, sample, 0) };
        match first_try {
            Ok(()) => {}
            Err(e) if e.code() == MF_E_NOTACCEPTING => {
                self.drain_sync_outputs(pts_100ns, out_frames)?;
                unsafe {
                    self.active
                        .transform
                        .ProcessInput(in_id, sample, 0)
                        .map_err(|e2| {
                            MftError::Windows(format!("ProcessInput retry failed: {e2}"))
                        })?;
                }
            }
            Err(e) => {
                return Err(MftError::Windows(format!("ProcessInput failed: {e}")));
            }
        }

        self.drain_sync_outputs(pts_100ns, out_frames)
    }

    fn drain_sync_outputs(
        &mut self,
        fallback_pts: i64,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        for _ in 0..MAX_OUTPUT_ITERATIONS {
            match self.pull_one_output(fallback_pts, out_frames)? {
                PullOutcome::FrameProduced | PullOutcome::StreamChanged => continue,
                PullOutcome::NeedMoreInput => break,
            }
        }
        Ok(())
    }

    fn decode_async(
        &mut self,
        sample: &IMFSample,
        pts_100ns: i64,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        if self.active.pending_need_input == 0 {
            self.pump_async_events(true, false, ASYNC_INPUT_TIMEOUT, pts_100ns, out_frames)?;
        }

        if self.active.pending_need_input == 0 {
            return Err(MftError::Windows(
                "async MFT timed out waiting for METransformNeedInput".into(),
            ));
        }

        let in_id = self.active.input_stream_id;
        let input_res = unsafe { self.active.transform.ProcessInput(in_id, sample, 0) };
        match input_res {
            Ok(()) => {
                self.active.pending_need_input = self.active.pending_need_input.saturating_sub(1);
            }
            Err(e) if e.code() == MF_E_NOTACCEPTING => {
                self.active.pending_need_input = 0;
                self.pump_async_events(true, false, ASYNC_INPUT_TIMEOUT, pts_100ns, out_frames)?;
                if self.active.pending_need_input == 0 {
                    return Err(MftError::Windows(
                        "async MFT stayed MF_E_NOTACCEPTING after pumping events".into(),
                    ));
                }
                unsafe {
                    self.active
                        .transform
                        .ProcessInput(in_id, sample, 0)
                        .map_err(|e2| {
                            MftError::Windows(format!("async ProcessInput retry failed: {e2}"))
                        })?;
                }
                self.active.pending_need_input = self.active.pending_need_input.saturating_sub(1);
            }
            Err(e) => {
                return Err(MftError::Windows(format!("async ProcessInput failed: {e}")));
            }
        }

        // Collect any immediately available outputs without blocking.
        self.pump_async_events(false, false, Duration::ZERO, pts_100ns, out_frames)?;
        Ok(())
    }

    fn pump_async_events(
        &mut self,
        wait_for_need_input: bool,
        wait_for_drain_complete: bool,
        max_wait: Duration,
        fallback_pts: i64,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<(), MftError> {
        let start = Instant::now();
        let deadline = start + max_wait;
        let mut drain_complete = false;
        let mut idle_spins: u32 = 0;

        loop {
            let mut saw_any_event = false;
            for _ in 0..MAX_OUTPUT_ITERATIONS {
                let ev_res = {
                    let ev_gen = match &self.active.event_gen {
                        Some(g) => g,
                        None => return Ok(()),
                    };
                    unsafe { ev_gen.GetEvent(MF_EVENT_FLAG_NO_WAIT) }
                };

                let event = match ev_res {
                    Ok(ev) => ev,
                    Err(e) if e.code() == MF_E_NO_EVENTS_AVAILABLE => break,
                    Err(e) => {
                        return Err(MftError::Windows(format!(
                            "IMFMediaEventGenerator::GetEvent failed: {e}"
                        )));
                    }
                };
                saw_any_event = true;
                idle_spins = 0;

                let ev_type = unsafe {
                    event.GetType().map_err(|e| {
                        MftError::Windows(format!("IMFMediaEvent::GetType failed: {e}"))
                    })?
                };

                if ev_type == METransformNeedInput.0 as u32 {
                    self.active.pending_need_input += 1;
                } else if ev_type == METransformHaveOutput.0 as u32 {
                    let _ = self.pull_one_output(fallback_pts, out_frames)?;
                } else if ev_type == METransformDrainComplete.0 as u32 {
                    drain_complete = true;
                } else if ev_type == MEError.0 as u32 {
                    let status = unsafe { event.GetStatus() };
                    return Err(MftError::Windows(format!(
                        "async MFT reported MEError: {:?}",
                        status
                    )));
                }
            }

            let need_met = !wait_for_need_input || self.active.pending_need_input > 0;
            let drain_met = !wait_for_drain_complete || drain_complete;
            if need_met && drain_met {
                return Ok(());
            }

            let now = Instant::now();
            if now >= deadline {
                return Ok(());
            }

            if !saw_any_event {
                // On Windows, `thread::sleep(1ms)` actually sleeps an entire 15.625ms
                // OS timer tick, which causes severe frame-time spikes on 25-30fps high-res
                // streams. Hardware MFT events normally arrive within < 1ms, so yield
                // briefly for the first 3ms before falling back to OS sleep.
                idle_spins = idle_spins.saturating_add(1);
                if now.duration_since(start) < Duration::from_millis(3) {
                    if idle_spins <= 16 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }

    fn pull_one_output(
        &mut self,
        fallback_pts: i64,
        out_frames: &mut Vec<DecodedFrame>,
    ) -> Result<PullOutcome, MftError> {
        let provides_samples = self.active.provides_samples;
        let out_stream_id = self.active.output_stream_id;

        let input_sample = if provides_samples {
            None
        } else {
            Some(self.acquire_output_sample()?)
        };

        let mut out_bufs = [MFT_OUTPUT_DATA_BUFFER {
            dwStreamID: out_stream_id,
            pSample: ManuallyDrop::new(input_sample),
            dwStatus: 0,
            pEvents: ManuallyDrop::new(None),
        }];
        let mut status: u32 = 0;

        let res = unsafe {
            self.active
                .transform
                .ProcessOutput(0, &mut out_bufs, &mut status)
        };

        // ALWAYS reclaim ManuallyDrop fields immediately to avoid COM reference leaks!
        let returned_sample = unsafe { ManuallyDrop::take(&mut out_bufs[0].pSample) };
        let _returned_events = unsafe { ManuallyDrop::take(&mut out_bufs[0].pEvents) };
        let buf_status = out_bufs[0].dwStatus;

        match res {
            Ok(()) => {
                if (buf_status & (MFT_OUTPUT_DATA_BUFFER_FORMAT_CHANGE.0 as u32)) != 0 {
                    renegotiate_output(&mut self.active)?;
                    return Ok(PullOutcome::StreamChanged);
                }

                if let Some(sample) = returned_sample {
                    let frame_res = self.extract_frame(&sample, fallback_pts);
                    if !provides_samples {
                        self.active.reusable_out_sample = Some(sample);
                    }
                    let frame = frame_res?;
                    self.active.dimensions_known = true;
                    out_frames.push(frame);
                    Ok(PullOutcome::FrameProduced)
                } else {
                    Ok(PullOutcome::NeedMoreInput)
                }
            }
            Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                drop(returned_sample);
                renegotiate_output(&mut self.active)?;
                Ok(PullOutcome::StreamChanged)
            }
            Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => {
                if !provides_samples {
                    self.active.reusable_out_sample = returned_sample;
                }
                Ok(PullOutcome::NeedMoreInput)
            }
            Err(e) => {
                drop(returned_sample);
                Err(MftError::Windows(format!("ProcessOutput failed: {e}")))
            }
        }
    }

    fn acquire_output_sample(&mut self) -> Result<IMFSample, MftError> {
        let min_bytes = self
            .active
            .output_buf_size
            .max(self.active.output_format.min_cpu_buffer_bytes())
            .max(4096);

        if let Some(sample) = self.active.reusable_out_sample.take() {
            if let Ok(buf) = unsafe { sample.GetBufferByIndex(0) } {
                let _ = unsafe { buf.SetCurrentLength(0) };
                return Ok(sample);
            }
        }

        let sample = unsafe {
            MFCreateSample()
                .map_err(|e| MftError::Windows(format!("MFCreateSample (output) failed: {e}")))?
        };
        let buffer = unsafe {
            MFCreateMemoryBuffer(min_bytes).map_err(|e| {
                MftError::Windows(format!(
                    "MFCreateMemoryBuffer (output, {min_bytes} bytes) failed: {e}"
                ))
            })?
        };
        unsafe {
            sample
                .AddBuffer(&buffer)
                .map_err(|e| MftError::Windows(format!("IMFSample::AddBuffer failed: {e}")))?;
        }
        Ok(sample)
    }

    fn take_rgba_buffer(&mut self) -> Vec<u8> {
        self.buffer_pool.pop().unwrap_or_default()
    }

    fn extract_frame(
        &mut self,
        sample: &IMFSample,
        fallback_pts: i64,
    ) -> Result<DecodedFrame, MftError> {
        let pts_100ns = unsafe { sample.GetSampleTime().unwrap_or(fallback_pts) };

        let buf_count = unsafe {
            sample
                .GetBufferCount()
                .map_err(|e| MftError::Windows(format!("GetBufferCount failed: {e}")))?
        };
        if buf_count == 0 {
            return Err(MftError::Windows("output sample has zero buffers".into()));
        }

        let buffer: IMFMediaBuffer = unsafe {
            if buf_count == 1 {
                sample
                    .GetBufferByIndex(0)
                    .map_err(|e| MftError::Windows(format!("GetBufferByIndex failed: {e}")))?
            } else {
                sample.ConvertToContiguousBuffer().map_err(|e| {
                    MftError::Windows(format!("ConvertToContiguousBuffer failed: {e}"))
                })?
            }
        };

        let fmt = self.active.output_format;
        let mut rgba = self.take_rgba_buffer();

        // Path 1: D3D11 hardware surface (`IMFDXGIBuffer`).
        if let Ok(dxgi_buf) = buffer.cast::<IMFDXGIBuffer>() {
            let (width, height) = self.convert_dxgi_buffer(&dxgi_buf, fmt, &mut rgba)?;
            return Ok(DecodedFrame {
                width,
                height,
                pts_100ns,
                rgba,
            });
        }

        // Path 2: CPU 2D buffer (`IMF2DBuffer2` -> `IMF2DBuffer`) or linear `IMFMediaBuffer`.
        let (width, height) = convert_cpu_buffer(&buffer, fmt, &mut rgba)?;
        Ok(DecodedFrame {
            width,
            height,
            pts_100ns,
            rgba,
        })
    }

    fn convert_dxgi_buffer(
        &mut self,
        dxgi_buf: &IMFDXGIBuffer,
        fmt: OutputFormat,
        rgba: &mut Vec<u8>,
    ) -> Result<(u32, u32), MftError> {
        let mut raw_tex: *mut core::ffi::c_void = std::ptr::null_mut();
        unsafe {
            dxgi_buf
                .GetResource(&ID3D11Texture2D::IID, &mut raw_tex)
                .map_err(|e| MftError::Windows(format!("IMFDXGIBuffer::GetResource failed: {e}")))?;
        }
        if raw_tex.is_null() {
            return Err(MftError::Windows(
                "IMFDXGIBuffer::GetResource returned null ID3D11Texture2D".into(),
            ));
        }
        let texture: ID3D11Texture2D = unsafe { ID3D11Texture2D::from_raw(raw_tex) };
        let subresource = unsafe {
            dxgi_buf.GetSubresourceIndex().map_err(|e| {
                MftError::Windows(format!("IMFDXGIBuffer::GetSubresourceIndex failed: {e}"))
            })?
        };

        // Read back the GPU surface under the shared runtime's mutex, then release the lock
        // before running CPU YUV -> RGBA color conversion.
        let surface = self.runtime.readback_texture(
            &texture,
            subresource,
            &mut self.staging_tex,
            &mut self.readback_scratch,
        )?;

        let crop = if fmt.crop.width > 0 && fmt.crop.height > 0 {
            fmt.crop.clamp(surface.width, surface.height)
        } else {
            CropRect::full(surface.width, surface.height)
        };
        let matrix = ColorMatrix::for_resolution(crop.width, crop.height);
        let row_pitch = surface.row_pitch as usize;

        match surface.format {
            DXGI_FORMAT_NV12 => {
                // Critical D3D11 NV12 invariant: UV plane starts at `RowPitch * Desc.Height`!
                let y_bytes = row_pitch * surface.height as usize;
                let y_plane = &self.readback_scratch[..y_bytes];
                let uv_plane = &self.readback_scratch[y_bytes..];
                nv12_to_rgba(
                    y_plane,
                    row_pitch as isize,
                    uv_plane,
                    row_pitch as isize,
                    surface.width,
                    surface.height,
                    crop,
                    matrix,
                    rgba,
                )?;
            }
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8X8_UNORM => {
                bgra_to_rgba(
                    &self.readback_scratch,
                    row_pitch as isize,
                    surface.width,
                    surface.height,
                    crop,
                    rgba,
                )?;
            }
            DXGI_FORMAT_R8G8B8A8_UNORM => {
                rgba_copy_crop(
                    &self.readback_scratch,
                    row_pitch as isize,
                    surface.width,
                    surface.height,
                    crop,
                    rgba,
                )?;
            }
            other => {
                return Err(MftError::Windows(format!(
                    "unsupported DXGI output format: {:?}",
                    other
                )));
            }
        }

        Ok((crop.width, crop.height))
    }
}

enum PullOutcome {
    FrameProduced,
    StreamChanged,
    NeedMoreInput,
}

struct Unlock2DGuard<'a>(&'a IMF2DBuffer);
impl Drop for Unlock2DGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.Unlock2D();
        }
    }
}

struct Unlock2D2Guard<'a>(&'a IMF2DBuffer2);
impl Drop for Unlock2D2Guard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.Unlock2D();
        }
    }
}

struct UnlockLinearGuard<'a>(&'a IMFMediaBuffer);
impl Drop for UnlockLinearGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.Unlock();
        }
    }
}

fn convert_cpu_buffer(
    buffer: &IMFMediaBuffer,
    fmt: OutputFormat,
    rgba: &mut Vec<u8>,
) -> Result<(u32, u32), MftError> {
    let coded_w = fmt.coded_width;
    let coded_h = fmt.coded_height;
    if coded_w == 0 || coded_h == 0 {
        return Err(MftError::Windows(
            "decoded output media type has zero coded dimensions".into(),
        ));
    }
    let crop = fmt.crop.clamp(coded_w, coded_h);
    let matrix = ColorMatrix::for_resolution(crop.width, crop.height);

    // Try IMF2DBuffer2::Lock2DSize first (safest: provides exact buffer start & byte length).
    if let Ok(buf2d2) = buffer.cast::<IMF2DBuffer2>() {
        let mut scanline0: *mut u8 = std::ptr::null_mut();
        let mut pitch: i32 = 0;
        let mut buf_start: *mut u8 = std::ptr::null_mut();
        let mut buf_len: u32 = 0;
        if unsafe {
            buf2d2.Lock2DSize(
                MF2DBuffer_LockFlags_Read,
                &mut scanline0,
                &mut pitch,
                &mut buf_start,
                &mut buf_len,
            )
        }
        .is_ok()
        {
            let _guard = Unlock2D2Guard(&buf2d2);
            if !buf_start.is_null() && buf_len > 0 {
                let slice = unsafe { std::slice::from_raw_parts(buf_start, buf_len as usize) };
                convert_cpu_slice(slice, scanline0, buf_start, pitch as isize, fmt, crop, matrix, rgba)?;
                return Ok((crop.width, crop.height));
            }
        }
    }

    // Try IMF2DBuffer::Lock2D next.
    if let Ok(buf2d) = buffer.cast::<IMF2DBuffer>() {
        let mut scanline0: *mut u8 = std::ptr::null_mut();
        let mut pitch: i32 = 0;
        if unsafe { buf2d.Lock2D(&mut scanline0, &mut pitch) }.is_ok() {
            let _guard = Unlock2DGuard(&buf2d);
            if !scanline0.is_null() && pitch != 0 {
                convert_2d_scanline0(scanline0, pitch as isize, fmt, crop, matrix, rgba)?;
                return Ok((crop.width, crop.height));
            }
        }
    }

    // Fallback: IMFMediaBuffer::Lock linear memory buffer.
    let mut ptr: *mut u8 = std::ptr::null_mut();
    let mut cur_len: u32 = 0;
    unsafe {
        buffer
            .Lock(&mut ptr, None, Some(&mut cur_len))
            .map_err(|e| MftError::Windows(format!("IMFMediaBuffer::Lock failed: {e}")))?;
    }
    let _guard = UnlockLinearGuard(buffer);
    if ptr.is_null() || cur_len == 0 {
        return Err(MftError::Windows("locked CPU media buffer is empty".into()));
    }

    let slice = unsafe { std::slice::from_raw_parts(ptr, cur_len as usize) };
    let stride = if fmt.default_stride != 0 {
        fmt.default_stride as isize
    } else {
        match fmt.pixel_format {
            OutputPixelFormat::Rgb32 => (coded_w * 4) as isize,
            _ => coded_w as isize,
        }
    };

    convert_linear_slice(slice, stride, fmt, crop, matrix, rgba)?;
    Ok((crop.width, crop.height))
}

#[allow(clippy::too_many_arguments)]
fn convert_cpu_slice(
    buf: &[u8],
    scanline0: *mut u8,
    buf_start: *mut u8,
    pitch: isize,
    fmt: OutputFormat,
    crop: CropRect,
    matrix: ColorMatrix,
    rgba: &mut Vec<u8>,
) -> Result<(), MftError> {
    if pitch >= 0 {
        let start_off = (scanline0 as usize).saturating_sub(buf_start as usize);
        if start_off >= buf.len() {
            return Err(MftError::Windows(
                "Lock2DSize scanline0 outside buffer range".into(),
            ));
        }
        convert_linear_slice(&buf[start_off..], pitch, fmt, crop, matrix, rgba)
    } else {
        // Bottom-up layout: `buf_start` is lowest memory address (bottom visual row).
        convert_linear_slice(buf, pitch, fmt, crop, matrix, rgba)
    }
}

fn convert_2d_scanline0(
    scanline0: *mut u8,
    pitch: isize,
    fmt: OutputFormat,
    crop: CropRect,
    matrix: ColorMatrix,
    rgba: &mut Vec<u8>,
) -> Result<(), MftError> {
    let abs_pitch = pitch.unsigned_abs();
    let coded_h = fmt.coded_height as usize;
    let total_rows = match fmt.pixel_format {
        OutputPixelFormat::Nv12 | OutputPixelFormat::Iyuv | OutputPixelFormat::Yv12 => {
            coded_h + coded_h.div_ceil(2)
        }
        OutputPixelFormat::Rgb32 => coded_h,
    };

    if pitch > 0 {
        let slice = unsafe { std::slice::from_raw_parts(scanline0, abs_pitch * total_rows) };
        convert_linear_slice(slice, pitch, fmt, crop, matrix, rgba)
    } else {
        // For negative pitch, row 0 is at `scanline0` and row `coded_h - 1` is lowest address.
        let base_ptr = unsafe { scanline0.offset(((coded_h - 1) as isize) * pitch) };
        let slice = unsafe { std::slice::from_raw_parts(base_ptr, abs_pitch * coded_h) };
        convert_linear_slice(slice, pitch, fmt, crop, matrix, rgba)
    }
}

fn convert_linear_slice(
    buf: &[u8],
    stride: isize,
    fmt: OutputFormat,
    crop: CropRect,
    matrix: ColorMatrix,
    rgba: &mut Vec<u8>,
) -> Result<(), MftError> {
    let abs_stride = stride.unsigned_abs();
    let coded_h = fmt.coded_height as usize;

    match fmt.pixel_format {
        OutputPixelFormat::Nv12 => {
            let y_bytes = abs_stride * coded_h;
            if y_bytes > buf.len() {
                return Err(MftError::Windows(format!(
                    "CPU NV12 buffer too small: len={}, y_bytes={}",
                    buf.len(),
                    y_bytes
                )));
            }
            nv12_to_rgba(
                &buf[..y_bytes],
                stride,
                &buf[y_bytes..],
                stride,
                fmt.coded_width,
                fmt.coded_height,
                crop,
                matrix,
                rgba,
            )
        }
        OutputPixelFormat::Iyuv | OutputPixelFormat::Yv12 => {
            let y_bytes = abs_stride * coded_h;
            let uv_stride = abs_stride / 2;
            let uv_h = coded_h.div_ceil(2);
            let uv_bytes = uv_stride * uv_h;
            if y_bytes + uv_bytes * 2 > buf.len() {
                return Err(MftError::Windows(format!(
                    "CPU planar YUV buffer too small: len={}, need={}",
                    buf.len(),
                    y_bytes + uv_bytes * 2
                )));
            }
            let y_plane = &buf[..y_bytes];
            let p1 = &buf[y_bytes..y_bytes + uv_bytes];
            let p2 = &buf[y_bytes + uv_bytes..y_bytes + uv_bytes * 2];
            let signed_uv_stride = if stride >= 0 {
                uv_stride as isize
            } else {
                -(uv_stride as isize)
            };
            let (u_plane, v_plane) = if fmt.pixel_format == OutputPixelFormat::Iyuv {
                (p1, p2)
            } else {
                (p2, p1)
            };
            iyuv_to_rgba(
                y_plane,
                stride,
                u_plane,
                signed_uv_stride,
                v_plane,
                signed_uv_stride,
                fmt.coded_width,
                fmt.coded_height,
                crop,
                matrix,
                rgba,
            )
        }
        OutputPixelFormat::Rgb32 => bgra_to_rgba(
            buf,
            stride,
            fmt.coded_width,
            fmt.coded_height,
            crop,
            rgba,
        ),
    }
}

fn build_input_sample(
    annex_b: &[u8],
    pts_100ns: i64,
    is_keyframe: bool,
) -> Result<IMFSample, MftError> {
    let len_u32 = u32::try_from(annex_b.len())
        .map_err(|_| MftError::InvalidInput("access unit exceeds 4 GiB".into()))?;

    let sample = unsafe {
        MFCreateSample()
            .map_err(|e| MftError::Windows(format!("MFCreateSample (input) failed: {e}")))?
    };
    let buffer = unsafe {
        MFCreateMemoryBuffer(len_u32)
            .map_err(|e| MftError::Windows(format!("MFCreateMemoryBuffer (input) failed: {e}")))?
    };

    unsafe {
        let mut dst_ptr: *mut u8 = std::ptr::null_mut();
        buffer
            .Lock(&mut dst_ptr, None, None)
            .map_err(|e| MftError::Windows(format!("input buffer Lock failed: {e}")))?;
        std::ptr::copy_nonoverlapping(annex_b.as_ptr(), dst_ptr, annex_b.len());
        let _ = buffer.Unlock();
        buffer
            .SetCurrentLength(len_u32)
            .map_err(|e| MftError::Windows(format!("SetCurrentLength failed: {e}")))?;
        sample
            .AddBuffer(&buffer)
            .map_err(|e| MftError::Windows(format!("AddBuffer failed: {e}")))?;
        sample
            .SetSampleTime(pts_100ns)
            .map_err(|e| MftError::Windows(format!("SetSampleTime failed: {e}")))?;
        if is_keyframe {
            let _ = sample.SetUINT32(&MFSampleExtension_CleanPoint, 1);
        }
    }

    Ok(sample)
}

fn create_active_mft(
    runtime: &MftRuntime,
    codec: VideoCodec,
    config: &DecoderConfig,
) -> Result<ActiveMft, MftError> {
    let input_subtype = match codec {
        VideoCodec::H264 => MFVideoFormat_H264,
        VideoCodec::H265 => MFVideoFormat_HEVC,
    };

    let candidates = discover_candidates(codec, input_subtype, runtime, config);
    if candidates.is_empty() {
        return Err(MftError::NotAvailable(format!(
            "no Windows Media Foundation decoder MFT registered for {:?}",
            codec
        )));
    }

    let mut errors = Vec::new();
    for candidate in candidates {
        let label = format!(
            "{} (d3d11={})",
            candidate.friendly_name, candidate.use_d3d11
        );
        match try_activate_candidate(candidate, input_subtype, runtime, config) {
            Ok(active) => return Ok(active),
            Err(err) => errors.push(format!("{label}: {err}")),
        }
    }

    Err(MftError::NotAvailable(format!(
        "all Media Foundation decoder candidates failed for {:?}: {}",
        codec,
        errors.join("; ")
    )))
}

fn discover_candidates(
    codec: VideoCodec,
    input_subtype: GUID,
    runtime: &MftRuntime,
    config: &DecoderConfig,
) -> Vec<MftCandidate> {
    let mut out = Vec::new();
    let allow_hw = config.prefer_hardware && runtime.has_d3d11();

    if allow_hw {
        // 1. Hardware MFTs (vendor / dedicated HW MFTs).
        for (act, name, clsid) in enumerate_mfts(
            input_subtype,
            MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
        ) {
            out.push(MftCandidate {
                source: CandidateSource::Activate(act),
                friendly_name: name,
                clsid,
                use_d3d11: true,
                is_hw_enum: true,
            });
        }
    }

    // 2. Sync / Async / Local MFTs (note: Microsoft inbox H.264 & HEVC MFTs appear here
    //    AND support D3D11 DXVA hardware decoding via MF_SA_D3D11_AWARE + SET_D3D_MANAGER!).
    let local_mfts = enumerate_mfts(
        input_subtype,
        MFT_ENUM_FLAG_SYNCMFT
            | MFT_ENUM_FLAG_ASYNCMFT
            | MFT_ENUM_FLAG_LOCALMFT
            | MFT_ENUM_FLAG_SORTANDFILTER,
    );

    let mut saw_ms_h264 = false;

    if allow_hw {
        for (act, name, clsid) in &local_mfts {
            if *clsid == Some(CLSID_MSH264DecoderMFT) {
                saw_ms_h264 = true;
            }
            out.push(MftCandidate {
                source: CandidateSource::Activate(act.clone()),
                friendly_name: name.clone(),
                clsid: *clsid,
                use_d3d11: true,
                is_hw_enum: false,
            });
        }
    }

    for (act, name, clsid) in local_mfts {
        if clsid == Some(CLSID_MSH264DecoderMFT) {
            saw_ms_h264 = true;
        }
        out.push(MftCandidate {
            source: CandidateSource::Activate(act),
            friendly_name: name,
            clsid,
            use_d3d11: false,
            is_hw_enum: false,
        });
    }

    // 3. Direct fallback to inbox Microsoft H.264 Decoder MFT CLSID if not enumerated.
    if codec == VideoCodec::H264 && !saw_ms_h264 {
        if allow_hw {
            out.push(MftCandidate {
                source: CandidateSource::Clsid(CLSID_MSH264DecoderMFT),
                friendly_name: "Microsoft H264 Video Decoder MFT".into(),
                clsid: Some(CLSID_MSH264DecoderMFT),
                use_d3d11: true,
                is_hw_enum: false,
            });
        }
        out.push(MftCandidate {
            source: CandidateSource::Clsid(CLSID_MSH264DecoderMFT),
            friendly_name: "Microsoft H264 Video Decoder MFT".into(),
            clsid: Some(CLSID_MSH264DecoderMFT),
            use_d3d11: false,
            is_hw_enum: false,
        });
    }

    out
}

fn enumerate_mfts(
    input_subtype: GUID,
    flags: MFT_ENUM_FLAG,
) -> Vec<(IMFActivate, String, Option<GUID>)> {
    let input_info = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: input_subtype,
    };

    let mut pp_activates: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count: u32 = 0;

    let res = unsafe {
        MFTEnumEx(
            MFT_CATEGORY_VIDEO_DECODER,
            flags,
            Some(&input_info),
            None,
            &mut pp_activates,
            &mut count,
        )
    };
    if res.is_err() || pp_activates.is_null() || count == 0 {
        if !pp_activates.is_null() {
            unsafe { CoTaskMemFree(Some(pp_activates as *const _)) };
        }
        return Vec::new();
    }

    let mut results = Vec::with_capacity(count as usize);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(pp_activates, count as usize);
        for slot in slice.iter_mut() {
            if let Some(activate) = slot.take() {
                let name = read_friendly_name(&activate);
                let clsid = activate.GetGUID(&MFT_TRANSFORM_CLSID_Attribute).ok();
                results.push((activate, name, clsid));
            }
        }
        CoTaskMemFree(Some(pp_activates as *const _));
    }

    results
}

fn read_friendly_name(activate: &IMFActivate) -> String {
    let mut pwstr = PWSTR::null();
    let mut len: u32 = 0;
    let res = unsafe {
        activate.GetAllocatedString(&MFT_FRIENDLY_NAME_Attribute, &mut pwstr, &mut len)
    };
    if res.is_ok() && !pwstr.is_null() {
        let name = unsafe { pwstr.to_string().unwrap_or_default() };
        unsafe { CoTaskMemFree(Some(pwstr.0 as *const _)) };
        if !name.is_empty() {
            return name;
        }
    }
    "Unknown MFT Decoder".into()
}

fn try_activate_candidate(
    candidate: MftCandidate,
    input_subtype: GUID,
    runtime: &MftRuntime,
    config: &DecoderConfig,
) -> Result<ActiveMft, String> {
    let _clsid = candidate.clsid;

    let transform: IMFTransform = match &candidate.source {
        CandidateSource::Activate(act) => unsafe {
            act.ActivateObject::<IMFTransform>()
                .map_err(|e| format!("ActivateObject failed: {e}"))?
        },
        CandidateSource::Clsid(clsid) => unsafe {
            CoCreateInstance(clsid, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("CoCreateInstance failed: {e}"))?
        },
    };

    // Ensure ShutdownObject is called if configuration fails before we build ActiveMft.
    let setup_res = configure_transform(
        &transform,
        &candidate.friendly_name,
        candidate.use_d3d11,
        candidate.is_hw_enum,
        input_subtype,
        runtime,
        config,
    );

    match setup_res {
        Ok(active) => Ok(active),
        Err(err) => {
            unsafe {
                let _ = MFShutdownObject(&transform);
                if let CandidateSource::Activate(act) = &candidate.source {
                    let _ = act.ShutdownObject();
                }
            }
            Err(err)
        }
    }
}

fn configure_transform(
    transform: &IMFTransform,
    friendly_name: &str,
    use_d3d11: bool,
    is_hw_enum: bool,
    input_subtype: GUID,
    runtime: &MftRuntime,
    config: &DecoderConfig,
) -> Result<ActiveMft, String> {
    let attrs = unsafe { transform.GetAttributes().ok() };

    // 1. Unlock async MFT if MF_TRANSFORM_ASYNC != 0.
    let is_async = attrs
        .as_ref()
        .and_then(|a| unsafe { a.GetUINT32(&MF_TRANSFORM_ASYNC).ok() })
        .unwrap_or(0)
        != 0;

    let event_gen = if is_async {
        if let Some(a) = &attrs {
            unsafe {
                a.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)
                    .map_err(|e| format!("MF_TRANSFORM_ASYNC_UNLOCK failed: {e}"))?;
            }
        }
        let gen: IMFMediaEventGenerator = transform
            .cast()
            .map_err(|e| format!("QI IMFMediaEventGenerator failed: {e}"))?;
        Some(gen)
    } else {
        None
    };

    // 2. Bind shared D3D11 DXGI device manager when hardware mode is requested.
    let backend = if use_d3d11 {
        let mgr = runtime
            .dxgi_manager()
            .ok_or_else(|| "D3D11 DXGI device manager unavailable".to_string())?;

        if !is_hw_enum {
            let d3d11_aware = attrs
                .as_ref()
                .and_then(|a| unsafe { a.GetUINT32(&MF_SA_D3D11_AWARE).ok() })
                .unwrap_or(0)
                != 0;
            if !d3d11_aware {
                return Err("MFT is not MF_SA_D3D11_AWARE".into());
            }
        }

        unsafe {
            transform
                .ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, mgr.as_raw() as usize)
                .map_err(|e| format!("MFT_MESSAGE_SET_D3D_MANAGER failed: {e}"))?;
        }
        DecoderBackend::HardwareD3D11(friendly_name.to_string())
    } else {
        DecoderBackend::Software(friendly_name.to_string())
    };

    // 3. Configure low-latency decoding when requested (best-effort).
    if config.low_latency {
        if let Some(a) = &attrs {
            unsafe {
                let _ = a.SetUINT32(&MF_LOW_LATENCY, 1);
            }
        }
        if let Ok(codec_api) = transform.cast::<ICodecAPI>() {
            let val = VARIANT::from(true);
            unsafe {
                let _ = codec_api.SetValue(&CODECAPI_AVLowLatencyMode, &val);
            }
        }
    }

    // 4. Determine input & output stream IDs (default 0, 0 when E_NOTIMPL).
    let mut input_stream_id = 0u32;
    let mut output_stream_id = 0u32;
    let mut in_ids = [0u32; 1];
    let mut out_ids = [0u32; 1];
    if unsafe { transform.GetStreamIDs(&mut in_ids, &mut out_ids) }.is_ok() {
        input_stream_id = in_ids[0];
        output_stream_id = out_ids[0];
    }

    // 5. Configure input media type and negotiate initial output media type
    //    (NV12 -> IYUV -> YV12 -> RGB32).
    //
    //    Some MFTs (notably Microsoft's `HEVCVideoExtension`) accept SetInputType without
    //    `MF_MT_FRAME_SIZE`, then fail `SetOutputType` with `MF_E_ATTRIBUTENOTFOUND` until
    //    an initial `MF_MT_FRAME_SIZE` hint is set on the input type (later updated via
    //    `MF_E_TRANSFORM_STREAM_CHANGE` once real VPS/SPS headers arrive).
    let (used_size_hint, (output_format, provides_samples, output_buf_size)) =
        match set_input_media_type(transform, input_stream_id, input_subtype, false)
            .and_then(|()| select_output_media_type(transform, output_stream_id))
        {
            Ok(res) => (false, res),
            Err(_) => {
                set_input_media_type(transform, input_stream_id, input_subtype, true)?;
                (
                    true,
                    select_output_media_type(transform, output_stream_id)?,
                )
            }
        };

    // 7. Start streaming.
    unsafe {
        let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
        transform
            .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)
            .map_err(|e| format!("MFT_MESSAGE_NOTIFY_START_OF_STREAM failed: {e}"))?;
    }

    let dimensions_known = !used_size_hint && output_format.display_dimensions().is_some();

    Ok(ActiveMft {
        transform: transform.clone(),
        event_gen,
        backend,
        input_stream_id,
        output_stream_id,
        provides_samples,
        output_buf_size,
        output_format,
        dimensions_known,
        reusable_out_sample: None,
        pending_need_input: 0,
    })
}

fn set_input_media_type(
    transform: &IMFTransform,
    input_stream_id: u32,
    input_subtype: GUID,
    with_size_hint: bool,
) -> Result<(), String> {
    let in_type = unsafe {
        MFCreateMediaType().map_err(|e| format!("MFCreateMediaType (input) failed: {e}"))?
    };
    unsafe {
        in_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
            .map_err(|e| format!("SetGUID(MF_MT_MAJOR_TYPE) failed: {e}"))?;
        in_type
            .SetGUID(&MF_MT_SUBTYPE, &input_subtype)
            .map_err(|e| format!("SetGUID(MF_MT_SUBTYPE) failed: {e}"))?;
        in_type
            .SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)
            .map_err(|e| format!("SetUINT32(MF_MT_INTERLACE_MODE) failed: {e}"))?;
        if with_size_hint {
            let _ = in_type.SetUINT64(&MF_MT_FRAME_SIZE, (1920u64 << 32) | 1080u64);
            let _ = in_type.SetUINT64(&MF_MT_FRAME_RATE, (30u64 << 32) | 1u64);
            let _ = in_type.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1u64 << 32) | 1u64);
        }
        transform
            .SetInputType(input_stream_id, &in_type, 0)
            .map_err(|e| format!("SetInputType failed: {e}"))?;
    }

    Ok(())
}

fn select_output_media_type(
    transform: &IMFTransform,
    output_stream_id: u32,
) -> Result<(OutputFormat, bool, u32), String> {
    let mut best: Option<(u8, OutputPixelFormat, IMFMediaType)> = None;

    for idx in 0..64u32 {
        let avail = match unsafe { transform.GetOutputAvailableType(output_stream_id, idx) } {
            Ok(mt) => mt,
            Err(e) if e.code() == MF_E_NO_MORE_TYPES => break,
            Err(_) => break,
        };

        let subtype = match unsafe { avail.GetGUID(&MF_MT_SUBTYPE) } {
            Ok(g) => g,
            Err(_) => continue,
        };

        if let Some((pix_fmt, rank)) = OutputPixelFormat::from_subtype(&subtype) {
            let is_better = match &best {
                Some((best_rank, _, _)) => rank < *best_rank,
                None => true,
            };
            if is_better {
                best = Some((rank, pix_fmt, avail));
                if rank == 0 {
                    break; // NV12 is our top preference.
                }
            }
        }
    }

    let (_, pix_fmt, chosen) = best
        .ok_or_else(|| "no supported output media type (NV12/IYUV/YV12/RGB32) offered".to_string())?;

    unsafe {
        transform
            .SetOutputType(output_stream_id, &chosen, 0)
            .map_err(|e| format!("SetOutputType failed: {e}"))?;
    }

    let current = unsafe { transform.GetOutputCurrentType(output_stream_id) }.unwrap_or(chosen);
    let output_format = OutputFormat::parse(&current, pix_fmt);

    let stream_info = unsafe {
        transform
            .GetOutputStreamInfo(output_stream_id)
            .map_err(|e| format!("GetOutputStreamInfo failed: {e}"))?
    };

    let provides_flags = (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32)
        | (MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32);
    let provides_samples = (stream_info.dwFlags & provides_flags) != 0;

    Ok((output_format, provides_samples, stream_info.cbSize))
}

fn renegotiate_output(active: &mut ActiveMft) -> Result<(), MftError> {
    active.reusable_out_sample = None;
    let (fmt, provides_samples, buf_size) =
        select_output_media_type(&active.transform, active.output_stream_id)
            .map_err(MftError::Windows)?;
    active.output_format = fmt;
    active.dimensions_known = fmt.display_dimensions().is_some();
    active.provides_samples = provides_samples;
    active.output_buf_size = buf_size;
    Ok(())
}

/// Scans an Annex-B bitstream and extracts parameter-set NALUs (H.264 SPS/PPS or H.265 VPS/SPS/PPS)
/// so runtime hardware-to-software fallback can seamlessly re-initialize the software decoder.
fn extract_param_sets(codec: VideoCodec, annex_b: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let len = annex_b.len();

    while i < len {
        // Locate next start code (00 00 01 or 00 00 00 01).
        let (sc_start, sc_len) = find_start_code(annex_b, i)?;
        let nalu_start = sc_start + sc_len;
        if nalu_start >= len {
            break;
        }
        let nalu_end = find_start_code(annex_b, nalu_start)
            .map(|(next_sc, _)| next_sc)
            .unwrap_or(len);

        let header = annex_b[nalu_start];
        let is_param_set = match codec {
            VideoCodec::H264 => {
                let nal_type = header & 0x1F;
                nal_type == 7 || nal_type == 8
            }
            VideoCodec::H265 => {
                let nal_type = (header >> 1) & 0x3F;
                nal_type == 32 || nal_type == 33 || nal_type == 34
            }
        };

        if is_param_set {
            out.extend_from_slice(&annex_b[sc_start..nalu_end]);
        }
        i = nalu_end;
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, 4));
            }
        }
        i += 1;
    }
    None
}
