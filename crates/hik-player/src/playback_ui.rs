//! Single-channel playback engine, interactive zoomable/draggable timeline with
//! auto-snap to recordings, date/calendar picker, and MP4/PS clip downloader.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, ColorImage, FontId, Key, Pos2, Rect, RichText, Rounding, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use hik_mft::{DecodedFrame, DecoderBackend, DecoderConfig, MftDecoder, VideoCodec};
use hik_rs::{
    next_segment_after, snap_playback_time, AudioCodec, BoundedAudioQueue, Codec, DownloadFormat,
    DownloadProgress, DownloadStats, HikTime, NvrSession, RecordSegment, RecordTimeSpan,
    StreamCancelHandle,
};

use crate::audio_out::AudioSlotTarget;
use crate::decoder_pool::{FrameSlot, RepaintCallback};
use crate::state::NvrEntry;

/// Dedicated pseudo slot index used when routing playback audio into [`crate::audio_out::AudioPlayer`].
pub const PLAYBACK_AUDIO_SLOT_IDX: usize = 999;

const MIN_TIMELINE_SPAN_SECS: f64 = 300.0; // 5 minutes max zoom-in
const MAX_TIMELINE_SPAN_SECS: f64 = 86_400.0; // full 24-hour day

// Palette matching app.rs
const BG_CANVAS: Color32 = Color32::from_rgb(13, 16, 21);
const BG_PANEL: Color32 = Color32::from_rgb(19, 24, 34);
const BG_CARD: Color32 = Color32::from_rgb(26, 32, 44);
const BG_TILE: Color32 = Color32::from_rgb(11, 14, 20);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(40, 50, 66);
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);
const ACCENT_BLUE_DIM: Color32 = Color32::from_rgb(37, 99, 235);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
const COLOR_REC: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_REC_DIM: Color32 = Color32::from_rgb(22, 163, 74);
const COLOR_CLIP: Color32 = Color32::from_rgb(245, 158, 11);
const COLOR_PLAYHEAD: Color32 = Color32::from_rgb(248, 113, 113);
const COLOR_ERR: Color32 = Color32::from_rgb(248, 113, 113);
const COLOR_HW: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_SW: Color32 = Color32::from_rgb(234, 179, 8);

/// Speed presets supported in single-channel playback.
pub const PLAYBACK_SPEEDS: &[(u32, &str)] = &[(50, "0.5x"), (100, "1x"), (200, "2x"), (400, "4x")];

/// Selected channel target for single-channel playback.
#[derive(Clone)]
pub struct PlaybackTarget {
    pub nvr_id: String,
    pub nvr_name: String,
    pub channel: u32,
    pub display_index: u32,
    pub label: String,
    pub session: NvrSession,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaybackRunState {
    Idle,
    Connecting,
    Playing,
    Paused,
    Ended,
    Error(String),
}

#[derive(Debug, Clone)]
pub struct PlaybackStatus {
    pub state: PlaybackRunState,
    pub current_time: Option<HikTime>,
    pub codec: Option<Codec>,
    pub audio_codec: Option<AudioCodec>,
    pub width: u32,
    pub height: u32,
    pub backend: Option<DecoderBackend>,
    pub frames_decoded: u64,
    pub generation: u64,
}

impl Default for PlaybackStatus {
    fn default() -> Self {
        Self {
            state: PlaybackRunState::Idle,
            current_time: None,
            codec: None,
            audio_codec: None,
            width: 0,
            height: 0,
            backend: None,
            frames_decoded: 0,
            generation: 0,
        }
    }
}

/// Pure timeline viewport math (zoom, pan, pixel <-> seconds conversion, adaptive ticks).
#[derive(Debug, Clone)]
pub struct TimelineView {
    pub view_start_sec: f64,
    pub view_span_sec: f64,
    pub dragging_playhead: bool,
    pub drag_raw_sec: Option<f64>,
    pub drag_snapped_sec: Option<f64>,
    pub panning: bool,
    pub pan_last_x: f32,
}

impl Default for TimelineView {
    fn default() -> Self {
        Self {
            view_start_sec: 0.0,
            view_span_sec: MAX_TIMELINE_SPAN_SECS,
            dragging_playhead: false,
            drag_raw_sec: None,
            drag_snapped_sec: None,
            panning: false,
            pan_last_x: 0.0,
        }
    }
}

impl TimelineView {
    pub fn reset_full_day(&mut self) {
        self.view_start_sec = 0.0;
        self.view_span_sec = MAX_TIMELINE_SPAN_SECS;
    }

    pub fn view_end_sec(&self) -> f64 {
        (self.view_start_sec + self.view_span_sec).min(MAX_TIMELINE_SPAN_SECS)
    }

    /// Zoom viewport around `anchor_sec` by `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn zoom_around(&mut self, factor: f64, anchor_sec: f64) {
        let old_span = self.view_span_sec.max(MIN_TIMELINE_SPAN_SECS);
        let new_span = (old_span * factor).clamp(MIN_TIMELINE_SPAN_SECS, MAX_TIMELINE_SPAN_SECS);
        let frac = ((anchor_sec - self.view_start_sec) / old_span).clamp(0.0, 1.0);
        let new_start = (anchor_sec - frac * new_span)
            .clamp(0.0, (MAX_TIMELINE_SPAN_SECS - new_span).max(0.0));
        self.view_span_sec = new_span;
        self.view_start_sec = new_start;
    }

    /// Pan viewport horizontally by `delta_sec` seconds.
    pub fn pan_by_secs(&mut self, delta_sec: f64) {
        let max_start = (MAX_TIMELINE_SPAN_SECS - self.view_span_sec).max(0.0);
        self.view_start_sec = (self.view_start_sec + delta_sec).clamp(0.0, max_start);
    }

    /// Keep `sec` inside the visible window when playing zoomed-in.
    pub fn ensure_visible(&mut self, sec: f64) {
        if self.view_span_sec >= MAX_TIMELINE_SPAN_SECS - 1.0 {
            return;
        }
        let margin = self.view_span_sec * 0.1;
        if sec < self.view_start_sec + margin || sec > self.view_end_sec() - margin {
            let max_start = (MAX_TIMELINE_SPAN_SECS - self.view_span_sec).max(0.0);
            self.view_start_sec = (sec - self.view_span_sec * 0.25).clamp(0.0, max_start);
        }
    }

    pub fn time_to_x(&self, sec: f64, rect: Rect) -> f32 {
        let frac = (sec - self.view_start_sec) / self.view_span_sec.max(1.0);
        rect.min.x + (frac as f32) * rect.width()
    }

    pub fn x_to_time(&self, x: f32, rect: Rect) -> f64 {
        if rect.width() <= 0.0 {
            return self.view_start_sec;
        }
        let frac = ((x - rect.min.x) / rect.width()).clamp(0.0, 1.0) as f64;
        (self.view_start_sec + frac * self.view_span_sec).clamp(0.0, 86_399.0)
    }

    /// Adaptive ruler tick spacing in seconds for the current viewport and width.
    pub fn tick_step_secs(&self, width_px: f32) -> u32 {
        let target_ticks = (width_px / 76.0).clamp(4.0, 24.0) as f64;
        let raw_step = self.view_span_sec / target_ticks;
        const CANDIDATES: &[u32] = &[
            30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 10_800, 14_400,
        ];
        for &c in CANDIDATES {
            if f64::from(c) >= raw_step {
                return c;
            }
        }
        14_400
    }

    pub fn zoom_label(&self) -> String {
        let mins = (self.view_span_sec / 60.0).round() as u32;
        if mins >= 60 {
            let hrs = self.view_span_sec / 3600.0;
            if (hrs - hrs.round()).abs() < 0.05 {
                format!("{}h", hrs.round() as u32)
            } else {
                format!("{hrs:.1}h")
            }
        } else {
            format!("{mins}m")
        }
    }
}

/// Single-channel background playback stream + MFT video decoder + PTS pacer.
struct PlaybackEngine {
    frame_slot: Arc<Mutex<FrameSlot>>,
    status: Arc<Mutex<PlaybackStatus>>,
    audio_queue: Arc<BoundedAudioQueue>,
    paused: Arc<AtomicBool>,
    speed_x100: Arc<AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    cancel_handle: Arc<Mutex<Option<StreamCancelHandle>>>,
    generation: AtomicU64,
    worker: Option<JoinHandle<()>>,
}

impl PlaybackEngine {
    fn new() -> Self {
        let audio_queue = Arc::new(BoundedAudioQueue::new(64, 0));
        Self {
            frame_slot: Arc::new(Mutex::new(FrameSlot::default())),
            status: Arc::new(Mutex::new(PlaybackStatus::default())),
            audio_queue,
            paused: Arc::new(AtomicBool::new(false)),
            speed_x100: Arc::new(AtomicU32::new(100)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            generation: AtomicU64::new(0),
            worker: None,
        }
    }

    fn status(&self) -> PlaybackStatus {
        self.status
            .lock()
            .expect("playback status lock poisoned")
            .clone()
    }

    fn audio_target(&self) -> Option<AudioSlotTarget> {
        let st = self.status();
        if matches!(st.state, PlaybackRunState::Playing) && self.speed_x100.load(Ordering::Relaxed) == 100
        {
            Some(AudioSlotTarget {
                slot_idx: PLAYBACK_AUDIO_SLOT_IDX,
                generation: st.generation,
                queue: Arc::clone(&self.audio_queue),
            })
        } else {
            None
        }
    }

    fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        if paused {
            self.audio_queue.clear();
        }
        if let Ok(mut st) = self.status.lock() {
            if paused && st.state == PlaybackRunState::Playing {
                st.state = PlaybackRunState::Paused;
            } else if !paused && st.state == PlaybackRunState::Paused {
                st.state = PlaybackRunState::Playing;
            }
        }
    }

    fn speed_x100(&self) -> u32 {
        self.speed_x100.load(Ordering::Relaxed)
    }

    fn set_speed_x100(&self, speed_x100: u32) {
        let clamped = speed_x100.clamp(25, 800);
        self.speed_x100.store(clamped, Ordering::SeqCst);
        if clamped != 100 {
            self.audio_queue.clear();
        }
    }

    fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.cancel_handle.lock() {
            if let Some(ch) = guard.take() {
                ch.cancel();
            }
        }
        self.audio_queue.close();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(mut st) = self.status.lock() {
            st.state = PlaybackRunState::Idle;
        }
    }

    fn start(
        &mut self,
        session: NvrSession,
        channel: u32,
        start: HikTime,
        end: HikTime,
        decoder_cfg: DecoderConfig,
        repaint_cb: RepaintCallback,
    ) {
        self.stop();

        let gen_id = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop_flag = Arc::new(AtomicBool::new(false));
        self.paused.store(false, Ordering::SeqCst);
        self.audio_queue = Arc::new(BoundedAudioQueue::new(64, gen_id));

        if let Ok(mut st) = self.status.lock() {
            *st = PlaybackStatus {
                state: PlaybackRunState::Connecting,
                current_time: Some(start),
                generation: gen_id,
                ..Default::default()
            };
        }

        let frame_slot = Arc::clone(&self.frame_slot);
        let status = Arc::clone(&self.status);
        let audio_queue = Arc::clone(&self.audio_queue);
        let paused = Arc::clone(&self.paused);
        let speed_x100 = Arc::clone(&self.speed_x100);
        let stop_flag = Arc::clone(&self.stop_flag);
        let cancel_handle = Arc::clone(&self.cancel_handle);

        let handle = thread::Builder::new()
            .name(format!("hik-pb-ch{channel}"))
            .spawn(move || {
                run_playback_worker(
                    session,
                    channel,
                    start,
                    end,
                    decoder_cfg,
                    frame_slot,
                    status,
                    audio_queue,
                    paused,
                    speed_x100,
                    stop_flag,
                    cancel_handle,
                    repaint_cb,
                );
            })
            .expect("failed to spawn playback worker");
        self.worker = Some(handle);
    }
}

impl Drop for PlaybackEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_playback_worker(
    session: NvrSession,
    channel: u32,
    start: HikTime,
    end: HikTime,
    decoder_cfg: DecoderConfig,
    frame_slot: Arc<Mutex<FrameSlot>>,
    status: Arc<Mutex<PlaybackStatus>>,
    audio_queue: Arc<BoundedAudioQueue>,
    paused: Arc<AtomicBool>,
    speed_x100: Arc<AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    cancel_handle: Arc<Mutex<Option<StreamCancelHandle>>>,
    repaint_cb: RepaintCallback,
) {
    let mut pb = match session.open_playback_stream(channel, start, end) {
        Ok(s) => s,
        Err(e) => {
            if !stop_flag.load(Ordering::Relaxed) {
                if let Ok(mut st) = status.lock() {
                    st.state = PlaybackRunState::Error(e.to_string());
                }
                repaint_cb();
            }
            return;
        }
    };

    if stop_flag.load(Ordering::Relaxed) {
        pb.disconnect();
        return;
    }
    {
        let mut guard = cancel_handle.lock().expect("pb cancel lock poisoned");
        *guard = Some(pb.cancel_handle());
    }

    let mut decoder: Option<MftDecoder> = None;
    let mut active_codec: Option<Codec> = None;
    let mut decoded_frames: Vec<DecodedFrame> = Vec::with_capacity(4);
    let mut audio_tmp = Vec::with_capacity(16);

    let mut anchor_wall: Option<Instant> = None;
    let mut anchor_pts_100ns: i64 = 0;
    let mut last_pts_100ns: i64 = 0;
    let mut last_speed = speed_x100.load(Ordering::Relaxed);
    let mut frames_decoded: u64 = 0;

    loop {
        if stop_flag.load(Ordering::Relaxed) {
            break;
        }

        // Hold cleanly while paused (TCP flow control automatically throttles the NVR).
        if paused.load(Ordering::Relaxed) {
            audio_queue.clear();
            while paused.load(Ordering::Relaxed) && !stop_flag.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(15));
            }
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            // Reset pacing anchor on resume so playback continues smoothly without burst catch-up.
            anchor_wall = Some(Instant::now());
            anchor_pts_100ns = last_pts_100ns;
        }

        let pau = match pb.next_access_unit() {
            Ok(Some(p)) => p,
            Ok(None) => {
                if !stop_flag.load(Ordering::Relaxed) {
                    if let Ok(mut st) = status.lock() {
                        st.state = PlaybackRunState::Ended;
                    }
                    repaint_cb();
                }
                break;
            }
            Err(e) => {
                if !stop_flag.load(Ordering::Relaxed) {
                    if let Ok(mut st) = status.lock() {
                        st.state = PlaybackRunState::Error(e.to_string());
                    }
                    repaint_cb();
                }
                break;
            }
        };

        // Drain audio frames extracted alongside this video AU.
        audio_tmp.clear();
        pb.drain_audio_frames(&mut audio_tmp);
        let cur_speed = speed_x100.load(Ordering::Relaxed);
        let audio_codec = pb.audio_info().map(|a| a.codec);
        if cur_speed == 100 && !paused.load(Ordering::Relaxed) {
            for af in audio_tmp.drain(..) {
                audio_queue.push(af);
            }
        }

        // Lazily initialize MFT video decoder on first keyframe.
        if decoder.is_none() || active_codec != Some(pau.au.codec) {
            if !pau.au.is_keyframe {
                continue;
            }
            let mft_codec = match pau.au.codec {
                Codec::H264 => VideoCodec::H264,
                Codec::H265 => VideoCodec::H265,
            };
            match MftDecoder::new(mft_codec, decoder_cfg.clone()) {
                Ok(d) => {
                    let backend = d.backend().clone();
                    active_codec = Some(pau.au.codec);
                    decoder = Some(d);
                    if let Ok(mut st) = status.lock() {
                        st.codec = Some(pau.au.codec);
                        st.audio_codec = audio_codec;
                        st.backend = Some(backend);
                    }
                }
                Err(e) => {
                    if let Ok(mut st) = status.lock() {
                        st.state = PlaybackRunState::Error(format!("MFT decoder error: {e}"));
                    }
                    repaint_cb();
                    break;
                }
            }
        }

        let Some(dec) = decoder.as_mut() else {
            continue;
        };
        decoded_frames.clear();
        if let Err(_e) = dec.decode_access_unit(
            &pau.au.data,
            pau.au.pts_100ns,
            pau.au.is_keyframe,
            &mut decoded_frames,
        ) {
            continue;
        }

        for mut frame in decoded_frames.drain(..) {
            if stop_flag.load(Ordering::Relaxed) {
                dec.recycle_buffer(frame.rgba);
                break;
            }

            // Re-anchor if speed changed or on first frame.
            let spd = speed_x100.load(Ordering::Relaxed).max(25);
            if anchor_wall.is_none() || spd != last_speed {
                anchor_wall = Some(Instant::now());
                anchor_pts_100ns = frame.pts_100ns;
                last_speed = spd;
            }

            // Pace frame presentation against 100ns PTS & active speed multiplier.
            if let Some(aw) = anchor_wall {
                let delta_100ns = frame.pts_100ns.saturating_sub(anchor_pts_100ns).max(0);
                let target_secs = (delta_100ns as f64 / 10_000_000.0) / (f64::from(spd) / 100.0);
                // Guard against large timestamp jumps in recorded clips (> 3s gap -> re-anchor).
                if target_secs > 3.0 {
                    anchor_wall = Some(Instant::now());
                    anchor_pts_100ns = frame.pts_100ns;
                } else {
                    let target_dur = Duration::from_secs_f64(target_secs);
                    while aw.elapsed() < target_dur {
                        if stop_flag.load(Ordering::Relaxed)
                            || paused.load(Ordering::Relaxed)
                            || speed_x100.load(Ordering::Relaxed) != spd
                        {
                            break;
                        }
                        let rem = target_dur.saturating_sub(aw.elapsed());
                        thread::sleep(rem.min(Duration::from_millis(12)));
                    }
                }
            }

            if stop_flag.load(Ordering::Relaxed) {
                dec.recycle_buffer(frame.rgba);
                break;
            }

            last_pts_100ns = frame.pts_100ns;
            frames_decoded += 1;

            let offset_ms = (frame.pts_100ns.max(0) / 10_000) as u64;
            let media_time = start.add_secs((offset_ms / 1000) as i64);

            let (w, h) = (frame.width, frame.height);
            if let Ok(mut slot) = frame_slot.lock() {
                slot.publish_frame(w, h, frame.pts_100ns, &mut frame.rgba);
            }
            dec.recycle_buffer(frame.rgba);

            if let Ok(mut st) = status.lock() {
                st.state = if paused.load(Ordering::Relaxed) {
                    PlaybackRunState::Paused
                } else {
                    PlaybackRunState::Playing
                };
                st.current_time = Some(media_time);
                st.width = w;
                st.height = h;
                st.audio_codec = audio_codec.or(st.audio_codec);
                st.frames_decoded = frames_decoded;
            }
            repaint_cb();
        }
    }

    pb.disconnect();
    audio_queue.close();
}

// ============================================================================
// Background async queries & clip downloader events
// ============================================================================

enum PbBgEvent {
    InitDateReady {
        req_id: u64,
        device_now: Option<HikTime>,
        span: Option<RecordTimeSpan>,
    },
    DayRecordsReady {
        req_id: u64,
        date: (u32, u32, u32),
        auto_play: bool,
        result: Result<Vec<RecordSegment>, String>,
    },
    MonthDaysReady {
        req_id: u64,
        year: u32,
        month: u32,
        result: Result<Vec<u32>, String>,
    },
    DownloadProgress {
        dl_id: u64,
        progress: DownloadProgress,
    },
    DownloadFinished {
        dl_id: u64,
        path: PathBuf,
        result: Result<DownloadStats, String>,
    },
}

struct ActiveDownload {
    dl_id: u64,
    cancel: Arc<AtomicBool>,
    progress: DownloadProgress,
}

/// Complete single-channel Playback tab controller owned by [`crate::app::HikPlayerApp`].
pub struct PlaybackController {
    target: Option<PlaybackTarget>,
    engine: PlaybackEngine,

    // Selected calendar date (year, month, day) & visible calendar month (year, month)
    selected_date: (u32, u32, u32),
    cal_month: (u32, u32),
    record_span: Option<RecordTimeSpan>,
    recorded_days: HashSet<u32>,
    loading_day: bool,
    loading_month: bool,

    // Recording segments on `selected_date`
    segments: Vec<RecordSegment>,
    timeline: TimelineView,
    playhead_sec: f64,
    last_handled_end_gen: u64,

    // Clip download range (seconds of day on `selected_date`) & active task
    clip_in_sec: Option<u32>,
    clip_out_sec: Option<u32>,
    download_format: DownloadFormat,
    active_download: Option<ActiveDownload>,
    download_notice: Option<(String, bool)>,
    next_dl_id: u64,
    next_req_id: u64,
    active_day_req: u64,
    active_month_req: u64,

    // Texture upload state for single playback video canvas
    texture: Option<TextureHandle>,
    last_seq: u64,
    last_dims: (u32, u32),
    upload_scratch: Vec<u8>,

    bg_tx: Sender<PbBgEvent>,
    bg_rx: Receiver<PbBgEvent>,
    repaint_cb: RepaintCallback,
}

impl PlaybackController {
    pub fn new(repaint_cb: RepaintCallback) -> Self {
        let (bg_tx, bg_rx) = mpsc::channel();
        let today = local_today_date();
        Self {
            target: None,
            engine: PlaybackEngine::new(),
            selected_date: today,
            cal_month: (today.0, today.1),
            record_span: None,
            recorded_days: HashSet::new(),
            loading_day: false,
            loading_month: false,
            segments: Vec::new(),
            timeline: TimelineView::default(),
            playhead_sec: 0.0,
            last_handled_end_gen: 0,
            clip_in_sec: None,
            clip_out_sec: None,
            download_format: DownloadFormat::Mp4,
            active_download: None,
            download_notice: None,
            next_dl_id: 0,
            next_req_id: 0,
            active_day_req: 0,
            active_month_req: 0,
            texture: None,
            last_seq: 0,
            last_dims: (0, 0),
            upload_scratch: Vec::new(),
            bg_tx,
            bg_rx,
            repaint_cb,
        }
    }

    pub fn target(&self) -> Option<&PlaybackTarget> {
        self.target.as_ref()
    }

    pub fn audio_target(&self) -> Option<AudioSlotTarget> {
        self.engine.audio_target()
    }

    pub fn stop_playback(&mut self) {
        self.engine.stop();
        self.texture = None;
        self.last_seq = 0;
        self.last_dims = (0, 0);
    }

    pub fn stop_all(&mut self) {
        self.stop_playback();
        if let Some(dl) = self.active_download.take() {
            dl.cancel.store(true, Ordering::SeqCst);
        }
    }

    /// Select a channel for single-channel playback, querying its device date,
    /// recording span, current month's recorded days, and latest day's segments.
    pub fn select_channel(&mut self, target: PlaybackTarget, ctx: &egui::Context) {
        let same = self
            .target
            .as_ref()
            .is_some_and(|t| t.nvr_id == target.nvr_id && t.channel == target.channel);
        if same && !self.segments.is_empty() {
            return;
        }
        self.stop_playback();
        self.target = Some(target.clone());
        self.segments.clear();
        self.recorded_days.clear();
        self.record_span = None;
        self.clip_in_sec = None;
        self.clip_out_sec = None;
        self.timeline.reset_full_day();
        self.loading_day = true;
        self.loading_month = true;

        self.next_req_id += 1;
        let req_id = self.next_req_id;
        self.active_day_req = req_id;
        self.active_month_req = req_id;

        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        thread::Builder::new()
            .name("hik-pb-init".into())
            .spawn(move || {
                let device_now = target.session.device_time().ok();
                let span = target.session.record_time_span(target.channel).ok().flatten();
                let _ = tx.send(PbBgEvent::InitDateReady {
                    req_id,
                    device_now,
                    span,
                });
                repaint.request_repaint();
            })
            .expect("failed to spawn playback init thread");
    }

    fn request_day_records(&mut self, date: (u32, u32, u32), auto_play: bool, ctx: &egui::Context) {
        let Some(target) = self.target.clone() else {
            return;
        };
        self.selected_date = date;
        self.loading_day = true;
        self.segments.clear();
        self.clip_in_sec = None;
        self.clip_out_sec = None;
        self.timeline.reset_full_day();

        self.next_req_id += 1;
        let req_id = self.next_req_id;
        self.active_day_req = req_id;

        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        let start = HikTime::day_start(date.0, date.1, date.2);
        let end = HikTime::day_end(date.0, date.1, date.2);
        thread::Builder::new()
            .name("hik-pb-day".into())
            .spawn(move || {
                let res = target
                    .session
                    .find_records(target.channel, start, end)
                    .map_err(|e| e.to_string());
                let _ = tx.send(PbBgEvent::DayRecordsReady {
                    req_id,
                    date,
                    auto_play,
                    result: res,
                });
                repaint.request_repaint();
            })
            .expect("failed to spawn day search thread");
    }

    fn request_month_days(&mut self, year: u32, month: u32, ctx: &egui::Context) {
        let Some(target) = self.target.clone() else {
            return;
        };
        self.cal_month = (year, month);
        self.loading_month = true;
        self.recorded_days.clear();

        self.next_req_id += 1;
        let req_id = self.next_req_id;
        self.active_month_req = req_id;

        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        thread::Builder::new()
            .name("hik-pb-month".into())
            .spawn(move || {
                let res = target
                    .session
                    .find_recorded_days_in_month(target.channel, year, month)
                    .map_err(|e| e.to_string());
                let _ = tx.send(PbBgEvent::MonthDaysReady {
                    req_id,
                    year,
                    month,
                    result: res,
                });
                repaint.request_repaint();
            })
            .expect("failed to spawn month search thread");
    }

    /// Seek playback to `target_time` (automatically snapping to the nearest recording segment!).
    pub fn seek_to_time_snapped(&mut self, target_time: HikTime, decoder_cfg: DecoderConfig) {
        let Some(snapped) = snap_playback_time(&self.segments, target_time) else {
            return;
        };
        self.play_from_time(snapped, decoder_cfg);
    }

    fn play_from_time(&mut self, start_time: HikTime, decoder_cfg: DecoderConfig) {
        let Some(target) = self.target.clone() else {
            return;
        };
        // Find the containing (or nearest upcoming) segment's end, falling back to day end.
        let end_time = self
            .segments
            .iter()
            .find(|s| start_time >= s.start && start_time <= s.end)
            .map(|s| s.end)
            .unwrap_or_else(|| {
                HikTime::day_end(
                    self.selected_date.0,
                    self.selected_date.1,
                    self.selected_date.2,
                )
            });

        let sec = self.hik_time_to_day_secs(start_time);
        self.playhead_sec = sec;
        self.timeline.ensure_visible(sec);
        self.engine.start(
            target.session,
            target.channel,
            start_time,
            end_time,
            decoder_cfg,
            Arc::clone(&self.repaint_cb),
        );
    }

    fn start_download(&mut self, start: HikTime, end: HikTime, ctx: &egui::Context) {
        let Some(target) = self.target.clone() else {
            return;
        };
        if end <= start {
            self.download_notice = Some(("Clip end time must be after start time.".into(), true));
            return;
        }
        if let Some(prev) = self.active_download.take() {
            prev.cancel.store(true, Ordering::SeqCst);
        }

        let ext = match self.download_format {
            DownloadFormat::Mp4 => "mp4",
            DownloadFormat::RawPs => "mpg",
        };
        let fname = format!(
            "hik_CH{:02}_{:04}{:02}{:02}_{:02}{:02}{:02}_{:02}{:02}{:02}.{ext}",
            target.display_index,
            start.year,
            start.month,
            start.day,
            start.hour,
            start.minute,
            start.second,
            end.hour,
            end.minute,
            end.second,
        );
        let dir = default_downloads_dir();
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(fname);

        self.next_dl_id += 1;
        let dl_id = self.next_dl_id;
        let cancel = Arc::new(AtomicBool::new(false));
        let format = self.download_format;

        self.active_download = Some(ActiveDownload {
            dl_id,
            cancel: Arc::clone(&cancel),
            progress: DownloadProgress {
                bytes_rx: 0,
                total_bytes_hint: None,
                video_frames: 0,
                audio_frames: 0,
            },
        });
        self.download_notice = None;

        let tx = self.bg_tx.clone();
        let repaint = ctx.clone();
        thread::Builder::new()
            .name("hik-pb-download".into())
            .spawn(move || {
                let tx_prog = tx.clone();
                let rep_prog = repaint.clone();
                let res = target
                    .session
                    .download_clip(
                        target.channel,
                        start,
                        end,
                        &path,
                        format,
                        Some(&cancel),
                        |p| {
                            let _ = tx_prog.send(PbBgEvent::DownloadProgress {
                                dl_id,
                                progress: p,
                            });
                            rep_prog.request_repaint();
                        },
                    )
                    .map_err(|e| e.to_string());
                if res.is_err() {
                    let _ = std::fs::remove_file(&path);
                }
                let _ = tx.send(PbBgEvent::DownloadFinished {
                    dl_id,
                    path,
                    result: res,
                });
                repaint.request_repaint();
            })
            .expect("failed to spawn clip download thread");
    }

    fn hik_time_to_day_secs(&self, t: HikTime) -> f64 {
        let day_start =
            HikTime::day_start(self.selected_date.0, self.selected_date.1, self.selected_date.2);
        let diff = t.seconds_since(day_start);
        (diff as f64).clamp(0.0, 86_400.0)
    }

    fn day_secs_to_hik_time(&self, secs: f64) -> HikTime {
        HikTime::from_day_and_secs(
            self.selected_date.0,
            self.selected_date.1,
            self.selected_date.2,
            secs.round().clamp(0.0, 86_399.0) as u32,
        )
    }

    fn default_download_range(&self) -> Option<(HikTime, HikTime)> {
        if let (Some(i), Some(o)) = (self.clip_in_sec, self.clip_out_sec) {
            let (a, b) = if i <= o { (i, o) } else { (o, i) };
            let b = b.max(a.saturating_add(1)).min(86_399);
            return Some((
                self.day_secs_to_hik_time(f64::from(a)),
                self.day_secs_to_hik_time(f64::from(b)),
            ));
        }
        // Default to the segment containing the playhead (or nearest segment).
        let cur = self.day_secs_to_hik_time(self.playhead_sec);
        if let Some(seg) = self.segments.iter().find(|s| s.contains(cur)) {
            return Some((seg.start, seg.end));
        }
        self.segments.first().map(|s| (s.start, s.end))
    }

    fn drain_events(&mut self, ctx: &egui::Context, decoder_cfg: DecoderConfig) {
        while let Ok(ev) = self.bg_rx.try_recv() {
            match ev {
                PbBgEvent::InitDateReady {
                    req_id,
                    device_now,
                    span,
                } => {
                    if req_id != self.active_day_req {
                        continue;
                    }
                    self.record_span = span;
                    let target_day = span
                        .map(|s| (s.end.year, s.end.month, s.end.day))
                        .or_else(|| device_now.map(|t| (t.year, t.month, t.day)))
                        .unwrap_or(self.selected_date);
                    self.request_month_days(target_day.0, target_day.1, ctx);
                    self.request_day_records(target_day, true, ctx);
                }
                PbBgEvent::DayRecordsReady {
                    req_id,
                    date,
                    auto_play,
                    result,
                } => {
                    if req_id != self.active_day_req {
                        continue;
                    }
                    self.loading_day = false;
                    self.selected_date = date;
                    match result {
                        Ok(segs) => {
                            self.segments = segs;
                            if !self.segments.is_empty() {
                                self.recorded_days.insert(date.2);
                                // Auto-snap to first available recording segment on the selected date!
                                let first_start = self.segments[0].start;
                                self.playhead_sec = self.hik_time_to_day_secs(first_start);
                                if auto_play {
                                    self.play_from_time(first_start, decoder_cfg.clone());
                                }
                            } else {
                                self.stop_playback();
                            }
                        }
                        Err(err) => {
                            self.download_notice =
                                Some((format!("Record search failed: {err}"), true));
                        }
                    }
                }
                PbBgEvent::MonthDaysReady {
                    req_id,
                    year,
                    month,
                    result,
                } => {
                    if req_id != self.active_month_req {
                        continue;
                    }
                    if self.cal_month == (year, month) {
                        self.loading_month = false;
                        if let Ok(days) = result {
                            self.recorded_days = days.into_iter().collect();
                        }
                    }
                }
                PbBgEvent::DownloadProgress { dl_id, progress } => {
                    if let Some(dl) = self.active_download.as_mut() {
                        if dl.dl_id == dl_id {
                            dl.progress = progress;
                        }
                    }
                }
                PbBgEvent::DownloadFinished {
                    dl_id,
                    path,
                    result,
                } => {
                    if self
                        .active_download
                        .as_ref()
                        .is_some_and(|d| d.dl_id == dl_id)
                    {
                        self.active_download = None;
                    }
                    match result {
                        Ok(stats) => {
                            let mb = stats.bytes_written as f64 / (1024.0 * 1024.0);
                            self.download_notice = Some((
                                format!(
                                    "Saved {:.2} MB ({} frames) -> {}",
                                    mb,
                                    stats.video_frames,
                                    path.display()
                                ),
                                false,
                            ));
                        }
                        Err(err) => {
                            self.download_notice = Some((format!("Download failed: {err}"), true));
                        }
                    }
                }
            }
        }
    }

    /// Render the complete Playback workspace (left date/channel/segment sidebar,
    /// bottom interactive zoomable timeline & download bar, and central video canvas).
    pub fn render(
        &mut self,
        ctx: &egui::Context,
        nvrs: &[NvrEntry],
        sidebar_open: bool,
        show_hud: bool,
        decoder_cfg: DecoderConfig,
    ) {
        self.drain_events(ctx, decoder_cfg.clone());

        // Sync playhead from active playback engine & auto-advance to next segment on EOF.
        let status = self.engine.status();
        if !self.timeline.dragging_playhead {
            if let Some(cur_t) = status.current_time {
                if cur_t.year == self.selected_date.0
                    && cur_t.month == self.selected_date.1
                    && cur_t.day == self.selected_date.2
                {
                    let sec = self.hik_time_to_day_secs(cur_t);
                    self.playhead_sec = sec;
                    if status.state == PlaybackRunState::Playing {
                        self.timeline.ensure_visible(sec);
                    }
                }
            }
        }
        if status.state == PlaybackRunState::Ended && status.generation != self.last_handled_end_gen
        {
            self.last_handled_end_gen = status.generation;
            let cur_t = status
                .current_time
                .unwrap_or_else(|| self.day_secs_to_hik_time(self.playhead_sec));
            if let Some(next_seg) = next_segment_after(&self.segments, cur_t).cloned() {
                self.play_from_time(next_seg.start, decoder_cfg.clone());
            }
        }

        // Keyboard shortcuts for Playback mode (`Space` = play/pause, `[` / `]` = clip in/out)
        if !ctx.wants_keyboard_input() {
            let mut toggle_pause = false;
            let mut step_delta: Option<i64> = None;
            ctx.input(|i| {
                if i.key_pressed(Key::Space) {
                    toggle_pause = true;
                } else if i.key_pressed(Key::ArrowLeft) {
                    step_delta = Some(-10);
                } else if i.key_pressed(Key::ArrowRight) {
                    step_delta = Some(10);
                }
            });
            if toggle_pause {
                self.toggle_play_pause(decoder_cfg.clone());
            } else if let Some(delta) = step_delta {
                let target = self
                    .day_secs_to_hik_time((self.playhead_sec + delta as f64).clamp(0.0, 86_399.0));
                self.seek_to_time_snapped(target, decoder_cfg.clone());
            }
        }

        if sidebar_open {
            self.render_sidebar(ctx, nvrs, &decoder_cfg);
        }
        self.render_timeline_panel(ctx, &status, &decoder_cfg);
        self.render_video_canvas(ctx, &status, show_hud);
    }

    fn toggle_play_pause(&mut self, decoder_cfg: DecoderConfig) {
        let st = self.engine.status();
        match st.state {
            PlaybackRunState::Playing => self.engine.set_paused(true),
            PlaybackRunState::Paused => self.engine.set_paused(false),
            PlaybackRunState::Idle | PlaybackRunState::Ended | PlaybackRunState::Error(_) => {
                let t = self.day_secs_to_hik_time(self.playhead_sec);
                self.seek_to_time_snapped(t, decoder_cfg);
            }
            PlaybackRunState::Connecting => {}
        }
    }

    fn render_sidebar(
        &mut self,
        ctx: &egui::Context,
        nvrs: &[NvrEntry],
        decoder_cfg: &DecoderConfig,
    ) {
        let mut pick_channel: Option<PlaybackTarget> = None;
        let mut pick_date: Option<(u32, u32, u32)> = None;
        let mut pick_month: Option<(u32, u32)> = None;
        let mut seek_seg: Option<HikTime> = None;
        let mut download_seg: Option<(HikTime, HikTime)> = None;

        egui::SidePanel::left("hik_playback_sidebar")
            .resizable(true)
            .default_width(304.0)
            .min_width(280.0)
            .max_width(420.0)
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::same(10.0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                let panel_inner_w = ui.available_width();
                ui.set_max_width(panel_inner_w);

                ui.label(
                    RichText::new("Playback Control")
                        .size(15.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(6.0);

                // 1. Channel selector dropdown (single-channel playback)
                let cur_ch_label = self
                    .target
                    .as_ref()
                    .map(|t| t.label.clone())
                    .unwrap_or_else(|| "Select a channel...".into());
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Channel:").size(12.0).color(TEXT_MUTED));
                    let combo_w = (ui.available_width() - 2.0).max(120.0);
                    let combo_resp = egui::ComboBox::from_id_salt("pb_channel_combo")
                        .selected_text(&cur_ch_label)
                        .width(combo_w)
                        .truncate()
                        .show_ui(ui, |ui| {
                            for nvr in nvrs {
                                for ch in nvr.active_channels() {
                                    let lbl = if nvrs.len() > 1 {
                                        format!("{} · CH{:02}", nvr.name, ch.display_index)
                                    } else {
                                        format!("CH{:02} ({})", ch.display_index, nvr.name)
                                    };
                                    let selected = self.target.as_ref().is_some_and(|t| {
                                        t.nvr_id == nvr.id && t.channel == ch.channel
                                    });
                                    if ui.selectable_label(selected, &lbl).clicked() {
                                        pick_channel = Some(PlaybackTarget {
                                            nvr_id: nvr.id.clone(),
                                            nvr_name: nvr.name.clone(),
                                            channel: ch.channel,
                                            display_index: ch.display_index,
                                            label: lbl,
                                            session: nvr.session.clone(),
                                        });
                                    }
                                }
                            }
                        });
                    combo_resp.response.on_hover_text(&cur_ch_label);
                });

                if let Some(span) = self.record_span {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Archive: {} to {}",
                                span.begin.format_date(),
                                span.end.format_date()
                            ))
                            .size(11.0)
                            .color(TEXT_MUTED),
                        )
                        .truncate(),
                    );
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(6.0);

                // 2. Date Picker & Interactive Month Calendar
                let (sel_y, sel_m, sel_d) = self.selected_date;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui
                        .add(
                            egui::Button::new(RichText::new("<").size(12.0))
                                .fill(BG_CARD)
                                .min_size(Vec2::new(26.0, 24.0)),
                        )
                        .on_hover_text("Previous day")
                        .clicked()
                    {
                        let p = HikTime::day_start(sel_y, sel_m, sel_d).prev_day();
                        pick_date = Some((p.year, p.month, p.day));
                    }

                    ui.label(
                        RichText::new(format!("{sel_y:04}-{sel_m:02}-{sel_d:02}"))
                            .size(13.0)
                            .strong()
                            .monospace()
                            .color(TEXT_PRIMARY),
                    );

                    if ui
                        .add(
                            egui::Button::new(RichText::new(">").size(12.0))
                                .fill(BG_CARD)
                                .min_size(Vec2::new(26.0, 24.0)),
                        )
                        .on_hover_text("Next day")
                        .clicked()
                    {
                        let n = HikTime::day_start(sel_y, sel_m, sel_d).next_day();
                        pick_date = Some((n.year, n.month, n.day));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Latest").size(11.5))
                                    .fill(BG_CARD),
                            )
                            .on_hover_text("Jump to latest recorded day")
                            .clicked()
                        {
                            let latest = self
                                .record_span
                                .map(|s| (s.end.year, s.end.month, s.end.day))
                                .unwrap_or_else(local_today_date);
                            pick_date = Some(latest);
                        }
                    });
                });

                ui.add_space(6.0);

                // Month Calendar Card (explicitly sized so it never overflows the sidebar)
                let cal_inner_w = (panel_inner_w - 14.0).max(200.0);
                let cell_gap = 3.0f32;
                let cell_w = ((cal_inner_w - cell_gap * 6.0) / 7.0).floor().max(22.0);
                egui::Frame::none()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .rounding(Rounding::same(6.0))
                    .inner_margin(egui::Margin::same(6.0))
                    .show(ui, |ui| {
                        ui.set_width(cal_inner_w);
                        ui.set_max_width(cal_inner_w);
                        let (cy, cm) = self.cal_month;

                        // Month header row with exact widths so `<`, title, and `>` always fit cleanly
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().button_padding = Vec2::ZERO;
                            if ui
                                .add_sized(
                                    Vec2::new(24.0, 22.0),
                                    egui::Button::new(RichText::new("<").size(11.5)).fill(BG_PANEL),
                                )
                                .on_hover_text("Previous month")
                                .clicked()
                            {
                                let (ny, nm) = if cm == 1 { (cy - 1, 12) } else { (cy, cm - 1) };
                                pick_month = Some((ny, nm));
                            }

                            let title_w = (cal_inner_w - 24.0 * 2.0 - 8.0).max(60.0);
                            let title_text = if self.loading_month {
                                format!("{} {cy} ...", month_name(cm))
                            } else {
                                format!("{} {cy}", month_name(cm))
                            };
                            ui.add_sized(
                                Vec2::new(title_w, 22.0),
                                egui::Label::new(
                                    RichText::new(title_text)
                                        .size(12.5)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                )
                                .truncate(),
                            );

                            if ui
                                .add_sized(
                                    Vec2::new(24.0, 22.0),
                                    egui::Button::new(RichText::new(">").size(11.5)).fill(BG_PANEL),
                                )
                                .on_hover_text("Next month")
                                .clicked()
                            {
                                let (ny, nm) = if cm == 12 { (cy + 1, 1) } else { (cy, cm + 1) };
                                pick_month = Some((ny, nm));
                            }
                        });

                        ui.add_space(4.0);
                        ui.scope(|ui| {
                            ui.spacing_mut().button_padding = Vec2::new(1.0, 1.0);
                            egui::Grid::new("pb_cal_grid")
                                .min_col_width(cell_w)
                                .max_col_width(cell_w)
                                .spacing([cell_gap, cell_gap])
                                .show(ui, |ui| {
                                    for dow in ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"] {
                                        ui.add_sized(
                                            Vec2::new(cell_w, 16.0),
                                            egui::Label::new(
                                                RichText::new(dow).size(10.5).color(TEXT_MUTED),
                                            ),
                                        );
                                    }
                                    ui.end_row();

                                    let first_wd = HikTime::weekday(cy, cm, 1);
                                    let total_days = HikTime::days_in_month(cy, cm);
                                    let mut col = 0u32;
                                    for _ in 0..first_wd {
                                        ui.allocate_exact_size(
                                            Vec2::new(cell_w, 22.0),
                                            Sense::hover(),
                                        );
                                        col += 1;
                                    }
                                    for day in 1..=total_days {
                                        let is_selected = self.selected_date == (cy, cm, day);
                                        let has_rec = self.recorded_days.contains(&day);
                                        let bg = if is_selected {
                                            ACCENT_BLUE
                                        } else if has_rec {
                                            Color32::from_rgb(20, 62, 48)
                                        } else {
                                            BG_PANEL
                                        };
                                        let fg = if is_selected {
                                            Color32::WHITE
                                        } else if has_rec {
                                            COLOR_REC
                                        } else {
                                            TEXT_MUTED
                                        };
                                        let stroke = if has_rec && !is_selected {
                                            Stroke::new(1.0, COLOR_REC_DIM)
                                        } else {
                                            Stroke::NONE
                                        };
                                        let btn = egui::Button::new(
                                            RichText::new(format!("{day}"))
                                                .size(11.5)
                                                .strong()
                                                .color(fg),
                                        )
                                        .fill(bg)
                                        .stroke(stroke)
                                        .rounding(Rounding::same(4.0))
                                        .min_size(Vec2::new(cell_w, 22.0));

                                        if ui.add_sized(Vec2::new(cell_w, 22.0), btn).clicked() {
                                            pick_date = Some((cy, cm, day));
                                        }
                                        col += 1;
                                        if col == 7 {
                                            col = 0;
                                            ui.end_row();
                                        }
                                    }
                                });
                        });
                    });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Recordings ({})", self.segments.len()))
                            .size(13.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    if self.loading_day {
                        ui.spinner();
                    }
                });
                ui.add_space(4.0);

                // 3. Scrollable list of segments on the selected date (reserving scrollbar width so Save never clips)
                egui::ScrollArea::vertical()
                    .max_width(panel_inner_w)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let card_inner_w = (ui.available_width() - 28.0).max(150.0);
                        if self.segments.is_empty() && !self.loading_day {
                            ui.label(
                                RichText::new("No recordings found on this date.")
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                            );
                        }
                        let cur_t = self.day_secs_to_hik_time(self.playhead_sec);
                        for seg in &self.segments {
                            let is_active = seg.contains(cur_t);
                            let mb = seg.size_bytes as f64 / (1024.0 * 1024.0);
                            let dur = seg.duration_secs();
                            egui::Frame::none()
                                .fill(if is_active {
                                    Color32::from_rgb(26, 46, 72)
                                } else {
                                    BG_CARD
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if is_active { ACCENT_BLUE } else { BORDER_SUBTLE },
                                ))
                                .rounding(Rounding::same(5.0))
                                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                                .show(ui, |ui| {
                                    ui.set_min_width(card_inner_w);
                                    ui.set_max_width(card_inner_w);
                                    ui.horizontal(|ui| {
                                        let time_lbl = format!(
                                            "{} - {}",
                                            seg.start.format_hms(),
                                            seg.end.format_hms()
                                        );
                                        if ui
                                            .add(
                                                egui::Label::new(
                                                    RichText::new(time_lbl)
                                                        .size(11.5)
                                                        .monospace()
                                                        .strong()
                                                        .color(if is_active {
                                                            Color32::WHITE
                                                        } else {
                                                            TEXT_PRIMARY
                                                        }),
                                                )
                                                .sense(Sense::click()),
                                            )
                                            .on_hover_text("Click to play this segment")
                                            .clicked()
                                        {
                                            seek_seg = Some(seg.start);
                                        }

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Save")
                                                                .size(11.0)
                                                                .color(Color32::WHITE),
                                                        )
                                                        .fill(ACCENT_BLUE_DIM)
                                                        .rounding(Rounding::same(4.0))
                                                        .min_size(Vec2::new(42.0, 20.0)),
                                                    )
                                                    .on_hover_text("Download this entire segment")
                                                    .clicked()
                                                {
                                                    download_seg = Some((seg.start, seg.end));
                                                }
                                            },
                                        );
                                    });
                                    ui.label(
                                        RichText::new(format!("{dur}s · {mb:.1} MB"))
                                            .size(10.5)
                                            .color(TEXT_MUTED),
                                    );
                                });
                            ui.add_space(4.0);
                        }
                    });
            });

        if let Some(target) = pick_channel {
            self.select_channel(target, ctx);
        }
        if let Some((y, m)) = pick_month {
            self.request_month_days(y, m, ctx);
        }
        if let Some((y, m, d)) = pick_date {
            if (y, m) != self.cal_month {
                self.request_month_days(y, m, ctx);
            }
            self.request_day_records((y, m, d), true, ctx);
        }
        if let Some(t) = seek_seg {
            self.play_from_time(t, decoder_cfg.clone());
        }
        if let Some((s, e)) = download_seg {
            self.clip_in_sec = Some(self.hik_time_to_day_secs(s) as u32);
            self.clip_out_sec = Some(self.hik_time_to_day_secs(e) as u32);
            self.start_download(s, e, ctx);
        }
    }

    fn render_timeline_panel(
        &mut self,
        ctx: &egui::Context,
        status: &PlaybackStatus,
        decoder_cfg: &DecoderConfig,
    ) {
        let mut seek_request: Option<HikTime> = None;
        let mut download_request: Option<(HikTime, HikTime)> = None;
        let mut cancel_download = false;

        egui::TopBottomPanel::bottom("hik_playback_timeline_panel")
            .exact_height(156.0)
            .frame(
                egui::Frame::none()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(12.0, 8.0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                // Row 1: Transport controls, Speed, Playhead time (left) + Timeline Zoom controls (right)
                let row_w = ui.available_width();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let is_playing = status.state == PlaybackRunState::Playing;
                    let play_lbl = if is_playing { "Pause" } else { "Play" };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(play_lbl)
                                    .size(12.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(if is_playing { ACCENT_BLUE_DIM } else { ACCENT_BLUE })
                            .rounding(Rounding::same(5.0))
                            .min_size(Vec2::new(54.0, 26.0)),
                        )
                        .on_hover_text("Play / Pause (Space)")
                        .clicked()
                    {
                        self.toggle_play_pause(decoder_cfg.clone());
                    }

                    if ui
                        .add(
                            egui::Button::new(RichText::new("Stop").size(12.0))
                                .fill(BG_CARD)
                                .rounding(Rounding::same(5.0))
                                .min_size(Vec2::new(42.0, 26.0)),
                        )
                        .clicked()
                    {
                        self.stop_playback();
                    }

                    if ui
                        .add(
                            egui::Button::new(RichText::new("-10s").size(11.5))
                                .fill(BG_CARD)
                                .rounding(Rounding::same(5.0)),
                        )
                        .clicked()
                    {
                        let t = self
                            .day_secs_to_hik_time((self.playhead_sec - 10.0).max(0.0));
                        seek_request = Some(t);
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("+10s").size(11.5))
                                .fill(BG_CARD)
                                .rounding(Rounding::same(5.0)),
                        )
                        .clicked()
                    {
                        let t = self
                            .day_secs_to_hik_time((self.playhead_sec + 10.0).min(86_399.0));
                        seek_request = Some(t);
                    }

                    ui.separator();

                    // Speed selector buttons
                    let cur_spd = self.engine.speed_x100();
                    for &(spd, lbl) in PLAYBACK_SPEEDS {
                        let active = cur_spd == spd;
                        if ui
                            .add(
                                egui::Button::new(RichText::new(lbl).size(11.5).color(if active {
                                    Color32::WHITE
                                } else {
                                    TEXT_MUTED
                                }))
                                .fill(if active { ACCENT_BLUE_DIM } else { BG_CARD })
                                .rounding(Rounding::same(4.0)),
                            )
                            .clicked()
                        {
                            self.engine.set_speed_x100(spd);
                        }
                    }

                    ui.separator();

                    // Current playhead time display (compact HH:MM:SS on narrow viewports)
                    let display_sec = self
                        .timeline
                        .drag_snapped_sec
                        .unwrap_or(self.playhead_sec);
                    let display_time = self.day_secs_to_hik_time(display_sec);
                    let time_txt = if row_w >= 680.0 {
                        format!("{} {}", display_time.format_date(), display_time.format_hms())
                    } else {
                        display_time.format_hms()
                    };
                    ui.label(
                        RichText::new(time_txt)
                            .size(12.5)
                            .strong()
                            .monospace()
                            .color(TEXT_PRIMARY),
                    );

                    // Right-aligned Timeline Zoom controls
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Fit").size(11.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Reset timeline to full 24h day")
                            .clicked()
                        {
                            self.timeline.reset_full_day();
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Zoom +").size(11.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Zoom in around playhead (or scroll mouse wheel on timeline)")
                            .clicked()
                        {
                            self.timeline.zoom_around(0.5, self.playhead_sec);
                        }
                        ui.label(
                            RichText::new(self.timeline.zoom_label())
                                .size(11.5)
                                .monospace()
                                .color(TEXT_MUTED),
                        );
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Zoom -").size(11.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Zoom out timeline")
                            .clicked()
                        {
                            self.timeline.zoom_around(2.0, self.playhead_sec);
                        }
                    });
                });

                ui.add_space(6.0);

                // Row 2: Interactive Zoomable + Draggable + Auto-Snapping Timeline Canvas
                let avail = ui.available_rect_before_wrap();
                let track_h = 62.0f32.min(avail.height().saturating_sub_f32(34.0)).max(44.0);
                let (track_rect, resp) = ui.allocate_exact_size(
                    Vec2::new(avail.width(), track_h),
                    Sense::click_and_drag(),
                );

                // Mouse wheel over timeline zooms smoothly around cursor timestamp!
                if ui.rect_contains_pointer(track_rect) {
                    let scroll_y = ctx.input(|i| i.raw_scroll_delta.y);
                    if scroll_y.abs() > 0.1 {
                        let pointer_x = ctx
                            .input(|i| i.pointer.hover_pos())
                            .map(|p| p.x)
                            .unwrap_or_else(|| track_rect.center().x);
                        let anchor = self.timeline.x_to_time(pointer_x, track_rect);
                        let factor = if scroll_y > 0.0 { 0.72 } else { 1.38 };
                        self.timeline.zoom_around(factor, anchor);
                    }
                }

                // Right-button or middle-button drag pans the zoomed timeline viewport.
                if resp.drag_started_by(egui::PointerButton::Secondary)
                    || resp.drag_started_by(egui::PointerButton::Middle)
                {
                    self.timeline.panning = true;
                    if let Some(pos) = resp.interact_pointer_pos() {
                        self.timeline.pan_last_x = pos.x;
                    }
                }
                if self.timeline.panning {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let dx = pos.x - self.timeline.pan_last_x;
                        self.timeline.pan_last_x = pos.x;
                        if track_rect.width() > 0.0 {
                            let dsec = -(dx as f64 / track_rect.width() as f64)
                                * self.timeline.view_span_sec;
                            self.timeline.pan_by_secs(dsec);
                        }
                    }
                    if resp.drag_stopped() {
                        self.timeline.panning = false;
                    }
                }

                // Left-button drag or click scrubs playhead with live auto-snap to nearest recording!
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    self.timeline.dragging_playhead = true;
                }
                if self.timeline.dragging_playhead {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let raw_sec = self.timeline.x_to_time(pos.x, track_rect);
                        let raw_t = self.day_secs_to_hik_time(raw_sec);
                        let snapped_sec = snap_playback_time(&self.segments, raw_t)
                            .map(|st| self.hik_time_to_day_secs(st))
                            .unwrap_or(raw_sec);
                        self.timeline.drag_raw_sec = Some(raw_sec);
                        self.timeline.drag_snapped_sec = Some(snapped_sec);
                        self.playhead_sec = snapped_sec;
                    }
                    if resp.drag_stopped() {
                        self.timeline.dragging_playhead = false;
                        if let Some(snapped_sec) = self.timeline.drag_snapped_sec.take() {
                            self.timeline.drag_raw_sec = None;
                            seek_request = Some(self.day_secs_to_hik_time(snapped_sec));
                        }
                    }
                } else if resp.clicked_by(egui::PointerButton::Primary) {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let raw_sec = self.timeline.x_to_time(pos.x, track_rect);
                        let raw_t = self.day_secs_to_hik_time(raw_sec);
                        if let Some(snapped) = snap_playback_time(&self.segments, raw_t) {
                            self.playhead_sec = self.hik_time_to_day_secs(snapped);
                            seek_request = Some(snapped);
                        }
                    }
                }

                // Paint timeline track
                let painter = ui.painter_at(track_rect);
                painter.rect_filled(track_rect, Rounding::same(5.0), BG_TILE);

                let ruler_h = 20.0;
                let ruler_rect = Rect::from_min_max(
                    track_rect.min,
                    Pos2::new(track_rect.max.x, track_rect.min.y + ruler_h),
                );
                let bar_rect = Rect::from_min_max(
                    Pos2::new(track_rect.min.x, track_rect.min.y + ruler_h),
                    track_rect.max,
                );
                painter.rect_filled(ruler_rect, Rounding::ZERO, Color32::from_rgb(20, 26, 36));
                painter.line_segment(
                    [
                        Pos2::new(track_rect.min.x, ruler_rect.max.y),
                        Pos2::new(track_rect.max.x, ruler_rect.max.y),
                    ],
                    Stroke::new(1.0, BORDER_SUBTLE),
                );

                // Ruler ticks & HH:MM labels
                let step = self.timeline.tick_step_secs(track_rect.width());
                let first_tick = ((self.timeline.view_start_sec / f64::from(step)).ceil() as u32)
                    .saturating_mul(step);
                let end_sec = self.timeline.view_end_sec();
                let mut t_sec = first_tick;
                while f64::from(t_sec) <= end_sec {
                    let x = self.timeline.time_to_x(f64::from(t_sec), track_rect);
                    painter.line_segment(
                        [Pos2::new(x, ruler_rect.max.y - 5.0), Pos2::new(x, bar_rect.max.y)],
                        Stroke::new(1.0, Color32::from_rgb(30, 38, 52)),
                    );
                    let hh = (t_sec / 3600) % 24;
                    let mm = (t_sec % 3600) / 60;
                    let ss = t_sec % 60;
                    let lbl = if step < 60 {
                        format!("{hh:02}:{mm:02}:{ss:02}")
                    } else {
                        format!("{hh:02}:{mm:02}")
                    };
                    if x > track_rect.min.x + 22.0 && x < track_rect.max.x - 22.0 {
                        painter.text(
                            Pos2::new(x, ruler_rect.center().y),
                            Align2::CENTER_CENTER,
                            lbl,
                            FontId::monospace(10.0),
                            TEXT_MUTED,
                        );
                    }
                    t_sec = t_sec.saturating_add(step);
                }

                // Recording segment blocks
                let seg_top = bar_rect.min.y + 7.0;
                let seg_bot = bar_rect.max.y - 7.0;
                for seg in &self.segments {
                    let s0 = self.hik_time_to_day_secs(seg.start);
                    let s1 = self.hik_time_to_day_secs(seg.end);
                    if s1 < self.timeline.view_start_sec || s0 > end_sec {
                        continue;
                    }
                    let x0 = self.timeline.time_to_x(s0, track_rect).max(bar_rect.min.x);
                    let x1 = self
                        .timeline
                        .time_to_x(s1, track_rect)
                        .min(bar_rect.max.x)
                        .max(x0 + 2.5);
                    let r = Rect::from_min_max(Pos2::new(x0, seg_top), Pos2::new(x1, seg_bot));
                    painter.rect_filled(r, Rounding::same(2.0), COLOR_REC_DIM);
                    painter.rect_stroke(r, Rounding::same(2.0), Stroke::new(0.8, COLOR_REC));
                }

                // Selected download clip range highlight [In, Out]
                if let (Some(in_s), Some(out_s)) = (self.clip_in_sec, self.clip_out_sec) {
                    let (a, b) = if in_s <= out_s {
                        (f64::from(in_s), f64::from(out_s))
                    } else {
                        (f64::from(out_s), f64::from(in_s))
                    };
                    let x0 = self.timeline.time_to_x(a, track_rect).max(bar_rect.min.x);
                    let x1 = self
                        .timeline
                        .time_to_x(b, track_rect)
                        .min(bar_rect.max.x)
                        .max(x0 + 2.0);
                    let r = Rect::from_min_max(
                        Pos2::new(x0, bar_rect.min.y + 2.0),
                        Pos2::new(x1, bar_rect.max.y - 2.0),
                    );
                    painter.rect_filled(r, Rounding::same(2.0), Color32::from_rgba_unmultiplied(245, 158, 11, 60));
                    painter.rect_stroke(r, Rounding::same(2.0), Stroke::new(1.5, COLOR_CLIP));
                }

                // Subtle raw pointer line while dragging inside an empty gap (shows snap pull!)
                if let (Some(raw_s), Some(snap_s)) =
                    (self.timeline.drag_raw_sec, self.timeline.drag_snapped_sec)
                {
                    if (raw_s - snap_s).abs() > 2.0 {
                        let rx = self.timeline.time_to_x(raw_s, track_rect);
                        let sx = self.timeline.time_to_x(snap_s, track_rect);
                        painter.line_segment(
                            [Pos2::new(rx, bar_rect.min.y), Pos2::new(rx, bar_rect.max.y)],
                            Stroke::new(1.0, Color32::from_white_alpha(90)),
                        );
                        painter.line_segment(
                            [
                                Pos2::new(rx, bar_rect.center().y),
                                Pos2::new(sx, bar_rect.center().y),
                            ],
                            Stroke::new(1.5, COLOR_CLIP),
                        );
                    }
                }

                // Active playhead needle
                let ph_x = self.timeline.time_to_x(self.playhead_sec, track_rect);
                if ph_x >= track_rect.min.x && ph_x <= track_rect.max.x {
                    painter.line_segment(
                        [Pos2::new(ph_x, track_rect.min.y), Pos2::new(ph_x, track_rect.max.y)],
                        Stroke::new(2.0, COLOR_PLAYHEAD),
                    );
                    let head = [
                        Pos2::new(ph_x - 5.0, track_rect.min.y),
                        Pos2::new(ph_x + 5.0, track_rect.min.y),
                        Pos2::new(ph_x, track_rect.min.y + 7.0),
                    ];
                    painter.add(egui::Shape::convex_polygon(
                        head.to_vec(),
                        COLOR_PLAYHEAD,
                        Stroke::NONE,
                    ));
                }

                // Hover tooltip showing exact timestamp (and snap target if in gap)
                if let Some(hover_pos) = resp.hover_pos() {
                    let h_sec = self.timeline.x_to_time(hover_pos.x, track_rect);
                    let h_time = self.day_secs_to_hik_time(h_sec);
                    let snapped = snap_playback_time(&self.segments, h_time);
                    let tip = match snapped {
                        Some(st) if st != h_time => {
                            format!("{} -> snap {}", h_time.format_hms(), st.format_hms())
                        }
                        _ => h_time.format_hms(),
                    };
                    let galley =
                        painter.layout_no_wrap(tip, FontId::monospace(10.5), Color32::WHITE);
                    let tw = galley.size().x + 10.0;
                    let tx = (hover_pos.x - tw * 0.5)
                        .clamp(track_rect.min.x + 2.0, track_rect.max.x - tw - 2.0);
                    let tip_rect = Rect::from_min_size(
                        Pos2::new(tx, bar_rect.min.y + 2.0),
                        Vec2::new(tw, galley.size().y + 4.0),
                    );
                    painter.rect_filled(tip_rect, Rounding::same(3.0), Color32::from_black_alpha(200));
                    painter.galley(
                        Pos2::new(tip_rect.min.x + 5.0, tip_rect.min.y + 2.0),
                        galley,
                        Color32::WHITE,
                    );
                }

                painter.rect_stroke(track_rect, Rounding::same(5.0), Stroke::new(1.0, BORDER_SUBTLE));

                ui.add_space(6.0);

                // Row 3: Clip Download controls (left) + status notice / timeline hint (right)
                ui.horizontal(|ui| {
                    if let Some(dl) = &self.active_download {
                        ui.spinner();
                        let mb = dl.progress.bytes_rx as f64 / (1024.0 * 1024.0);
                        let pct_str = match dl.progress.fraction() {
                            Some(f) => format!("{:.0}% ({mb:.1} MB)", f * 100.0),
                            None => format!("{mb:.1} MB"),
                        };
                        ui.label(
                            RichText::new(format!("Downloading {pct_str}"))
                                .size(11.5)
                                .monospace()
                                .color(COLOR_CLIP),
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Cancel").size(11.5).color(COLOR_ERR),
                                )
                                .fill(BG_CARD)
                                .rounding(Rounding::same(4.0)),
                            )
                            .clicked()
                        {
                            cancel_download = true;
                        }
                    } else {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("[ In").size(11.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Set clip download start time to current playhead")
                            .clicked()
                        {
                            let s = self.playhead_sec.round().clamp(0.0, 86_399.0) as u32;
                            self.clip_in_sec = Some(s);
                            if self.clip_out_sec.is_none() {
                                self.clip_out_sec = Some((s + 60).min(86_399));
                            }
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Out ]").size(11.5))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Set clip download end time to current playhead")
                            .clicked()
                        {
                            let s = self.playhead_sec.round().clamp(0.0, 86_399.0) as u32;
                            self.clip_out_sec = Some(s);
                            if self.clip_in_sec.is_none() {
                                self.clip_in_sec = Some(s.saturating_sub(60));
                            }
                        }
                        if (self.clip_in_sec.is_some() || self.clip_out_sec.is_some())
                            && ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Clear").size(11.0).color(TEXT_MUTED),
                                    )
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                                )
                                .clicked()
                        {
                            self.clip_in_sec = None;
                            self.clip_out_sec = None;
                        }

                        let fmt_lbl = match self.download_format {
                            DownloadFormat::Mp4 => "MP4",
                            DownloadFormat::RawPs => "MPG",
                        };
                        if ui
                            .add(
                                egui::Button::new(RichText::new(fmt_lbl).size(11.0))
                                    .fill(BG_CARD)
                                    .rounding(Rounding::same(4.0)),
                            )
                            .on_hover_text("Toggle export format: MP4 (standard) / MPG (raw PS)")
                            .clicked()
                        {
                            self.download_format = match self.download_format {
                                DownloadFormat::Mp4 => DownloadFormat::RawPs,
                                DownloadFormat::RawPs => DownloadFormat::Mp4,
                            };
                        }

                        let dl_range = self.default_download_range();
                        if ui
                            .add_enabled(
                                dl_range.is_some(),
                                egui::Button::new(
                                    RichText::new("Download Clip")
                                        .size(12.0)
                                        .strong()
                                        .color(Color32::from_rgb(10, 14, 20)),
                                )
                                .fill(COLOR_CLIP)
                                .rounding(Rounding::same(5.0)),
                            )
                            .on_hover_text(
                                "Download the selected [In, Out] range (or active recording segment) as playable MP4",
                            )
                            .clicked()
                        {
                            download_request = dl_range;
                        }
                    }

                    ui.separator();

                    if let Some((msg, is_err)) = &self.download_notice {
                        ui.add(
                            egui::Label::new(
                                RichText::new(msg)
                                    .size(11.0)
                                    .color(if *is_err { COLOR_ERR } else { COLOR_REC }),
                            )
                            .truncate(),
                        )
                        .on_hover_text(msg);
                    } else {
                        ui.add(
                            egui::Label::new(
                                RichText::new(
                                    "Drag/Click: Scrub (auto-snap) · Wheel: Zoom · Right-drag: Pan · Space: Play/Pause",
                                )
                                .size(11.0)
                                .color(TEXT_MUTED),
                            )
                            .truncate(),
                        );
                    }
                });
            });

        if cancel_download {
            if let Some(dl) = self.active_download.take() {
                dl.cancel.store(true, Ordering::SeqCst);
            }
            self.download_notice = Some(("Download cancelled.".into(), false));
        }
        if let Some(t) = seek_request {
            self.play_from_time(t, decoder_cfg.clone());
        }
        if let Some((s, e)) = download_request {
            self.start_download(s, e, ctx);
        }
    }

    fn render_video_canvas(
        &mut self,
        ctx: &egui::Context,
        status: &PlaybackStatus,
        show_hud: bool,
    ) {
        // Upload newest decoded playback frame into GPU texture.
        let updated = if let Ok(mut slot) = self.engine.frame_slot.lock() {
            slot.take_frame_into(self.last_seq, &mut self.upload_scratch)
        } else {
            None
        };
        if let Some((w, h, _pts, seq)) = updated {
            let image = ColorImage::from_rgba_unmultiplied(
                [w as usize, h as usize],
                &self.upload_scratch,
            );
            if let Some(tex) = &mut self.texture {
                if self.last_dims == (w, h) {
                    tex.set(image, TextureOptions::LINEAR);
                } else {
                    *tex = ctx.load_texture("hik-playback-frame", image, TextureOptions::LINEAR);
                }
            } else {
                self.texture = Some(ctx.load_texture(
                    "hik-playback-frame",
                    image,
                    TextureOptions::LINEAR,
                ));
            }
            self.last_seq = seq;
            self.last_dims = (w, h);
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(4.0)),
            )
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                ui.advance_cursor_after_rect(rect);
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, Rounding::same(4.0), BG_TILE);

                let mut has_video = false;
                if let Some(tex) = &self.texture {
                    let (w, h) = self.last_dims;
                    if w > 0 && h > 0 {
                        let dst = letterbox_rect(rect, w as f32, h as f32);
                        painter.image(
                            tex.id(),
                            dst,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        has_video = true;
                    }
                }

                if !has_video {
                    let (title, sub, col) = if self.target.is_none() {
                        (
                            "No Channel Selected".to_string(),
                            Some("Connect an NVR and pick a channel on the left for playback.".into()),
                            TEXT_MUTED,
                        )
                    } else if self.loading_day {
                        ("Loading recordings...".to_string(), None, ACCENT_BLUE)
                    } else if self.segments.is_empty() {
                        (
                            "No Recordings on Selected Date".to_string(),
                            Some("Pick a highlighted date on the calendar to play recordings.".into()),
                            TEXT_MUTED,
                        )
                    } else {
                        match &status.state {
                            PlaybackRunState::Connecting => {
                                ("Seeking & buffering...".to_string(), None, ACCENT_BLUE)
                            }
                            PlaybackRunState::Error(e) => {
                                ("Playback Error".to_string(), Some(e.clone()), COLOR_ERR)
                            }
                            PlaybackRunState::Ended => (
                                "End of Recordings".to_string(),
                                Some("Drag the timeline or pick another date to replay.".into()),
                                TEXT_MUTED,
                            ),
                            _ => ("Ready for Playback".to_string(), None, TEXT_MUTED),
                        }
                    };
                    let center = rect.center();
                    painter.text(
                        Pos2::new(center.x, center.y - 10.0),
                        Align2::CENTER_CENTER,
                        title,
                        FontId::proportional(16.0),
                        col,
                    );
                    if let Some(detail) = sub {
                        painter.text(
                            Pos2::new(center.x, center.y + 12.0),
                            Align2::CENTER_CENTER,
                            detail,
                            FontId::proportional(12.5),
                            TEXT_MUTED,
                        );
                    }
                }

                // Clean Playback OSD overlay
                if show_hud {
                    if let Some(target) = &self.target {
                        let top_rect = Rect::from_min_max(
                            rect.min,
                            Pos2::new(rect.max.x, (rect.min.y + 26.0).min(rect.max.y)),
                        );
                        painter.rect_filled(top_rect, Rounding::ZERO, Color32::from_black_alpha(155));
                        let cy = top_rect.center().y;

                        let time_str = status
                            .current_time
                            .map(|t| t.to_string())
                            .unwrap_or_else(|| {
                                self.day_secs_to_hik_time(self.playhead_sec).to_string()
                            });
                        let state_tag = match &status.state {
                            PlaybackRunState::Playing => {
                                let spd = self.engine.speed_x100();
                                if spd == 100 {
                                    "PLAY".to_string()
                                } else {
                                    format!("PLAY {:.1}x", f32::from(spd as u16) / 100.0)
                                }
                            }
                            PlaybackRunState::Paused => "PAUSED".to_string(),
                            PlaybackRunState::Connecting => "SEEKING".to_string(),
                            PlaybackRunState::Ended => "ENDED".to_string(),
                            PlaybackRunState::Error(_) => "ERROR".to_string(),
                            PlaybackRunState::Idle => "IDLE".to_string(),
                        };

                        painter.text(
                            Pos2::new(top_rect.min.x + 8.0, cy),
                            Align2::LEFT_CENTER,
                            format!(
                                "CH{:02}  ·  {}  [{}]",
                                target.display_index, time_str, state_tag
                            ),
                            FontId::monospace(12.0),
                            Color32::WHITE,
                        );

                        let mut right_parts = Vec::new();
                        if let Some(c) = status.codec {
                            if status.width > 0 && status.height > 0 {
                                right_parts.push(format!("{c} {}×{}", status.width, status.height));
                            } else {
                                right_parts.push(format!("{c}"));
                            }
                        }
                        if let Some(ac) = status.audio_codec {
                            right_parts.push(format!("AUD {}", ac.label()));
                        }
                        if let Some(be) = &status.backend {
                            let tag = match be {
                                DecoderBackend::HardwareD3D11(_) => "HW",
                                DecoderBackend::Software(_) => "SW",
                            };
                            right_parts.push(tag.to_string());
                        }
                        if !right_parts.is_empty() {
                            let col = match &status.backend {
                                Some(DecoderBackend::HardwareD3D11(_)) => COLOR_HW,
                                Some(DecoderBackend::Software(_)) => COLOR_SW,
                                None => TEXT_MUTED,
                            };
                            painter.text(
                                Pos2::new(top_rect.max.x - 8.0, cy),
                                Align2::RIGHT_CENTER,
                                right_parts.join(" · "),
                                FontId::monospace(11.5),
                                col,
                            );
                        }
                    }
                }

                painter.rect_stroke(rect.shrink(0.5), Rounding::same(4.0), Stroke::new(1.0, BORDER_SUBTLE));
            });
    }
}

trait SaturatingSubF32 {
    fn saturating_sub_f32(self, rhs: f32) -> f32;
}
impl SaturatingSubF32 for f32 {
    fn saturating_sub_f32(self, rhs: f32) -> f32 {
        (self - rhs).max(0.0)
    }
}

fn letterbox_rect(bounds: Rect, src_w: f32, src_h: f32) -> Rect {
    if src_w <= 0.0 || src_h <= 0.0 || bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / src_w).min(bounds.height() / src_h);
    let w = src_w * scale;
    let h = src_h * scale;
    Rect::from_center_size(bounds.center(), Vec2::new(w, h))
}

fn default_downloads_dir() -> PathBuf {
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let dl = PathBuf::from(profile).join("Downloads");
        if dl.exists() {
            return dl;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let dl = PathBuf::from(home).join("Downloads");
        if dl.exists() {
            return dl;
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn local_today_date() -> (u32, u32, u32) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_796_371_200);
    let t = HikTime::from_epoch_secs(secs);
    (t.year, t.month, t.day)
}

fn month_name(month: u32) -> &'static str {
    match month {
        1 => "January",
        2 => "February",
        3 => "March",
        4 => "April",
        5 => "May",
        6 => "June",
        7 => "July",
        8 => "August",
        9 => "September",
        10 => "October",
        11 => "November",
        12 => "December",
        _ => "Month",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_zoom_anchors_cursor_and_pans_clamped() {
        let mut tv = TimelineView::default();
        let rect = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(1000.0, 60.0));
        assert_eq!(tv.zoom_label(), "24h");

        // Zoom in 4x around 12:00 (43200s -> midpoint x=500)
        let anchor = 43_200.0;
        tv.zoom_around(0.25, anchor);
        assert_eq!(tv.zoom_label(), "6h");
        let x_after = tv.time_to_x(anchor, rect);
        assert!((x_after - 500.0).abs() < 0.5, "anchor shifted to x={x_after}");

        // Pan beyond right edge -> clamps cleanly at 86400
        tv.pan_by_secs(100_000.0);
        assert!((tv.view_end_sec() - 86_400.0).abs() < 1e-6);

        // Pan beyond left edge -> clamps cleanly at 0
        tv.pan_by_secs(-100_000.0);
        assert!((tv.view_start_sec - 0.0).abs() < 1e-6);

        // Zoom in past minimum -> clamps at 5m (300s)
        tv.zoom_around(0.001, 1000.0);
        assert_eq!(tv.zoom_label(), "5m");
    }

    #[test]
    fn playback_sidebar_and_canvas_have_no_overflow_gap_or_clipped_controls() {
        use hik_rs::{MockNvrConfig, MockNvrServer, NvrConfig};

        let mut mock = MockNvrServer::start(MockNvrConfig {
            channel_count: 1,
            ..Default::default()
        })
        .expect("start mock nvr");
        let session = NvrSession::connect(NvrConfig::new(mock.addr().to_string(), "admin", "12345"))
            .expect("connect mock nvr");

        let mut pb = PlaybackController::new(Arc::new(|| {}));
        // Long 44-char Hikvision-style serial number (51 chars total) that previously overflowed ComboBox
        pb.target = Some(PlaybackTarget {
            nvr_id: "nvr-1".into(),
            nvr_name: "DS-7832N-Z2/X(B)1620200101AABB1234567890DEMO".into(),
            channel: 33,
            display_index: 1,
            label: "CH01 (DS-7832N-Z2/X(B)1620200101AABB1234567890DEMO)".into(),
            session,
        });
        pb.selected_date = (2026, 12, 4);
        pb.cal_month = (2026, 12);
        pb.record_span = Some(RecordTimeSpan {
            begin: HikTime::new(2026, 11, 20, 0, 0, 0),
            end: HikTime::new(2026, 12, 4, 15, 0, 0),
        });
        pb.recorded_days = (1..=31).collect();
        pb.segments = (0..20)
            .map(|i| RecordSegment {
                file_name: format!("ch01_{i:04}"),
                start: HikTime::new(2026, 12, 4, i, 0, 0),
                end: HikTime::new(2026, 12, 4, i, 45, 0),
                size_bytes: 512 * 1024 * 1024,
                file_type: 0,
                locked: false,
            })
            .collect();

        let cfg = DecoderConfig::default();

        for (vw, vh) in [(1360.0f32, 820.0f32), (960.0f32, 680.0f32), (920.0f32, 620.0f32)] {
            let ctx = egui::Context::default();
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(vw, vh))),
                ..Default::default()
            };

            let mut after_sidebar = Rect::NOTHING;
            let mut after_timeline = Rect::NOTHING;
            let mut last_shapes = Vec::new();

            // Run 4 frames so egui PanelState stabilizes across frames.
            for _ in 0..4 {
                let output = ctx.run(raw.clone(), |ctx| {
                    let st = pb.engine.status();
                    pb.render_sidebar(ctx, &[], &cfg);
                    after_sidebar = ctx.available_rect();
                    pb.render_timeline_panel(ctx, &st, &cfg);
                    after_timeline = ctx.available_rect();
                    pb.render_video_canvas(ctx, &st, true);
                });
                last_shapes = output.shapes;
            }

            let panel_state =
                egui::containers::panel::PanelState::load(&ctx, egui::Id::new("hik_playback_sidebar"))
                    .expect("sidebar panel state stored");

            // 1. Sidebar width must NOT expand beyond default_width (304px) — no overflow!
            assert!(
                panel_state.rect.width() <= 305.0,
                "viewport {vw}x{vh}: sidebar overflowed to width={} (rect={:?})",
                panel_state.rect.width(),
                panel_state.rect
            );

            // 2. Zero gap between sidebar panel and player/timeline!
            assert!(
                (after_sidebar.min.x - panel_state.rect.max.x).abs() <= 1.0,
                "viewport {vw}x{vh}: gap between sidebar ({}) and canvas ({})!",
                panel_state.rect.max.x,
                after_sidebar.min.x
            );
            assert!(
                (after_timeline.min.x - panel_state.rect.max.x).abs() <= 1.0,
                "viewport {vw}x{vh}: gap between sidebar and central canvas!"
            );

            // 3. Every calendar label ("Su".."Sa", "1".."31", "<", ">"), "Latest", and "Save"
            //    button (including full button padding!) must be completely inside its clip rect
            //    and clear of the sidebar right border & scrollbar!
            let mut saw_sat = false;
            let mut saw_day31 = false;
            let mut saw_save = false;
            let mut saw_latest = false;
            let mut gt_buttons_in_sidebar = 0usize;
            let mut row1_time_max_x = 0.0f32;
            let mut row1_zoom_min_x = f32::INFINITY;
            let timeline_top_y = after_timeline.max.y;

            #[allow(clippy::too_many_arguments)]
            fn visit_shape(
                shape: &egui::Shape,
                clip: Rect,
                sidebar_max_x: f32,
                timeline_top_y: f32,
                saw_sat: &mut bool,
                saw_day31: &mut bool,
                saw_save: &mut bool,
                saw_latest: &mut bool,
                gt_buttons_in_sidebar: &mut usize,
                row1_time_max_x: &mut f32,
                row1_zoom_min_x: &mut f32,
            ) {
                match shape {
                    egui::Shape::Text(ts) => {
                        let txt = ts.galley.text();
                        let b = ts.visual_bounding_rect();
                        if b.min.x < sidebar_max_x {
                            if txt == "Sa" {
                                *saw_sat = true;
                                assert!(
                                    b.max.x <= clip.max.x && b.max.x <= sidebar_max_x - 14.0,
                                    "Calendar 'Sa' clipped: text={b:?}, clip={clip:?}, sidebar_max_x={sidebar_max_x}"
                                );
                            } else if txt == "31" {
                                *saw_day31 = true;
                                assert!(
                                    b.max.x <= clip.max.x && b.max.x <= sidebar_max_x - 14.0,
                                    "Calendar '31' clipped: text={b:?}, clip={clip:?}, sidebar_max_x={sidebar_max_x}"
                                );
                            } else if txt == ">" {
                                *gt_buttons_in_sidebar += 1;
                                assert!(
                                    b.center().x + 12.0 <= clip.max.x
                                        && b.center().x + 12.0 <= sidebar_max_x - 10.0,
                                    "'>' button clipped: text={b:?}, clip={clip:?}, sidebar_max_x={sidebar_max_x}"
                                );
                            } else if txt == "Latest" {
                                *saw_latest = true;
                                assert!(
                                    b.max.x + 4.0 <= clip.max.x
                                        && b.max.x + 4.0 <= sidebar_max_x - 8.0,
                                    "'Latest' button clipped: text={b:?}, clip={clip:?}, sidebar_max_x={sidebar_max_x}"
                                );
                            } else if txt == "Save" {
                                *saw_save = true;
                                // Save button is 42px wide, centered around text -> check full button right edge
                                let btn_right = b.center().x + 21.0;
                                assert!(
                                    btn_right <= clip.max.x && btn_right <= sidebar_max_x - 10.0,
                                    "'Save' button clipped or touching edge: text={b:?}, btn_right={btn_right}, clip={clip:?}, sidebar_max_x={sidebar_max_x}"
                                );
                            }
                        } else if b.min.y >= timeline_top_y && b.min.y <= timeline_top_y + 36.0 {
                            // Timeline panel Row 1 collision check
                            if txt.contains(':') && (txt.contains("00:00:00") || txt.contains("2026-12-04")) {
                                *row1_time_max_x = row1_time_max_x.max(b.max.x);
                            } else if txt == "Zoom -" {
                                *row1_zoom_min_x = row1_zoom_min_x.min(b.min.x);
                            }
                        }
                    }
                    egui::Shape::Vec(v) => {
                        for s in v {
                            visit_shape(
                                s,
                                clip,
                                sidebar_max_x,
                                timeline_top_y,
                                saw_sat,
                                saw_day31,
                                saw_save,
                                saw_latest,
                                gt_buttons_in_sidebar,
                                row1_time_max_x,
                                row1_zoom_min_x,
                            );
                        }
                    }
                    _ => {}
                }
            }
            for cs in &last_shapes {
                visit_shape(
                    &cs.shape,
                    cs.clip_rect,
                    panel_state.rect.max.x,
                    timeline_top_y,
                    &mut saw_sat,
                    &mut saw_day31,
                    &mut saw_save,
                    &mut saw_latest,
                    &mut gt_buttons_in_sidebar,
                    &mut row1_time_max_x,
                    &mut row1_zoom_min_x,
                );
            }
            assert!(saw_sat, "viewport {vw}x{vh}: expected calendar 'Sa' column to be rendered");
            assert!(saw_day31, "viewport {vw}x{vh}: expected calendar day '31' to be rendered");
            assert!(saw_latest, "viewport {vw}x{vh}: expected 'Latest' button to be rendered");
            assert!(
                gt_buttons_in_sidebar >= 2,
                "viewport {vw}x{vh}: expected both day '>' and month '>' buttons inside sidebar, got {gt_buttons_in_sidebar}"
            );
            assert!(saw_save, "viewport {vw}x{vh}: expected segment 'Save' button to be rendered");
            assert!(
                row1_time_max_x > 0.0 && row1_time_max_x < row1_zoom_min_x,
                "viewport {vw}x{vh}: timeline Row 1 timestamp ({row1_time_max_x}) collided with Zoom - ({row1_zoom_min_x})!"
            );
        }

        mock.stop();
    }
}
