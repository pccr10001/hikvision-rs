//! 16-channel simultaneous sub-stream preview engine.
//!
//! Coordinates up to [`MAX_PREVIEW_SLOTS`] (16) concurrent channel workers,
//! bounded drop-to-keyframe [`AccessUnit`] queues, staggered connection pacing
//! ([`ConnectionPacer`]), diff-based slot reconciliation ([`PreviewManager`]),
//! and per-slot live telemetry ([`SlotTelemetry`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::audio::{AudioCodec, AudioFrame};
use crate::client::StreamType;
use crate::rtp::{AccessUnit, Codec};
use crate::session::{NvrSession, StreamCancelHandle};
use crate::Error;

/// Maximum number of concurrent preview slots managed by [`PreviewManager`].
pub const MAX_PREVIEW_SLOTS: usize = 16;

/// Multi-view grid layout presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridLayout {
    Grid1x1,
    Grid2x2,
    Grid3x3,
    #[default]
    Grid4x4,
}

impl GridLayout {
    pub const fn rows(self) -> usize {
        match self {
            GridLayout::Grid1x1 => 1,
            GridLayout::Grid2x2 => 2,
            GridLayout::Grid3x3 => 3,
            GridLayout::Grid4x4 => 4,
        }
    }

    pub const fn cols(self) -> usize {
        self.rows()
    }

    pub const fn capacity(self) -> usize {
        self.rows() * self.cols()
    }

    pub const fn label(self) -> &'static str {
        match self {
            GridLayout::Grid1x1 => "1x1",
            GridLayout::Grid2x2 => "2x2",
            GridLayout::Grid3x3 => "3x3",
            GridLayout::Grid4x4 => "4x4",
        }
    }

    pub const fn all() -> [GridLayout; 4] {
        [
            GridLayout::Grid1x1,
            GridLayout::Grid2x2,
            GridLayout::Grid3x3,
            GridLayout::Grid4x4,
        ]
    }
}

impl std::fmt::Display for GridLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Policy deciding whether a layout subscribes to sub-streams or main-streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StreamPolicy {
    SubOnly,
    MainOnly,
    #[default]
    AutoByLayout,
}

impl StreamPolicy {
    pub const fn resolve(self, layout: GridLayout) -> StreamType {
        match self {
            StreamPolicy::SubOnly => StreamType::Sub,
            StreamPolicy::MainOnly => StreamType::Main,
            StreamPolicy::AutoByLayout => match layout {
                GridLayout::Grid1x1 => StreamType::Main,
                GridLayout::Grid2x2 | GridLayout::Grid3x3 | GridLayout::Grid4x4 => StreamType::Sub,
            },
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            StreamPolicy::SubOnly => "Sub Only",
            StreamPolicy::MainOnly => "Main Only",
            StreamPolicy::AutoByLayout => "Auto (1x1 Main)",
        }
    }
}

impl std::fmt::Display for StreamPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Unique identity of a channel stream subscription.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChannelKey {
    pub nvr_id: String,
    pub channel: u32,
    pub stream_type: StreamType,
}

/// Desired configuration for one preview grid slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotSpec {
    pub key: ChannelKey,
    pub label: String,
    pub codec_hint: Option<Codec>,
}

/// Lifecycle state of a preview slot.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SlotState {
    #[default]
    Empty,
    Connecting,
    Buffering,
    Streaming,
    Reconnecting {
        attempt: u32,
        next_retry_ms: u64,
    },
    Error(String),
}

/// Live telemetry snapshot for a preview slot.
#[derive(Debug, Clone, Default)]
pub struct SlotTelemetry {
    pub state: SlotState,
    pub codec: Option<Codec>,
    pub audio_codec: Option<AudioCodec>,
    pub stream_type: StreamType,
    pub packets_rx: u64,
    pub audio_packets_rx: u64,
    pub bytes_rx: u64,
    pub access_units_rx: u64,
    pub keyframes_rx: u64,
    pub dropped_aus: u64,
    /// Number of successful stream recoveries after an unexpected drop on this slot.
    pub reconnect_count: u64,
    pub bitrate_kbps: f32,
    pub input_fps: f32,
    pub last_error: Option<String>,
}

/// Lifecycle events emitted by [`PreviewManager`] slot workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewEvent {
    SlotConnected {
        slot: usize,
        key: ChannelKey,
        codec: Codec,
    },
    SlotDisconnected {
        slot: usize,
        key: ChannelKey,
        reason: String,
    },
    SlotReconnecting {
        slot: usize,
        key: ChannelKey,
        attempt: u32,
        next_retry_ms: u64,
        reason: String,
    },
    SlotReconnected {
        slot: usize,
        key: ChannelKey,
        reconnect_count: u64,
    },
    /// Terminal error (e.g. authentication failure, explicit session disconnect,
    /// or `max_reconnect_attempts` exhausted). The worker stops retrying.
    SlotError {
        slot: usize,
        key: ChannelKey,
        reason: String,
    },
}

/// Observer callback type for [`PreviewManager`] slot lifecycle events.
pub type PreviewEventCallback = Arc<dyn Fn(PreviewEvent) + Send + Sync>;

/// Tuning parameters for [`PreviewManager`].
#[derive(Debug, Clone)]
pub struct PreviewConfig {
    pub max_slots: usize,
    pub au_queue_capacity: usize,
    pub dial_stagger: Duration,
    pub max_concurrent_dials: usize,
    pub backoff_initial: Duration,
    pub backoff_max: Duration,
    /// Maximum consecutive reconnect attempts before transitioning a slot into
    /// [`SlotState::Error`] and stopping retries. `None` retries transient
    /// network/stream failures indefinitely (authentication failures and
    /// explicit session disconnects always stop immediately).
    pub max_reconnect_attempts: Option<u32>,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        PreviewConfig {
            max_slots: MAX_PREVIEW_SLOTS,
            // Real Hikvision main streams (200-600 KB IDR keyframes with 4s/100-frame GOPs)
            // routinely burst 8-15 frames in 10-30ms right after each keyframe; a 32-frame
            // queue (~1.2s at 25fps) absorbs bursts without triggering false GOP drops.
            au_queue_capacity: 32,
            dial_stagger: Duration::from_millis(35),
            max_concurrent_dials: 4,
            backoff_initial: Duration::from_secs(1),
            backoff_max: Duration::from_secs(15),
            max_reconnect_attempts: None,
        }
    }
}

struct QueueState {
    buf: VecDeque<AccessUnit>,
    closed: bool,
    awaiting_keyframe: bool,
    reconnect_epoch: u64,
}

/// Bounded ring-buffer queue of [`AccessUnit`]s with drop-to-keyframe backpressure.
///
/// When a decoder falls behind and the queue is full:
/// * Incoming keyframes flush stale buffered AUs and resume cleanly at the new IDR.
/// * Incoming non-keyframes are dropped and set `awaiting_keyframe = true` so
///   subsequent P-frames are skipped until the next keyframe arrives, avoiding
///   corrupted reference-frame artifacts.
pub struct BoundedAuQueue {
    capacity: usize,
    generation: u64,
    state: Mutex<QueueState>,
    not_empty: Condvar,
}

impl BoundedAuQueue {
    pub fn new(capacity: usize, generation: u64) -> Self {
        let cap = capacity.max(1);
        BoundedAuQueue {
            capacity: cap,
            generation,
            state: Mutex::new(QueueState {
                buf: VecDeque::with_capacity(cap),
                closed: false,
                awaiting_keyframe: false,
                reconnect_epoch: 0,
            }),
            not_empty: Condvar::new(),
        }
    }

    /// Clear stale buffered frames after a mid-stream disconnect, force the next
    /// emitted frame to be an IDR/IRAP keyframe, and bump [`Self::reconnect_epoch`]
    /// so downstream decoders can flush reference pictures cleanly.
    pub fn reset_for_reconnect(&self) -> u64 {
        let mut st = self.state.lock().expect("BoundedAuQueue lock poisoned");
        st.buf.clear();
        st.awaiting_keyframe = true;
        st.reconnect_epoch = st.reconnect_epoch.saturating_add(1);
        st.reconnect_epoch
    }

    /// Current stream discontinuity / reconnect epoch counter (starts at `0`,
    /// incremented on each mid-stream reconnect).
    pub fn reconnect_epoch(&self) -> u64 {
        self.state
            .lock()
            .expect("BoundedAuQueue lock poisoned")
            .reconnect_epoch
    }

    /// Enqueue an access unit with drop-to-keyframe backpressure.
    /// Returns the number of dropped access units (either stale queued frames or
    /// the incoming frame itself).
    pub fn push(&self, au: AccessUnit) -> u64 {
        let mut st = self.state.lock().expect("BoundedAuQueue lock poisoned");
        if st.closed {
            return 0;
        }

        if st.awaiting_keyframe {
            if au.is_keyframe {
                let dropped = st.buf.len() as u64;
                st.buf.clear();
                st.awaiting_keyframe = false;
                st.buf.push_back(au);
                self.not_empty.notify_one();
                return dropped;
            } else {
                return 1;
            }
        }

        if st.buf.len() >= self.capacity {
            if au.is_keyframe {
                let dropped = st.buf.len() as u64;
                st.buf.clear();
                st.awaiting_keyframe = false;
                st.buf.push_back(au);
                self.not_empty.notify_one();
                return dropped;
            }
            // If a newer keyframe is already queued inside `st.buf`, discard only the
            // obsolete frames ahead of it so decoding advances cleanly without entering
            // `awaiting_keyframe` and losing an entire multi-second GOP.
            if let Some(kf_pos) = st.buf.iter().rposition(|f| f.is_keyframe) {
                if kf_pos > 0 {
                    st.buf.drain(..kf_pos);
                    st.buf.push_back(au);
                    self.not_empty.notify_one();
                    return kf_pos as u64;
                }
            }
            st.awaiting_keyframe = true;
            return 1;
        }

        st.buf.push_back(au);
        self.not_empty.notify_one();
        0
    }

    /// Wait up to `timeout` for the next access unit. Returns `None` on timeout
    /// or when the queue is closed and drained.
    pub fn pop_timeout(&self, timeout: Duration) -> Option<AccessUnit> {
        self.pop_with_epoch_timeout(timeout).map(|(au, _)| au)
    }

    /// Wait up to `timeout` for the next access unit together with the queue's
    /// current [`Self::reconnect_epoch`]. When the epoch increases compared to
    /// the previous frame, downstream decoders should flush reference frames
    /// and resynchronize on the incoming keyframe.
    pub fn pop_with_epoch_timeout(&self, timeout: Duration) -> Option<(AccessUnit, u64)> {
        let mut st = self.state.lock().expect("BoundedAuQueue lock poisoned");
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(au) = st.buf.pop_front() {
                return Some((au, st.reconnect_epoch));
            }
            if st.closed {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let wait = deadline - now;
            let (guard, res) = self
                .not_empty
                .wait_timeout(st, wait)
                .expect("BoundedAuQueue condvar poisoned");
            st = guard;
            if res.timed_out() && st.buf.is_empty() {
                return None;
            }
        }
    }

    /// Close the queue and wake all waiting consumers immediately.
    pub fn close(&self) {
        let mut st = self.state.lock().expect("BoundedAuQueue lock poisoned");
        st.closed = true;
        self.not_empty.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.state
            .lock()
            .expect("BoundedAuQueue lock poisoned")
            .closed
    }

    pub fn len(&self) -> usize {
        self.state
            .lock()
            .expect("BoundedAuQueue lock poisoned")
            .buf
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn awaiting_keyframe(&self) -> bool {
        self.state
            .lock()
            .expect("BoundedAuQueue lock poisoned")
            .awaiting_keyframe
    }
}

struct AudioQueueState {
    buf: VecDeque<AudioFrame>,
    closed: bool,
}

/// Bounded ring-buffer queue of [`AudioFrame`]s for one preview slot.
///
/// Drops the oldest frame on overflow so live audio playback stays low-latency
/// and never blocks video streaming when audio is muted or unconsumed.
pub struct BoundedAudioQueue {
    capacity: usize,
    generation: u64,
    state: Mutex<AudioQueueState>,
    not_empty: Condvar,
}

impl BoundedAudioQueue {
    pub fn new(capacity: usize, generation: u64) -> Self {
        let cap = capacity.max(1);
        BoundedAudioQueue {
            capacity: cap,
            generation,
            state: Mutex::new(AudioQueueState {
                buf: VecDeque::with_capacity(cap),
                closed: false,
            }),
            not_empty: Condvar::new(),
        }
    }

    /// Push a new [`AudioFrame`], evicting the oldest frame if full.
    pub fn push(&self, frame: AudioFrame) {
        let mut st = self.state.lock().expect("BoundedAudioQueue lock poisoned");
        if st.closed {
            return;
        }
        if st.buf.len() >= self.capacity {
            st.buf.pop_front();
        }
        st.buf.push_back(frame);
        self.not_empty.notify_one();
    }

    /// Wait up to `timeout` for the next [`AudioFrame`]. Returns `None` on timeout
    /// or once closed and drained.
    pub fn pop_timeout(&self, timeout: Duration) -> Option<AudioFrame> {
        let mut st = self.state.lock().expect("BoundedAudioQueue lock poisoned");
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(af) = st.buf.pop_front() {
                return Some(af);
            }
            if st.closed {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, res) = self
                .not_empty
                .wait_timeout(st, deadline - now)
                .expect("BoundedAudioQueue condvar poisoned");
            st = guard;
            if res.timed_out() && st.buf.is_empty() {
                return None;
            }
        }
    }

    /// Discard buffered audio frames (e.g. when switching active audio slot or on reconnect).
    pub fn clear(&self) {
        let mut st = self.state.lock().expect("BoundedAudioQueue lock poisoned");
        st.buf.clear();
    }

    /// Close the queue and wake any waiting audio playback thread immediately.
    pub fn close(&self) {
        let mut st = self.state.lock().expect("BoundedAudioQueue lock poisoned");
        st.closed = true;
        self.not_empty.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.state
            .lock()
            .expect("BoundedAudioQueue lock poisoned")
            .closed
    }

    pub fn len(&self) -> usize {
        self.state
            .lock()
            .expect("BoundedAudioQueue lock poisoned")
            .buf
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
}

struct PacerState {
    in_flight: usize,
    last_dial: Option<Instant>,
}

/// Staggers outbound TCP stream dials across concurrent workers and caps
/// simultaneous in-flight handshakes so opening 16 streams never bursts the NVR.
pub struct ConnectionPacer {
    dial_stagger: Duration,
    max_concurrent: usize,
    state: Mutex<PacerState>,
    cv: Condvar,
}

/// RAII permit released automatically when a dial attempt finishes.
pub struct DialPermit<'a> {
    pacer: &'a ConnectionPacer,
}

impl Drop for DialPermit<'_> {
    fn drop(&mut self) {
        let mut st = self.pacer.state.lock().expect("ConnectionPacer poisoned");
        st.in_flight = st.in_flight.saturating_sub(1);
        self.pacer.cv.notify_all();
    }
}

impl ConnectionPacer {
    pub fn new(dial_stagger: Duration, max_concurrent: usize) -> Self {
        ConnectionPacer {
            dial_stagger,
            max_concurrent: max_concurrent.max(1),
            state: Mutex::new(PacerState {
                in_flight: 0,
                last_dial: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Acquire a dial permit, waiting for both concurrency slot and stagger
    /// spacing. Returns `None` immediately if `cancel` is set.
    pub fn acquire(&self, cancel: &AtomicBool) -> Option<DialPermit<'_>> {
        let mut st = self.state.lock().expect("ConnectionPacer poisoned");
        loop {
            if cancel.load(Ordering::SeqCst) {
                return None;
            }
            let stagger_wait = match st.last_dial {
                Some(prev) => {
                    let elapsed = prev.elapsed();
                    if elapsed < self.dial_stagger {
                        Some(self.dial_stagger - elapsed)
                    } else {
                        None
                    }
                }
                None => None,
            };

            if st.in_flight < self.max_concurrent && stagger_wait.is_none() {
                st.in_flight += 1;
                st.last_dial = Some(Instant::now());
                return Some(DialPermit { pacer: self });
            }

            let wait = match stagger_wait {
                Some(rem) if st.in_flight < self.max_concurrent => {
                    rem.min(Duration::from_millis(20))
                }
                _ => Duration::from_millis(20),
            };
            let (guard, _) = self
                .cv
                .wait_timeout(st, wait)
                .expect("ConnectionPacer condvar poisoned");
            st = guard;
        }
    }

    /// Wake any waiters (e.g. after setting a slot's cancel flag).
    pub fn notify_all(&self) {
        self.cv.notify_all();
    }
}

struct CancelSignal {
    cancelled: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

impl CancelSignal {
    fn new() -> Self {
        CancelSignal {
            cancelled: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let _guard = self.mu.lock().expect("CancelSignal poisoned");
        self.cv.notify_all();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Wait up to `duration`, returning `true` immediately if cancelled.
    fn sleep_cancellable(&self, duration: Duration) -> bool {
        let mut guard = self.mu.lock().expect("CancelSignal poisoned");
        let deadline = Instant::now() + duration;
        loop {
            if self.cancelled.load(Ordering::SeqCst) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, deadline - now)
                .expect("CancelSignal condvar poisoned");
            guard = g;
        }
    }
}

struct SlotHandle {
    spec: SlotSpec,
    generation: u64,
    queue: Arc<BoundedAuQueue>,
    audio_queue: Arc<BoundedAudioQueue>,
    telemetry: Arc<Mutex<SlotTelemetry>>,
    signal: Arc<CancelSignal>,
    stream_cancel: Arc<Mutex<Option<StreamCancelHandle>>>,
    join: Option<JoinHandle<()>>,
}

impl SlotHandle {
    fn initiate_stop(&self) {
        self.signal.cancel();
        self.queue.close();
        self.audio_queue.close();
        if let Ok(guard) = self.stream_cancel.lock() {
            if let Some(handle) = guard.as_ref() {
                handle.cancel();
            }
        }
    }

    fn finish_join(&mut self) {
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Manages up to 16 simultaneous channel preview workers with diff-based
/// reconciliation, bounded drop-to-keyframe queues, and clean shutdown.
pub struct PreviewManager {
    config: PreviewConfig,
    nvrs: HashMap<String, NvrSession>,
    pacer: Arc<ConnectionPacer>,
    event_cb: Arc<RwLock<Option<PreviewEventCallback>>>,
    next_generation: u64,
    slots: Vec<Option<SlotHandle>>,
}

impl PreviewManager {
    pub fn new(config: PreviewConfig) -> Self {
        let max_slots = config.max_slots.clamp(1, MAX_PREVIEW_SLOTS);
        let mut cfg = config;
        cfg.max_slots = max_slots;
        let pacer = Arc::new(ConnectionPacer::new(
            cfg.dial_stagger,
            cfg.max_concurrent_dials,
        ));
        let mut slots = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slots.push(None);
        }
        PreviewManager {
            config: cfg,
            nvrs: HashMap::new(),
            pacer,
            event_cb: Arc::new(RwLock::new(None)),
            next_generation: 0,
            slots,
        }
    }

    pub fn config(&self) -> &PreviewConfig {
        &self.config
    }

    /// Register an observer callback notified of slot connect, disconnect,
    /// reconnect, and terminal error events.
    pub fn set_event_callback(&mut self, cb: PreviewEventCallback) {
        let mut guard = self
            .event_cb
            .write()
            .expect("preview event_cb lock poisoned");
        *guard = Some(cb);
    }

    /// Remove any previously registered preview event callback.
    pub fn clear_event_callback(&mut self) {
        let mut guard = self
            .event_cb
            .write()
            .expect("preview event_cb lock poisoned");
        *guard = None;
    }

    /// Register (or replace) a shared [`NvrSession`] under `nvr_id`.
    pub fn register_nvr(&mut self, nvr_id: impl Into<String>, session: NvrSession) {
        self.nvrs.insert(nvr_id.into(), session);
    }

    /// Restart all active or errored slots bound to `nvr_id` (e.g. after calling
    /// [`NvrSession::reconnect`] or [`NvrSession::reconnect_with_credentials`]).
    ///
    /// Returns the list of restarted slot indices.
    pub fn restart_nvr_slots(&mut self, nvr_id: &str) -> Vec<usize> {
        let mut desired: Vec<Option<SlotSpec>> = Vec::with_capacity(self.slots.len());
        let mut to_stop = Vec::new();
        for slot in &mut self.slots {
            if let Some(existing) = slot.as_ref() {
                desired.push(Some(existing.spec.clone()));
                if existing.spec.key.nvr_id == nvr_id {
                    if let Some(handle) = slot.take() {
                        handle.initiate_stop();
                        to_stop.push(handle);
                    }
                }
            } else {
                desired.push(None);
            }
        }
        if !to_stop.is_empty() {
            self.pacer.notify_all();
            for mut h in to_stop {
                h.finish_join();
            }
        }
        self.reconcile_slots(&desired)
    }

    /// Remove an NVR session and immediately stop any slots streaming from it.
    pub fn unregister_nvr(&mut self, nvr_id: &str) {
        self.nvrs.remove(nvr_id);
        let mut to_stop = Vec::new();
        for slot in &mut self.slots {
            if let Some(existing) = slot.as_ref() {
                if existing.spec.key.nvr_id == nvr_id {
                    if let Some(handle) = slot.take() {
                        handle.initiate_stop();
                        to_stop.push(handle);
                    }
                }
            }
        }
        if !to_stop.is_empty() {
            self.pacer.notify_all();
            for mut h in to_stop {
                h.finish_join();
            }
        }
    }

    /// Reconcile the active preview slots against `desired`.
    ///
    /// Diffs each slot by [`ChannelKey`]: unchanged slots keep streaming without
    /// interruption, removed/changed slots are cancelled in parallel and joined,
    /// and new slots are spawned with fresh [`BoundedAuQueue`] generations.
    ///
    /// Returns the list of slot indices whose stream changed or restarted.
    pub fn reconcile_slots(&mut self, desired: &[Option<SlotSpec>]) -> Vec<usize> {
        let mut changed = Vec::new();
        let mut to_stop: Vec<SlotHandle> = Vec::new();
        let mut to_start: Vec<(usize, SlotSpec)> = Vec::new();

        for i in 0..self.slots.len() {
            let want = desired.get(i).and_then(|s| s.as_ref());
            match (&mut self.slots[i], want) {
                (None, None) => {}
                (Some(existing), Some(new_spec))
                    if existing.spec.key == new_spec.key
                        && (existing.join.is_some()
                            || !self.nvrs.contains_key(&new_spec.key.nvr_id)) =>
                {
                    // Same channel stream already active (or still missing the same NVR);
                    // keep it running seamlessly and only refresh the label.
                    existing.spec.label = new_spec.label.clone();
                }
                (slot_opt, maybe_new) => {
                    if let Some(old) = slot_opt.take() {
                        old.initiate_stop();
                        to_stop.push(old);
                    }
                    changed.push(i);
                    if let Some(spec) = maybe_new {
                        to_start.push((i, spec.clone()));
                    }
                }
            }
        }

        if !to_stop.is_empty() {
            self.pacer.notify_all();
            for mut old in to_stop {
                old.finish_join();
            }
        }

        for (slot_idx, spec) in to_start {
            self.next_generation += 1;
            let generation = self.next_generation;
            let queue = Arc::new(BoundedAuQueue::new(
                self.config.au_queue_capacity,
                generation,
            ));
            let audio_queue = Arc::new(BoundedAudioQueue::new(32, generation));
            let signal = Arc::new(CancelSignal::new());
            let stream_cancel = Arc::new(Mutex::new(None));

            if let Some(session) = self.nvrs.get(&spec.key.nvr_id).cloned() {
                let telemetry = Arc::new(Mutex::new(SlotTelemetry {
                    state: SlotState::Connecting,
                    codec: spec.codec_hint,
                    stream_type: spec.key.stream_type,
                    ..Default::default()
                }));

                let worker_spec = spec.clone();
                let worker_queue = Arc::clone(&queue);
                let worker_audio = Arc::clone(&audio_queue);
                let worker_tel = Arc::clone(&telemetry);
                let worker_sig = Arc::clone(&signal);
                let worker_sc = Arc::clone(&stream_cancel);
                let worker_pacer = Arc::clone(&self.pacer);
                let worker_cb = Arc::clone(&self.event_cb);
                let backoff_initial = self.config.backoff_initial;
                let backoff_max = self.config.backoff_max;
                let max_reconnect_attempts = self.config.max_reconnect_attempts;

                let join = thread::Builder::new()
                    .name(format!("hik-slot-{slot_idx}"))
                    .spawn(move || {
                        run_slot_worker(
                            slot_idx,
                            worker_spec,
                            session,
                            worker_pacer,
                            worker_queue,
                            worker_audio,
                            worker_tel,
                            worker_sig,
                            worker_sc,
                            worker_cb,
                            backoff_initial,
                            backoff_max,
                            max_reconnect_attempts,
                        );
                    })
                    .expect("failed to spawn preview slot worker thread");

                self.slots[slot_idx] = Some(SlotHandle {
                    spec,
                    generation,
                    queue,
                    audio_queue,
                    telemetry,
                    signal,
                    stream_cancel,
                    join: Some(join),
                });
            } else {
                let msg = format!("unknown NVR id: {}", spec.key.nvr_id);
                queue.close();
                audio_queue.close();
                let telemetry = Arc::new(Mutex::new(SlotTelemetry {
                    state: SlotState::Error(msg.clone()),
                    codec: spec.codec_hint,
                    stream_type: spec.key.stream_type,
                    last_error: Some(msg),
                    ..Default::default()
                }));
                self.slots[slot_idx] = Some(SlotHandle {
                    spec,
                    generation,
                    queue,
                    audio_queue,
                    telemetry,
                    signal,
                    stream_cancel,
                    join: None,
                });
            }
        }

        changed
    }

    /// Return `(generation, queue)` for an active slot so a decoder can consume frames.
    pub fn slot_stream(&self, slot_idx: usize) -> Option<(u64, Arc<BoundedAuQueue>)> {
        self.slots
            .get(slot_idx)
            .and_then(|s| s.as_ref())
            .map(|h| (h.generation, Arc::clone(&h.queue)))
    }

    /// Return `(generation, audio_queue)` for an active slot so an audio player
    /// can consume decoded/extracted [`AudioFrame`]s for that slot.
    pub fn slot_audio(&self, slot_idx: usize) -> Option<(u64, Arc<BoundedAudioQueue>)> {
        self.slots
            .get(slot_idx)
            .and_then(|s| s.as_ref())
            .map(|h| (h.generation, Arc::clone(&h.audio_queue)))
    }

    /// Return the current [`SlotSpec`] assigned to `slot_idx`, if any.
    pub fn slot_spec(&self, slot_idx: usize) -> Option<SlotSpec> {
        self.slots
            .get(slot_idx)
            .and_then(|s| s.as_ref())
            .map(|h| h.spec.clone())
    }

    /// Snapshot live telemetry for `slot_idx`.
    pub fn slot_telemetry(&self, slot_idx: usize) -> SlotTelemetry {
        match self.slots.get(slot_idx).and_then(|s| s.as_ref()) {
            Some(h) => h
                .telemetry
                .lock()
                .expect("telemetry lock poisoned")
                .clone(),
            None => SlotTelemetry::default(),
        }
    }

    /// Snapshot live telemetry for all configured slots (`0..max_slots`).
    pub fn all_telemetry(&self) -> Vec<SlotTelemetry> {
        (0..self.slots.len())
            .map(|i| self.slot_telemetry(i))
            .collect()
    }

    /// Stop all active preview workers and join their threads cleanly.
    pub fn stop_all(&mut self) {
        let mut to_stop = Vec::new();
        for slot in &mut self.slots {
            if let Some(handle) = slot.take() {
                handle.initiate_stop();
                to_stop.push(handle);
            }
        }
        if !to_stop.is_empty() {
            self.pacer.notify_all();
            for mut h in to_stop {
                h.finish_join();
            }
        }
    }
}

impl Drop for PreviewManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

fn emit_preview_event(cb_lock: &RwLock<Option<PreviewEventCallback>>, ev: PreviewEvent) {
    let cb = cb_lock
        .read()
        .expect("preview event_cb lock poisoned")
        .clone();
    if let Some(cb) = cb {
        cb(ev);
    }
}

fn mark_slot_terminal_error(
    slot_idx: usize,
    spec: &SlotSpec,
    telemetry: &Mutex<SlotTelemetry>,
    event_cb: &RwLock<Option<PreviewEventCallback>>,
    reason: String,
) {
    {
        let mut tel = telemetry.lock().expect("telemetry poisoned");
        tel.state = SlotState::Error(reason.clone());
        tel.bitrate_kbps = 0.0;
        tel.input_fps = 0.0;
        tel.last_error = Some(reason.clone());
    }
    emit_preview_event(
        event_cb,
        PreviewEvent::SlotError {
            slot: slot_idx,
            key: spec.key.clone(),
            reason,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn run_slot_worker(
    slot_idx: usize,
    spec: SlotSpec,
    session: NvrSession,
    pacer: Arc<ConnectionPacer>,
    queue: Arc<BoundedAuQueue>,
    audio_queue: Arc<BoundedAudioQueue>,
    telemetry: Arc<Mutex<SlotTelemetry>>,
    signal: Arc<CancelSignal>,
    stream_cancel: Arc<Mutex<Option<StreamCancelHandle>>>,
    event_cb: Arc<RwLock<Option<PreviewEventCallback>>>,
    backoff_initial: Duration,
    backoff_max: Duration,
    max_reconnect_attempts: Option<u32>,
) {
    let mut attempt: u32 = 0;
    let mut base_packets_rx: u64 = 0;
    let mut base_audio_packets_rx: u64 = 0;
    let mut base_bytes_rx: u64 = 0;
    let mut ever_streamed = false;
    let mut disconnected_pending_recovery = false;
    let mut reconnect_count: u64 = 0;
    let mut audio_scratch: Vec<AudioFrame> = Vec::with_capacity(8);

    while !signal.is_cancelled() {
        if attempt == 0 {
            let mut tel = telemetry.lock().expect("telemetry poisoned");
            tel.state = SlotState::Connecting;
        }

        // Stagger outbound TCP connects across up to 16 concurrent slots.
        let Some(permit) = pacer.acquire(&signal.cancelled) else {
            break;
        };
        let dial_gen = session.snapshot().generation;
        let open_res =
            session.open_channel_stream(spec.key.channel, spec.key.stream_type, spec.codec_hint);
        drop(permit);

        if signal.is_cancelled() {
            break;
        }

        let mut stream = match open_res {
            Ok(s) => s,
            Err(e) => {
                if !e.is_retryable() || session.is_disconnected() {
                    mark_slot_terminal_error(
                        slot_idx,
                        &spec,
                        &telemetry,
                        &event_cb,
                        e.to_string(),
                    );
                    break;
                }
                let err_msg = e.to_string();
                let mut relogin_refreshed = false;
                match session.relogin_if_stale(dial_gen) {
                    Ok(_) => relogin_refreshed = true,
                    Err(Error::Auth(auth_msg)) => {
                        mark_slot_terminal_error(
                            slot_idx,
                            &spec,
                            &telemetry,
                            &event_cb,
                            Error::Auth(auth_msg).to_string(),
                        );
                        break;
                    }
                    Err(Error::Disconnected(disc_msg)) => {
                        mark_slot_terminal_error(
                            slot_idx,
                            &spec,
                            &telemetry,
                            &event_cb,
                            Error::Disconnected(disc_msg).to_string(),
                        );
                        break;
                    }
                    Err(_) => {}
                }

                attempt = attempt.saturating_add(1);
                if max_reconnect_attempts.is_some_and(|max| attempt > max) {
                    mark_slot_terminal_error(
                        slot_idx,
                        &spec,
                        &telemetry,
                        &event_cb,
                        format!("max reconnect attempts reached: {err_msg}"),
                    );
                    break;
                }

                let backoff = if relogin_refreshed && attempt == 1 {
                    Duration::from_millis(50)
                } else {
                    compute_backoff(attempt, slot_idx, backoff_initial, backoff_max)
                };
                {
                    let mut tel = telemetry.lock().expect("telemetry poisoned");
                    tel.state = SlotState::Reconnecting {
                        attempt,
                        next_retry_ms: backoff.as_millis() as u64,
                    };
                    tel.bitrate_kbps = 0.0;
                    tel.input_fps = 0.0;
                    tel.last_error = Some(err_msg.clone());
                }
                emit_preview_event(
                    &event_cb,
                    PreviewEvent::SlotReconnecting {
                        slot: slot_idx,
                        key: spec.key.clone(),
                        attempt,
                        next_retry_ms: backoff.as_millis() as u64,
                        reason: err_msg,
                    },
                );
                if signal.sleep_cancellable(backoff) {
                    break;
                }
                continue;
            }
        };

        // Register socket cancel handle so stop/reconcile unblocks read() immediately.
        {
            let mut sc = stream_cancel.lock().expect("stream_cancel poisoned");
            *sc = Some(stream.cancel_handle());
        }
        if signal.is_cancelled() {
            stream.cancel_handle().cancel();
            break;
        }

        {
            let mut tel = telemetry.lock().expect("telemetry poisoned");
            tel.state = SlotState::Buffering;
        }

        let mut rate_start = Instant::now();
        let mut rate_bytes: u64 = 0;
        let mut rate_aus: u64 = 0;
        let mut prev_stream_bytes: u64 = 0;

        let stream_err = loop {
            if signal.is_cancelled() {
                break None;
            }
            match stream.next_access_unit() {
                Ok(au) => {
                    attempt = 0;
                    let codec_val = au.codec;
                    let codec = Some(codec_val);
                    let is_kf = au.is_keyframe;
                    let dropped = queue.push(au);

                    audio_scratch.clear();
                    stream.drain_audio_frames(&mut audio_scratch);
                    let mut latest_audio_codec = stream.audio_info().map(|i| i.codec);
                    for af in audio_scratch.drain(..) {
                        latest_audio_codec = Some(af.codec);
                        audio_queue.push(af);
                    }

                    let conn_pkts = stream.packets_rx();
                    let conn_audio_pkts = stream.audio_packets_rx();
                    let conn_bytes = stream.bytes_rx();
                    let delta_bytes = conn_bytes.saturating_sub(prev_stream_bytes);
                    prev_stream_bytes = conn_bytes;
                    rate_bytes += delta_bytes;
                    rate_aus += 1;

                    let elapsed = rate_start.elapsed();
                    let mut new_rates = None;
                    if elapsed >= Duration::from_millis(250) && rate_aus > 0 {
                        let dt = elapsed.as_secs_f32().max(0.001);
                        let kbps = (rate_bytes as f32 * 8.0) / (dt * 1000.0);
                        let fps = rate_aus as f32 / dt;
                        new_rates = Some((kbps, fps));
                        rate_start = Instant::now();
                        rate_bytes = 0;
                        rate_aus = 0;
                    }

                    let mut emit_connected = false;
                    let mut emit_reconnected = false;
                    if disconnected_pending_recovery {
                        disconnected_pending_recovery = false;
                        reconnect_count = reconnect_count.saturating_add(1);
                        emit_reconnected = true;
                    } else if !ever_streamed {
                        ever_streamed = true;
                        emit_connected = true;
                    }

                    {
                        let mut tel = telemetry.lock().expect("telemetry poisoned");
                        tel.state = SlotState::Streaming;
                        tel.codec = codec;
                        if let Some(ac) = latest_audio_codec {
                            tel.audio_codec = Some(ac);
                        }
                        tel.packets_rx = base_packets_rx + conn_pkts;
                        tel.audio_packets_rx = base_audio_packets_rx + conn_audio_pkts;
                        tel.bytes_rx = base_bytes_rx + conn_bytes;
                        tel.access_units_rx += 1;
                        if is_kf {
                            tel.keyframes_rx += 1;
                        }
                        tel.dropped_aus += dropped;
                        tel.reconnect_count = reconnect_count;
                        if let Some((kbps, fps)) = new_rates {
                            tel.bitrate_kbps = kbps;
                            tel.input_fps = fps;
                        }
                        tel.last_error = None;
                    }

                    if emit_connected {
                        emit_preview_event(
                            &event_cb,
                            PreviewEvent::SlotConnected {
                                slot: slot_idx,
                                key: spec.key.clone(),
                                codec: codec_val,
                            },
                        );
                    } else if emit_reconnected {
                        emit_preview_event(
                            &event_cb,
                            PreviewEvent::SlotReconnected {
                                slot: slot_idx,
                                key: spec.key.clone(),
                                reconnect_count,
                            },
                        );
                    }
                }
                Err(e) => {
                    break Some(e);
                }
            }
        };

        base_packets_rx += stream.packets_rx();
        base_audio_packets_rx += stream.audio_packets_rx();
        base_bytes_rx += stream.bytes_rx();
        let got_any_packets = stream.packets_rx() > 0;
        let failed_gen = stream.session_generation();

        {
            let mut sc = stream_cancel.lock().expect("stream_cancel poisoned");
            *sc = None;
        }
        drop(stream);

        if signal.is_cancelled() {
            break;
        }

        if let Some(err) = stream_err {
            let err_msg = err.to_string();
            if ever_streamed && !disconnected_pending_recovery {
                disconnected_pending_recovery = true;
                // Clear stale frames from dead TCP stream and bump epoch so
                // downstream decoders flush reference pictures and await IDR.
                queue.reset_for_reconnect();
                audio_queue.clear();
                emit_preview_event(
                    &event_cb,
                    PreviewEvent::SlotDisconnected {
                        slot: slot_idx,
                        key: spec.key.clone(),
                        reason: err_msg.clone(),
                    },
                );
            }

            if !err.is_retryable() || session.is_disconnected() {
                mark_slot_terminal_error(slot_idx, &spec, &telemetry, &event_cb, err_msg);
                break;
            }

            // If the NVR rejected the session token (0x1e/0x97) or closed before
            // sending any video RTP, refresh the shared NVR session single-flight.
            let mut relogin_refreshed = false;
            if !got_any_packets || err.is_session_expired() {
                match session.relogin_if_stale(failed_gen) {
                    Ok(_) => relogin_refreshed = true,
                    Err(Error::Auth(auth_msg)) => {
                        mark_slot_terminal_error(
                            slot_idx,
                            &spec,
                            &telemetry,
                            &event_cb,
                            Error::Auth(auth_msg).to_string(),
                        );
                        break;
                    }
                    Err(Error::Disconnected(disc_msg)) => {
                        mark_slot_terminal_error(
                            slot_idx,
                            &spec,
                            &telemetry,
                            &event_cb,
                            Error::Disconnected(disc_msg).to_string(),
                        );
                        break;
                    }
                    Err(_) => {}
                }
            }

            attempt = attempt.saturating_add(1);
            if max_reconnect_attempts.is_some_and(|max| attempt > max) {
                mark_slot_terminal_error(
                    slot_idx,
                    &spec,
                    &telemetry,
                    &event_cb,
                    format!("max reconnect attempts reached: {err_msg}"),
                );
                break;
            }

            let backoff = if relogin_refreshed && err.is_session_expired() {
                Duration::from_millis(50)
            } else {
                compute_backoff(attempt, slot_idx, backoff_initial, backoff_max)
            };
            {
                let mut tel = telemetry.lock().expect("telemetry poisoned");
                tel.state = SlotState::Reconnecting {
                    attempt,
                    next_retry_ms: backoff.as_millis() as u64,
                };
                tel.bitrate_kbps = 0.0;
                tel.input_fps = 0.0;
                tel.last_error = Some(err_msg.clone());
            }
            emit_preview_event(
                &event_cb,
                PreviewEvent::SlotReconnecting {
                    slot: slot_idx,
                    key: spec.key.clone(),
                    attempt,
                    next_retry_ms: backoff.as_millis() as u64,
                    reason: err_msg,
                },
            );
            if signal.sleep_cancellable(backoff) {
                break;
            }
        }
    }

    {
        let mut sc = stream_cancel.lock().expect("stream_cancel poisoned");
        *sc = None;
    }
    queue.close();
    audio_queue.close();
}

fn compute_backoff(attempt: u32, slot_idx: usize, initial: Duration, max: Duration) -> Duration {
    let shift = attempt.saturating_sub(1).min(10);
    let factor = 1u32 << shift;
    let base = initial.saturating_mul(factor).min(max);
    // Small deterministic per-slot stagger (0..150ms) so reconnects don't synchronize.
    let jitter = Duration::from_millis(((slot_idx as u64 * 17) % 150).min(base.as_millis() as u64 / 4 + 1));
    (base + jitter).min(max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn dummy_au(ts: u32, is_keyframe: bool) -> AccessUnit {
        AccessUnit {
            codec: Codec::H264,
            rtp_timestamp: ts,
            pts_100ns: ts as i64 * 100,
            is_keyframe,
            data: vec![0, 0, 0, 1, if is_keyframe { 0x65 } else { 0x61 }, ts as u8],
        }
    }

    #[test]
    fn grid_layout_and_stream_policy() {
        assert_eq!(GridLayout::all().len(), 4);
        assert_eq!(GridLayout::Grid1x1.capacity(), 1);
        assert_eq!(GridLayout::Grid2x2.capacity(), 4);
        assert_eq!(GridLayout::Grid3x3.capacity(), 9);
        assert_eq!(GridLayout::Grid4x4.capacity(), 16);
        assert_eq!(GridLayout::Grid4x4.rows(), 4);
        assert_eq!(GridLayout::Grid4x4.cols(), 4);
        assert_eq!(GridLayout::Grid4x4.label(), "4x4");

        assert_eq!(StreamPolicy::SubOnly.resolve(GridLayout::Grid1x1), StreamType::Sub);
        assert_eq!(StreamPolicy::MainOnly.resolve(GridLayout::Grid4x4), StreamType::Main);
        assert_eq!(StreamPolicy::AutoByLayout.resolve(GridLayout::Grid1x1), StreamType::Main);
        assert_eq!(StreamPolicy::AutoByLayout.resolve(GridLayout::Grid2x2), StreamType::Sub);
        assert_eq!(StreamPolicy::AutoByLayout.resolve(GridLayout::Grid4x4), StreamType::Sub);
    }

    #[test]
    fn bounded_au_queue_drops_to_keyframe_and_recovers() {
        let q = BoundedAuQueue::new(3, 7);
        assert_eq!(q.generation(), 7);
        assert_eq!(q.push(dummy_au(1, true)), 0);
        assert_eq!(q.push(dummy_au(2, false)), 0);
        assert_eq!(q.push(dummy_au(3, false)), 0);
        assert_eq!(q.len(), 3);
        assert!(!q.awaiting_keyframe());

        // Queue full + non-keyframe -> dropped, enters awaiting_keyframe state!
        assert_eq!(q.push(dummy_au(4, false)), 1);
        assert!(q.awaiting_keyframe());
        // Further non-keyframes are skipped even if consumer drains an item!
        let first = q.pop_timeout(Duration::from_millis(50)).unwrap();
        assert_eq!(first.rtp_timestamp, 1);
        assert_eq!(q.push(dummy_au(5, false)), 1);
        assert!(q.awaiting_keyframe());

        // Next keyframe clears stale [2, 3] (2 dropped), enqueues [6], clears awaiting_keyframe!
        assert_eq!(q.push(dummy_au(6, true)), 2);
        assert!(!q.awaiting_keyframe());
        assert_eq!(q.len(), 1);
        let kf = q.pop_timeout(Duration::from_millis(50)).unwrap();
        assert_eq!(kf.rtp_timestamp, 6);
        assert!(kf.is_keyframe);

        // Subsequent P-frame flows normally again
        assert_eq!(q.push(dummy_au(7, false)), 0);
        let p = q.pop_timeout(Duration::from_millis(50)).unwrap();
        assert_eq!(p.rtp_timestamp, 7);

        // Full queue + incoming keyframe directly clears stale frames and keeps the keyframe!
        assert_eq!(q.push(dummy_au(10, true)), 0);
        assert_eq!(q.push(dummy_au(11, false)), 0);
        assert_eq!(q.push(dummy_au(12, false)), 0);
        assert_eq!(q.push(dummy_au(20, true)), 3);
        assert_eq!(q.len(), 1);
        assert_eq!(q.pop_timeout(Duration::from_millis(50)).unwrap().rtp_timestamp, 20);
    }

    #[test]
    fn bounded_au_queue_close_wakes_consumer() {
        let q = Arc::new(BoundedAuQueue::new(4, 1));
        let q2 = Arc::clone(&q);
        let t0 = Instant::now();
        let h = thread::spawn(move || q2.pop_timeout(Duration::from_secs(5)));
        thread::sleep(Duration::from_millis(25));
        q.close();
        assert!(h.join().unwrap().is_none());
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert!(q.is_closed());
    }

    #[test]
    fn connection_pacer_enforces_concurrency_stagger_and_cancel() {
        let pacer = Arc::new(ConnectionPacer::new(Duration::from_millis(20), 2));
        let cancel = Arc::new(AtomicBool::new(false));
        let current = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        let t0 = Instant::now();
        let mut handles = Vec::new();
        for _ in 0..6 {
            let p = Arc::clone(&pacer);
            let c = Arc::clone(&cancel);
            let cur = Arc::clone(&current);
            let pk = Arc::clone(&peak);
            handles.push(thread::spawn(move || {
                let _permit = p.acquire(&c).expect("should acquire permit");
                let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
                pk.fetch_max(now, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(25));
                cur.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 2, "must not exceed max_concurrent=2");
        assert!(
            t0.elapsed() >= Duration::from_millis(60),
            "6 dials at max 2 / 20ms stagger should be spaced"
        );

        // Cancellation test while pacer is saturated
        let p1 = pacer.acquire(&cancel).unwrap();
        let p2 = pacer.acquire(&cancel).unwrap();
        let pacer2 = Arc::clone(&pacer);
        let cancel2 = Arc::clone(&cancel);
        let waiter = thread::spawn(move || pacer2.acquire(&cancel2).is_none());
        thread::sleep(Duration::from_millis(15));
        cancel.store(true, Ordering::SeqCst);
        pacer.notify_all();
        assert!(waiter.join().unwrap(), "cancelled acquire must return None immediately");
        drop((p1, p2));
    }

    #[test]
    fn bounded_au_queue_reset_for_reconnect_bumps_epoch_and_awaits_keyframe() {
        let q = BoundedAuQueue::new(4, 9);
        assert_eq!(q.reconnect_epoch(), 0);
        assert_eq!(q.push(dummy_au(1, true)), 0);
        assert_eq!(q.push(dummy_au(2, false)), 0);
        let (au, ep0) = q.pop_with_epoch_timeout(Duration::from_millis(50)).unwrap();
        assert_eq!(au.rtp_timestamp, 1);
        assert_eq!(ep0, 0);

        // Simulate mid-stream disconnect: stale frame (ts=2) is cleared, epoch bumps to 1,
        // and non-keyframes are dropped until a clean IDR arrives.
        assert_eq!(q.reset_for_reconnect(), 1);
        assert_eq!(q.reconnect_epoch(), 1);
        assert!(q.is_empty());
        assert!(q.awaiting_keyframe());

        assert_eq!(q.push(dummy_au(3, false)), 1);
        assert!(q.is_empty());

        assert_eq!(q.push(dummy_au(4, true)), 0);
        let (au2, ep1) = q.pop_with_epoch_timeout(Duration::from_millis(50)).unwrap();
        assert_eq!(au2.rtp_timestamp, 4);
        assert!(au2.is_keyframe);
        assert_eq!(ep1, 1);
    }

    #[test]
    fn bounded_au_queue_advances_to_queued_keyframe_instead_of_dropping_gop() {
        let q = BoundedAuQueue::new(4, 1);
        assert_eq!(q.push(dummy_au(1, false)), 0);
        assert_eq!(q.push(dummy_au(2, false)), 0);
        assert_eq!(q.push(dummy_au(3, true)), 0); // newer keyframe at index 2
        assert_eq!(q.push(dummy_au(4, false)), 0);
        assert_eq!(q.len(), 4);

        // Next P-frame overflows capacity=4; instead of entering awaiting_keyframe
        // and losing the entire GOP, queue drops [1, 2] and advances cleanly to KF(3)!
        assert_eq!(q.push(dummy_au(5, false)), 2);
        assert!(!q.awaiting_keyframe());
        assert_eq!(q.len(), 3);
        assert_eq!(q.pop_timeout(Duration::from_millis(50)).unwrap().rtp_timestamp, 3);
        assert_eq!(q.pop_timeout(Duration::from_millis(50)).unwrap().rtp_timestamp, 4);
        assert_eq!(q.pop_timeout(Duration::from_millis(50)).unwrap().rtp_timestamp, 5);
    }
}
