//! 16-channel Windows Media Foundation (`hik-mft`) decoder pool.
//!
//! Designed to operate cleanly both behind an `egui` UI and in headless
//! integration tests without a window. Each slot owns a dedicated worker thread
//! sharing the global [`MftRuntime`] and publishes decoded RGBA8 frames into a
//! zero-allocation-after-warmup [`FrameSlot`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use hik_mft::{DecodedFrame, DecoderBackend, DecoderConfig, MftDecoder, MftRuntime, VideoCodec};
use hik_rs::{BoundedAuQueue, Codec, PreviewManager, MAX_PREVIEW_SLOTS};

/// Poll interval used by decoder worker threads when waiting on a [`BoundedAuQueue`].
const DECODE_POLL_TIMEOUT: Duration = Duration::from_millis(25);

/// Minimum window before updating the rolling decode FPS estimate.
const FPS_WINDOW_DURATION: Duration = Duration::from_millis(500);

/// Reset displayed FPS to 0 if no frame has been decoded within this interval.
const FPS_IDLE_TIMEOUT: Duration = Duration::from_secs(2);

/// Optional callback triggered whenever a slot publishes a newly decoded frame.
pub type RepaintCallback = Arc<dyn Fn() + Send + Sync>;

/// Double-buffered RGBA8 frame handoff slot between a decoder worker and UI consumer.
///
/// After the first 2-3 warmup frames, buffers ping-pong between `MftDecoder`'s
/// internal pool, [`FrameSlot::rgba`], the UI scratch buffer, and [`FrameSlot::recycle`]
/// so steady-state decoding performs zero per-frame heap allocations.
#[derive(Debug, Default)]
pub struct FrameSlot {
    pub width: u32,
    pub height: u32,
    pub pts_100ns: i64,
    pub frame_seq: u64,
    pub rgba: Vec<u8>,
    recycle: Vec<u8>,
}

impl FrameSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Publish a freshly decoded RGBA8 frame into this slot.
    ///
    /// Swaps `rgba_buf` with the slot's buffer (or its recycled buffer) so the
    /// caller can return the previous buffer back to `MftDecoder::recycle_buffer`.
    pub fn publish_frame(
        &mut self,
        width: u32,
        height: u32,
        pts_100ns: i64,
        rgba_buf: &mut Vec<u8>,
    ) {
        std::mem::swap(&mut self.rgba, rgba_buf);
        if rgba_buf.capacity() == 0 && self.recycle.capacity() > 0 {
            std::mem::swap(rgba_buf, &mut self.recycle);
        }
        rgba_buf.clear();

        self.width = width;
        self.height = height;
        self.pts_100ns = pts_100ns;
        self.frame_seq = self.frame_seq.wrapping_add(1).max(1);
    }

    /// Take the latest frame into `target_buf` if `frame_seq != last_seq` and pixel
    /// data is available, recycling the consumer's previous `target_buf` back to the
    /// producer with zero allocations.
    ///
    /// Returns `Some((width, height, pts_100ns, frame_seq))` on update, or `None` if
    /// no newer frame is ready.
    pub fn take_frame_into(
        &mut self,
        last_seq: u64,
        target_buf: &mut Vec<u8>,
    ) -> Option<(u32, u32, i64, u64)> {
        if self.frame_seq == 0 || self.frame_seq == last_seq || self.width == 0 || self.height == 0
        {
            return None;
        }
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if self.rgba.len() != expected {
            return None;
        }

        std::mem::swap(&mut self.rgba, target_buf);
        if self.rgba.capacity() > 0 {
            std::mem::swap(&mut self.recycle, &mut self.rgba);
            self.rgba.clear();
        }
        Some((self.width, self.height, self.pts_100ns, self.frame_seq))
    }

    /// Clear visible frame state while preserving buffer capacity for reuse.
    pub fn clear(&mut self) {
        if self.rgba.capacity() > self.recycle.capacity() {
            std::mem::swap(&mut self.recycle, &mut self.rgba);
        }
        self.rgba.clear();
        self.recycle.clear();
        self.width = 0;
        self.height = 0;
        self.pts_100ns = 0;
        self.frame_seq = 0;
    }
}

/// Live per-slot decode telemetry snapshot.
#[derive(Debug, Clone, Default)]
pub struct DecodeStats {
    pub backend: Option<DecoderBackend>,
    pub codec: Option<Codec>,
    pub width: u32,
    pub height: u32,
    pub frames_decoded: u64,
    pub decode_fps: f32,
    pub decode_errors: u64,
    pub last_decode_error: Option<String>,
}

impl DecodeStats {
    /// Returns `true` if the active backend is hardware D3D11 acceleration.
    pub fn is_hardware(&self) -> bool {
        matches!(self.backend, Some(DecoderBackend::HardwareD3D11(_)))
    }

    /// Short badge label (`"HW"` / `"SW"`) if a backend is active.
    pub fn backend_badge(&self) -> Option<&'static str> {
        match &self.backend {
            Some(DecoderBackend::HardwareD3D11(_)) => Some("HW"),
            Some(DecoderBackend::Software(_)) => Some("SW"),
            None => None,
        }
    }
}

struct SlotDecoderWorker {
    generation: u64,
    prefer_hardware: bool,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl SlotDecoderWorker {
    fn signal_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    fn finish_join(&mut self) {
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

struct DecoderSlot {
    frame: Arc<Mutex<FrameSlot>>,
    stats: Arc<Mutex<DecodeStats>>,
    worker: Option<SlotDecoderWorker>,
}

/// Pool managing up to [`MAX_PREVIEW_SLOTS`] (16) concurrent [`MftDecoder`] workers.
pub struct DecoderPool {
    runtime: Result<Arc<MftRuntime>, String>,
    slots: Vec<DecoderSlot>,
}

impl Default for DecoderPool {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderPool {
    /// Create a new 16-slot decoder pool backed by the process-global [`MftRuntime`].
    pub fn new() -> Self {
        let runtime = MftRuntime::global().map_err(|e| e.to_string());
        let mut slots = Vec::with_capacity(MAX_PREVIEW_SLOTS);
        for _ in 0..MAX_PREVIEW_SLOTS {
            slots.push(DecoderSlot {
                frame: Arc::new(Mutex::new(FrameSlot::new())),
                stats: Arc::new(Mutex::new(DecodeStats::default())),
                worker: None,
            });
        }
        Self { runtime, slots }
    }

    /// Returns whether the shared D3D11 video runtime initialized successfully.
    pub fn has_d3d11(&self) -> bool {
        self.runtime.as_ref().is_ok_and(|rt| rt.has_d3d11())
    }

    /// Returns the runtime initialization error if Media Foundation failed to start.
    pub fn runtime_error(&self) -> Option<&str> {
        self.runtime.as_ref().err().map(String::as_str)
    }

    /// Synchronize a single slot against its desired `(generation, queue)` and decoder config.
    ///
    /// If `(generation, config.prefer_hardware)` is unchanged, the running worker
    /// continues uninterrupted. Otherwise, the old worker is stopped cleanly and a new
    /// worker is started when `stream` is `Some`.
    pub fn sync_slot(
        &mut self,
        slot_idx: usize,
        stream: Option<(u64, Arc<BoundedAuQueue>)>,
        config: DecoderConfig,
        repaint_cb: Option<RepaintCallback>,
    ) {
        if slot_idx >= self.slots.len() {
            return;
        }
        let runtime = self.runtime.clone();
        let slot = &mut self.slots[slot_idx];

        let unchanged = match (&slot.worker, &stream) {
            (None, None) => true,
            (Some(w), Some((gen_id, _))) => {
                w.generation == *gen_id && w.prefer_hardware == config.prefer_hardware
            }
            _ => false,
        };
        if unchanged {
            return;
        }

        let same_stream_gen = match (&slot.worker, &stream) {
            (Some(w), Some((gen_id, _))) => w.generation == *gen_id,
            _ => false,
        };

        if let Some(mut old) = slot.worker.take() {
            old.signal_stop();
            old.finish_join();
        }

        if !same_stream_gen {
            if let Ok(mut frame) = slot.frame.lock() {
                frame.clear();
            }
        }
        if let Ok(mut stats) = slot.stats.lock() {
            *stats = DecodeStats::default();
        }

        if let Some((generation, queue)) = stream {
            slot.worker = Some(spawn_slot_worker(
                slot_idx,
                generation,
                queue,
                config,
                runtime,
                Arc::clone(&slot.frame),
                Arc::clone(&slot.stats),
                repaint_cb,
            ));
        }
    }

    /// Synchronize all 16 slots against a [`PreviewManager`] in one batch.
    ///
    /// Stops all changed/removed workers in parallel before joining so toggling
    /// hardware/software decoding or flipping pages completes with minimal latency.
    pub fn sync_from_manager(
        &mut self,
        manager: &PreviewManager,
        config: DecoderConfig,
        repaint_cb: Option<RepaintCallback>,
    ) {
        let mut to_stop: Vec<SlotDecoderWorker> = Vec::new();
        let mut to_clear: Vec<(usize, bool)> = Vec::new();
        let mut to_start: Vec<(usize, u64, Arc<BoundedAuQueue>)> = Vec::new();

        for i in 0..self.slots.len() {
            let stream = manager.slot_stream(i);
            let slot = &mut self.slots[i];

            let unchanged = match (&slot.worker, &stream) {
                (None, None) => true,
                (Some(w), Some((gen_id, _))) => {
                    w.generation == *gen_id && w.prefer_hardware == config.prefer_hardware
                }
                _ => false,
            };
            if unchanged {
                continue;
            }

            let same_stream_gen = match (&slot.worker, &stream) {
                (Some(w), Some((gen_id, _))) => w.generation == *gen_id,
                _ => false,
            };

            if let Some(old) = slot.worker.take() {
                old.signal_stop();
                to_stop.push(old);
            }

            to_clear.push((i, same_stream_gen));

            if let Some((gen_id, queue)) = stream {
                to_start.push((i, gen_id, queue));
            }
        }

        // Wait for all stopped workers to exit BEFORE clearing FrameSlot / DecodeStats
        // so an in-flight decode from the previous channel can never overwrite the
        // cleared slot after double-click zoom or page flip.
        for mut old in to_stop {
            old.finish_join();
        }

        for (slot_idx, same_stream_gen) in to_clear {
            let slot = &self.slots[slot_idx];
            if !same_stream_gen {
                if let Ok(mut frame) = slot.frame.lock() {
                    frame.clear();
                }
            }
            if let Ok(mut stats) = slot.stats.lock() {
                *stats = DecodeStats::default();
            }
        }

        for (slot_idx, generation, queue) in to_start {
            let runtime = self.runtime.clone();
            let slot = &mut self.slots[slot_idx];
            slot.worker = Some(spawn_slot_worker(
                slot_idx,
                generation,
                queue,
                config.clone(),
                runtime,
                Arc::clone(&slot.frame),
                Arc::clone(&slot.stats),
                repaint_cb.clone(),
            ));
        }
    }

    /// Return the shared [`FrameSlot`] handle for `slot_idx`.
    pub fn slot_frame(&self, slot_idx: usize) -> Arc<Mutex<FrameSlot>> {
        Arc::clone(&self.slots[slot_idx].frame)
    }

    /// Snapshot live [`DecodeStats`] for `slot_idx`.
    pub fn slot_stats(&self, slot_idx: usize) -> DecodeStats {
        match self.slots.get(slot_idx) {
            Some(slot) => slot
                .stats
                .lock()
                .expect("DecodeStats mutex poisoned")
                .clone(),
            None => DecodeStats::default(),
        }
    }

    /// Snapshot live [`DecodeStats`] for all 16 slots.
    pub fn all_stats(&self) -> Vec<DecodeStats> {
        (0..self.slots.len())
            .map(|i| self.slot_stats(i))
            .collect()
    }

    /// Stop all active decoder worker threads cleanly in parallel.
    pub fn stop_all(&mut self) {
        let mut to_stop = Vec::new();
        for slot in &mut self.slots {
            if let Some(w) = slot.worker.take() {
                w.signal_stop();
                to_stop.push(w);
            }
        }
        for mut w in to_stop {
            w.finish_join();
        }
        for slot in &self.slots {
            if let Ok(mut frame) = slot.frame.lock() {
                frame.clear();
            }
            if let Ok(mut stats) = slot.stats.lock() {
                *stats = DecodeStats::default();
            }
        }
    }
}

impl Drop for DecoderPool {
    fn drop(&mut self) {
        self.stop_all();
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_slot_worker(
    slot_idx: usize,
    generation: u64,
    queue: Arc<BoundedAuQueue>,
    config: DecoderConfig,
    runtime: Result<Arc<MftRuntime>, String>,
    frame_slot: Arc<Mutex<FrameSlot>>,
    stats: Arc<Mutex<DecodeStats>>,
    repaint_cb: Option<RepaintCallback>,
) -> SlotDecoderWorker {
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let prefer_hardware = config.prefer_hardware;

    let join = thread::Builder::new()
        .name(format!("hik-mft-slot-{slot_idx}"))
        .spawn(move || {
            run_decoder_worker(
                queue,
                config,
                runtime,
                frame_slot,
                stats,
                worker_stop,
                repaint_cb,
            );
        })
        .expect("failed to spawn MFT decoder worker thread");

    SlotDecoderWorker {
        generation,
        prefer_hardware,
        stop,
        join: Some(join),
    }
}

fn to_video_codec(codec: Codec) -> VideoCodec {
    match codec {
        Codec::H264 => VideoCodec::H264,
        Codec::H265 => VideoCodec::H265,
    }
}

fn run_decoder_worker(
    queue: Arc<BoundedAuQueue>,
    config: DecoderConfig,
    runtime: Result<Arc<MftRuntime>, String>,
    frame_slot: Arc<Mutex<FrameSlot>>,
    stats: Arc<Mutex<DecodeStats>>,
    stop: Arc<AtomicBool>,
    repaint_cb: Option<RepaintCallback>,
) {
    let runtime = match runtime {
        Ok(rt) => rt,
        Err(err) => {
            if let Ok(mut st) = stats.lock() {
                st.decode_errors += 1;
                st.last_decode_error = Some(err);
            }
            if let Some(cb) = &repaint_cb {
                cb();
            }
            return;
        }
    };

    let mut decoder: Option<MftDecoder> = None;
    let mut active_codec: Option<Codec> = None;
    let mut awaiting_keyframe = true;
    let mut last_reconnect_epoch = queue.reconnect_epoch();
    let mut out_frames: Vec<DecodedFrame> = Vec::with_capacity(4);

    let mut fps_window_start = Instant::now();
    let mut fps_window_frames: u64 = 0;
    let mut last_frame_at: Option<Instant> = None;

    while !stop.load(Ordering::Relaxed) {
        let Some((au, epoch)) = queue.pop_with_epoch_timeout(DECODE_POLL_TIMEOUT) else {
            if queue.is_closed() || stop.load(Ordering::Relaxed) {
                break;
            }
            if let Some(last) = last_frame_at {
                if last.elapsed() >= FPS_IDLE_TIMEOUT {
                    if let Ok(mut st) = stats.lock() {
                        if st.decode_fps != 0.0 {
                            st.decode_fps = 0.0;
                        }
                    }
                    fps_window_start = Instant::now();
                    fps_window_frames = 0;
                    last_frame_at = None;
                }
            }
            continue;
        };

        if stop.load(Ordering::Relaxed) {
            break;
        }

        // Flush decoder reference pictures on stream disconnect/reconnect discontinuity.
        if epoch != last_reconnect_epoch {
            last_reconnect_epoch = epoch;
            if let Some(dec) = decoder.as_mut() {
                let _ = dec.flush();
            }
            awaiting_keyframe = true;
        }

        // Re-initialize decoder lazily on first AU or if codec changes mid-stream.
        if active_codec != Some(au.codec) || decoder.is_none() {
            decoder = None;
            active_codec = None;
            awaiting_keyframe = true;

            match MftDecoder::with_runtime(
                Arc::clone(&runtime),
                to_video_codec(au.codec),
                config.clone(),
            ) {
                Ok(dec) => {
                    let backend = dec.backend().clone();
                    if let Ok(mut st) = stats.lock() {
                        st.backend = Some(backend);
                        st.codec = Some(au.codec);
                        st.last_decode_error = None;
                    }
                    active_codec = Some(au.codec);
                    decoder = Some(dec);
                }
                Err(e) => {
                    if let Ok(mut st) = stats.lock() {
                        st.codec = Some(au.codec);
                        st.decode_errors += 1;
                        st.last_decode_error = Some(e.to_string());
                    }
                    if let Some(cb) = &repaint_cb {
                        cb();
                    }
                    // Avoid tight spinning if a codec is unsupported on this machine.
                    thread::sleep(Duration::from_millis(250));
                    continue;
                }
            }
        }

        if awaiting_keyframe {
            if !au.is_keyframe {
                continue;
            }
            awaiting_keyframe = false;
        }

        let Some(dec) = decoder.as_mut() else {
            continue;
        };

        out_frames.clear();
        match dec.decode_access_unit(&au.data, au.pts_100ns, au.is_keyframe, &mut out_frames) {
            Ok(()) => {
                if out_frames.is_empty() {
                    continue;
                }

                if stop.load(Ordering::Relaxed) {
                    break;
                }

                let decoded_count = out_frames.len() as u64;
                // Keep only the latest decoded frame; recycle any intermediate buffers.
                let mut latest = out_frames.pop().expect("non-empty out_frames");
                for old in out_frames.drain(..) {
                    dec.recycle_buffer(old.rgba);
                }

                let w = latest.width;
                let h = latest.height;
                let pts = latest.pts_100ns;

                if let Ok(mut slot) = frame_slot.lock() {
                    slot.publish_frame(w, h, pts, &mut latest.rgba);
                }
                if latest.rgba.capacity() > 0 {
                    dec.recycle_buffer(latest.rgba);
                }

                let now = Instant::now();
                last_frame_at = Some(now);
                fps_window_frames += decoded_count;
                let elapsed = fps_window_start.elapsed();
                let mut updated_fps = None;
                if elapsed >= FPS_WINDOW_DURATION {
                    let fps = fps_window_frames as f32 / elapsed.as_secs_f32();
                    updated_fps = Some(fps);
                    fps_window_start = now;
                    fps_window_frames = 0;
                }

                let backend = dec.backend().clone();
                if let Ok(mut st) = stats.lock() {
                    st.backend = Some(backend);
                    st.codec = Some(au.codec);
                    st.width = w;
                    st.height = h;
                    st.frames_decoded += decoded_count;
                    if let Some(fps) = updated_fps {
                        st.decode_fps = fps;
                    } else if st.decode_fps == 0.0 && st.frames_decoded >= 2 {
                        let secs = elapsed.as_secs_f32().max(0.05);
                        st.decode_fps = (fps_window_frames as f32 / secs).min(120.0);
                    }
                    st.last_decode_error = None;
                }

                if let Some(cb) = &repaint_cb {
                    cb();
                }
            }
            Err(e) => {
                let err_msg = e.to_string();
                let _ = dec.flush();
                awaiting_keyframe = true;
                let backend = dec.backend().clone();
                if let Ok(mut st) = stats.lock() {
                    st.backend = Some(backend);
                    st.decode_errors += 1;
                    st.last_decode_error = Some(err_msg);
                }
                if let Some(cb) = &repaint_cb {
                    cb();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_slot_recycles_buffers_without_allocations() {
        let mut slot = FrameSlot::new();
        let mut ui_buf = Vec::new();

        // Warmup frames 1 and 2 establish buffers in the ring.
        let mut prod1 = vec![0xAAu8; 64];
        slot.publish_frame(4, 4, 100, &mut prod1);
        assert_eq!(slot.frame_seq, 1);
        assert_eq!(slot.take_frame_into(0, &mut ui_buf), Some((4, 4, 100, 1)));
        assert_eq!(ui_buf, vec![0xAAu8; 64]);

        let mut prod2 = vec![0xBBu8; 64];
        slot.publish_frame(4, 4, 200, &mut prod2);
        assert_eq!(slot.take_frame_into(1, &mut ui_buf), Some((4, 4, 200, 2)));
        assert_eq!(ui_buf, vec![0xBBu8; 64]);

        // Frame 3 should hand back the recycled 64-byte capacity buffer to the producer.
        let mut prod3 = vec![0xCCu8; 64];
        slot.publish_frame(4, 4, 300, &mut prod3);
        assert!(prod3.capacity() >= 64);
        assert!(prod3.is_empty());
        assert_eq!(slot.take_frame_into(2, &mut ui_buf), Some((4, 4, 300, 3)));
        assert_eq!(ui_buf, vec![0xCCu8; 64]);
        // Duplicate seq returns None.
        assert_eq!(slot.take_frame_into(3, &mut ui_buf), None);
    }
}
