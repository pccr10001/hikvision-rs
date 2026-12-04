//! Native Windows `waveOut` audio playback engine for [`hik_rs::BoundedAudioQueue`].
//!
//! Decodes G.711 A-law / μ-law / PCM16LE in pure Rust via [`hik_rs::decode_audio_to_pcm16`]
//! and raw AAC-LC frames via Windows' built-in [`hik_mft::MftAacDecoder`], then streams
//! volume-scaled 16-bit signed PCM directly to the default Windows audio output device
//! (`WAVE_MAPPER`) with zero external codecs or third-party audio dependencies.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use hik_rs::{decode_audio_to_pcm16, AudioCodec, AudioFrame, BoundedAudioQueue};

/// Active audio slot binding passed from the UI to [`AudioPlayer`].
#[derive(Clone)]
pub struct AudioSlotTarget {
    pub slot_idx: usize,
    pub generation: u64,
    pub queue: Arc<BoundedAudioQueue>,
}

struct SharedControl {
    target: Mutex<Option<AudioSlotTarget>>,
    wake: Condvar,
    switch_seq: AtomicU64,
    volume_bits: AtomicU32,
    muted: AtomicBool,
    stop: AtomicBool,
}

/// Scales signed 16-bit PCM samples in-place by `volume` (`0.0..=1.0`), or silences when `muted`.
///
/// Uses a smooth perceptual exponent (`volume^1.5`) so mid-range slider positions
/// sound natural while `0.0` is exact silence and `1.0` is exact unity gain.
pub fn apply_volume_pcm16(samples: &mut [i16], volume: f32, muted: bool) {
    let clamped = volume.clamp(0.0, 1.0);
    if muted || clamped <= 0.0001 {
        samples.fill(0);
        return;
    }
    if clamped >= 0.9999 {
        return;
    }
    let gain = clamped.powf(1.5);
    for s in samples.iter_mut() {
        let scaled = (f32::from(*s) * gain).round() as i32;
        *s = scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

/// Background audio playback controller with lock-free volume/mute and instant slot switching.
pub struct AudioPlayer {
    ctrl: Arc<SharedControl>,
    worker: Option<JoinHandle<()>>,
}

impl AudioPlayer {
    /// Spawns the background audio playback worker.
    pub fn new(initial_volume: f32, initial_muted: bool) -> Self {
        let clamped = initial_volume.clamp(0.0, 1.0);
        let ctrl = Arc::new(SharedControl {
            target: Mutex::new(None),
            wake: Condvar::new(),
            switch_seq: AtomicU64::new(0),
            volume_bits: AtomicU32::new(clamped.to_bits()),
            muted: AtomicBool::new(initial_muted),
            stop: AtomicBool::new(false),
        });

        let worker_ctrl = Arc::clone(&ctrl);
        let worker = thread::Builder::new()
            .name("hik-audio-out".into())
            .spawn(move || run_audio_worker(worker_ctrl))
            .ok();

        Self { ctrl, worker }
    }

    /// Sets playback volume (`0.0` = silence, `1.0` = full scale).
    pub fn set_volume(&self, volume: f32) {
        let clamped = volume.clamp(0.0, 1.0);
        self.ctrl
            .volume_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    /// Returns the current playback volume (`0.0..=1.0`).
    pub fn volume(&self) -> f32 {
        f32::from_bits(self.ctrl.volume_bits.load(Ordering::Relaxed)).clamp(0.0, 1.0)
    }

    /// Mutes or unmutes playback immediately.
    pub fn set_muted(&self, muted: bool) {
        let prev = self.ctrl.muted.swap(muted, Ordering::SeqCst);
        if prev != muted {
            // Wake worker so muting flushes queued waveOut audio without delay.
            self.ctrl.wake.notify_all();
        }
    }

    /// Returns `true` if audio output is currently muted.
    pub fn is_muted(&self) -> bool {
        self.ctrl.muted.load(Ordering::Relaxed)
    }

    /// Binds playback to a specific preview slot (or `None` to pause audio).
    ///
    /// Cheap to call on every UI frame: only triggers a reset when the target
    /// `(slot_idx, generation)` actually changes.
    pub fn sync_slot(&self, next: Option<AudioSlotTarget>) {
        let mut guard = self.ctrl.target.lock().expect("audio target lock poisoned");
        let unchanged = match (guard.as_ref(), next.as_ref()) {
            (None, None) => true,
            (Some(a), Some(b)) => a.slot_idx == b.slot_idx && a.generation == b.generation,
            _ => false,
        };
        if unchanged {
            return;
        }
        *guard = next;
        self.ctrl.switch_seq.fetch_add(1, Ordering::SeqCst);
        self.ctrl.wake.notify_all();
    }

    /// Stops playback and joins the background worker thread.
    pub fn stop(&mut self) {
        self.ctrl.stop.store(true, Ordering::SeqCst);
        {
            let mut guard = self.ctrl.target.lock().expect("audio target lock poisoned");
            *guard = None;
        }
        self.ctrl.switch_seq.fetch_add(1, Ordering::SeqCst);
        self.ctrl.wake.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_audio_worker(ctrl: Arc<SharedControl>) {
    let mut sink = AudioSink::new();
    let mut aac_decoder: Option<AacDecoderState> = None;
    let mut pcm_buf: Vec<i16> = Vec::with_capacity(4096);
    let mut observed_seq = ctrl.switch_seq.load(Ordering::SeqCst);
    let mut last_muted = ctrl.muted.load(Ordering::Relaxed);
    let mut reopen_backoff_until: Option<Instant> = None;

    while !ctrl.stop.load(Ordering::Relaxed) {
        // Grab active target or sleep until a slot is bound or stop is signaled.
        let target = {
            let mut guard = ctrl.target.lock().expect("audio target lock poisoned");
            while guard.is_none() && !ctrl.stop.load(Ordering::Relaxed) {
                sink.reset();
                aac_decoder = None;
                guard = ctrl
                    .wake
                    .wait_timeout(guard, Duration::from_millis(50))
                    .expect("audio wake condvar poisoned")
                    .0;
            }
            guard.clone()
        };

        if ctrl.stop.load(Ordering::Relaxed) {
            break;
        }

        let Some(target) = target else {
            continue;
        };

        // Detect slot switch: flush audio output and discard stale queued audio so live playback starts immediately.
        let cur_seq = ctrl.switch_seq.load(Ordering::SeqCst);
        if cur_seq != observed_seq {
            observed_seq = cur_seq;
            sink.reset();
            aac_decoder = None;
            reopen_backoff_until = None;
            drain_to_latest(&target.queue, 1);
        }

        // Pop the next audio frame with a short timeout so mute/switch/stop remain snappy.
        let frame = match target.queue.pop_timeout(Duration::from_millis(25)) {
            Some(f) => f,
            None => {
                let muted = ctrl.muted.load(Ordering::Relaxed);
                if muted && !last_muted {
                    sink.reset();
                }
                last_muted = muted;
                continue;
            }
        };

        if ctrl.stop.load(Ordering::Relaxed)
            || ctrl.switch_seq.load(Ordering::SeqCst) != observed_seq
        {
            continue;
        }

        let muted = ctrl.muted.load(Ordering::Relaxed);
        let volume = f32::from_bits(ctrl.volume_bits.load(Ordering::Relaxed));
        if muted || volume <= 0.0001 {
            if !last_muted {
                sink.reset();
            }
            last_muted = true;
            // Discard audio frames while muted so unmuting resumes at the live edge.
            continue;
        }
        if last_muted {
            last_muted = false;
            drain_to_latest(&target.queue, 1);
        }

        // Keep latency tight if the queue backed up while the output device was busy.
        if target.queue.len() > 8 {
            drain_to_latest(&target.queue, 2);
        }

        // Decode frame into PCM16.
        pcm_buf.clear();
        let decoded_fmt = decode_frame_to_pcm16(&frame, &mut aac_decoder, &mut pcm_buf);
        let Some((sample_rate, channels)) = decoded_fmt else {
            continue;
        };
        if pcm_buf.is_empty() {
            continue;
        }

        apply_volume_pcm16(&mut pcm_buf, volume, false);

        if let Some(until) = reopen_backoff_until {
            if Instant::now() < until {
                continue;
            }
            reopen_backoff_until = None;
        }

        if let Err(_e) = sink.write_pcm(sample_rate, channels, &pcm_buf, &ctrl, observed_seq) {
            // Device unavailable or disconnected (e.g. headless machine or unplugged headphones):
            // back off briefly so we never burn CPU or disturb video playback.
            sink.close();
            reopen_backoff_until = Some(Instant::now() + Duration::from_secs(2));
        }
    }

    sink.close();
}

/// Drops oldest queued audio frames until at most `keep` remain.
fn drain_to_latest(queue: &BoundedAudioQueue, keep: usize) {
    while queue.len() > keep {
        if queue.pop_timeout(Duration::ZERO).is_none() {
            break;
        }
    }
}

struct AacDecoderState {
    sample_rate: u32,
    channels: u16,
    decoder: hik_mft::MftAacDecoder,
}

fn decode_frame_to_pcm16(
    frame: &AudioFrame,
    aac_state: &mut Option<AacDecoderState>,
    out_pcm: &mut Vec<i16>,
) -> Option<(u32, u16)> {
    match frame.codec {
        AudioCodec::G711Alaw | AudioCodec::G711Ulaw | AudioCodec::Pcm16Le => {
            decode_audio_to_pcm16(frame, out_pcm);
            Some((frame.sample_rate.max(8000), frame.channels.clamp(1, 2)))
        }
        AudioCodec::Aac => {
            let sr = frame.sample_rate.max(8000);
            let ch = frame.channels.clamp(1, 8);
            let needs_new = match aac_state {
                Some(st) => st.sample_rate != sr || st.channels != ch,
                None => true,
            };
            if needs_new {
                *aac_state = None;
                let asc = hik_rs::aac_lc_audio_specific_config(sr, ch);
                match hik_mft::MftAacDecoder::new(sr, ch, Some(&asc)) {
                    Ok(decoder) => {
                        *aac_state = Some(AacDecoderState {
                            sample_rate: sr,
                            channels: ch,
                            decoder,
                        });
                    }
                    Err(_) => return None,
                }
            }
            let st = aac_state.as_mut()?;
            match st.decoder.decode_frame(&frame.payload, out_pcm) {
                Ok((out_sr, out_ch)) => Some((out_sr, out_ch)),
                Err(_) => {
                    // Flush on corrupted AAC frame and recover cleanly on the next packet.
                    let _ = st.decoder.flush();
                    None
                }
            }
        }
    }
}

// ============================================================================
// Platform audio output sink (Windows native `waveOut`, no-op on other OSes)
// ============================================================================

#[cfg(windows)]
mod platform {
    use std::mem::size_of;
    use std::sync::atomic::Ordering;

    use windows::core::PSTR;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Media::Audio::{
        waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader,
        waveOutWrite, CALLBACK_EVENT, HWAVEOUT, WAVEFORMATEX, WAVEHDR, WAVE_FORMAT_PCM,
        WAVE_MAPPER, WHDR_DONE,
    };
    use windows::Win32::Media::MMSYSERR_NOERROR;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    use super::SharedControl;

    const NUM_WAVE_SLOTS: usize = 8;

    struct WaveSlot {
        hdr: Box<WAVEHDR>,
        pcm: Vec<i16>,
        prepared: bool,
    }

    impl WaveSlot {
        fn new() -> Self {
            Self {
                hdr: Box::new(WAVEHDR::default()),
                pcm: Vec::new(),
                prepared: false,
            }
        }
    }

    pub(super) struct AudioSink {
        handle: Option<HWAVEOUT>,
        event: Option<HANDLE>,
        sample_rate: u32,
        channels: u16,
        slots: Vec<WaveSlot>,
        next_slot: usize,
    }

    impl AudioSink {
        pub(super) fn new() -> Self {
            Self {
                handle: None,
                event: None,
                sample_rate: 0,
                channels: 0,
                slots: (0..NUM_WAVE_SLOTS).map(|_| WaveSlot::new()).collect(),
                next_slot: 0,
            }
        }

        fn ensure_open(&mut self, sample_rate: u32, channels: u16) -> Result<(), u32> {
            if self.handle.is_some()
                && self.sample_rate == sample_rate
                && self.channels == channels
            {
                return Ok(());
            }
            self.close();

            let event = unsafe { CreateEventW(None, false, false, None) }.map_err(|_| 1u32)?;
            let block_align = channels.saturating_mul(2);
            let avg_bytes_per_sec = sample_rate.saturating_mul(u32::from(block_align));
            let fmt = WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_PCM as u16,
                nChannels: channels,
                nSamplesPerSec: sample_rate,
                nAvgBytesPerSec: avg_bytes_per_sec,
                nBlockAlign: block_align,
                wBitsPerSample: 16,
                cbSize: 0,
            };

            let mut hwo = HWAVEOUT::default();
            let rc = unsafe {
                waveOutOpen(
                    Some(&mut hwo),
                    WAVE_MAPPER,
                    &fmt,
                    event.0 as usize,
                    0,
                    CALLBACK_EVENT,
                )
            };
            if rc != MMSYSERR_NOERROR {
                unsafe {
                    let _ = CloseHandle(event);
                }
                return Err(rc);
            }

            self.handle = Some(hwo);
            self.event = Some(event);
            self.sample_rate = sample_rate;
            self.channels = channels;
            self.next_slot = 0;
            Ok(())
        }

        pub(super) fn write_pcm(
            &mut self,
            sample_rate: u32,
            channels: u16,
            pcm: &[i16],
            ctrl: &SharedControl,
            observed_seq: u64,
        ) -> Result<(), u32> {
            self.ensure_open(sample_rate, channels)?;
            let hwo = self.handle.ok_or(1u32)?;
            let event = self.event.ok_or(1u32)?;

            let slot_idx = self.next_slot;

            // Wait until the ring slot finishes playback, aborting immediately on mute/switch/stop.
            loop {
                if ctrl.stop.load(Ordering::Relaxed)
                    || ctrl.muted.load(Ordering::Relaxed)
                    || ctrl.switch_seq.load(Ordering::SeqCst) != observed_seq
                {
                    self.reset();
                    return Ok(());
                }

                let slot = &self.slots[slot_idx];
                if !slot.prepared || (slot.hdr.dwFlags & WHDR_DONE) != 0 {
                    break;
                }
                unsafe {
                    let _ = WaitForSingleObject(event, 20);
                }
            }

            let slot = &mut self.slots[slot_idx];
            if slot.prepared {
                unsafe {
                    let _ = waveOutUnprepareHeader(
                        hwo,
                        &mut *slot.hdr as *mut WAVEHDR,
                        size_of::<WAVEHDR>() as u32,
                    );
                }
                slot.prepared = false;
            }

            slot.pcm.clear();
            slot.pcm.extend_from_slice(pcm);
            let byte_len = (slot.pcm.len() * size_of::<i16>()) as u32;
            *slot.hdr = WAVEHDR {
                lpData: PSTR(slot.pcm.as_mut_ptr() as *mut u8),
                dwBufferLength: byte_len,
                dwBytesRecorded: 0,
                dwUser: 0,
                dwFlags: 0,
                dwLoops: 0,
                lpNext: std::ptr::null_mut(),
                reserved: 0,
            };

            let rc_prep = unsafe {
                waveOutPrepareHeader(
                    hwo,
                    &mut *slot.hdr as *mut WAVEHDR,
                    size_of::<WAVEHDR>() as u32,
                )
            };
            if rc_prep != MMSYSERR_NOERROR {
                return Err(rc_prep);
            }
            slot.prepared = true;

            let rc_write = unsafe {
                waveOutWrite(
                    hwo,
                    &mut *slot.hdr as *mut WAVEHDR,
                    size_of::<WAVEHDR>() as u32,
                )
            };
            if rc_write != MMSYSERR_NOERROR {
                unsafe {
                    let _ = waveOutUnprepareHeader(
                        hwo,
                        &mut *slot.hdr as *mut WAVEHDR,
                        size_of::<WAVEHDR>() as u32,
                    );
                }
                slot.prepared = false;
                return Err(rc_write);
            }

            self.next_slot = (self.next_slot + 1) % self.slots.len();
            Ok(())
        }

        pub(super) fn reset(&mut self) {
            let Some(hwo) = self.handle else {
                return;
            };
            unsafe {
                let _ = waveOutReset(hwo);
            }
            for slot in &mut self.slots {
                if slot.prepared {
                    unsafe {
                        let _ = waveOutUnprepareHeader(
                            hwo,
                            &mut *slot.hdr as *mut WAVEHDR,
                            size_of::<WAVEHDR>() as u32,
                        );
                    }
                    slot.prepared = false;
                }
            }
            self.next_slot = 0;
        }

        pub(super) fn close(&mut self) {
            self.reset();
            if let Some(hwo) = self.handle.take() {
                unsafe {
                    let _ = waveOutClose(hwo);
                }
            }
            if let Some(event) = self.event.take() {
                if !event.0.is_null() {
                    unsafe {
                        let _ = CloseHandle(event);
                    }
                }
            }
            self.sample_rate = 0;
            self.channels = 0;
        }
    }

    impl Drop for AudioSink {
        fn drop(&mut self) {
            self.close();
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use super::SharedControl;

    pub(super) struct AudioSink;

    impl AudioSink {
        pub(super) fn new() -> Self {
            Self
        }

        pub(super) fn write_pcm(
            &mut self,
            _sample_rate: u32,
            _channels: u16,
            _pcm: &[i16],
            _ctrl: &SharedControl,
            _observed_seq: u64,
        ) -> Result<(), u32> {
            Ok(())
        }

        pub(super) fn reset(&mut self) {}
        pub(super) fn close(&mut self) {}
    }
}

use platform::AudioSink;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_scaling_and_mute_behavior() {
        let mut unity = vec![10000i16, -20000, 32767, -32768];
        apply_volume_pcm16(&mut unity, 1.0, false);
        assert_eq!(unity, vec![10000, -20000, 32767, -32768]);

        let mut half = vec![10000i16, -20000];
        apply_volume_pcm16(&mut half, 0.5, false);
        // 0.5^1.5 ≈ 0.35355
        assert!(half[0] > 3000 && half[0] < 4000, "got {}", half[0]);
        assert!(half[1] < -6000 && half[1] > -8000, "got {}", half[1]);

        let mut muted = vec![12345i16, -12345];
        apply_volume_pcm16(&mut muted, 0.8, true);
        assert_eq!(muted, vec![0, 0]);

        let mut zero = vec![12345i16, -12345];
        apply_volume_pcm16(&mut zero, 0.0, false);
        assert_eq!(zero, vec![0, 0]);
    }
}
