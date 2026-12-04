//! Pure-Rust ISO-BMFF (`.mp4`) muxer for Annex-B H.264/H.265 video and AAC/G.711 audio.
//!
//! Streams media bytes directly into the `mdat` box as frames arrive (keeping memory
//! usage minimal even for long recordings) and writes a standard `moov` box with
//! keyframe sync tables (`stss`) on [`Mp4Writer::finish`] so exported clips play
//! directly in Windows Media Player, VLC, QuickTime, and browsers with zero `ffmpeg`.

use std::io::{self, Seek, SeekFrom, Write};

use crate::audio::{aac_lc_audio_specific_config, AudioCodec, AudioFrame};
use crate::rtp::{AccessUnit, Codec};

const VIDEO_TIMESCALE: u32 = 90_000;

struct VideoSampleMeta {
    size: u32,
    offset: u64,
    pts_90k: u64,
    is_keyframe: bool,
}

struct AudioChunkMeta {
    offset: u64,
    /// Number of MP4 audio samples in this chunk:
    /// * AAC: `1` access unit (1024 PCM frames)
    /// * G.711 A-law / μ-law: number of bytes (each byte = 1 sample @ sample_rate)
    /// * PCM16LE: number of PCM frames (`bytes / (2 * channels)`)
    sample_count: u32,
    /// Byte size of the chunk (used by AAC `stsz`).
    byte_size: u32,
}

/// Streaming ISO-BMFF (`.mp4`) muxer for Hikvision recordings.
pub struct Mp4Writer<W: Write + Seek> {
    writer: W,
    mdat_start: u64,
    mdat_data_start: u64,
    cur_pos: u64,

    video_codec: Option<Codec>,
    width: u32,
    height: u32,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    video_samples: Vec<VideoSampleMeta>,
    first_video_pts: Option<u64>,

    audio_codec: Option<AudioCodec>,
    audio_sample_rate: u32,
    audio_channels: u16,
    audio_chunks: Vec<AudioChunkMeta>,

    finished: bool,
}

impl<W: Write + Seek> Mp4Writer<W> {
    /// Creates a new `.mp4` writer and emits the `ftyp` header + 64-bit `mdat` placeholder.
    pub fn new(mut writer: W) -> io::Result<Self> {
        // `ftyp` box: major_brand="isom", minor_version=512, compatible=["isom","iso2","avc1","mp41","hvc1"]
        let ftyp: [u8; 36] = [
            0, 0, 0, 36, b'f', b't', b'y', b'p', b'i', b's', b'o', b'm', 0, 0, 2, 0, b'i', b's',
            b'o', b'm', b'i', b's', b'o', b'2', b'a', b'v', b'c', b'1', b'h', b'v', b'c', b'1',
            b'm', b'p', b'4', b'1',
        ];
        writer.write_all(&ftyp)?;

        // 16-byte 64-bit `mdat` header (`size = 1`, `type = "mdat"`, `largesize = 0` patched in finish())
        let mdat_start = ftyp.len() as u64;
        let mdat_hdr: [u8; 16] = [
            0, 0, 0, 1, b'm', b'd', b'a', b't', 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        writer.write_all(&mdat_hdr)?;
        let mdat_data_start = mdat_start + mdat_hdr.len() as u64;

        Ok(Self {
            writer,
            mdat_start,
            mdat_data_start,
            cur_pos: mdat_data_start,
            video_codec: None,
            width: 0,
            height: 0,
            vps: Vec::new(),
            sps: Vec::new(),
            pps: Vec::new(),
            video_samples: Vec::new(),
            first_video_pts: None,
            audio_codec: None,
            audio_sample_rate: 0,
            audio_channels: 0,
            audio_chunks: Vec::new(),
            finished: false,
        })
    }

    /// Number of video frames muxed so far.
    pub fn video_frame_count(&self) -> usize {
        self.video_samples.len()
    }

    /// Number of audio chunks muxed so far.
    pub fn audio_chunk_count(&self) -> usize {
        self.audio_chunks.len()
    }

    /// Total bytes written into the `mdat` payload so far.
    pub fn media_bytes_written(&self) -> u64 {
        self.cur_pos.saturating_sub(self.mdat_data_start)
    }

    /// Appends one Annex-B video [`AccessUnit`] into the MP4 stream.
    ///
    /// Automatically extracts VPS/SPS/PPS for the decoder configuration box
    /// (`avcC` / `hvcC`) and converts Annex-B start codes into 4-byte length prefixes.
    pub fn push_video(&mut self, au: &AccessUnit) -> io::Result<()> {
        if self.finished || au.data.is_empty() {
            return Ok(());
        }
        if self.video_codec.is_none() {
            self.video_codec = Some(au.codec);
        }
        let codec = self.video_codec.unwrap_or(au.codec);

        // Extract NAL units from Annex-B stream and keep non-parameter-set NALs for mdat.
        let mut sample_bytes: Vec<u8> = Vec::with_capacity(au.data.len() + 32);
        let mut has_vcl = false;
        let mut detected_keyframe = au.is_keyframe;

        for nal in split_annexb_nals(&au.data) {
            if nal.is_empty() {
                continue;
            }
            match codec {
                Codec::H264 => {
                    let nt = nal[0] & 0x1f;
                    match nt {
                        7 => {
                            if self.sps.is_empty() {
                                self.sps = nal.to_vec();
                                if let Some((w, h)) = parse_h264_sps_dimensions(nal) {
                                    self.width = w;
                                    self.height = h;
                                }
                            }
                            continue;
                        }
                        8 => {
                            if self.pps.is_empty() {
                                self.pps = nal.to_vec();
                            }
                            continue;
                        }
                        9 => continue, // AUD
                        5 => {
                            has_vcl = true;
                            detected_keyframe = true;
                        }
                        1..=4 => {
                            has_vcl = true;
                        }
                        _ => {}
                    }
                }
                Codec::H265 => {
                    let nt = (nal[0] >> 1) & 0x3f;
                    match nt {
                        32 => {
                            if self.vps.is_empty() {
                                self.vps = nal.to_vec();
                            }
                            continue;
                        }
                        33 => {
                            if self.sps.is_empty() {
                                self.sps = nal.to_vec();
                                if let Some((w, h)) = parse_h265_sps_dimensions(nal) {
                                    self.width = w;
                                    self.height = h;
                                }
                            }
                            continue;
                        }
                        34 => {
                            if self.pps.is_empty() {
                                self.pps = nal.to_vec();
                            }
                            continue;
                        }
                        35 => continue, // AUD
                        16..=21 => {
                            has_vcl = true;
                            detected_keyframe = true;
                        }
                        0..=15 => {
                            has_vcl = true;
                        }
                        _ => {}
                    }
                }
            }

            sample_bytes.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            sample_bytes.extend_from_slice(nal);
        }

        if !has_vcl || sample_bytes.is_empty() {
            return Ok(());
        }

        // Wait until we have seen the first keyframe + parameter sets so the clip starts cleanly.
        if self.video_samples.is_empty() && !detected_keyframe {
            return Ok(());
        }

        // Convert 100ns PTS into 90 kHz ticks.
        let pts_90k = ((au.pts_100ns.max(0) as u128 * u128::from(VIDEO_TIMESCALE)) / 10_000_000)
            as u64;
        let base = *self.first_video_pts.get_or_insert(pts_90k);
        let rel_pts = pts_90k.saturating_sub(base);

        let offset = self.cur_pos;
        self.writer.write_all(&sample_bytes)?;
        self.cur_pos += sample_bytes.len() as u64;

        self.video_samples.push(VideoSampleMeta {
            size: sample_bytes.len() as u32,
            offset,
            pts_90k: rel_pts,
            is_keyframe: detected_keyframe,
        });
        Ok(())
    }

    /// Appends one audio frame (AAC, G.711 A-law, G.711 μ-law, or PCM16LE) into the MP4 stream.
    pub fn push_audio(&mut self, frame: &AudioFrame) -> io::Result<()> {
        if self.finished || frame.payload.is_empty() {
            return Ok(());
        }
        // Only start recording audio once video has begun (or if audio-only).
        if self.video_codec.is_some() && self.video_samples.is_empty() {
            return Ok(());
        }

        let sr = frame.sample_rate.max(8000);
        let ch = frame.channels.clamp(1, 2);

        if let Some(existing_codec) = self.audio_codec {
            if existing_codec != frame.codec
                || self.audio_sample_rate != sr
                || self.audio_channels != ch
            {
                return Ok(());
            }
        } else {
            self.audio_codec = Some(frame.codec);
            self.audio_sample_rate = sr;
            self.audio_channels = ch;
        }

        let sample_count = match frame.codec {
            AudioCodec::Aac => 1u32,
            AudioCodec::G711Alaw | AudioCodec::G711Ulaw => {
                (frame.payload.len() / usize::from(ch)).max(1) as u32
            }
            AudioCodec::Pcm16Le => (frame.payload.len() / (2 * usize::from(ch))).max(1) as u32,
        };

        let offset = self.cur_pos;
        self.writer.write_all(&frame.payload)?;
        self.cur_pos += frame.payload.len() as u64;

        self.audio_chunks.push(AudioChunkMeta {
            offset,
            sample_count,
            byte_size: frame.payload.len() as u32,
        });
        Ok(())
    }

    /// Patches the `mdat` box length, appends the `moov` metadata box, and flushes.
    pub fn finish(mut self) -> io::Result<W> {
        if self.finished {
            return Ok(self.writer);
        }
        self.finished = true;

        let mdat_end = self.cur_pos;
        let mdat_size = mdat_end - self.mdat_start;

        // Patch 64-bit `mdat` largesize at `mdat_start + 8`.
        self.writer.seek(SeekFrom::Start(self.mdat_start + 8))?;
        self.writer.write_all(&mdat_size.to_be_bytes())?;

        // Seek back to end of `mdat` and write `moov`.
        self.writer.seek(SeekFrom::Start(mdat_end))?;
        let moov = self.build_moov();
        self.writer.write_all(&moov)?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    fn build_moov(&self) -> Vec<u8> {
        let video_durations = compute_video_durations(&self.video_samples);
        let video_dur_90k: u64 = video_durations.iter().map(|&d| u64::from(d)).sum();
        let movie_timescale: u32 = 1000;
        let video_dur_ms = (video_dur_90k * u64::from(movie_timescale)) / u64::from(VIDEO_TIMESCALE);

        let audio_dur_ticks: u64 = match self.audio_codec {
            Some(AudioCodec::Aac) => (self.audio_chunks.len() as u64) * 1024,
            Some(_) => self
                .audio_chunks
                .iter()
                .map(|c| u64::from(c.sample_count))
                .sum(),
            None => 0,
        };
        let audio_dur_ms = if self.audio_sample_rate > 0 {
            (audio_dur_ticks * u64::from(movie_timescale)) / u64::from(self.audio_sample_rate)
        } else {
            0
        };
        let movie_dur_ms = video_dur_ms.max(audio_dur_ms);

        let has_video = self.video_codec.is_some()
            && !self.video_samples.is_empty()
            && !self.sps.is_empty()
            && !self.pps.is_empty();
        let has_audio = self.audio_codec.is_some() && !self.audio_chunks.is_empty();
        let next_track_id: u32 = 1 + u32::from(has_video) + u32::from(has_audio);

        let mut moov_body = Vec::with_capacity(4096);
        moov_body.extend_from_slice(&build_mvhd(movie_timescale, movie_dur_ms, next_track_id));

        let mut track_id = 1u32;
        if has_video {
            let trak = self.build_video_trak(track_id, movie_dur_ms, video_dur_90k, &video_durations);
            moov_body.extend_from_slice(&trak);
            track_id += 1;
        }
        if has_audio {
            let trak = self.build_audio_trak(track_id, movie_dur_ms, audio_dur_ticks);
            moov_body.extend_from_slice(&trak);
        }

        make_box(b"moov", &moov_body)
    }

    fn build_video_trak(
        &self,
        track_id: u32,
        movie_dur_ms: u64,
        media_dur_90k: u64,
        durations: &[u32],
    ) -> Vec<u8> {
        let w = if self.width > 0 { self.width } else { 1920 };
        let h = if self.height > 0 { self.height } else { 1080 };
        let codec = self.video_codec.unwrap_or(Codec::H264);

        let tkhd = build_tkhd(track_id, movie_dur_ms, w, h, false);
        let mdhd = build_mdhd(VIDEO_TIMESCALE, media_dur_90k);
        let hdlr = build_hdlr(b"vide", "VideoHandler");

        let vmhd = make_full_box(b"vmhd", 0, 1, &[0u8; 8]);
        let dinf = build_dinf();

        let stsd_entry = match codec {
            Codec::H264 => build_avc1_entry(w as u16, h as u16, &self.sps, &self.pps),
            Codec::H265 => build_hvc1_entry(w as u16, h as u16, &self.vps, &self.sps, &self.pps),
        };
        let mut stsd_body = Vec::with_capacity(4 + stsd_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&stsd_entry);
        let stsd = make_full_box(b"stsd", 0, 0, &stsd_body);

        let stts = build_stts_from_durations(durations);

        // `stss`: 1-based indices of sync (keyframe) samples.
        let sync_indices: Vec<u32> = self
            .video_samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_keyframe)
            .map(|(i, _)| (i + 1) as u32)
            .collect();
        let mut stss_body = Vec::with_capacity(4 + sync_indices.len() * 4);
        stss_body.extend_from_slice(&(sync_indices.len() as u32).to_be_bytes());
        for idx in sync_indices {
            stss_body.extend_from_slice(&idx.to_be_bytes());
        }
        let stss = make_full_box(b"stss", 0, 0, &stss_body);

        // 1 sample per chunk -> simple and exact even when audio is interleaved.
        let mut stsc_body = Vec::with_capacity(16);
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes()); // first_chunk
        stsc_body.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk
        stsc_body.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
        let stsc = make_full_box(b"stsc", 0, 0, &stsc_body);

        let mut stsz_body = Vec::with_capacity(8 + self.video_samples.len() * 4);
        stsz_body.extend_from_slice(&0u32.to_be_bytes());
        stsz_body.extend_from_slice(&(self.video_samples.len() as u32).to_be_bytes());
        for s in &self.video_samples {
            stsz_body.extend_from_slice(&s.size.to_be_bytes());
        }
        let stsz = make_full_box(b"stsz", 0, 0, &stsz_body);

        let offsets: Vec<u64> = self.video_samples.iter().map(|s| s.offset).collect();
        let stco = build_chunk_offsets(&offsets);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        if !self.video_samples.is_empty() {
            stbl_body.extend_from_slice(&stss);
        }
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = make_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = make_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = make_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        make_box(b"trak", &trak_body)
    }

    fn build_audio_trak(&self, track_id: u32, movie_dur_ms: u64, media_dur_ticks: u64) -> Vec<u8> {
        let codec = self.audio_codec.unwrap_or(AudioCodec::G711Alaw);
        let sr = self.audio_sample_rate.max(8000);
        let ch = self.audio_channels.clamp(1, 2);

        let tkhd = build_tkhd(track_id, movie_dur_ms, 0, 0, true);
        let mdhd = build_mdhd(sr, media_dur_ticks);
        let hdlr = build_hdlr(b"soun", "SoundHandler");

        let smhd = make_full_box(b"smhd", 0, 0, &[0u8; 4]);
        let dinf = build_dinf();

        let stsd_entry = build_audio_sample_entry(codec, sr, ch);
        let mut stsd_body = Vec::with_capacity(4 + stsd_entry.len());
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&stsd_entry);
        let stsd = make_full_box(b"stsd", 0, 0, &stsd_body);

        let (stts, stsc, stsz) = match codec {
            AudioCodec::Aac => {
                // Each chunk = 1 AAC access unit = 1024 audio ticks @ sample_rate.
                let n = self.audio_chunks.len() as u32;
                let mut stts_body = Vec::with_capacity(12);
                stts_body.extend_from_slice(&1u32.to_be_bytes());
                stts_body.extend_from_slice(&n.to_be_bytes());
                stts_body.extend_from_slice(&1024u32.to_be_bytes());
                let stts = make_full_box(b"stts", 0, 0, &stts_body);

                let mut stsc_body = Vec::with_capacity(16);
                stsc_body.extend_from_slice(&1u32.to_be_bytes());
                stsc_body.extend_from_slice(&1u32.to_be_bytes());
                stsc_body.extend_from_slice(&1u32.to_be_bytes());
                stsc_body.extend_from_slice(&1u32.to_be_bytes());
                let stsc = make_full_box(b"stsc", 0, 0, &stsc_body);

                let mut stsz_body = Vec::with_capacity(8 + self.audio_chunks.len() * 4);
                stsz_body.extend_from_slice(&0u32.to_be_bytes());
                stsz_body.extend_from_slice(&n.to_be_bytes());
                for c in &self.audio_chunks {
                    stsz_body.extend_from_slice(&c.byte_size.to_be_bytes());
                }
                let stsz = make_full_box(b"stsz", 0, 0, &stsz_body);
                (stts, stsc, stsz)
            }
            AudioCodec::G711Alaw | AudioCodec::G711Ulaw | AudioCodec::Pcm16Le => {
                // Sample-based audio: each PCM/G.711 frame has duration=1 tick @ sample_rate.
                let total_samples: u32 = self
                    .audio_chunks
                    .iter()
                    .map(|c| c.sample_count)
                    .fold(0u32, |a, b| a.saturating_add(b));
                let mut stts_body = Vec::with_capacity(12);
                stts_body.extend_from_slice(&1u32.to_be_bytes());
                stts_body.extend_from_slice(&total_samples.to_be_bytes());
                stts_body.extend_from_slice(&1u32.to_be_bytes());
                let stts = make_full_box(b"stts", 0, 0, &stts_body);

                // Run-length encode `stsc` (samples_per_chunk per chunk).
                let mut stsc_entries: Vec<(u32, u32)> = Vec::new();
                for (i, c) in self.audio_chunks.iter().enumerate() {
                    if stsc_entries
                        .last()
                        .is_none_or(|&(_, spc)| spc != c.sample_count)
                    {
                        stsc_entries.push(((i + 1) as u32, c.sample_count));
                    }
                }
                let mut stsc_body = Vec::with_capacity(4 + stsc_entries.len() * 12);
                stsc_body.extend_from_slice(&(stsc_entries.len() as u32).to_be_bytes());
                for (first_chunk, spc) in stsc_entries {
                    stsc_body.extend_from_slice(&first_chunk.to_be_bytes());
                    stsc_body.extend_from_slice(&spc.to_be_bytes());
                    stsc_body.extend_from_slice(&1u32.to_be_bytes());
                }
                let stsc = make_full_box(b"stsc", 0, 0, &stsc_body);

                let bytes_per_sample: u32 = match codec {
                    AudioCodec::Pcm16Le => 2 * u32::from(ch),
                    _ => u32::from(ch),
                };
                let mut stsz_body = Vec::with_capacity(8);
                stsz_body.extend_from_slice(&bytes_per_sample.to_be_bytes());
                stsz_body.extend_from_slice(&total_samples.to_be_bytes());
                let stsz = make_full_box(b"stsz", 0, 0, &stsz_body);
                (stts, stsc, stsz)
            }
        };

        let offsets: Vec<u64> = self.audio_chunks.iter().map(|c| c.offset).collect();
        let stco = build_chunk_offsets(&offsets);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = make_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&smhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = make_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = make_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        make_box(b"trak", &trak_body)
    }
}

fn compute_video_durations(samples: &[VideoSampleMeta]) -> Vec<u32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let default_dur: u32 = 3600; // 25 fps @ 90kHz fallback
    let mut durs = Vec::with_capacity(samples.len());
    for i in 0..samples.len() {
        if i + 1 < samples.len() {
            let delta = samples[i + 1].pts_90k.saturating_sub(samples[i].pts_90k);
            // Clamp pathological gaps/duplicates to sensible bounds (1ms .. 2s).
            let clamped = if (90..=180_000).contains(&delta) {
                delta as u32
            } else {
                durs.last().copied().unwrap_or(default_dur)
            };
            durs.push(clamped);
        } else {
            durs.push(durs.last().copied().unwrap_or(default_dur));
        }
    }
    durs
}

fn build_stts_from_durations(durations: &[u32]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &d in durations {
        if let Some(last) = runs.last_mut() {
            if last.1 == d {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, d));
    }
    let mut body = Vec::with_capacity(4 + runs.len() * 8);
    body.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (count, delta) in runs {
        body.extend_from_slice(&count.to_be_bytes());
        body.extend_from_slice(&delta.to_be_bytes());
    }
    make_full_box(b"stts", 0, 0, &body)
}

fn build_chunk_offsets(offsets: &[u64]) -> Vec<u8> {
    let needs_64 = offsets.iter().any(|&o| o > u32::MAX as u64);
    if needs_64 {
        let mut body = Vec::with_capacity(4 + offsets.len() * 8);
        body.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
        for &o in offsets {
            body.extend_from_slice(&o.to_be_bytes());
        }
        make_full_box(b"co64", 0, 0, &body)
    } else {
        let mut body = Vec::with_capacity(4 + offsets.len() * 4);
        body.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
        for &o in offsets {
            body.extend_from_slice(&(o as u32).to_be_bytes());
        }
        make_full_box(b"stco", 0, 0, &body)
    }
}

fn make_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn make_full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let total = (12 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    let vf = (u32::from(version) << 24) | (flags & 0x00ff_ffff);
    out.extend_from_slice(&vf.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn build_mvhd(timescale: u32, duration: u64, next_track_id: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(100);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    body.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    body.extend_from_slice(&timescale.to_be_bytes());
    body.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    body.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    body.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    body.extend_from_slice(&[0u8; 10]); // reserved
    // Unity 3x3 matrix
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        body.extend_from_slice(&v.to_be_bytes());
    }
    body.extend_from_slice(&[0u8; 24]); // pre_defined
    body.extend_from_slice(&next_track_id.to_be_bytes());
    make_full_box(b"mvhd", 0, 0, &body)
}

fn build_tkhd(track_id: u32, duration: u64, width: u32, height: u32, is_audio: bool) -> Vec<u8> {
    let mut body = Vec::with_capacity(84);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation
    body.extend_from_slice(&0u32.to_be_bytes()); // modification
    body.extend_from_slice(&track_id.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes()); // reserved
    body.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    body.extend_from_slice(&[0u8; 8]); // reserved
    body.extend_from_slice(&0u16.to_be_bytes()); // layer
    body.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    body.extend_from_slice(&(if is_audio { 0x0100u16 } else { 0u16 }).to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        body.extend_from_slice(&v.to_be_bytes());
    }
    body.extend_from_slice(&(width << 16).to_be_bytes());
    body.extend_from_slice(&(height << 16).to_be_bytes());
    make_full_box(b"tkhd", 0, 3, &body) // flags=3: track_enabled | track_in_movie
}

fn build_mdhd(timescale: u32, duration: u64) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(&0u32.to_be_bytes()); // creation
    body.extend_from_slice(&0u32.to_be_bytes()); // modification
    body.extend_from_slice(&timescale.to_be_bytes());
    body.extend_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    body.extend_from_slice(&0x55c4u16.to_be_bytes()); // language "und"
    body.extend_from_slice(&0u16.to_be_bytes());
    make_full_box(b"mdhd", 0, 0, &body)
}

fn build_hdlr(handler_type: &[u8; 4], name: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(24 + name.len());
    body.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    body.extend_from_slice(handler_type);
    body.extend_from_slice(&[0u8; 12]); // reserved
    body.extend_from_slice(name.as_bytes());
    body.push(0);
    make_full_box(b"hdlr", 0, 0, &body)
}

fn build_dinf() -> Vec<u8> {
    let url_box = make_full_box(b"url ", 0, 1, &[]); // flag 1 = self-contained
    let mut dref_body = Vec::with_capacity(4 + url_box.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    let dref = make_full_box(b"dref", 0, 0, &dref_body);
    make_box(b"dinf", &dref)
}

fn build_visual_sample_entry_prefix(width: u16, height: u16) -> Vec<u8> {
    let mut b = Vec::with_capacity(78);
    b.extend_from_slice(&[0u8; 6]); // reserved
    b.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    b.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
    b.extend_from_slice(&width.to_be_bytes());
    b.extend_from_slice(&height.to_be_bytes());
    b.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution 72 dpi
    b.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution 72 dpi
    b.extend_from_slice(&0u32.to_be_bytes()); // reserved
    b.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    b.extend_from_slice(&[0u8; 32]); // compressorname
    b.extend_from_slice(&0x0018u16.to_be_bytes()); // depth 24-bit
    b.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1
    b
}

fn build_avc1_entry(width: u16, height: u16, sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let mut avcc = Vec::with_capacity(16 + sps.len() + pps.len());
    avcc.push(1); // configurationVersion
    avcc.push(sps.get(1).copied().unwrap_or(0x4d)); // AVCProfileIndication
    avcc.push(sps.get(2).copied().unwrap_or(0x00)); // profile_compatibility
    avcc.push(sps.get(3).copied().unwrap_or(0x28)); // AVCLevelIndication
    avcc.push(0xff); // lengthSizeMinusOne = 3 (4-byte length)
    avcc.push(0xe1); // numOfSequenceParameterSets = 1
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1); // numOfPictureParameterSets = 1
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);

    let mut body = build_visual_sample_entry_prefix(width, height);
    body.extend_from_slice(&make_box(b"avcC", &avcc));
    make_box(b"avc1", &body)
}

fn build_hvc1_entry(width: u16, height: u16, vps: &[u8], sps: &[u8], pps: &[u8]) -> Vec<u8> {
    // Extract 12-byte profile_tier_level from SPS RBSP bytes [1..13] if available.
    let sps_rbsp = if sps.len() > 2 {
        strip_emulation_prevention(&sps[2..])
    } else {
        Vec::new()
    };
    let mut ptl = [0u8; 12];
    if sps_rbsp.len() >= 13 {
        ptl.copy_from_slice(&sps_rbsp[1..13]);
    } else {
        ptl[0] = 1; // Main profile
        ptl[11] = 120; // Level 4.0
    }

    let mut hvcc = Vec::with_capacity(48 + vps.len() + sps.len() + pps.len());
    hvcc.push(1); // configurationVersion
    hvcc.extend_from_slice(&ptl); // 12 bytes profile_tier_level
    hvcc.extend_from_slice(&0xf000u16.to_be_bytes()); // min_spatial_segmentation_idc
    hvcc.push(0xfc); // parallelismType
    hvcc.push(0xfd); // chromaFormat = 1 (4:2:0)
    hvcc.push(0xf8); // bitDepthLumaMinus8 = 0
    hvcc.push(0xf8); // bitDepthChromaMinus8 = 0
    hvcc.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate
    hvcc.push(0x0f); // constantFrameRate=0, numTemporalLayers=1, temporalIdNested=1, lengthSizeMinusOne=3

    let arrays: &[(u8, &[u8])] = &[(32, vps), (33, sps), (34, pps)];
    let array_count = arrays.iter().filter(|(_, d)| !d.is_empty()).count() as u8;
    hvcc.push(array_count);
    for &(nal_type, data) in arrays {
        if data.is_empty() {
            continue;
        }
        hvcc.push(0x80 | (nal_type & 0x3f)); // array_completeness=1 | nal_unit_type
        hvcc.extend_from_slice(&1u16.to_be_bytes()); // numNalus = 1
        hvcc.extend_from_slice(&(data.len() as u16).to_be_bytes());
        hvcc.extend_from_slice(data);
    }

    let mut body = build_visual_sample_entry_prefix(width, height);
    body.extend_from_slice(&make_box(b"hvcC", &hvcc));
    make_box(b"hvc1", &body)
}

fn build_audio_sample_entry(codec: AudioCodec, sample_rate: u32, channels: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(64);
    body.extend_from_slice(&[0u8; 6]); // reserved
    body.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    body.extend_from_slice(&[0u8; 8]); // reserved
    body.extend_from_slice(&channels.to_be_bytes());
    body.extend_from_slice(&16u16.to_be_bytes()); // samplesize = 16
    body.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    body.extend_from_slice(&((sample_rate.min(0xffff)) << 16).to_be_bytes()); // 16.16 fixed point

    match codec {
        AudioCodec::Aac => {
            let asc = aac_lc_audio_specific_config(sample_rate, channels);
            let esds_payload: [u8; 27] = [
                0x03, 0x19, // ES_Descriptor tag=3, len=25
                0x00, 0x02, // ES_ID = 2
                0x00, // flags
                0x04, 0x11, // DecoderConfigDescriptor tag=4, len=17
                0x40, // objectTypeIndication = MPEG-4 Audio
                0x15, // streamType = audio (5 << 2 | 1)
                0x00, 0x00, 0x00, // bufferSizeDB
                0x00, 0x01, 0xf4, 0x00, // maxBitrate 128000
                0x00, 0x00, 0xfa, 0x00, // avgBitrate 64000
                0x05, 0x02, // DecoderSpecificInfo tag=5, len=2
                asc[0], asc[1], // AudioSpecificConfig
                0x06, 0x01, 0x02, // SLConfigDescriptor
            ];
            body.extend_from_slice(&make_full_box(b"esds", 0, 0, &esds_payload));
            make_box(b"mp4a", &body)
        }
        AudioCodec::G711Alaw => make_box(b"alaw", &body),
        AudioCodec::G711Ulaw => make_box(b"ulaw", &body),
        AudioCodec::Pcm16Le => make_box(b"sowt", &body),
    }
}

/// Split an Annex-B byte buffer into individual NAL unit slices (start codes removed).
pub(crate) fn split_annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0;
    let mut cur_start: Option<usize> = None;

    while i < data.len() {
        let sc_len = if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if i + 3 <= data.len() && data[i..i + 3] == [0, 0, 1] {
            3
        } else {
            0
        };

        if sc_len > 0 {
            if let Some(s) = cur_start {
                if s < i {
                    nals.push(&data[s..i]);
                }
            }
            i += sc_len;
            cur_start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(s) = cur_start {
        if s < data.len() {
            nals.push(&data[s..]);
        }
    }
    nals
}

fn strip_emulation_prevention(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if i + 2 < raw.len() && raw[i] == 0 && raw[i + 1] == 0 && raw[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    out
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Option<u32> {
        let byte_idx = self.bit_pos / 8;
        if byte_idx >= self.data.len() {
            return None;
        }
        let shift = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        Some(u32::from((self.data[byte_idx] >> shift) & 1))
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Some(v)
    }

    fn skip_bits(&mut self, n: usize) -> Option<()> {
        if self.bit_pos.checked_add(n)? > self.data.len() * 8 {
            return None;
        }
        self.bit_pos += n;
        Some(())
    }

    fn read_ue(&mut self) -> Option<u32> {
        let mut zeros = 0usize;
        while self.read_bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        if zeros == 0 {
            return Some(0);
        }
        let suffix = self.read_bits(zeros)?;
        Some((1u32 << zeros) - 1 + suffix)
    }

    fn read_se(&mut self) -> Option<i32> {
        let v = self.read_ue()?;
        if (v & 1) == 1 {
            Some(v.div_ceil(2) as i32)
        } else {
            Some(-((v / 2) as i32))
        }
    }
}

/// Parses coded/cropped `(width, height)` from a raw H.264 SPS NAL unit (without start code).
pub(crate) fn parse_h264_sps_dimensions(sps_nal: &[u8]) -> Option<(u32, u32)> {
    if sps_nal.len() < 4 || (sps_nal[0] & 0x1f) != 7 {
        return None;
    }
    let rbsp = strip_emulation_prevention(&sps_nal[1..]);
    let mut br = BitReader::new(&rbsp);
    let profile_idc = br.read_bits(8)?;
    br.skip_bits(8)?; // constraint flags
    br.skip_bits(8)?; // level_idc
    let _sps_id = br.read_ue()?;

    let mut chroma_format_idc = 1u32;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134
    ) {
        chroma_format_idc = br.read_ue()?;
        if chroma_format_idc == 3 {
            br.skip_bits(1)?;
        }
        let _ = br.read_ue()?; // bit_depth_luma_minus8
        let _ = br.read_ue()?; // bit_depth_chroma_minus8
        br.skip_bits(1)?; // qpprime_y_zero_transform_bypass_flag
        if br.read_bit()? == 1 {
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if br.read_bit()? == 1 {
                    let size = if i < 6 { 16 } else { 64 };
                    let mut last_scale = 8i32;
                    let mut next_scale = 8i32;
                    for _ in 0..size {
                        if next_scale != 0 {
                            let delta = br.read_se()?;
                            next_scale = (last_scale + delta + 256) % 256;
                        }
                        last_scale = if next_scale == 0 { last_scale } else { next_scale };
                    }
                }
            }
        }
    }

    let _log2_max_frame_num = br.read_ue()?;
    let pic_order_cnt_type = br.read_ue()?;
    if pic_order_cnt_type == 0 {
        let _ = br.read_ue()?;
    } else if pic_order_cnt_type == 1 {
        br.skip_bits(1)?;
        let _ = br.read_se()?;
        let _ = br.read_se()?;
        let n = br.read_ue()?;
        for _ in 0..n {
            let _ = br.read_se()?;
        }
    }
    let _max_num_ref_frames = br.read_ue()?;
    br.skip_bits(1)?; // gaps_in_frame_num_value_allowed_flag
    let pic_width_in_mbs_minus1 = br.read_ue()?;
    let pic_height_in_map_units_minus1 = br.read_ue()?;
    let frame_mbs_only_flag = br.read_bit()?;
    if frame_mbs_only_flag == 0 {
        br.skip_bits(1)?;
    }
    br.skip_bits(1)?; // direct_8x8_inference_flag

    let mut width = (pic_width_in_mbs_minus1 + 1) * 16;
    let mut height = (2 - frame_mbs_only_flag) * (pic_height_in_map_units_minus1 + 1) * 16;

    if br.read_bit()? == 1 {
        let crop_l = br.read_ue()?;
        let crop_r = br.read_ue()?;
        let crop_t = br.read_ue()?;
        let crop_b = br.read_ue()?;
        let (sub_w, sub_h) = match chroma_format_idc {
            0 => (1, 2 - frame_mbs_only_flag),
            1 => (2, 2 * (2 - frame_mbs_only_flag)),
            2 => (2, 2 - frame_mbs_only_flag),
            _ => (1, 2 - frame_mbs_only_flag),
        };
        width = width.saturating_sub((crop_l + crop_r) * sub_w);
        height = height.saturating_sub((crop_t + crop_b) * sub_h);
    }

    if width > 0 && height > 0 {
        Some((width, height))
    } else {
        None
    }
}

/// Parses coded/cropped `(width, height)` from a raw H.265 SPS NAL unit (without start code).
pub(crate) fn parse_h265_sps_dimensions(sps_nal: &[u8]) -> Option<(u32, u32)> {
    if sps_nal.len() < 16 || ((sps_nal[0] >> 1) & 0x3f) != 33 {
        return None;
    }
    let rbsp = strip_emulation_prevention(&sps_nal[2..]);
    let mut br = BitReader::new(&rbsp);
    br.skip_bits(4)?; // sps_video_parameter_set_id
    let max_sub_layers_minus1 = br.read_bits(3)? as usize;
    br.skip_bits(1)?; // sps_temporal_id_nesting_flag

    // profile_tier_level(1, max_sub_layers_minus1)
    br.skip_bits(88)?; // general profile/tier/compat/constraint
    br.skip_bits(8)?; // general_level_idc
    let mut sub_profile_present = [false; 8];
    let mut sub_level_present = [false; 8];
    for i in 0..max_sub_layers_minus1.min(8) {
        sub_profile_present[i] = br.read_bit()? == 1;
        sub_level_present[i] = br.read_bit()? == 1;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            br.skip_bits(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1.min(8) {
        if sub_profile_present[i] {
            br.skip_bits(88)?;
        }
        if sub_level_present[i] {
            br.skip_bits(8)?;
        }
    }

    let _sps_id = br.read_ue()?;
    let chroma_format_idc = br.read_ue()?;
    if chroma_format_idc == 3 {
        br.skip_bits(1)?;
    }
    let mut width = br.read_ue()?;
    let mut height = br.read_ue()?;
    if br.read_bit()? == 1 {
        let crop_l = br.read_ue()?;
        let crop_r = br.read_ue()?;
        let crop_t = br.read_ue()?;
        let crop_b = br.read_ue()?;
        let (sub_w, sub_h) = match chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        width = width.saturating_sub((crop_l + crop_r) * sub_w);
        height = height.saturating_sub((crop_t + crop_b) * sub_h);
    }

    if width > 0 && height > 0 {
        Some((width, height))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mp4_muxer_produces_valid_h264_alaw_boxes_and_dimensions() {
        let frame = crate::mock_nvr::generate_h264_ipcm_frame(320, 192, |_, _| (0x80, 0x80, 0x80));
        let mut cursor = Cursor::new(Vec::new());
        let mut mux = Mp4Writer::new(&mut cursor).expect("Mp4Writer::new");

        for i in 0..5u64 {
            let au = AccessUnit {
                codec: Codec::H264,
                data: frame.clone(),
                rtp_timestamp: (i * 3600) as u32,
                pts_100ns: (i * 400_000) as i64,
                is_keyframe: true,
            };
            mux.push_video(&au).expect("push_video");

            let af = AudioFrame {
                codec: AudioCodec::G711Alaw,
                sample_rate: 8000,
                channels: 1,
                rtp_timestamp: (i * 320) as u32,
                payload: vec![0xd5u8; 320],
            };
            mux.push_audio(&af).expect("push_audio");
        }
        assert_eq!(mux.video_frame_count(), 5);
        assert_eq!(mux.audio_chunk_count(), 5);
        let _ = mux.finish().expect("finish");

        let bytes = cursor.into_inner();
        assert_eq!(&bytes[4..8], b"ftyp");
        assert!(bytes.windows(4).any(|w| w == b"mdat"));
        assert!(bytes.windows(4).any(|w| w == b"moov"));
        assert!(bytes.windows(4).any(|w| w == b"avc1"));
        assert!(bytes.windows(4).any(|w| w == b"avcC"));
        assert!(bytes.windows(4).any(|w| w == b"alaw"));
        assert!(bytes.windows(4).any(|w| w == b"stss"));
    }

    #[test]
    fn h264_sps_dimension_parser_extracts_exact_cropped_size() {
        let frame = crate::mock_nvr::generate_h264_ipcm_frame(640, 360, |_, _| (128, 128, 128));
        let nals = split_annexb_nals(&frame);
        let sps = nals.iter().find(|n| (n[0] & 0x1f) == 7).expect("SPS NAL");
        assert_eq!(parse_h264_sps_dimensions(sps), Some((640, 360)));
    }
}
