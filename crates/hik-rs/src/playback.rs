//! Clean-room Hikvision TCP/8000 record search, single-channel playback,
//! MPEG-2 Program Stream demuxer, and clip download support.
//!
//! All wire formats were verified directly against a live `DS-7832N-Z2/X(B)`:
//!
//! * `0x0002_0500` (`GET_TIMECFG`): device wall-clock time (`6 × u32 BE`)
//! * `0x0011_6107` (`InquiryRecordTimeSpan`): earliest/latest recorded timestamps for a channel
//! * `0x0011_1040` (`FindFile_V40`): paginated 80-byte recording segment search
//! * `0x0003_0102` + `0x0003_0103` (`PlayBackByTime_V40` / `GetFileByTime_V40`):
//!   framed `IMKH` (`0x13`) + MPEG-2 Program Stream (`0x14`) + EOF (`0x15`) media transfer

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::audio::{parse_imkh_audio_info, AudioCodec, AudioFrame, AudioInfo};
use crate::mp4::split_annexb_nals;
use crate::proto::checksum::{build_v99_header, V99SessionAuth};
use crate::proto::stream::MediaInfo;
use crate::rtp::{AccessUnit, Codec};
use crate::session::StreamCancelHandle;
use crate::Error;

/// v99 (`0x63`) command id for querying device current wall-clock time (`NET_DVR_GET_TIMECFG`).
pub const CMD_GET_TIME: u32 = 0x0002_0500;
/// v99 (`0x63`) command id for querying earliest/latest recording timestamps (`InquiryRecordTimeSpan`).
pub const CMD_INQUIRY_RECORD_TIME_SPAN: u32 = 0x0011_6107;
/// v99 (`0x63`) command id for searching recording segments (`FindFile_V40`).
pub const CMD_FIND_FILES: u32 = 0x0011_1040;
/// v99 (`0x63`) command id for initiating playback or download by time (`PlayBackByTime_V40` / `GetFileByTime_V40`).
pub const CMD_PLAYBACK_BY_TIME: u32 = 0x0003_0102;
/// v99 (`0x63`) command id for starting transfer on a playback/download connection (`PLAYSTART`).
pub const CMD_PLAYBACK_START: u32 = 0x0003_0103;

// Search reply framing codes on `CMD_FIND_FILES` socket.
pub(crate) const FIND_CODE_SEARCHING: u32 = 0x0000_0019;
pub(crate) const FIND_CODE_DONE: u32 = 0x0000_001a;
pub(crate) const FIND_CODE_BATCH: u32 = 0x0000_001b;

// Media stream framing codes on `CMD_PLAYBACK_BY_TIME` socket.
pub(crate) const PB_REC_SIZE_HINT: u32 = 0x0000_005d;
pub(crate) const PB_REC_IMKH_HEADER: u32 = 0x0000_0013;
pub(crate) const PB_REC_PS_DATA: u32 = 0x0000_0014;
pub(crate) const PB_REC_EOF: u32 = 0x0000_0015;

/// Device local calendar date & time used by Hikvision TCP/8000 commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HikTime {
    pub year: u32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl HikTime {
    pub const fn new(
        year: u32,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
    ) -> Self {
        Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
        }
    }

    pub const fn day_start(year: u32, month: u32, day: u32) -> Self {
        Self::new(year, month, day, 0, 0, 0)
    }

    pub const fn day_end(year: u32, month: u32, day: u32) -> Self {
        Self::new(year, month, day, 23, 59, 59)
    }

    pub const fn from_day_and_secs(year: u32, month: u32, day: u32, secs_of_day: u32) -> Self {
        let clamped = if secs_of_day > 86_399 {
            86_399
        } else {
            secs_of_day
        };
        let hour = clamped / 3600;
        let minute = (clamped % 3600) / 60;
        let second = clamped % 60;
        Self::new(year, month, day, hour, minute, second)
    }

    pub const fn seconds_of_day(&self) -> u32 {
        self.hour * 3600 + self.minute * 60 + self.second
    }

    pub const fn is_leap_year(year: u32) -> bool {
        (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
    }

    pub const fn days_in_month(year: u32, month: u32) -> u32 {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if Self::is_leap_year(year) {
                    29
                } else {
                    28
                }
            }
            _ => 30,
        }
    }

    /// Day of week (`0` = Sunday .. `6` = Saturday).
    pub fn weekday(year: u32, month: u32, day: u32) -> u32 {
        // 1970-01-01 was Thursday (4).
        let days = days_from_civil(year as i64, month, day);
        (days + 4).rem_euclid(7) as u32
    }

    /// Convert to seconds since `1970-01-01 00:00:00` (in the NVR's local clock).
    pub fn to_epoch_secs(&self) -> i64 {
        let days = days_from_civil(self.year as i64, self.month, self.day);
        days * 86_400 + i64::from(self.seconds_of_day())
    }

    /// Convert from seconds since `1970-01-01 00:00:00` (in the NVR's local clock).
    pub fn from_epoch_secs(epoch_secs: i64) -> Self {
        let days = epoch_secs.div_euclid(86_400);
        let rem = epoch_secs.rem_euclid(86_400) as u32;
        let (y, m, d) = civil_from_days(days);
        Self::from_day_and_secs(y.max(1970) as u32, m, d, rem)
    }

    /// Return a new [`HikTime`] shifted by `delta_secs` seconds.
    pub fn add_secs(&self, delta_secs: i64) -> Self {
        Self::from_epoch_secs(self.to_epoch_secs().saturating_add(delta_secs))
    }

    /// Signed difference in seconds (`self - other`).
    pub fn seconds_since(&self, other: HikTime) -> i64 {
        self.to_epoch_secs() - other.to_epoch_secs()
    }

    /// Previous calendar day (`00:00:00`).
    pub fn prev_day(&self) -> Self {
        Self::day_start(self.year, self.month, self.day).add_secs(-86_400)
    }

    /// Next calendar day (`00:00:00`).
    pub fn next_day(&self) -> Self {
        Self::day_start(self.year, self.month, self.day).add_secs(86_400)
    }

    /// Encode as 24 big-endian bytes (`6 × u32 BE`).
    pub fn to_be24(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&self.year.to_be_bytes());
        out[4..8].copy_from_slice(&self.month.to_be_bytes());
        out[8..12].copy_from_slice(&self.day.to_be_bytes());
        out[12..16].copy_from_slice(&self.hour.to_be_bytes());
        out[16..20].copy_from_slice(&self.minute.to_be_bytes());
        out[20..24].copy_from_slice(&self.second.to_be_bytes());
        out
    }

    /// Decode from 24 big-endian bytes (`6 × u32 BE`).
    pub fn from_be24(b: &[u8]) -> Option<Self> {
        if b.len() < 24 {
            return None;
        }
        let year = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        let month = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
        let day = u32::from_be_bytes([b[8], b[9], b[10], b[11]]);
        let hour = u32::from_be_bytes([b[12], b[13], b[14], b[15]]);
        let minute = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
        let second = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
        if (1970..=2100).contains(&year)
            && (1..=12).contains(&month)
            && (1..=31).contains(&day)
            && hour < 24
            && minute < 60
            && second < 60
        {
            Some(Self::new(year, month, day, hour, minute, second))
        } else {
            None
        }
    }

    pub fn format_date(&self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    pub fn format_hms(&self) -> String {
        format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second)
    }
}

impl fmt::Display for HikTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let m = i64::from(month);
    let d = i64::from(day);
    let y = year - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) as u64 + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Howard Hinnant's days-to-civil algorithm (inverse of `days_from_civil`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Earliest and latest recording timestamps available on a channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordTimeSpan {
    pub begin: HikTime,
    pub end: HikTime,
}

/// One recorded video segment returned by [`crate::NvrSession::find_records`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordSegment {
    pub file_name: String,
    pub start: HikTime,
    pub end: HikTime,
    pub size_bytes: u32,
    pub file_type: u8,
    pub locked: bool,
}

impl RecordSegment {
    pub fn duration_secs(&self) -> i64 {
        self.end.seconds_since(self.start).max(0)
    }

    pub fn contains(&self, t: HikTime) -> bool {
        t >= self.start && t <= self.end
    }
}

/// Automatically snaps `target` onto the nearest recording segment when `target`
/// lands inside an empty gap on the timeline.
///
/// * If `target` is already inside a segment, returns `Some(target)` unchanged
///   (clamping 2 seconds before segment end if right on the tail edge).
/// * If `target` is in a gap before the first segment, snaps to `first.start`.
/// * If `target` is in a gap after the last segment, snaps near the tail of `last`
///   (`max(last.start, last.end - 5s)`) so playback still shows video.
/// * If `target` is between two segments, snaps to whichever boundary is closer
///   (preferring the start of the upcoming segment on ties).
pub fn snap_playback_time(segments: &[RecordSegment], target: HikTime) -> Option<HikTime> {
    if segments.is_empty() {
        return None;
    }

    // 1. Already inside a recording segment.
    for seg in segments {
        if target >= seg.start && target <= seg.end {
            let safe_end = if seg.duration_secs() > 3 {
                seg.end.add_secs(-2)
            } else {
                seg.start
            };
            return Some(if target > safe_end { safe_end } else { target });
        }
    }

    // 2. Find nearest segment before and after `target`.
    let mut prev: Option<&RecordSegment> = None;
    let mut next: Option<&RecordSegment> = None;
    for seg in segments {
        if seg.end < target {
            if prev.is_none_or(|p| seg.end > p.end) {
                prev = Some(seg);
            }
        } else if seg.start > target && next.is_none_or(|n| seg.start < n.start) {
            next = Some(seg);
        }
    }

    match (prev, next) {
        (None, Some(n)) => Some(n.start),
        (Some(p), None) => {
            let tail = p.end.add_secs(-5);
            Some(if tail > p.start { tail } else { p.start })
        }
        (Some(p), Some(n)) => {
            let dist_prev = target.seconds_since(p.end).abs();
            let dist_next = n.start.seconds_since(target).abs();
            if dist_next <= dist_prev {
                Some(n.start)
            } else {
                let tail = p.end.add_secs(-3);
                Some(if tail > p.start { tail } else { p.start })
            }
        }
        (None, None) => Some(segments[0].start),
    }
}

/// Returns the first recording segment that starts strictly after `t`, if any.
pub fn next_segment_after(segments: &[RecordSegment], t: HikTime) -> Option<&RecordSegment> {
    segments
        .iter()
        .filter(|s| s.start > t)
        .min_by_key(|s| s.start)
}

/// Build the 72-byte body for `CMD_INQUIRY_RECORD_TIME_SPAN` (`0x0011_6107`).
pub(crate) fn build_inquiry_record_time_span_body(channel: u32) -> [u8; 72] {
    let mut body = [0u8; 72];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&68u32.to_be_bytes()); // sizeof(NET_DVR_RECORD_TIME_SPAN_INQUIRY)
    body
}

/// Parse the 88-byte reply payload of `CMD_INQUIRY_RECORD_TIME_SPAN`.
pub(crate) fn parse_record_time_span_reply(payload: &[u8]) -> Option<RecordTimeSpan> {
    if payload.len() < 52 {
        return None;
    }
    let begin = HikTime::from_be24(&payload[4..28])?;
    let end = HikTime::from_be24(&payload[28..52])?;
    Some(RecordTimeSpan { begin, end })
}

/// Build the 148-byte body for `CMD_FIND_FILES` (`0x0011_1040`, `NET_DVR_FindFile_V40`).
pub(crate) fn build_find_files_body(channel: u32, start: HikTime, end: HikTime) -> [u8; 148] {
    let mut body = [0u8; 148];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&0xffu32.to_be_bytes()); // dwFileType = all
    body[8..12].copy_from_slice(&0xffu32.to_be_bytes()); // dwIsLocked = all
    body[12..16].copy_from_slice(&0u32.to_be_bytes()); // dwUseCardNo = 0
    body[36..60].copy_from_slice(&start.to_be24());
    body[60..84].copy_from_slice(&end.to_be24());
    body
}

/// Parse one 80-byte file entry from a `FIND_CODE_BATCH` (`0x1b`) payload.
pub(crate) fn parse_find_file_record(rec: &[u8]) -> Option<RecordSegment> {
    if rec.len() < 80 {
        return None;
    }
    let name_end = rec[..32].iter().position(|&b| b == 0).unwrap_or(32);
    let file_name = String::from_utf8_lossy(&rec[..name_end]).into_owned();
    let start_epoch = u32::from_be_bytes([rec[32], rec[33], rec[34], rec[35]]) as i64;
    let end_epoch = u32::from_be_bytes([rec[36], rec[37], rec[38], rec[39]]) as i64;
    let size_bytes = u32::from_be_bytes([rec[40], rec[41], rec[42], rec[43]]);
    if start_epoch <= 0 || end_epoch < start_epoch {
        return None;
    }
    Some(RecordSegment {
        file_name,
        start: HikTime::from_epoch_secs(start_epoch),
        end: HikTime::from_epoch_secs(end_epoch),
        size_bytes,
        file_type: rec[44],
        locked: rec[45] != 0,
    })
}

/// Build the signed 96-byte `CMD_PLAYBACK_BY_TIME` (`0x0003_0102`) request.
pub(crate) fn build_playback_by_time_request(
    auth: &V99SessionAuth,
    channel: u32,
    start: HikTime,
    end: HikTime,
    is_download: bool,
) -> Vec<u8> {
    let hdr = build_v99_header(CMD_PLAYBACK_BY_TIME, 64, auth);
    let mut out = Vec::with_capacity(96);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&channel.to_be_bytes());
    out.extend_from_slice(&start.to_be24());
    out.extend_from_slice(&end.to_be24());
    out.extend_from_slice(&[0u8, u8::from(is_download), 0u8, 0u8]);
    out.extend_from_slice(&[0u8; 8]);
    out
}

/// Build the signed 36-byte `CMD_PLAYBACK_START` (`0x0003_0103`) request.
pub(crate) fn build_playback_start_request(auth: &V99SessionAuth) -> [u8; 36] {
    let hdr = build_v99_header(CMD_PLAYBACK_START, 4, auth);
    let mut out = [0u8; 36];
    out[..32].copy_from_slice(&hdr);
    out
}

// ============================================================================
// Pure-Rust streaming MPEG-2 Program Stream (PS) Demuxer
// ============================================================================

/// One video access unit emitted from a playback stream, paired with its
/// estimated wall-clock timestamp (`media_time`) derived from 90 kHz PTS.
#[derive(Debug, Clone)]
pub struct PlaybackAccessUnit {
    pub au: AccessUnit,
    /// Estimated wall-clock timestamp (`start_time + offset_ms`).
    pub media_time: HikTime,
    /// Elapsed media offset in milliseconds since the start of this playback stream.
    pub offset_ms: u64,
}

/// Pure-Rust streaming MPEG-2 Program Stream (`0x000001BA/BC/E0/C0`) demuxer.
///
/// Extracts complete Annex-B H.264/H.265 [`AccessUnit`]s (with cached VPS/SPS/PPS
/// automatically prepended to keyframes) and [`AudioFrame`]s (G.711 A/μ-law, PCM16LE,
/// or ADTS/raw AAC-LC) with monotonic 90 kHz PTS tracking.
pub struct PsDemuxer {
    buf: Vec<u8>,
    cursor: usize,
    video_codec: Option<Codec>,
    audio_info: Option<AudioInfo>,

    // Cached parameter sets for self-contained keyframes.
    vps: Option<Vec<u8>>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,

    // Video AU accumulator (flushed on next 0x000001BA pack header or EOF).
    cur_video_data: Vec<u8>,
    cur_video_pts_90k: Option<u64>,

    // Monotonic 90 kHz PTS tracker (handles 33-bit wraparound cleanly).
    base_video_pts_90k: Option<u64>,
    last_video_pts_90k: Option<u64>,
    accum_video_90k: u64,

    // Audio RTP-like monotonic timestamp tracker.
    audio_ts: u32,
}

impl Default for PsDemuxer {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PsDemuxer {
    pub fn new(imkh_audio: Option<AudioInfo>) -> Self {
        Self {
            buf: Vec::with_capacity(131_072),
            cursor: 0,
            video_codec: None,
            audio_info: imkh_audio,
            vps: None,
            sps: None,
            pps: None,
            cur_video_data: Vec::with_capacity(65_536),
            cur_video_pts_90k: None,
            base_video_pts_90k: None,
            last_video_pts_90k: None,
            accum_video_90k: 0,
            audio_ts: 0,
        }
    }

    pub fn set_imkh_audio(&mut self, info: Option<AudioInfo>) {
        if self.audio_info.is_none() {
            self.audio_info = info;
        }
    }

    pub fn video_codec(&self) -> Option<Codec> {
        self.video_codec
    }

    pub fn audio_info(&self) -> Option<AudioInfo> {
        self.audio_info
    }

    /// Feed raw MPEG-PS bytes and emit any completed video [`AccessUnit`]s and [`AudioFrame`]s.
    pub fn feed(
        &mut self,
        chunk: &[u8],
        out_video: &mut Vec<AccessUnit>,
        out_audio: &mut Vec<AudioFrame>,
    ) {
        if self.cursor > 0 && self.cursor >= self.buf.len() {
            self.buf.clear();
            self.cursor = 0;
        } else if self.cursor >= 65_536 && self.cursor * 2 >= self.buf.len() {
            self.buf.drain(..self.cursor);
            self.cursor = 0;
        }
        self.buf.extend_from_slice(chunk);
        self.parse_available(false, out_video, out_audio);
    }

    /// Flush any remaining buffered video Access Unit at end-of-stream.
    pub fn flush(&mut self, out_video: &mut Vec<AccessUnit>, out_audio: &mut Vec<AudioFrame>) {
        self.parse_available(true, out_video, out_audio);
        self.flush_current_video_au(out_video);
    }

    fn parse_available(
        &mut self,
        eof: bool,
        out_video: &mut Vec<AccessUnit>,
        out_audio: &mut Vec<AudioFrame>,
    ) {
        loop {
            let rem = &self.buf[self.cursor..];
            if rem.len() < 4 {
                break;
            }
            let Some(rel) = find_ps_start_code(rem) else {
                // Keep trailing 3 bytes in case a 00 00 01 xx start code straddles the boundary.
                let drop_n = rem.len().saturating_sub(3);
                self.cursor += drop_n;
                break;
            };
            self.cursor += rel;
            let rem = &self.buf[self.cursor..];
            if rem.len() < 4 {
                break;
            }
            let sc = rem[3];
            match sc {
                0xba => {
                    // MPEG-2 Pack Header: 14 bytes + stuffing_length (rem[13] & 7).
                    if rem.len() < 14 {
                        break;
                    }
                    let stuffing = (rem[13] & 0x07) as usize;
                    let total = 14 + stuffing;
                    if rem.len() < total {
                        break;
                    }
                    // A new pack boundary completes the previous access unit.
                    self.flush_current_video_au(out_video);
                    self.cursor += total;
                }
                0xbc => {
                    // Program Stream Map (PSM): tells us exact video & audio stream types.
                    if rem.len() < 6 {
                        break;
                    }
                    let plen = u16::from_be_bytes([rem[4], rem[5]]) as usize;
                    let total = 6 + plen;
                    if rem.len() < total {
                        break;
                    }
                    let psm_payload = rem[6..total].to_vec();
                    self.parse_psm(&psm_payload);
                    self.cursor += total;
                }
                0xbb | 0xbd | 0xbe | 0xbf => {
                    // System header / private stream / padding: skip cleanly.
                    if rem.len() < 6 {
                        break;
                    }
                    let plen = u16::from_be_bytes([rem[4], rem[5]]) as usize;
                    let total = 6 + plen;
                    if rem.len() < total {
                        break;
                    }
                    self.cursor += total;
                }
                0xe0..=0xef => {
                    // Video PES packet.
                    if rem.len() < 9 {
                        break;
                    }
                    let plen = u16::from_be_bytes([rem[4], rem[5]]) as usize;
                    let total = if plen > 0 {
                        6 + plen
                    } else if let Some(next_sc) = find_ps_start_code(&rem[9..]) {
                        9 + next_sc
                    } else if eof {
                        rem.len()
                    } else {
                        break;
                    };
                    if rem.len() < total {
                        break;
                    }
                    let flags2 = rem[7];
                    let hdr_data_len = rem[8] as usize;
                    let payload_start = 9 + hdr_data_len;
                    let pts_parsed =
                        if (flags2 & 0x80) != 0 && hdr_data_len >= 5 && rem.len() >= 14 {
                            parse_pes_pts(&rem[9..14])
                        } else {
                            None
                        };
                    let abs_start = self.cursor + payload_start;
                    let abs_end = self.cursor + total;
                    if payload_start <= total {
                        if let Some(pts) = pts_parsed {
                            // If a video PES inside the same pack switches PTS, flush prior AU first.
                            if let Some(prev) = self.cur_video_pts_90k {
                                if prev != pts && !self.cur_video_data.is_empty() {
                                    self.flush_current_video_au(out_video);
                                }
                            }
                            if self.cur_video_pts_90k.is_none() {
                                self.cur_video_pts_90k = Some(pts);
                            }
                        }
                        self.cur_video_data
                            .extend_from_slice(&self.buf[abs_start..abs_end]);
                    }
                    self.cursor += total;
                }
                0xc0..=0xdf => {
                    // Audio PES packet.
                    if rem.len() < 9 {
                        break;
                    }
                    let plen = u16::from_be_bytes([rem[4], rem[5]]) as usize;
                    if plen == 0 {
                        self.cursor += 4;
                        continue;
                    }
                    let total = 6 + plen;
                    if rem.len() < total {
                        break;
                    }
                    let hdr_data_len = rem[8] as usize;
                    let payload_start = 9 + hdr_data_len;
                    if payload_start < total {
                        let audio_bytes = rem[payload_start..total].to_vec();
                        self.emit_audio_pes(&audio_bytes, out_audio);
                    }
                    self.cursor += total;
                }
                _ => {
                    self.cursor += 3;
                }
            }
        }
    }

    fn parse_psm(&mut self, payload: &[u8]) {
        // ISO/IEC 13818-1 Table 2-35:
        // [0..2]: map flags & version
        // [2..4]: program_stream_info_length (N)
        // [4+N .. 6+N]: elementary_stream_map_length (M)
        // followed by entries: stream_type(1) | es_id(1) | es_info_len(2) | es_info(es_info_len)
        if payload.len() < 6 {
            return;
        }
        let ps_info_len = u16::from_be_bytes([payload[2], payload[3]]) as usize;
        let esm_off = 4 + ps_info_len;
        if esm_off + 2 > payload.len() {
            return;
        }
        let esm_len = u16::from_be_bytes([payload[esm_off], payload[esm_off + 1]]) as usize;
        let mut i = esm_off + 2;
        let end = (i + esm_len).min(payload.len());

        while i + 4 <= end {
            let stream_type = payload[i];
            let es_id = payload[i + 1];
            let es_info_len = u16::from_be_bytes([payload[i + 2], payload[i + 3]]) as usize;
            i += 4;
            if i + es_info_len > end {
                break;
            }
            i += es_info_len;

            if (0xe0..=0xef).contains(&es_id) {
                match stream_type {
                    0x1b => self.video_codec = Some(Codec::H264),
                    0x24 => self.video_codec = Some(Codec::H265),
                    _ => {}
                }
            } else if (0xc0..=0xdf).contains(&es_id) {
                let detected_codec = match stream_type {
                    0x90 => Some((AudioCodec::G711Alaw, 8000)),
                    0x91 => Some((AudioCodec::G711Ulaw, 8000)),
                    0x0f | 0x11 => Some((AudioCodec::Aac, 16000)),
                    _ => None,
                };
                if let Some((codec, default_sr)) = detected_codec {
                    let sr = self
                        .audio_info
                        .filter(|a| a.codec == codec)
                        .map(|a| a.sample_rate)
                        .unwrap_or(default_sr);
                    let ch = self
                        .audio_info
                        .filter(|a| a.codec == codec)
                        .map(|a| a.channels)
                        .unwrap_or(1);
                    self.audio_info = Some(AudioInfo {
                        codec,
                        sample_rate: sr,
                        channels: ch,
                        bits_per_sample: 16,
                    });
                }
            }
        }
    }

    fn emit_audio_pes(&mut self, payload: &[u8], out_audio: &mut Vec<AudioFrame>) {
        if payload.is_empty() {
            return;
        }
        let info = self.audio_info.unwrap_or(AudioInfo {
            codec: AudioCodec::G711Alaw,
            sample_rate: 8000,
            channels: 1,
            bits_per_sample: 16,
        });

        if info.codec == AudioCodec::Aac {
            // Check for ADTS-framed AAC inside PS (`0xFFFx` syncword).
            if let Some(frames) = split_adts_frames(payload) {
                for (raw_au, adts_sr, adts_ch) in frames {
                    let sr = if adts_sr > 0 { adts_sr } else { info.sample_rate };
                    let ch = if adts_ch > 0 { adts_ch } else { info.channels };
                    self.audio_ts = self.audio_ts.wrapping_add(1024);
                    out_audio.push(AudioFrame {
                        codec: AudioCodec::Aac,
                        sample_rate: sr,
                        channels: ch,
                        rtp_timestamp: self.audio_ts,
                        payload: raw_au.to_vec(),
                    });
                }
                return;
            }
            self.audio_ts = self.audio_ts.wrapping_add(1024);
            out_audio.push(AudioFrame {
                codec: AudioCodec::Aac,
                sample_rate: info.sample_rate,
                channels: info.channels,
                rtp_timestamp: self.audio_ts,
                payload: payload.to_vec(),
            });
        } else {
            let step = payload.len() as u32;
            self.audio_ts = self.audio_ts.wrapping_add(step);
            out_audio.push(AudioFrame {
                codec: info.codec,
                sample_rate: info.sample_rate,
                channels: info.channels,
                rtp_timestamp: self.audio_ts,
                payload: payload.to_vec(),
            });
        }
    }

    fn flush_current_video_au(&mut self, out_video: &mut Vec<AccessUnit>) {
        if self.cur_video_data.is_empty() {
            self.cur_video_pts_90k = None;
            return;
        }

        let raw = std::mem::take(&mut self.cur_video_data);
        let pts_opt = self.cur_video_pts_90k.take();

        // Auto-detect codec from Annex-B NALs if PSM wasn't seen yet.
        let nals = split_annexb_nals(&raw);
        if self.video_codec.is_none() {
            self.video_codec = sniff_annexb_codec(&nals);
        }
        let codec = match self.video_codec {
            Some(c) => c,
            None => return,
        };

        let mut is_keyframe = false;
        let mut has_vcl = false;
        let mut has_vps = false;
        let mut has_sps = false;
        let mut has_pps = false;

        for nal in &nals {
            if nal.is_empty() {
                continue;
            }
            match codec {
                Codec::H264 => match nal[0] & 0x1f {
                    7 => {
                        self.sps = Some(nal.to_vec());
                        has_sps = true;
                    }
                    8 => {
                        self.pps = Some(nal.to_vec());
                        has_pps = true;
                    }
                    5 => {
                        is_keyframe = true;
                        has_vcl = true;
                    }
                    1..=4 => has_vcl = true,
                    _ => {}
                },
                Codec::H265 => match (nal[0] >> 1) & 0x3f {
                    32 => {
                        self.vps = Some(nal.to_vec());
                        has_vps = true;
                    }
                    33 => {
                        self.sps = Some(nal.to_vec());
                        has_sps = true;
                    }
                    34 => {
                        self.pps = Some(nal.to_vec());
                        has_pps = true;
                    }
                    16..=21 => {
                        is_keyframe = true;
                        has_vcl = true;
                    }
                    0..=15 => has_vcl = true,
                    _ => {}
                },
            }
        }

        if !has_vcl {
            return;
        }

        // Prepend cached parameter sets onto keyframes if missing from this AU.
        let needs_prepend = is_keyframe
            && match codec {
                Codec::H264 => (!has_sps && self.sps.is_some()) || (!has_pps && self.pps.is_some()),
                Codec::H265 => {
                    (!has_vps && self.vps.is_some())
                        || (!has_sps && self.sps.is_some())
                        || (!has_pps && self.pps.is_some())
                }
            };

        let data = if needs_prepend {
            let mut out = Vec::with_capacity(raw.len() + 128);
            if codec == Codec::H265 && !has_vps {
                if let Some(v) = &self.vps {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(v);
                }
            }
            if !has_sps {
                if let Some(s) = &self.sps {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(s);
                }
            }
            if !has_pps {
                if let Some(p) = &self.pps {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(p);
                }
            }
            out.extend_from_slice(&raw);
            out
        } else {
            raw
        };

        // Update monotonic 90 kHz timeline.
        if let Some(pts) = pts_opt {
            if self.base_video_pts_90k.is_none() {
                self.base_video_pts_90k = Some(pts);
                self.last_video_pts_90k = Some(pts);
                self.accum_video_90k = 0;
            } else if let Some(prev) = self.last_video_pts_90k {
                let delta = pts.wrapping_sub(prev) & 0x1_ffff_ffff;
                // Accept forward steps up to 60 seconds; ignore wild/backward jumps.
                if delta > 0 && delta <= 90_000 * 60 {
                    self.accum_video_90k = self.accum_video_90k.saturating_add(delta);
                    self.last_video_pts_90k = Some(pts);
                } else if delta == 0 {
                    // Duplicate PTS: advance gently by 40ms (25 fps).
                    self.accum_video_90k = self.accum_video_90k.saturating_add(3600);
                }
            }
        } else {
            // No PTS in PES: step by 40ms (25 fps).
            self.accum_video_90k = self.accum_video_90k.saturating_add(3600);
        }

        let pts_100ns = ((self.accum_video_90k as u128 * 10_000_000) / 90_000) as i64;
        let rtp_timestamp = (self.accum_video_90k & 0xffff_ffff) as u32;

        out_video.push(AccessUnit {
            codec,
            data,
            rtp_timestamp,
            pts_100ns,
            is_keyframe,
        });
    }
}

fn find_ps_start_code(data: &[u8]) -> Option<usize> {
    if data.len() < 4 {
        return None;
    }
    let mut i = 0;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let sc = data[i + 3];
            if matches!(sc, 0xba..=0xef) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn parse_pes_pts(p: &[u8]) -> Option<u64> {
    if p.len() < 5 {
        return None;
    }
    // Marker bits in standard MPEG-2 PTS: bit 0 of p[0], p[2], p[4] must be 1.
    if (p[0] & 0x01) == 0 || (p[2] & 0x01) == 0 || (p[4] & 0x01) == 0 {
        return None;
    }
    let pts = ((u64::from(p[0] & 0x0e)) << 29)
        | (u64::from(p[1]) << 22)
        | ((u64::from(p[2] & 0xfe)) << 14)
        | (u64::from(p[3]) << 7)
        | (u64::from(p[4]) >> 1);
    Some(pts & 0x1_ffff_ffff)
}

fn sniff_annexb_codec(nals: &[&[u8]]) -> Option<Codec> {
    for nal in nals {
        if nal.is_empty() {
            continue;
        }
        if nal.len() >= 2 && (nal[0] & 0x80) == 0 {
            let h265_nt = (nal[0] >> 1) & 0x3f;
            if matches!(h265_nt, 32..=34) && (nal[1] & 0x07) >= 1 {
                return Some(Codec::H265);
            }
        }
        let h264_nt = nal[0] & 0x1f;
        if (nal[0] & 0x80) == 0 && matches!(h264_nt, 7 | 8 | 5) {
            return Some(Codec::H264);
        }
    }
    None
}

fn split_adts_frames(data: &[u8]) -> Option<Vec<(&[u8], u32, u16)>> {
    const ADTS_RATES: [u32; 13] = [
        96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
    ];
    if data.len() < 7 || data[0] != 0xff || (data[1] & 0xf0) != 0xf0 {
        return None;
    }
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 7 <= data.len() {
        if data[off] != 0xff || (data[off + 1] & 0xf0) != 0xf0 {
            break;
        }
        let hdr_len = if (data[off + 1] & 0x01) == 0 { 9 } else { 7 };
        let sr_idx = ((data[off + 2] >> 2) & 0x0f) as usize;
        let sr = ADTS_RATES.get(sr_idx).copied().unwrap_or(0);
        let ch = (((data[off + 2] & 0x01) << 2) | ((data[off + 3] >> 6) & 0x03)) as u16;
        let frame_len = (((data[off + 3] & 0x03) as usize) << 11)
            | ((data[off + 4] as usize) << 3)
            | (((data[off + 5] >> 5) & 0x07) as usize);
        if frame_len <= hdr_len || off + frame_len > data.len() {
            break;
        }
        out.push((&data[off + hdr_len..off + frame_len], sr, ch));
        off += frame_len;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

// ============================================================================
// OwnedPlaybackStream & Clip Download
// ============================================================================

/// Output container format for [`crate::NvrSession::download_clip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadFormat {
    /// Standard ISO-BMFF `.mp4` playable directly in Windows Media Player, VLC, and browsers.
    Mp4,
    /// Raw MPEG-2 Program Stream (`.mpg`, `IMKH` header stripped).
    RawPs,
}

/// Live progress snapshot passed to download progress callbacks.
#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub bytes_rx: u64,
    pub total_bytes_hint: Option<u64>,
    pub video_frames: usize,
    pub audio_frames: usize,
}

impl DownloadProgress {
    /// Progress fraction in `0.0..=1.0`, if the NVR provided a total size hint.
    pub fn fraction(&self) -> Option<f32> {
        let total = self.total_bytes_hint?;
        if total == 0 {
            return None;
        }
        Some((self.bytes_rx as f32 / total as f32).clamp(0.0, 1.0))
    }
}

/// Summary returned when a clip download finishes cleanly.
#[derive(Debug, Clone, Copy)]
pub struct DownloadStats {
    pub bytes_rx: u64,
    pub bytes_written: u64,
    pub video_frames: usize,
    pub audio_frames: usize,
}

/// Independent owned TCP playback stream (`CMD_PLAYBACK_BY_TIME` + `CMD_PLAYBACK_START`)
/// demuxing MPEG-2 Program Stream chunks into Annex-B video [`PlaybackAccessUnit`]s and
/// [`AudioFrame`]s.
pub struct OwnedPlaybackStream {
    stream: TcpStream,
    cancel: StreamCancelHandle,
    read_timeout: Duration,
    channel: u32,
    start_time: HikTime,
    end_time: HikTime,

    read_buf: Vec<u8>,
    frame_buf: Vec<u8>,
    frame_cursor: usize,
    eof: bool,

    media_header: Option<MediaInfo>,
    total_size_hint: Option<u64>,
    bytes_rx: u64,

    demuxer: PsDemuxer,
    pending_video: VecDeque<AccessUnit>,
    pending_audio: VecDeque<AudioFrame>,
    raw_ps_sink: Option<Vec<u8>>,
}

impl OwnedPlaybackStream {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream: TcpStream,
        cancel: StreamCancelHandle,
        read_timeout: Duration,
        channel: u32,
        start_time: HikTime,
        end_time: HikTime,
    ) -> Self {
        Self {
            stream,
            cancel,
            read_timeout,
            channel,
            start_time,
            end_time,
            read_buf: vec![0u8; 65_536],
            frame_buf: Vec::with_capacity(131_072),
            frame_cursor: 0,
            eof: false,
            media_header: None,
            total_size_hint: None,
            bytes_rx: 0,
            demuxer: PsDemuxer::new(None),
            pending_video: VecDeque::new(),
            pending_audio: VecDeque::new(),
            raw_ps_sink: None,
        }
    }

    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel.clone()
    }

    pub fn disconnect(&self) {
        self.cancel.cancel();
    }

    pub fn channel(&self) -> u32 {
        self.channel
    }

    pub fn start_time(&self) -> HikTime {
        self.start_time
    }

    pub fn end_time(&self) -> HikTime {
        self.end_time
    }

    pub fn media_header(&self) -> Option<&MediaInfo> {
        self.media_header.as_ref()
    }

    pub fn audio_info(&self) -> Option<AudioInfo> {
        self.demuxer
            .audio_info()
            .or_else(|| self.media_header.as_ref().and_then(|m| m.audio_info))
    }

    pub fn video_codec(&self) -> Option<Codec> {
        self.demuxer.video_codec()
    }

    pub fn total_size_hint(&self) -> Option<u64> {
        self.total_size_hint
    }

    pub fn bytes_rx(&self) -> u64 {
        self.bytes_rx
    }

    pub fn drain_audio_frames(&mut self, out: &mut Vec<AudioFrame>) {
        out.extend(self.pending_audio.drain(..));
    }

    /// Reads the next raw MPEG-PS payload chunk (`PB_REC_PS_DATA` / `0x14`) directly.
    /// Returns `Ok(None)` cleanly on `PB_REC_EOF` (`0x15`) or remote socket close.
    pub fn next_raw_ps_chunk(&mut self, out: &mut Vec<u8>) -> Result<Option<usize>, Error> {
        out.clear();
        if self.cancel.is_cancelled() {
            return Err(Error::Disconnected("playback stream cancelled".into()));
        }
        if self.eof {
            return Ok(None);
        }

        let mut last_rx = Instant::now();
        loop {
            if self.cancel.is_cancelled() {
                return Err(Error::Disconnected("playback stream cancelled".into()));
            }
            if let Some(chunk) = self.pop_next_record_ps_only()? {
                out.extend_from_slice(&chunk);
                return Ok(Some(out.len()));
            }
            if self.eof {
                return Ok(None);
            }
            if !self.read_more_into_frame_buf(&mut last_rx)? {
                self.eof = true;
                return Ok(None);
            }
        }
    }

    /// Reads the next complete Annex-B video [`PlaybackAccessUnit`], returning
    /// `Ok(None)` when the clip reaches end-of-stream (`PB_REC_EOF`).
    pub fn next_access_unit(&mut self) -> Result<Option<PlaybackAccessUnit>, Error> {
        if self.cancel.is_cancelled() {
            return Err(Error::Disconnected("playback stream cancelled".into()));
        }
        if let Some(au) = self.pending_video.pop_front() {
            return Ok(Some(self.wrap_au(au)));
        }
        if self.eof {
            return Ok(None);
        }

        let mut last_rx = Instant::now();
        let mut vid_tmp = Vec::with_capacity(8);
        let mut aud_tmp = Vec::with_capacity(8);

        loop {
            if self.cancel.is_cancelled() {
                return Err(Error::Disconnected("playback stream cancelled".into()));
            }

            // Consume all complete records currently buffered.
            let mut got_eof = false;
            while let Some(ps_chunk) = self.pop_next_record_ps_only()? {
                vid_tmp.clear();
                aud_tmp.clear();
                self.demuxer.feed(&ps_chunk, &mut vid_tmp, &mut aud_tmp);
                self.pending_video.extend(vid_tmp.drain(..));
                for af in aud_tmp.drain(..) {
                    if self.pending_audio.len() >= 256 {
                        self.pending_audio.pop_front();
                    }
                    self.pending_audio.push_back(af);
                }
                if !self.pending_video.is_empty() {
                    break;
                }
            }
            if self.eof {
                got_eof = true;
            }

            if let Some(au) = self.pending_video.pop_front() {
                return Ok(Some(self.wrap_au(au)));
            }

            if got_eof {
                vid_tmp.clear();
                aud_tmp.clear();
                self.demuxer.flush(&mut vid_tmp, &mut aud_tmp);
                self.pending_video.extend(vid_tmp.drain(..));
                self.pending_audio.extend(aud_tmp.drain(..));
                return Ok(self.pending_video.pop_front().map(|au| self.wrap_au(au)));
            }

            if !self.read_more_into_frame_buf(&mut last_rx)? {
                self.eof = true;
                vid_tmp.clear();
                aud_tmp.clear();
                self.demuxer.flush(&mut vid_tmp, &mut aud_tmp);
                self.pending_video.extend(vid_tmp.drain(..));
                self.pending_audio.extend(aud_tmp.drain(..));
                return Ok(self.pending_video.pop_front().map(|au| self.wrap_au(au)));
            }
        }
    }

    fn wrap_au(&self, au: AccessUnit) -> PlaybackAccessUnit {
        let offset_ms = (au.pts_100ns.max(0) / 10_000) as u64;
        let media_time = self.start_time.add_secs((offset_ms / 1000) as i64);
        PlaybackAccessUnit {
            au,
            media_time,
            offset_ms,
        }
    }

    fn read_more_into_frame_buf(&mut self, last_rx: &mut Instant) -> Result<bool, Error> {
        if self.frame_cursor > 0 && self.frame_cursor >= self.frame_buf.len() {
            self.frame_buf.clear();
            self.frame_cursor = 0;
        } else if self.frame_cursor >= 65_536 && self.frame_cursor * 2 >= self.frame_buf.len() {
            self.frame_buf.drain(..self.frame_cursor);
            self.frame_cursor = 0;
        }

        loop {
            if self.cancel.is_cancelled() {
                return Err(Error::Disconnected("playback stream cancelled".into()));
            }
            match self.stream.read(&mut self.read_buf) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    *last_rx = Instant::now();
                    self.frame_buf.extend_from_slice(&self.read_buf[..n]);
                    return Ok(true);
                }
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    if self.cancel.is_cancelled() {
                        return Err(Error::Disconnected("playback stream cancelled".into()));
                    }
                    if last_rx.elapsed() >= self.read_timeout {
                        return Err(Error::Io(e));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    if self.cancel.is_cancelled() {
                        return Err(Error::Disconnected("playback stream cancelled".into()));
                    }
                    return Err(Error::Io(e));
                }
            }
        }
    }

    /// Parses framed playback records (`len: u32 BE | rtype: u32 BE | payload`),
    /// returning the next `PB_REC_PS_DATA` payload if a complete record is buffered.
    fn pop_next_record_ps_only(&mut self) -> Result<Option<Vec<u8>>, Error> {
        loop {
            let rem = &self.frame_buf[self.frame_cursor..];
            if rem.len() < 8 {
                return Ok(None);
            }
            let rlen = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]) as usize;
            let rtype = u32::from_be_bytes([rem[4], rem[5], rem[6], rem[7]]);
            if !(8..=8 * 1024 * 1024).contains(&rlen) {
                return Err(Error::Protocol(format!(
                    "invalid playback record length {rlen} (type 0x{rtype:08x})"
                )));
            }
            if rem.len() < rlen {
                return Ok(None);
            }

            let rec_start = self.frame_cursor;
            self.frame_cursor += rlen;
            let rec = &self.frame_buf[rec_start..rec_start + rlen];

            match rtype {
                PB_REC_SIZE_HINT => {
                    if rlen >= 12 {
                        let sz = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]) as u64;
                        if sz > 0 {
                            self.total_size_hint = Some(sz);
                        }
                    }
                }
                PB_REC_IMKH_HEADER => {
                    if rlen >= 12 && self.total_size_hint.is_none() {
                        let sz = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]) as u64;
                        if sz > 0 {
                            self.total_size_hint = Some(sz);
                        }
                    }
                    if rlen >= 64 && &rec[24..28] == b"IMKH" {
                        let raw_imkh = rec[24..64].to_vec();
                        let audio_info = parse_imkh_audio_info(&raw_imkh);
                        self.demuxer.set_imkh_audio(audio_info);
                        self.media_header = Some(MediaInfo {
                            raw: raw_imkh,
                            codec_hint: None,
                            audio_info,
                        });
                    }
                }
                PB_REC_PS_DATA => {
                    let payload = rec[8..].to_vec();
                    self.bytes_rx += payload.len() as u64;
                    if let Some(sink) = self.raw_ps_sink.as_mut() {
                        sink.extend_from_slice(&payload);
                    }
                    return Ok(Some(payload));
                }
                PB_REC_EOF => {
                    self.eof = true;
                    return Ok(None);
                }
                _ => {
                    // Ignore unknown control/status records safely.
                }
            }
        }
    }
}

/// Helper to execute a full `CMD_FIND_FILES` (`0x0011_1040`) transaction on an already-connected socket.
pub(crate) fn run_find_files_on_stream(
    stream: &mut TcpStream,
    auth: &V99SessionAuth,
    channel: u32,
    start: HikTime,
    end: HikTime,
) -> Result<Vec<RecordSegment>, Error> {
    let body = build_find_files_body(channel, start, end);
    let hdr = build_v99_header(CMD_FIND_FILES, body.len(), auth);
    let mut req = Vec::with_capacity(32 + body.len());
    req.extend_from_slice(&hdr);
    req.extend_from_slice(&body);
    stream.write_all(&req)?;

    // Read 16-byte initial ACK.
    let mut ack = [0u8; 16];
    stream.read_exact(&mut ack)?;
    let ack_len = u32::from_be_bytes([ack[0], ack[1], ack[2], ack[3]]) as usize;
    let status = u32::from_be_bytes([ack[8], ack[9], ack[10], ack[11]]);
    if ack_len > 16 && ack_len <= 65_536 {
        let mut extra = vec![0u8; ack_len - 16];
        stream.read_exact(&mut extra)?;
    }
    if status != 1 {
        let msg = format!(
            "find_records rejected with status {status} (0x{status:08x}: {})",
            crate::proto::login::describe_status(status)
        );
        if status == 0x1e || status == 0x97 {
            return Err(Error::SessionExpired(msg));
        }
        return Err(Error::Protocol(msg));
    }

    let mut segments = Vec::new();
    let mut hdr8 = [0u8; 8];
    loop {
        match stream.read_exact(&mut hdr8) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(Error::Io(e)),
        }
        let rlen = u32::from_be_bytes([hdr8[0], hdr8[1], hdr8[2], hdr8[3]]) as usize;
        let code = u32::from_be_bytes([hdr8[4], hdr8[5], hdr8[6], hdr8[7]]);
        if !(8..=4 * 1024 * 1024).contains(&rlen) {
            return Err(Error::Protocol(format!(
                "invalid find_records batch length {rlen} (code 0x{code:08x})"
            )));
        }
        let mut payload = vec![0u8; rlen - 8];
        if !payload.is_empty() {
            stream.read_exact(&mut payload)?;
        }

        match code {
            FIND_CODE_SEARCHING => continue,
            FIND_CODE_BATCH => {
                if payload.len() >= 4 {
                    let count =
                        u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                            as usize;
                    let entries = &payload[4..];
                    for idx in 0..count {
                        let off = idx * 80;
                        if off + 80 > entries.len() {
                            break;
                        }
                        if let Some(seg) = parse_find_file_record(&entries[off..off + 80]) {
                            segments.push(seg);
                        }
                    }
                }
            }
            FIND_CODE_DONE => break,
            _ => {
                // Any other 8-byte status code (e.g. no files) terminates cleanly.
                if rlen == 8 {
                    break;
                }
            }
        }
    }

    segments.sort_by_key(|s| (s.start, s.end));
    segments.dedup_by(|a, b| a.file_name == b.file_name && a.start == b.start && a.end == b.end);
    Ok(segments)
}

/// Download a clip from an already-opened [`OwnedPlaybackStream`] to `path` as either
/// a playable `.mp4` or raw MPEG-PS `.mpg`, invoking `on_progress` periodically.
pub fn write_playback_stream_to_file<F>(
    pb: &mut OwnedPlaybackStream,
    path: &std::path::Path,
    format: DownloadFormat,
    cancel: Option<&Arc<AtomicBool>>,
    mut on_progress: F,
) -> Result<DownloadStats, Error>
where
    F: FnMut(DownloadProgress),
{
    let file = std::fs::File::create(path)?;
    let mut writer = io::BufWriter::with_capacity(256 * 1024, file);

    let mut video_frames = 0usize;
    let mut audio_frames = 0usize;
    let mut last_cb = Instant::now();

    let result = match format {
        DownloadFormat::RawPs => {
            let mut chunk = Vec::with_capacity(32 * 1024);
            let mut bytes_written = 0u64;
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    pb.disconnect();
                    return Err(Error::Disconnected("download cancelled".into()));
                }
                match pb.next_raw_ps_chunk(&mut chunk)? {
                    Some(n) => {
                        writer.write_all(&chunk[..n])?;
                        bytes_written += n as u64;
                        if last_cb.elapsed() >= Duration::from_millis(80) {
                            last_cb = Instant::now();
                            on_progress(DownloadProgress {
                                bytes_rx: pb.bytes_rx(),
                                total_bytes_hint: pb.total_size_hint(),
                                video_frames,
                                audio_frames,
                            });
                        }
                    }
                    None => break,
                }
            }
            writer.flush()?;
            Ok(DownloadStats {
                bytes_rx: pb.bytes_rx(),
                bytes_written,
                video_frames,
                audio_frames,
            })
        }
        DownloadFormat::Mp4 => {
            let mut mux = crate::mp4::Mp4Writer::new(writer)?;
            let mut audio_tmp = Vec::with_capacity(16);
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    pb.disconnect();
                    return Err(Error::Disconnected("download cancelled".into()));
                }
                match pb.next_access_unit()? {
                    Some(pau) => {
                        mux.push_video(&pau.au)?;
                        video_frames = mux.video_frame_count();
                        audio_tmp.clear();
                        pb.drain_audio_frames(&mut audio_tmp);
                        for af in audio_tmp.drain(..) {
                            mux.push_audio(&af)?;
                        }
                        audio_frames = mux.audio_chunk_count();
                        if last_cb.elapsed() >= Duration::from_millis(80) {
                            last_cb = Instant::now();
                            on_progress(DownloadProgress {
                                bytes_rx: pb.bytes_rx(),
                                total_bytes_hint: pb.total_size_hint(),
                                video_frames,
                                audio_frames,
                            });
                        }
                    }
                    None => {
                        audio_tmp.clear();
                        pb.drain_audio_frames(&mut audio_tmp);
                        for af in audio_tmp.drain(..) {
                            mux.push_audio(&af)?;
                        }
                        audio_frames = mux.audio_chunk_count();
                        break;
                    }
                }
            }
            let bytes_written = mux.media_bytes_written();
            let _ = mux.finish()?;
            Ok(DownloadStats {
                bytes_rx: pb.bytes_rx(),
                bytes_written,
                video_frames,
                audio_frames,
            })
        }
    };

    if result.is_ok() {
        on_progress(DownloadProgress {
            bytes_rx: pb.bytes_rx(),
            total_bytes_hint: pb.total_size_hint(),
            video_frames,
            audio_frames,
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hik_time_calendar_and_epoch_roundtrip() {
        // Matches live wire capture: 0x6b120490 == 2026-12-04 00:08:48
        let t = HikTime::from_epoch_secs(0x6b12_0490);
        assert_eq!(t, HikTime::new(2026, 12, 4, 0, 8, 48));
        assert_eq!(t.to_epoch_secs(), 0x6b12_0490);

        // Leap year & month boundaries
        assert_eq!(HikTime::days_in_month(2024, 2), 29);
        assert_eq!(HikTime::days_in_month(2026, 2), 28);
        let feb28 = HikTime::day_start(2024, 2, 28);
        assert_eq!(feb28.next_day(), HikTime::day_start(2024, 2, 29));
        assert_eq!(feb28.next_day().next_day(), HikTime::day_start(2024, 3, 1));
        assert_eq!(HikTime::day_start(2026, 1, 1).prev_day(), HikTime::day_start(2025, 12, 31));
        assert_eq!(HikTime::weekday(2026, 12, 4), 5); // Friday

        let be = t.to_be24();
        assert_eq!(HikTime::from_be24(&be), Some(t));
    }

    #[test]
    fn snap_playback_time_moves_gaps_to_nearest_recording() {
        let segs = vec![
            RecordSegment {
                file_name: "seg1".into(),
                start: HikTime::new(2026, 12, 4, 1, 0, 0),
                end: HikTime::new(2026, 12, 4, 1, 10, 0),
                size_bytes: 1000,
                file_type: 1,
                locked: false,
            },
            RecordSegment {
                file_name: "seg2".into(),
                start: HikTime::new(2026, 12, 4, 2, 0, 0),
                end: HikTime::new(2026, 12, 4, 2, 10, 0),
                size_bytes: 1000,
                file_type: 1,
                locked: false,
            },
        ];

        // Inside segment 1 -> unchanged
        let inside = HikTime::new(2026, 12, 4, 1, 5, 0);
        assert_eq!(snap_playback_time(&segs, inside), Some(inside));

        // Before first segment -> snaps to seg1.start
        assert_eq!(
            snap_playback_time(&segs, HikTime::new(2026, 12, 4, 0, 30, 0)),
            Some(segs[0].start)
        );

        // In gap, closer to seg2 -> snaps to seg2.start
        assert_eq!(
            snap_playback_time(&segs, HikTime::new(2026, 12, 4, 1, 45, 0)),
            Some(segs[1].start)
        );

        // In gap, closer to seg1 -> snaps near seg1.end (-3s)
        assert_eq!(
            snap_playback_time(&segs, HikTime::new(2026, 12, 4, 1, 12, 0)),
            Some(HikTime::new(2026, 12, 4, 1, 9, 57))
        );

        // After last segment -> snaps near seg2.end (-5s)
        assert_eq!(
            snap_playback_time(&segs, HikTime::new(2026, 12, 4, 12, 0, 0)),
            Some(HikTime::new(2026, 12, 4, 2, 9, 55))
        );
    }

    #[test]
    fn find_file_80_byte_record_matches_live_capture() {
        let mut rec = [0u8; 80];
        let name = b"ch0001_00000000471006201";
        rec[..name.len()].copy_from_slice(name);
        rec[32..36].copy_from_slice(&0x6b12_0490u32.to_be_bytes());
        rec[36..40].copy_from_slice(&0x6b12_04c2u32.to_be_bytes());
        rec[40..44].copy_from_slice(&0x0066_896au32.to_be_bytes());

        let seg = parse_find_file_record(&rec).expect("parse 80B record");
        assert_eq!(seg.file_name, "ch0001_00000000471006201");
        assert_eq!(seg.start, HikTime::new(2026, 12, 4, 0, 8, 48));
        assert_eq!(seg.end, HikTime::new(2026, 12, 4, 0, 9, 38));
        assert_eq!(seg.duration_secs(), 50);
        assert_eq!(seg.size_bytes, 6_719_850);
    }

    #[test]
    fn ps_demuxer_extracts_h264_and_g711_across_fragmented_chunks() {
        let frame = crate::mock_nvr::generate_h264_ipcm_frame(160, 128, |_, _| (128, 128, 128));
        let mut ps = Vec::new();

        for i in 0..3u64 {
            // 0x000001BA Pack header (14 bytes, 0 stuffing)
            ps.extend_from_slice(&[
                0x00, 0x00, 0x01, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xc3, 0xf8,
            ]);
            if i == 0 {
                // Minimal PSM declaring 0x1b (H.264) on 0xe0 and 0x90 (G.711A) on 0xc0
                let psm_body: [u8; 18] = [
                    0xe0, 0xff, // flags
                    0x00, 0x00, // ps_info_len = 0
                    0x00, 0x08, // esm_len = 8
                    0x1b, 0xe0, 0x00, 0x00, // H.264 on 0xe0
                    0x90, 0xc0, 0x00, 0x00, // G.711A on 0xc0
                    0x00, 0x00, 0x00, 0x00, // crc
                ];
                ps.extend_from_slice(&[0x00, 0x00, 0x01, 0xbc]);
                ps.extend_from_slice(&(psm_body.len() as u16).to_be_bytes());
                ps.extend_from_slice(&psm_body);
            }
            // Video PES (0xe0) with 90kHz PTS = i * 3600
            let pts = i * 3600;
            let pts_bytes = encode_pes_pts(pts);
            let pes_len = (3 + 5 + frame.len()) as u16;
            ps.extend_from_slice(&[0x00, 0x00, 0x01, 0xe0]);
            ps.extend_from_slice(&pes_len.to_be_bytes());
            ps.extend_from_slice(&[0x80, 0x80, 0x05]);
            ps.extend_from_slice(&pts_bytes);
            ps.extend_from_slice(&frame);

            // Audio PES (0xc0) with 320 bytes G.711A
            let audio_len = (3 + 5 + 320) as u16;
            ps.extend_from_slice(&[0x00, 0x00, 0x01, 0xc0]);
            ps.extend_from_slice(&audio_len.to_be_bytes());
            ps.extend_from_slice(&[0x80, 0x80, 0x05]);
            ps.extend_from_slice(&pts_bytes);
            ps.extend_from_slice(&[0xd5u8; 320]);
        }

        let mut demux = PsDemuxer::new(None);
        let mut videos = Vec::new();
        let mut audios = Vec::new();
        // Feed in awkward 73-byte slices to stress boundary splitting!
        for chunk in ps.chunks(73) {
            demux.feed(chunk, &mut videos, &mut audios);
        }
        demux.flush(&mut videos, &mut audios);

        assert_eq!(videos.len(), 3);
        assert_eq!(audios.len(), 3);
        assert_eq!(videos[0].codec, Codec::H264);
        assert!(videos[0].is_keyframe);
        assert_eq!(videos[0].pts_100ns, 0);
        assert_eq!(videos[1].pts_100ns, 400_000); // 40ms
        assert_eq!(videos[2].pts_100ns, 800_000); // 80ms
        assert_eq!(audios[0].codec, AudioCodec::G711Alaw);
        assert_eq!(audios[0].payload.len(), 320);
    }

    fn encode_pes_pts(pts: u64) -> [u8; 5] {
        [
            0x21 | (((pts >> 29) & 0x0e) as u8),
            ((pts >> 22) & 0xff) as u8,
            0x01 | (((pts >> 14) & 0xfe) as u8),
            ((pts >> 7) & 0xff) as u8,
            0x01 | (((pts << 1) & 0xfe) as u8),
        ]
    }
}
