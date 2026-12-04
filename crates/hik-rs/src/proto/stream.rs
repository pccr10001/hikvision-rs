//! Framing of the media stream that the device sends for preview and playback.
//!
//! The connection starts with one media-header record:
//!
//! ```text
//! u32 BE  total length (usually 64)
//! u32 BE  0x0000034e
//! u32 BE  1
//! u32 BE  0
//! u32 BE  media-info length (usually 40)
//! u8[]    media info, starts with b"IMKH"
//! ```
//!
//! followed by data chunks:
//!
//! ```text
//! u8   0x03                    chunk type
//! u8   0x00
//! u16  LE total length          (includes these 4 bytes)
//! u8[] RTP packet
//! ```
//!
//! The same layout is used for live preview and for playback, which is why the
//! depacketiser below is shared by both.

use crate::audio::{parse_imkh_audio_info, AudioInfo};
use crate::rtp::RtpPacket;

pub const MEDIA_MAGIC: &[u8; 4] = b"IMKH";
pub const CHUNK_TYPE_STREAM: u8 = 0x03;
/// RTP payload type used by Hikvision TCP/8000 streams for H.264/H.265 video.
///
/// Audio packets (`pt=8` G.711 A-law, `pt=0` G.711 u-law, `pt=97` AAC/G.726,
/// `pt=104` PCM) and private smart-event/metadata packets (`pt=112`) share the
/// same TCP connection and SSRC (`0x55667788`) with independent timestamps and
/// marker bits, so video depacketizers must filter on [`is_video_rtp_pt`].
pub const RTP_PT_VIDEO: u8 = 96;

/// Returns `true` if the RTP payload type carries Hikvision elementary video.
#[inline]
pub const fn is_video_rtp_pt(payload_type: u8) -> bool {
    payload_type == RTP_PT_VIDEO
}

#[derive(Debug, Clone)]
pub struct MediaInfo {
    /// the whole IMKH block as sent by the device (40 bytes normally)
    pub raw: Vec<u8>,
    /// `MEDIAINFO` style fields, decoded on a best-effort basis
    pub codec_hint: Option<u16>,
    /// Audio format parsed from `IMKH[12..20]` when present.
    pub audio_info: Option<AudioInfo>,
}

impl MediaInfo {
    pub fn parse(raw: &[u8]) -> MediaInfo {
        let codec_hint = if raw.len() >= 10 {
            Some(u16::from_le_bytes([raw[8], raw[9]]))
        } else {
            None
        };
        let audio_info = parse_imkh_audio_info(raw);
        MediaInfo {
            raw: raw.to_vec(),
            codec_hint,
            audio_info,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OwnedRtp {
    pub sequence: u16,
    pub timestamp: u32,
    pub payload_type: u8,
    pub marker: bool,
    pub ssrc: u32,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    MediaHeader(MediaInfo),
    Rtp(OwnedRtp),
}

/// Borrowed zero-copy event emitted by [`StreamParser::feed_slices`].
#[derive(Debug)]
pub enum StreamSlice<'a> {
    MediaHeader(MediaInfo),
    Rtp(RtpPacket<'a>),
}

#[derive(Debug, Default)]
pub struct StreamParser {
    buf: Vec<u8>,
    head: usize,
    header_done: bool,
    chunks: u64,
}

impl StreamParser {
    pub fn new() -> Self {
        StreamParser::default()
    }

    pub fn chunks(&self) -> u64 {
        self.chunks
    }

    pub fn feed(&mut self, data: &[u8], out: &mut Vec<StreamEvent>) {
        self.feed_slices(data, |ev| match ev {
            StreamSlice::MediaHeader(m) => out.push(StreamEvent::MediaHeader(m)),
            StreamSlice::Rtp(rtp) => out.push(StreamEvent::Rtp(OwnedRtp {
                sequence: rtp.sequence,
                timestamp: rtp.timestamp,
                payload_type: rtp.payload_type,
                marker: rtp.marker,
                ssrc: rtp.ssrc,
                payload: rtp.payload.to_vec(),
            })),
        });
    }

    /// Zero-copy incremental parser: invokes `on_event` with borrowed
    /// [`StreamSlice`] events without allocating per-packet `Vec<u8>` buffers
    /// or shifting the receive buffer on every chunk.
    pub fn feed_slices<F>(&mut self, data: &[u8], mut on_event: F)
    where
        F: FnMut(StreamSlice<'_>),
    {
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        }
        self.buf.extend_from_slice(data);
        self.pump_slices(&mut on_event);
        self.compact();
    }

    fn compact(&mut self) {
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else if self.head >= 32 * 1024 || self.head * 2 >= self.buf.len() {
            let rem = self.buf.len() - self.head;
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(rem);
            self.head = 0;
        }
    }

    fn pump_slices<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamSlice<'_>),
    {
        loop {
            let avail = self.buf.len() - self.head;
            if !self.header_done {
                if avail < 4 {
                    return;
                }
                let b = &self.buf[self.head..];
                let len = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize;
                if !(20..=4096).contains(&len) {
                    // not a media header: assume the stream starts with data chunks
                    self.header_done = true;
                    continue;
                }
                if avail < len {
                    return;
                }
                let start = self.head;
                let end = start + len;
                self.head = end;
                let rec = &self.buf[start..end];
                if let Some(pos) = find(rec, MEDIA_MAGIC) {
                    let info_end = (pos + 40).min(rec.len());
                    on_event(StreamSlice::MediaHeader(MediaInfo::parse(&rec[pos..info_end])));
                }
                self.header_done = true;
                continue;
            }
            if avail < 4 {
                return;
            }
            let b = &self.buf[self.head..];
            let size = u16::from_le_bytes([b[2], b[3]]) as usize;
            if size < 4 {
                // desynchronised: skip one byte in O(1) and retry
                self.head += 1;
                continue;
            }
            if avail < size {
                return;
            }
            let start = self.head;
            let end = start + size;
            self.head = end;
            self.chunks += 1;
            if self.buf[start] != CHUNK_TYPE_STREAM {
                continue;
            }
            if let Some(rtp) = RtpPacket::parse(&self.buf[start + 4..end]) {
                on_event(StreamSlice::Rtp(rtp));
            }
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_record() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&64u32.to_be_bytes());
        v.extend_from_slice(&0x0000_034eu32.to_be_bytes());
        v.extend_from_slice(&1u32.to_be_bytes());
        v.extend_from_slice(&0u32.to_be_bytes());
        v.extend_from_slice(&40u32.to_be_bytes());
        v.extend_from_slice(b"IMKH");
        v.extend_from_slice(&[0x02, 0x01, 0x00, 0x00, 0x04, 0x00, 0x05, 0x00]);
        v.extend_from_slice(&[0u8; 24]);
        v.extend_from_slice(&[0x04, 0x00, 0x00, 0x00]);
        // pad to the declared 64 byte record length
        while v.len() < 64 {
            v.push(0);
        }
        v.truncate(64);
        v
    }

    fn data_chunk(payload: &[u8]) -> Vec<u8> {
        let total = 4 + 12 + payload.len();
        let mut v = Vec::new();
        v.push(0x03);
        v.push(0x00);
        v.extend_from_slice(&(total as u16).to_le_bytes());
        v.push(0x80);
        v.push(0x60);
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&1000u32.to_be_bytes());
        v.extend_from_slice(&0x5566_7788u32.to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn parses_header_and_chunks() {
        let mut p = StreamParser::new();
        let mut out = Vec::new();
        let mut data = header_record();
        data.extend_from_slice(&data_chunk(&[0x40, 0x01, 0x0c]));
        data.extend_from_slice(&data_chunk(&[0x42, 0x01, 0x01]));
        // feed byte by byte to exercise the incremental path
        for b in &data {
            p.feed(std::slice::from_ref(b), &mut out);
        }
        assert_eq!(out.len(), 3);
        match &out[0] {
            StreamEvent::MediaHeader(m) => assert_eq!(&m.raw[..4], b"IMKH"),
            _ => panic!("expected media header"),
        }
        match &out[1] {
            StreamEvent::Rtp(r) => {
                assert_eq!(r.sequence, 1);
                assert_eq!(r.payload, vec![0x40, 0x01, 0x0c]);
            }
            _ => panic!("expected rtp"),
        }
        assert_eq!(p.chunks(), 2);
    }
}
