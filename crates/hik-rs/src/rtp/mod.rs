//! RTP parsing and H.264 / H.265 depacketisation.
//!
//! The device sends live and playback video as RTP (version 2) where the payload
//! is a raw NAL unit in RFC 6184 (H.264) or RFC 7798 (H.265) form.  This module
//! turns those payloads back into Annex-B byte streams.

pub mod au;
pub mod depacketize;

pub use au::{AccessUnit, AccessUnitAssembler};
pub use depacketize::{Codec, Depacketizer};

#[derive(Debug, Clone)]
pub struct RtpPacket<'a> {
    pub version: u8,
    pub padding: bool,
    pub extension: bool,
    pub marker: bool,
    pub payload_type: u8,
    pub sequence: u16,
    pub timestamp: u32,
    pub ssrc: u32,
    pub payload: &'a [u8],
}

impl<'a> RtpPacket<'a> {
    pub fn parse(buf: &'a [u8]) -> Option<RtpPacket<'a>> {
        if buf.len() < 12 {
            return None;
        }
        let version = buf[0] >> 6;
        if version != 2 {
            return None;
        }
        let padding = buf[0] & 0x20 != 0;
        let extension = buf[0] & 0x10 != 0;
        let cc = (buf[0] & 0x0f) as usize;
        let marker = buf[1] & 0x80 != 0;
        let payload_type = buf[1] & 0x7f;
        let sequence = u16::from_be_bytes([buf[2], buf[3]]);
        let timestamp = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let ssrc = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let mut off = 12 + cc * 4;
        if extension {
            if buf.len() < off + 4 {
                return None;
            }
            let words = u16::from_be_bytes([buf[off + 2], buf[off + 3]]) as usize;
            off += 4 + words * 4;
        }
        if off > buf.len() {
            return None;
        }
        let mut end = buf.len();
        if padding {
            let pad = *buf.last()? as usize;
            if pad == 0 || pad > end - off {
                return None;
            }
            end -= pad;
        }
        Some(RtpPacket {
            version,
            padding,
            extension,
            marker,
            payload_type,
            sequence,
            timestamp,
            ssrc,
            payload: &buf[off..end],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_captured_header() {
        // header captured from the device preview stream
        let raw: Vec<u8> = vec![
            0x80, 0x60, 0xca, 0x0c, 0x5f, 0x68, 0xc5, 0x38, 0x55, 0x66, 0x77, 0x88, 0x40, 0x01,
            0x0c, 0x01,
        ];
        let p = RtpPacket::parse(&raw).unwrap();
        assert_eq!(p.version, 2);
        assert_eq!(p.payload_type, 96);
        assert_eq!(p.sequence, 0xca0c);
        assert_eq!(p.timestamp, 0x5f68_c538);
        assert_eq!(p.ssrc, 0x5566_7788);
        assert_eq!(p.payload, &[0x40, 0x01, 0x0c, 0x01]);
    }

    #[test]
    fn rejects_non_rtp() {
        assert!(RtpPacket::parse(&[0u8; 12]).is_none());
    }
}
