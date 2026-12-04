//! NAL unit reassembly (RFC 6184 for H.264, RFC 7798 for H.265).
//!
//! Output is Annex-B: every emitted unit starts with a 4-byte start code.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codec {
    H264,
    H265,
}

impl std::fmt::Display for Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Codec::H264 => write!(f, "H.264"),
            Codec::H265 => write!(f, "H.265"),
        }
    }
}

impl Codec {
    /// Guess from the SDP `rtpmap` or from `videoCodecType` in ISAPI config.
    pub fn from_name(name: &str) -> Option<Codec> {
        let n = name.to_ascii_uppercase();
        if n.contains("H265") || n.contains("HEVC") || n.contains("H.265") {
            Some(Codec::H265)
        } else if n.contains("H264") || n.contains("AVC") || n.contains("H.264") {
            Some(Codec::H264)
        } else {
            None
        }
    }

    /// Sniff the codec from an RTP payload (RFC 6184 H.264 or RFC 7798 H.265).
    ///
    /// Returns `None` when the payload is ambiguous (or not a recognisable RTP
    /// NAL payload such as an `IMKH` header) so callers can keep buffering until
    /// an unambiguous NAL arrives.
    pub fn sniff(payload: &[u8]) -> Option<Codec> {
        if payload.len() < 2 {
            return None;
        }
        // Forbidden zero bit (MSB) must be 0 in both H.264 and H.265 NAL headers.
        if payload[0] & 0x80 != 0 {
            return None;
        }

        // --- H.265 / HEVC RTP checks (RFC 7798) ---
        // Single-layer HEVC 2-byte NAL header: F=0, Type(6), LayerId=0, TID=1..=7.
        // That requires (payload[0] & 0x01) == 0, (payload[1] & 0xf8) == 0, and
        // (payload[1] & 0x07) >= 1 (almost always payload[1] == 0x01).
        let h265_layer0 =
            (payload[0] & 0x01) == 0 && (payload[1] & 0xf8) == 0 && (payload[1] & 0x07) >= 1;
        if h265_layer0 {
            let h265_type = (payload[0] >> 1) & 0x3f;
            match h265_type {
                // VPS (32: 0x40 0x01), SPS (33: 0x42 0x01), PPS (34: 0x44 0x01),
                // AUD (35: 0x46 0x01), PREFIX_SEI (39: 0x4e 0x01), SUFFIX_SEI (40: 0x50 0x01)
                32 | 33 | 34 | 35 | 39 | 40 => return Some(Codec::H265),
                // Aggregation Packet (AP, type 48: 0x60 0x01)
                48 if payload.len() >= 5 => {
                    let first_len = u16::from_be_bytes([payload[2], payload[3]]) as usize;
                    if first_len > 0 && 4 + first_len <= payload.len() {
                        return Some(Codec::H265);
                    }
                }
                // Fragmentation Unit (FU, type 49: 0x62 0x01 + FU header)
                49 if payload.len() >= 3 && payload[1] == 0x01 => {
                    let fu = payload[2];
                    let fu_type = fu & 0x3f;
                    let both_se = (fu & 0xc0) == 0xc0;
                    if !both_se && fu_type <= 40 {
                        return Some(Codec::H265);
                    }
                }
                // IRAP slices: IDR_W_RADL (19), IDR_N_LP (20), CRA_NUT (21) with TID=1
                19..=21 if payload[1] == 0x01 => return Some(Codec::H265),
                _ => {}
            }
        }

        // --- H.264 / AVC RTP checks (RFC 6184) ---
        let h264_nri = (payload[0] >> 5) & 0x03;
        let h264_type = payload[0] & 0x1f;
        match h264_type {
            // SPS (7: 0x67 / 0x47 / 0x27)
            7 if h264_nri != 0 => return Some(Codec::H264),
            // PPS (8: 0x68 / 0x48 / 0x28; note 0x28 0x01 already matched H.265 IDR_N_LP)
            8 if h264_nri != 0 => return Some(Codec::H264),
            // IDR slice (5: 0x65 / 0x45 / 0x25)
            5 if h264_nri != 0 => return Some(Codec::H264),
            // FU-A (28: 0x7c / 0x5c / 0x3c / 0x1c)
            28 if payload.len() >= 3 => {
                let fu = payload[1];
                let reserved_zero = (fu & 0x20) == 0;
                let both_se = (fu & 0xc0) == 0xc0;
                let inner = fu & 0x1f;
                if reserved_zero && !both_se && (1..=23).contains(&inner) {
                    return Some(Codec::H264);
                }
            }
            // STAP-A (24: 0x78 / 0x58 / 0x38 / 0x18)
            24 if payload.len() >= 4 => {
                let first_len = u16::from_be_bytes([payload[1], payload[2]]) as usize;
                if first_len > 0 && 3 + first_len <= payload.len() {
                    return Some(Codec::H264);
                }
            }
            // Non-IDR reference slice (1: 0x61 / 0x41 / 0x21; odd header impossible for layer-0 HEVC)
            1 if h264_nri != 0 => return Some(Codec::H264),
            _ => {}
        }

        None
    }
}

const START_CODE: [u8; 4] = [0, 0, 0, 1];

pub struct Depacketizer {
    codec: Codec,
    fu: Vec<u8>,
    in_fu: bool,
}

impl Depacketizer {
    pub fn new(codec: Codec) -> Self {
        Depacketizer {
            codec,
            fu: Vec::new(),
            in_fu: false,
        }
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    /// True if currently in the middle of reassembling a fragmented NAL unit.
    pub fn in_fu(&self) -> bool {
        self.in_fu
    }

    /// Discard any in-progress fragmented NAL unit (e.g. on RTP timestamp jump).
    pub fn reset(&mut self) {
        self.fu.clear();
        self.in_fu = false;
    }

    /// Feed one RTP payload. Appends complete Annex-B NAL units (4-byte start code prefixed).
    pub fn push(&mut self, payload: &[u8], out: &mut Vec<u8>) {
        if payload.is_empty() {
            return;
        }
        let mut nals = Vec::new();
        self.push_nals(payload, &mut nals);
        for nal in nals {
            self.emit(&nal, out);
        }
    }

    /// Feed one RTP payload and push each reassembled raw NAL unit (without Annex-B start code).
    pub fn push_nals(&mut self, payload: &[u8], out: &mut Vec<Vec<u8>>) {
        if payload.is_empty() {
            return;
        }
        match self.codec {
            Codec::H265 => self.push_h265_nals(payload, out),
            Codec::H264 => self.push_h264_nals(payload, out),
        }
    }

    fn emit(&self, nal: &[u8], out: &mut Vec<u8>) {
        if nal.is_empty() {
            return;
        }
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(nal);
    }

    fn push_h265_nals(&mut self, p: &[u8], out: &mut Vec<Vec<u8>>) {
        if p.len() < 2 {
            return;
        }
        let nal_type = (p[0] >> 1) & 0x3f;
        match nal_type {
            // fragmentation unit
            49 => {
                if p.len() < 3 {
                    return;
                }
                let fu = p[2];
                let start = fu & 0x80 != 0;
                let end = fu & 0x40 != 0;
                let fu_type = fu & 0x3f;
                if start {
                    self.fu.clear();
                    self.fu.push((p[0] & 0x81) | (fu_type << 1));
                    self.fu.push(p[1]);
                    self.in_fu = true;
                } else if !self.in_fu {
                    return;
                }
                self.fu.extend_from_slice(&p[3..]);
                if end {
                    let nal = std::mem::take(&mut self.fu);
                    self.in_fu = false;
                    if !nal.is_empty() {
                        out.push(nal);
                    }
                }
            }
            // aggregation packet
            48 => {
                self.reset();
                let mut i = 2;
                while i + 2 <= p.len() {
                    let len = u16::from_be_bytes([p[i], p[i + 1]]) as usize;
                    i += 2;
                    if len == 0 || i + len > p.len() {
                        break;
                    }
                    out.push(p[i..i + len].to_vec());
                    i += len;
                }
            }
            _ => {
                self.reset();
                out.push(p.to_vec());
            }
        }
    }

    fn push_h264_nals(&mut self, p: &[u8], out: &mut Vec<Vec<u8>>) {
        if p.is_empty() {
            return;
        }
        let nal_type = p[0] & 0x1f;
        match nal_type {
            28 => {
                if p.len() < 2 {
                    return;
                }
                let fu = p[1];
                let start = fu & 0x80 != 0;
                let end = fu & 0x40 != 0;
                let inner = fu & 0x1f;
                if start {
                    self.fu.clear();
                    self.fu.push((p[0] & 0xe0) | inner);
                    self.in_fu = true;
                } else if !self.in_fu {
                    return;
                }
                self.fu.extend_from_slice(&p[2..]);
                if end {
                    let nal = std::mem::take(&mut self.fu);
                    self.in_fu = false;
                    if !nal.is_empty() {
                        out.push(nal);
                    }
                }
            }
            24 => {
                self.reset();
                let mut i = 1;
                while i + 2 <= p.len() {
                    let len = u16::from_be_bytes([p[i], p[i + 1]]) as usize;
                    i += 2;
                    if len == 0 || i + len > p.len() {
                        break;
                    }
                    out.push(p[i..i + len].to_vec());
                    i += len;
                }
            }
            _ => {
                self.reset();
                out.push(p.to_vec());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h265_single_nal() {
        let mut d = Depacketizer::new(Codec::H265);
        let mut out = Vec::new();
        // VPS NAL header captured from the device stream
        d.push(&[0x40, 0x01, 0x0c, 0x01, 0xff], &mut out);
        assert_eq!(out, vec![0, 0, 0, 1, 0x40, 0x01, 0x0c, 0x01, 0xff]);
    }

    #[test]
    fn h265_fu_reassembly() {
        let mut d = Depacketizer::new(Codec::H265);
        let mut out = Vec::new();
        // FU start: type 49, inner type 1 (TRAIL_R)
        d.push(&[0x62, 0x01, 0x81, 0xaa, 0xbb], &mut out);
        assert!(out.is_empty());
        d.push(&[0x62, 0x01, 0x01, 0xcc], &mut out);
        assert!(out.is_empty());
        d.push(&[0x62, 0x01, 0x41, 0xdd], &mut out);
        // reconstructed NAL header: (0x62 & 0x81) | (type 1 << 1) = 0x02
        assert_eq!(out, vec![0, 0, 0, 1, 0x02, 0x01, 0xaa, 0xbb, 0xcc, 0xdd]);
    }

    #[test]
    fn h264_fu_a() {
        let mut d = Depacketizer::new(Codec::H264);
        let mut out = Vec::new();
        d.push(&[0x7c, 0x85, 0x11], &mut out); // FU-A start, NRI=3, type 5 (IDR)
        d.push(&[0x7c, 0x05, 0x22], &mut out);
        d.push(&[0x7c, 0x45, 0x33], &mut out); // end
        assert_eq!(out, vec![0, 0, 0, 1, 0x65, 0x11, 0x22, 0x33]);
    }

    #[test]
    fn sniff_detects_codecs() {
        // H.265 parameter sets & FU / IRAP
        assert_eq!(Codec::sniff(&[0x40, 0x01, 0x0c, 0x01]), Some(Codec::H265)); // VPS
        assert_eq!(Codec::sniff(&[0x42, 0x01, 0x01, 0x01]), Some(Codec::H265)); // SPS
        assert_eq!(Codec::sniff(&[0x44, 0x01, 0xc0, 0xf2]), Some(Codec::H265)); // PPS
        assert_eq!(Codec::sniff(&[0x62, 0x01, 0x81, 0xaa]), Some(Codec::H265)); // FU TRAIL_R
        assert_eq!(Codec::sniff(&[0x62, 0x01, 0x93, 0xaa]), Some(Codec::H265)); // FU IDR_W_RADL
        assert_eq!(Codec::sniff(&[0x26, 0x01, 0xaf, 0x00]), Some(Codec::H265)); // IDR_W_RADL
        assert_eq!(Codec::sniff(&[0x28, 0x01, 0xaf, 0x00]), Some(Codec::H265)); // IDR_N_LP

        // H.264 parameter sets, IDR, non-IDR, FU-A
        assert_eq!(Codec::sniff(&[0x67, 0x42, 0xc0, 0x1f]), Some(Codec::H264)); // SPS NRI=3
        assert_eq!(Codec::sniff(&[0x27, 0x42, 0xc0, 0x1f]), Some(Codec::H264)); // SPS NRI=1
        assert_eq!(Codec::sniff(&[0x68, 0xce, 0x38, 0x80]), Some(Codec::H264)); // PPS NRI=3
        assert_eq!(Codec::sniff(&[0x28, 0xce, 0x38, 0x80]), Some(Codec::H264)); // PPS NRI=1
        assert_eq!(Codec::sniff(&[0x65, 0x88, 0x84, 0x00]), Some(Codec::H264)); // IDR
        assert_eq!(Codec::sniff(&[0x7c, 0x85, 0x88, 0x84]), Some(Codec::H264)); // FU-A IDR
        assert_eq!(Codec::sniff(&[0x5c, 0x81, 0x9a, 0x00]), Some(Codec::H264)); // FU-A slice
        assert_eq!(Codec::sniff(&[0x61, 0x9a, 0x00, 0x01]), Some(Codec::H264)); // P-slice

        // IMKH media header bytes must NOT be mis-sniffed as H.264!
        assert_eq!(Codec::sniff(&[0x04, 0x00, 0x05, 0x00]), None);
        assert_eq!(Codec::sniff(&[0x80, 0x60, 0x00, 0x01]), None);
    }
}
