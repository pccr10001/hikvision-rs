//! Access Unit (frame) assembler turning RTP payloads into complete Annex-B frames.
//!
//! Decoders such as Windows Media Foundation expect complete access units with
//! Annex-B start codes (`00 00 00 01`), monotonic 100-nanosecond timestamps,
//! and in-band parameter sets (`SPS`/`PPS` for H.264, `VPS`/`SPS`/`PPS` for
//! H.265) present on every keyframe so decoding can start or recover cleanly
//! at any IDR/IRAP boundary.

use crate::rtp::depacketize::{Codec, Depacketizer};

const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// One complete video access unit (frame) in Annex-B format.
#[derive(Debug, Clone)]
pub struct AccessUnit {
    pub codec: Codec,
    pub rtp_timestamp: u32,
    pub pts_100ns: i64,
    pub is_keyframe: bool,
    /// Complete Annex-B frame (`00 00 00 01`-prefixed NAL units).
    pub data: Vec<u8>,
}

/// Stateful RTP -> Annex-B Access Unit assembler supporting H.264 and H.265.
pub struct AccessUnitAssembler {
    codec: Codec,
    depack: Depacketizer,
    vps: Option<Vec<u8>>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    current_ts: Option<u32>,
    current_nals: Vec<Vec<u8>>,
    nals_scratch: Vec<Vec<u8>>,
    current_has_vcl: bool,
    current_is_keyframe: bool,
    last_emitted_ts: Option<u32>,
    unwrapped_ticks: i64,
}

impl AccessUnitAssembler {
    pub fn new(codec: Codec) -> Self {
        AccessUnitAssembler {
            codec,
            depack: Depacketizer::new(codec),
            vps: None,
            sps: None,
            pps: None,
            current_ts: None,
            current_nals: Vec::new(),
            nals_scratch: Vec::with_capacity(4),
            current_has_vcl: false,
            current_is_keyframe: false,
            last_emitted_ts: None,
            unwrapped_ticks: 0,
        }
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    /// True if all parameter sets required to start decoding have been observed.
    pub fn has_parameter_sets(&self) -> bool {
        match self.codec {
            Codec::H264 => self.sps.is_some() && self.pps.is_some(),
            Codec::H265 => self.vps.is_some() && self.sps.is_some() && self.pps.is_some(),
        }
    }

    /// Feed one RTP packet (`timestamp`, `marker`, raw `payload`).
    /// Any completed frames are appended to `out`.
    pub fn push_rtp(&mut self, ts: u32, marker: bool, payload: &[u8], out: &mut Vec<AccessUnit>) {
        if payload.is_empty() {
            return;
        }

        // Timestamp transition indicates a new access unit boundary.
        if let Some(prev_ts) = self.current_ts {
            if prev_ts != ts {
                if self.current_has_vcl {
                    self.emit_current(out);
                } else {
                    // Any parameter sets seen at prev_ts are already cached.
                    self.clear_current();
                }
                self.depack.reset();
            }
        }
        self.current_ts = Some(ts);

        self.nals_scratch.clear();
        let mut nals = std::mem::take(&mut self.nals_scratch);
        self.depack.push_nals(payload, &mut nals);

        for nal in nals.drain(..) {
            self.ingest_nal(nal);
        }
        self.nals_scratch = nals;

        // Emit immediately on RTP marker bit once at least one VCL NAL is complete.
        if marker && self.current_has_vcl && !self.depack.in_fu() {
            self.emit_current(out);
        }
    }

    /// Flush any pending access unit containing VCL NALs (e.g. at EOF).
    pub fn flush(&mut self, out: &mut Vec<AccessUnit>) {
        if self.current_has_vcl {
            self.emit_current(out);
        } else {
            self.clear_current();
        }
        self.depack.reset();
    }

    fn ingest_nal(&mut self, nal: Vec<u8>) {
        if nal.is_empty() {
            return;
        }
        match self.codec {
            Codec::H264 => {
                let nal_type = nal[0] & 0x1f;
                match nal_type {
                    7 => self.sps = Some(nal.clone()),
                    8 => self.pps = Some(nal.clone()),
                    5 => {
                        self.current_has_vcl = true;
                        self.current_is_keyframe = true;
                    }
                    1..=4 => {
                        self.current_has_vcl = true;
                    }
                    _ => {}
                }
            }
            Codec::H265 => {
                if nal.len() < 2 {
                    return;
                }
                let nal_type = (nal[0] >> 1) & 0x3f;
                match nal_type {
                    32 => self.vps = Some(nal.clone()),
                    33 => self.sps = Some(nal.clone()),
                    34 => self.pps = Some(nal.clone()),
                    16..=21 => {
                        // BLA (16..=18), IDR_W_RADL (19), IDR_N_LP (20), CRA_NUT (21)
                        self.current_has_vcl = true;
                        self.current_is_keyframe = true;
                    }
                    0..=31 => {
                        self.current_has_vcl = true;
                    }
                    _ => {}
                }
            }
        }
        self.current_nals.push(nal);
    }

    fn emit_current(&mut self, out: &mut Vec<AccessUnit>) {
        let Some(rtp_timestamp) = self.current_ts else {
            self.clear_current();
            return;
        };
        let is_keyframe = self.current_is_keyframe;
        let pts_100ns = self.ts_to_pts_100ns(rtp_timestamp);

        let estimated_len: usize = self
            .current_nals
            .iter()
            .map(|n| START_CODE.len() + n.len())
            .sum::<usize>()
            + if is_keyframe { 256 } else { 0 };
        let mut data = Vec::with_capacity(estimated_len);
        if is_keyframe {
            self.write_keyframe_annexb(&mut data);
        } else {
            for nal in &self.current_nals {
                data.extend_from_slice(&START_CODE);
                data.extend_from_slice(nal);
            }
        }

        if !data.is_empty() {
            out.push(AccessUnit {
                codec: self.codec,
                rtp_timestamp,
                pts_100ns,
                is_keyframe,
                data,
            });
        }
        self.clear_current();
    }

    fn write_keyframe_annexb(&self, out: &mut Vec<u8>) {
        match self.codec {
            Codec::H264 => {
                let has_sps = self.current_nals.iter().any(|n| (n[0] & 0x1f) == 7);
                let has_pps = self.current_nals.iter().any(|n| (n[0] & 0x1f) == 8);
                if has_sps && has_pps {
                    for nal in &self.current_nals {
                        out.extend_from_slice(&START_CODE);
                        out.extend_from_slice(nal);
                    }
                    return;
                }
                // Preserve any leading AUD, then ensure canonical SPS -> PPS order, then rest.
                for nal in &self.current_nals {
                    if (nal[0] & 0x1f) == 9 {
                        out.extend_from_slice(&START_CODE);
                        out.extend_from_slice(nal);
                    }
                }
                if let Some(sps) = self
                    .current_nals
                    .iter()
                    .find(|n| (n[0] & 0x1f) == 7)
                    .or(self.sps.as_ref())
                {
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(sps);
                }
                if let Some(pps) = self
                    .current_nals
                    .iter()
                    .find(|n| (n[0] & 0x1f) == 8)
                    .or(self.pps.as_ref())
                {
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(pps);
                }
                for nal in &self.current_nals {
                    let t = nal[0] & 0x1f;
                    if !matches!(t, 7..=9) {
                        out.extend_from_slice(&START_CODE);
                        out.extend_from_slice(nal);
                    }
                }
            }
            Codec::H265 => {
                let has_vps = self
                    .current_nals
                    .iter()
                    .any(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 32);
                let has_sps = self
                    .current_nals
                    .iter()
                    .any(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 33);
                let has_pps = self
                    .current_nals
                    .iter()
                    .any(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 34);
                if has_vps && has_sps && has_pps {
                    for nal in &self.current_nals {
                        out.extend_from_slice(&START_CODE);
                        out.extend_from_slice(nal);
                    }
                    return;
                }
                // Preserve any leading AUD (35), then canonical VPS -> SPS -> PPS, then rest.
                for nal in &self.current_nals {
                    if nal.len() >= 2 && ((nal[0] >> 1) & 0x3f) == 35 {
                        out.extend_from_slice(&START_CODE);
                        out.extend_from_slice(nal);
                    }
                }
                if let Some(vps) = self
                    .current_nals
                    .iter()
                    .find(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 32)
                    .or(self.vps.as_ref())
                {
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(vps);
                }
                if let Some(sps) = self
                    .current_nals
                    .iter()
                    .find(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 33)
                    .or(self.sps.as_ref())
                {
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(sps);
                }
                if let Some(pps) = self
                    .current_nals
                    .iter()
                    .find(|n| n.len() >= 2 && ((n[0] >> 1) & 0x3f) == 34)
                    .or(self.pps.as_ref())
                {
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(pps);
                }
                for nal in &self.current_nals {
                    if nal.len() >= 2 {
                        let t = (nal[0] >> 1) & 0x3f;
                        if matches!(t, 32..=35) {
                            continue;
                        }
                    }
                    out.extend_from_slice(&START_CODE);
                    out.extend_from_slice(nal);
                }
            }
        }
    }

    fn ts_to_pts_100ns(&mut self, ts: u32) -> i64 {
        match self.last_emitted_ts {
            None => {
                self.last_emitted_ts = Some(ts);
                self.unwrapped_ticks = 0;
                0
            }
            Some(prev) => {
                let delta = ts.wrapping_sub(prev) as i32 as i64;
                self.last_emitted_ts = Some(ts);
                self.unwrapped_ticks += delta;
                ((self.unwrapped_ticks as i128 * 1_000) / 9) as i64
            }
        }
    }

    fn clear_current(&mut self) {
        self.current_ts = None;
        self.current_nals.clear();
        self.current_has_vcl = false;
        self.current_is_keyframe = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
        let mut positions = Vec::new();
        let mut i = 0;
        while i + 4 <= data.len() {
            if data[i..i + 4] == START_CODE {
                positions.push(i);
                i += 4;
            } else {
                i += 1;
            }
        }
        let mut out = Vec::new();
        for w in 0..positions.len() {
            let start = positions[w] + 4;
            let end = if w + 1 < positions.len() {
                positions[w + 1]
            } else {
                data.len()
            };
            out.push(&data[start..end]);
        }
        out
    }

    #[test]
    fn h264_assembles_keyframe_caches_and_prepends_sps_pps() {
        let mut asm = AccessUnitAssembler::new(Codec::H264);
        let mut out = Vec::new();

        let sps = vec![0x67, 0x42, 0xc0, 0x1f];
        let pps = vec![0x68, 0xce, 0x38, 0x80];
        let idr1 = vec![0x65, 0x88, 0x84, 0x01];
        let pframe = vec![0x61, 0x9a, 0x01, 0x02];
        let idr2 = vec![0x65, 0x88, 0x84, 0x02];

        // Frame 0: SPS + PPS + IDR (marker on IDR)
        asm.push_rtp(9000, false, &sps, &mut out);
        asm.push_rtp(9000, false, &pps, &mut out);
        assert!(out.is_empty());
        assert!(asm.has_parameter_sets());
        asm.push_rtp(9000, true, &idr1, &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_keyframe);
        assert_eq!(out[0].pts_100ns, 0);
        assert_eq!(split_annexb(&out[0].data), vec![&sps[..], &pps[..], &idr1[..]]);

        // Frame 1: P-frame (no marker -> emitted when Frame 2 arrives!)
        asm.push_rtp(12600, false, &pframe, &mut out);
        assert_eq!(out.len(), 1);

        // Frame 2: IDR without inline SPS/PPS -> flushes Frame 1 AND emits Frame 2 with cached SPS+PPS!
        asm.push_rtp(16200, true, &idr2, &mut out);
        assert_eq!(out.len(), 3);

        assert!(!out[1].is_keyframe);
        assert_eq!(out[1].pts_100ns, 400_000); // 3600 ticks @ 90kHz = 40ms
        assert_eq!(split_annexb(&out[1].data), vec![&pframe[..]]);

        assert!(out[2].is_keyframe);
        assert_eq!(out[2].pts_100ns, 800_000);
        assert_eq!(split_annexb(&out[2].data), vec![&sps[..], &pps[..], &idr2[..]]);
    }

    #[test]
    fn h264_fua_fragmented_keyframe_and_wraparound() {
        let mut asm = AccessUnitAssembler::new(Codec::H264);
        let mut out = Vec::new();

        let sps = vec![0x67, 0x42, 0xc0, 0x1f];
        let pps = vec![0x68, 0xce, 0x38, 0x80];
        let ts0 = u32::MAX - 1799; // 1800 ticks before wrapping to 0
        let ts1 = 1800;            // exact delta = 3600 ticks across 32-bit wrap!

        asm.push_rtp(ts0, false, &sps, &mut out);
        asm.push_rtp(ts0, false, &pps, &mut out);
        // FU-A IDR: 3 fragments
        asm.push_rtp(ts0, false, &[0x7c, 0x85, 0x11, 0x22], &mut out);
        asm.push_rtp(ts0, false, &[0x7c, 0x05, 0x33, 0x44], &mut out);
        assert!(out.is_empty());
        asm.push_rtp(ts0, true, &[0x7c, 0x45, 0x55], &mut out);

        assert_eq!(out.len(), 1);
        assert!(out[0].is_keyframe);
        assert_eq!(out[0].pts_100ns, 0);
        assert_eq!(
            split_annexb(&out[0].data),
            vec![&sps[..], &pps[..], &[0x65, 0x11, 0x22, 0x33, 0x44, 0x55][..]]
        );

        // Next frame after 32-bit RTP timestamp wraparound
        asm.push_rtp(ts1, true, &[0x61, 0xaa, 0xbb], &mut out);
        assert_eq!(out.len(), 2);
        assert!(!out[1].is_keyframe);
        assert_eq!(out[1].rtp_timestamp, ts1);
        assert_eq!(out[1].pts_100ns, 400_000);
    }

    #[test]
    fn h265_assembles_fu_and_prepends_vps_sps_pps_on_irap() {
        let mut asm = AccessUnitAssembler::new(Codec::H265);
        let mut out = Vec::new();

        let vps = vec![0x40, 0x01, 0x0c, 0x01];
        let sps = vec![0x42, 0x01, 0x01, 0x01];
        let pps = vec![0x44, 0x01, 0xc0, 0xf2];

        // Param sets arrive at ts=1000 without VCL
        asm.push_rtp(1000, false, &vps, &mut out);
        asm.push_rtp(1000, false, &sps, &mut out);
        asm.push_rtp(1000, false, &pps, &mut out);
        assert!(out.is_empty());
        assert!(asm.has_parameter_sets());

        // Fragmented CRA_NUT (type 21) at ts=1000
        asm.push_rtp(1000, false, &[0x62, 0x01, 0x80 | 21, 0xde, 0xad], &mut out);
        asm.push_rtp(1000, true, &[0x62, 0x01, 0x40 | 21, 0xbe, 0xef], &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_keyframe);
        assert_eq!(
            split_annexb(&out[0].data),
            vec![
                &vps[..],
                &sps[..],
                &pps[..],
                &[21 << 1, 0x01, 0xde, 0xad, 0xbe, 0xef][..]
            ]
        );

        // Non-keyframe TRAIL_R (type 1) at ts=4000 (3000 ticks = 333_333 100ns)
        asm.push_rtp(4000, true, &[0x02, 0x01, 0x99], &mut out);
        assert_eq!(out.len(), 2);
        assert!(!out[1].is_keyframe);
        assert_eq!(out[1].pts_100ns, 333_333);

        // Later IDR_W_RADL (type 19) without param sets -> must prepend cached VPS/SPS/PPS!
        asm.push_rtp(7000, false, &[0x26, 0x01, 0x77, 0x88], &mut out);
        asm.flush(&mut out);
        assert_eq!(out.len(), 3);
        assert!(out[2].is_keyframe);
        assert_eq!(out[2].pts_100ns, 666_666);
        assert_eq!(
            split_annexb(&out[2].data),
            vec![&vps[..], &sps[..], &pps[..], &[0x26, 0x01, 0x77, 0x88][..]]
        );
    }
}
