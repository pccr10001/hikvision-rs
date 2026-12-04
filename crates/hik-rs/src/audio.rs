//! Pure-Rust audio extraction and G.711 / PCM decoding for Hikvision TCP/8000 streams.
//!
//! Hikvision NVRs and IP cameras multiplex elementary audio RTP packets onto the
//! same TCP/8000 media connection as video (`pt=96`):
//!
//! * `pt = 8`  (`IMKH` tag `0x7111`): ITU-T G.711 A-law (`PCMA`, typically 8000 Hz mono)
//! * `pt = 0`  (`IMKH` tag `0x7110`): ITU-T G.711 μ-law (`PCMU`, typically 8000 Hz mono)
//! * `pt = 104` / `97` (`IMKH` tag `0x2001`): RFC 3640 `AAC-hbr` (e.g. 32000 Hz / 16000 Hz / 48000 Hz)
//! * `IMKH` tag `0x7001`: raw 16-bit little-endian linear PCM
//!
//! G.711 A-law, G.711 μ-law, and linear PCM are decoded directly in pure Rust via
//! compile-time lookup tables with zero external dependencies. Raw AAC access units
//! are depacketized (RFC 3640 AU-header stripped) so platform decoders such as
//! Windows Media Foundation (`hik-mft`) can decode them natively.

/// Audio codec carried inside a Hikvision TCP/8000 media stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioCodec {
    G711Alaw,
    G711Ulaw,
    Pcm16Le,
    Aac,
}

impl AudioCodec {
    /// Short human-readable codec name for telemetry/UI.
    pub const fn label(self) -> &'static str {
        match self {
            AudioCodec::G711Alaw => "G.711A",
            AudioCodec::G711Ulaw => "G.711U",
            AudioCodec::Pcm16Le => "PCM16",
            AudioCodec::Aac => "AAC",
        }
    }
}

impl std::fmt::Display for AudioCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Audio format metadata parsed from the 40-byte `IMKH` stream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInfo {
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
}

/// One audio access unit extracted from a Hikvision media stream.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
    pub rtp_timestamp: u32,
    /// Encoded payload bytes: G.711 A-law/μ-law bytes, PCM16LE bytes, or a single
    /// raw AAC-LC access unit (RFC 3640 AU-header already removed).
    pub payload: Vec<u8>,
}

/// Returns `true` if the RTP payload type is a known Hikvision audio payload type.
#[inline]
pub const fn is_audio_rtp_pt(payload_type: u8) -> bool {
    matches!(payload_type, 0 | 8 | 97 | 104)
}

/// Parse audio metadata from a 40-byte `IMKH` media info block (`b"IMKH"...`).
///
/// Verified on live Hikvision NVRs (`DS-7832N-Z2/X(B)`):
/// * `[12..14]` LE `u16`: audio codec tag (`0x7111` G.711A, `0x7110` G.711U, `0x2001` AAC, `0x7001` PCM)
/// * `[14]` `u8`: channel count (`1` = mono, `2` = stereo)
/// * `[15]` `u8`: bits per sample (`16`)
/// * `[16..20]` LE `u32`: sample rate in Hz (`8000`, `16000`, `32000`, `44100`, `48000`, ...)
pub fn parse_imkh_audio_info(raw: &[u8]) -> Option<AudioInfo> {
    if raw.len() < 20 || &raw[..4] != b"IMKH" {
        return None;
    }
    let tag = u16::from_le_bytes([raw[12], raw[13]]);
    let codec = match tag {
        0x7111 => AudioCodec::G711Alaw,
        0x7110 => AudioCodec::G711Ulaw,
        0x2001 => AudioCodec::Aac,
        0x7001 => AudioCodec::Pcm16Le,
        _ => return None,
    };
    let channels = match raw[14] {
        1 | 2 => raw[14] as u16,
        _ => 1,
    };
    let bits_per_sample = match raw[15] {
        8 | 16 | 24 | 32 => raw[15] as u16,
        _ => 16,
    };
    let rate_raw = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    let sample_rate = if (8_000..=96_000).contains(&rate_raw) {
        rate_raw
    } else {
        match codec {
            AudioCodec::G711Alaw | AudioCodec::G711Ulaw | AudioCodec::Pcm16Le => 8_000,
            AudioCodec::Aac => 16_000,
        }
    };
    Some(AudioInfo {
        codec,
        sample_rate,
        channels,
        bits_per_sample,
    })
}

/// Extract one or more [`AudioFrame`]s from an incoming audio RTP packet.
pub fn extract_audio_frames(
    payload_type: u8,
    rtp_timestamp: u32,
    payload: &[u8],
    header_hint: Option<AudioInfo>,
    out: &mut Vec<AudioFrame>,
) {
    if payload.is_empty() {
        return;
    }
    let (codec, sample_rate, channels) = match payload_type {
        8 => (
            AudioCodec::G711Alaw,
            header_hint
                .filter(|h| h.codec == AudioCodec::G711Alaw)
                .map(|h| h.sample_rate)
                .unwrap_or(8_000),
            header_hint
                .filter(|h| h.codec == AudioCodec::G711Alaw)
                .map(|h| h.channels)
                .unwrap_or(1),
        ),
        0 => (
            AudioCodec::G711Ulaw,
            header_hint
                .filter(|h| h.codec == AudioCodec::G711Ulaw)
                .map(|h| h.sample_rate)
                .unwrap_or(8_000),
            header_hint
                .filter(|h| h.codec == AudioCodec::G711Ulaw)
                .map(|h| h.channels)
                .unwrap_or(1),
        ),
        97 | 104 => {
            if let Some(h) = header_hint {
                (h.codec, h.sample_rate, h.channels)
            } else if looks_like_rfc3640_aac(payload) || looks_like_adts(payload) {
                (AudioCodec::Aac, 16_000, 1)
            } else {
                return;
            }
        }
        _ => return,
    };

    match codec {
        AudioCodec::G711Alaw | AudioCodec::G711Ulaw | AudioCodec::Pcm16Le => {
            out.push(AudioFrame {
                codec,
                sample_rate,
                channels,
                rtp_timestamp,
                payload: payload.to_vec(),
            });
        }
        AudioCodec::Aac => {
            let mut extracted = false;
            for raw_au in extract_rfc3640_aac_frames(payload) {
                if !raw_au.is_empty() {
                    out.push(AudioFrame {
                        codec: AudioCodec::Aac,
                        sample_rate,
                        channels,
                        rtp_timestamp,
                        payload: raw_au.to_vec(),
                    });
                    extracted = true;
                }
            }
            if !extracted {
                if let Some(stripped) = strip_adts_header(payload) {
                    if !stripped.is_empty() {
                        out.push(AudioFrame {
                            codec: AudioCodec::Aac,
                            sample_rate,
                            channels,
                            rtp_timestamp,
                            payload: stripped.to_vec(),
                        });
                    }
                }
            }
        }
    }
}

fn looks_like_adts(p: &[u8]) -> bool {
    p.len() >= 7 && p[0] == 0xff && (p[1] & 0xf0) == 0xf0
}

fn strip_adts_header(p: &[u8]) -> Option<&[u8]> {
    if !looks_like_adts(p) {
        return None;
    }
    let has_crc = (p[1] & 0x01) == 0;
    let hdr_len = if has_crc { 9 } else { 7 };
    if p.len() <= hdr_len {
        return None;
    }
    Some(&p[hdr_len..])
}

fn looks_like_rfc3640_aac(p: &[u8]) -> bool {
    if p.len() < 4 {
        return false;
    }
    let bits = u16::from_be_bytes([p[0], p[1]]) as usize;
    if bits == 0 || !bits.is_multiple_of(16) {
        return false;
    }
    let hdr_bytes = bits / 8;
    let data_start = 2 + hdr_bytes;
    if data_start >= p.len() {
        return false;
    }
    let first_size = (u16::from_be_bytes([p[2], p[3]]) >> 3) as usize;
    first_size > 0 && data_start + first_size <= p.len()
}

/// Depacketize RFC 3640 `AAC-hbr` RTP payload (`16-bit AU-headers-length` in bits,
/// followed by 16-bit `13-bit AU-size | 3-bit AU-index` headers and raw AAC frames).
pub fn extract_rfc3640_aac_frames(payload: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    if payload.len() < 4 {
        return frames;
    }
    let au_hdr_bits = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    if au_hdr_bits == 0 || !au_hdr_bits.is_multiple_of(16) {
        return frames;
    }
    let au_count = au_hdr_bits / 16;
    let data_start = 2 + au_count * 2;
    if data_start >= payload.len() {
        return frames;
    }
    let mut data_off = data_start;
    for i in 0..au_count {
        let h_off = 2 + i * 2;
        let au_size = (u16::from_be_bytes([payload[h_off], payload[h_off + 1]]) >> 3) as usize;
        if au_size == 0 || data_off + au_size > payload.len() {
            break;
        }
        frames.push(&payload[data_off..data_off + au_size]);
        data_off += au_size;
    }
    frames
}

/// Decode a single ITU-T G.711 A-law (`PCMA`) byte into a signed 16-bit PCM sample.
#[inline]
pub const fn decode_g711_alaw_sample(mut a_val: u8) -> i16 {
    a_val ^= 0x55;
    let mut t = ((a_val & 0x0f) as i32) << 4;
    let seg = ((a_val & 0x70) >> 4) as u32;
    match seg {
        0 => t += 8,
        1 => t += 0x108,
        _ => {
            t += 0x108;
            t <<= seg - 1;
        }
    }
    if (a_val & 0x80) != 0 {
        t as i16
    } else {
        (-t) as i16
    }
}

/// Decode a single ITU-T G.711 μ-law (`PCMU`) byte into a signed 16-bit PCM sample.
#[inline]
pub const fn decode_g711_ulaw_sample(u_val: u8) -> i16 {
    let u = !u_val;
    let sign = u & 0x80;
    let exponent = ((u >> 4) & 0x07) as u32;
    let mantissa = (u & 0x0f) as i32;
    let t = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    if sign != 0 {
        (-t) as i16
    } else {
        t as i16
    }
}

const fn build_alaw_table() -> [i16; 256] {
    let mut lut = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = decode_g711_alaw_sample(i as u8);
        i += 1;
    }
    lut
}

const fn build_ulaw_table() -> [i16; 256] {
    let mut lut = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = decode_g711_ulaw_sample(i as u8);
        i += 1;
    }
    lut
}

static ALAW_LUT: [i16; 256] = build_alaw_table();
static ULAW_LUT: [i16; 256] = build_ulaw_table();

/// Decode a G.711 A-law byte slice into signed 16-bit PCM samples, appending to `dst`.
pub fn decode_g711_alaw(src: &[u8], dst: &mut Vec<i16>) {
    dst.reserve(src.len());
    for &b in src {
        dst.push(ALAW_LUT[b as usize]);
    }
}

/// Decode a G.711 μ-law byte slice into signed 16-bit PCM samples, appending to `dst`.
pub fn decode_g711_ulaw(src: &[u8], dst: &mut Vec<i16>) {
    dst.reserve(src.len());
    for &b in src {
        dst.push(ULAW_LUT[b as usize]);
    }
}

/// Decode a pure-Rust supported [`AudioFrame`] (`G711Alaw`, `G711Ulaw`, or `Pcm16Le`)
/// into signed 16-bit linear PCM samples appended to `dst`.
///
/// Returns `true` if decoded in pure Rust, or `false` for [`AudioCodec::Aac`]
/// (which should be decoded with a platform AAC decoder such as `hik-mft`).
pub fn decode_audio_to_pcm16(frame: &AudioFrame, dst: &mut Vec<i16>) -> bool {
    match frame.codec {
        AudioCodec::G711Alaw => {
            decode_g711_alaw(&frame.payload, dst);
            true
        }
        AudioCodec::G711Ulaw => {
            decode_g711_ulaw(&frame.payload, dst);
            true
        }
        AudioCodec::Pcm16Le => {
            dst.reserve(frame.payload.len() / 2);
            for pair in frame.payload.chunks_exact(2) {
                dst.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            true
        }
        AudioCodec::Aac => false,
    }
}

/// Build the 2-byte ISO 14496-3 `AudioSpecificConfig` for AAC-LC (`objectType = 2`)
/// given `sample_rate` and `channels`. Used by platform decoders (e.g. Windows MFT AAC).
pub fn aac_lc_audio_specific_config(sample_rate: u32, channels: u16) -> [u8; 2] {
    let freq_idx: u8 = match sample_rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        7_350 => 12,
        _ => 8, // default 16000 Hz
    };
    let ch = (channels.clamp(1, 2)) as u8;
    // audioObjectType(5 bits = 2 AAC-LC) | samplingFrequencyIndex(4 bits) | channelConfiguration(4 bits) | 000
    let b0 = (2u8 << 3) | (freq_idx >> 1);
    let b1 = ((freq_idx & 1) << 7) | (ch << 3);
    [b0, b1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g711_alaw_and_ulaw_standard_vectors() {
        // ITU-T G.711 A-law: silence (0xD5 / 0x55) and full-scale (0xAA / 0x2A)
        assert_eq!(decode_g711_alaw_sample(0xd5), 8);
        assert_eq!(decode_g711_alaw_sample(0x55), -8);
        assert_eq!(decode_g711_alaw_sample(0xaa), 32256);
        assert_eq!(decode_g711_alaw_sample(0x2a), -32256);

        // ITU-T G.711 u-law: silence (0xFF / 0x7F) and full-scale (0x80 / 0x00)
        assert_eq!(decode_g711_ulaw_sample(0xff), 0);
        assert_eq!(decode_g711_ulaw_sample(0x7f), 0);
        assert_eq!(decode_g711_ulaw_sample(0x80), 32124);
        assert_eq!(decode_g711_ulaw_sample(0x00), -32124);

        let mut pcm = Vec::new();
        decode_g711_alaw(&[0xd5, 0xaa, 0x2a], &mut pcm);
        assert_eq!(pcm, vec![8, 32256, -32256]);
    }

    #[test]
    fn parse_imkh_audio_headers_from_live_captures() {
        // Captured ch33 G.711 A-law 8000Hz mono IMKH header
        let imkh_g711a: [u8; 24] = [
            0x49, 0x4d, 0x4b, 0x48, 0x02, 0x01, 0x00, 0x00, 0x04, 0x00, 0x05, 0x00, 0x11, 0x71,
            0x01, 0x10, 0x40, 0x1f, 0x00, 0x00, 0x00, 0xfa, 0x00, 0x00,
        ];
        assert_eq!(
            parse_imkh_audio_info(&imkh_g711a),
            Some(AudioInfo {
                codec: AudioCodec::G711Alaw,
                sample_rate: 8_000,
                channels: 1,
                bits_per_sample: 16,
            })
        );

        // Captured ch63 AAC 32000Hz mono IMKH header
        let imkh_aac: [u8; 24] = [
            0x49, 0x4d, 0x4b, 0x48, 0x02, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x01, 0x01, 0x20,
            0x01, 0x10, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00,
        ];
        assert_eq!(
            parse_imkh_audio_info(&imkh_aac),
            Some(AudioInfo {
                codec: AudioCodec::Aac,
                sample_rate: 32_000,
                channels: 1,
                bits_per_sample: 16,
            })
        );
    }

    #[test]
    fn rfc3640_aac_extraction_matches_live_ch63_capture() {
        // ch63 pt=104 packet: 00 10 (16 bits = 1 AU), 05 b0 (182 bytes), followed by 182 AAC bytes
        let mut pkt = vec![0x00, 0x10, 0x05, 0xb0];
        pkt.extend(std::iter::repeat_n(0xab, 182));
        let frames = extract_rfc3640_aac_frames(&pkt);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].len(), 182);

        // AudioSpecificConfig for 32000 Hz mono AAC-LC: objectType=2 (00010), freq=5 (0101), ch=1 (0001) -> 0x12 0x88
        assert_eq!(aac_lc_audio_specific_config(32_000, 1), [0x12, 0x88]);
        assert_eq!(aac_lc_audio_specific_config(16_000, 1), [0x14, 0x08]);
        assert_eq!(aac_lc_audio_specific_config(48_000, 2), [0x11, 0x90]);
    }
}
