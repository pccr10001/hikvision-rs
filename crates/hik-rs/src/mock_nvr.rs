//! Clean-room in-process mock TCP/8000 Hikvision NVR server and pure-Rust
//! H.264 Baseline `I_PCM` video frame generator (zero external dependencies).
//!
//! [`MockNvrServer`] speaks the exact Hikvision TCP/8000 wire protocol:
//! * C1/S1/C2/S2 RSA-1024 + SHA-256 + two-stage MD5 login handshake
//! * 44-byte big-endian stream request validation (`edge_session` + `session_token`)
//! * 64-byte `IMKH` media header record
//! * `03 00 <le16 len>` framed RTP v2 packets (PT=96, SSRC `0x55667788`,
//!   90 kHz timestamps, RFC 6184 FU-A for H.264 / RFC 7798 FU for H.265)
//!
//! By default, each channel emits live animated valid H.264 Baseline Annex-B
//! video frames generated purely in Rust using `I_PCM` macroblocks (`mb_type = 25`),
//! decodable directly by Windows Media Foundation or any standard H.264 decoder
//! with zero dependency on `ffmpeg`.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::client::StreamType;
use crate::md5::hex;
use crate::proto::channels::{
    encode_digital_channel_state_mock, encode_ipparacfg_v40_mock, CMD_GET_DIGITAL_CHANNEL_STATE,
    CMD_GET_IPPARACFG_V40,
};
use crate::proto::checksum::{
    expected_user_id_from_s1, v99_command_checksum, DEFAULT_CLIENT_MAC,
};
use crate::proto::frame::{CMD_LOGIN, MAGIC, REPLY_HDR_LEN, REQUEST_HDR_LEN};
use crate::proto::login::LOGIN_MARKER;
use crate::proto::stream::{CHUNK_TYPE_STREAM, MEDIA_MAGIC};
use crate::proto::usercode::{password_proof, user_code_with_random};
use crate::rsa::{PublicKey, Rng};
use crate::rtp::Codec;
use crate::Error;

const DEFAULT_SSRC: u32 = 0x5566_7788;
const RTP_PT_VIDEO: u8 = 96;
const MAX_RTP_PAYLOAD: usize = 1350;

// ============================================================================
// Pure-Rust H.264 Baseline Annex-B I_PCM Frame Generator
// ============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bit_pos: u8,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        BitWriter {
            bytes: Vec::with_capacity(cap),
            cur: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u8) {
        self.cur = (self.cur << 1) | (bit & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bit_pos = 0;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((val >> shift) & 1) as u8);
        }
    }

    /// Unsigned Exp-Golomb code `ue(v)` (ITU-T H.264 section 9.1).
    #[inline]
    fn write_ue(&mut self, val: u32) {
        let code_num = (val as u64) + 1;
        let num_bits = 64 - code_num.leading_zeros();
        let leading_zeros = (num_bits - 1) as u8;
        if leading_zeros > 0 {
            self.write_bits(0, leading_zeros);
        }
        self.write_bits(code_num as u32, num_bits as u8);
    }

    /// Signed Exp-Golomb code `se(v)` (ITU-T H.264 section 9.1.1).
    #[inline]
    fn write_se(&mut self, val: i32) {
        let mapped = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(mapped);
    }

    /// Pad with zero bits until byte-aligned (writes 0 bits if already aligned).
    #[inline]
    fn byte_align_zero(&mut self) {
        if self.bit_pos != 0 {
            self.cur <<= 8 - self.bit_pos;
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bit_pos = 0;
        }
    }

    /// Write `rbsp_trailing_bits()`: stop bit `1` followed by zero padding.
    #[inline]
    fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(1);
        self.byte_align_zero();
    }

    #[inline]
    fn write_aligned_bytes(&mut self, data: &[u8]) {
        debug_assert_eq!(self.bit_pos, 0);
        self.bytes.extend_from_slice(data);
    }

    fn into_bytes(self) -> Vec<u8> {
        debug_assert_eq!(self.bit_pos, 0);
        self.bytes
    }
}

/// Append one Annex-B NAL unit (`00 00 00 01 | nal_hdr | EBSP(rbsp)`).
/// Inserts `0x03` emulation-prevention bytes after any `0x00 0x00` followed by `0x00..=0x03`.
fn append_annexb_nal(nal_hdr: u8, rbsp: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, nal_hdr]);
    let mut zeros = 0u8;
    for &b in rbsp {
        if zeros == 2 && b <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0x00 {
            zeros = (zeros + 1).min(2);
        } else {
            zeros = 0;
        }
    }
}

fn build_h264_sps_rbsp(width: u32, height: u32) -> Vec<u8> {
    let w = width.max(16) & !1;
    let h = height.max(16) & !1;
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let total_mbs = mb_w * mb_h;
    // Pick level with ample MaxFS + MaxBR headroom for uncompressed I_PCM frames.
    let level_idc: u32 = if total_mbs <= 400 {
        31
    } else if total_mbs <= 2048 {
        41
    } else {
        51
    };

    let mut bw = BitWriter::with_capacity(32);
    bw.write_bits(66, 8); // profile_idc = 66 (Baseline)
    bw.write_bits(0xc0, 8); // constraint_set0=1, constraint_set1=1, rest=0 (Constrained Baseline)
    bw.write_bits(level_idc, 8); // level_idc
    bw.write_ue(0); // seq_parameter_set_id = 0
    bw.write_ue(0); // log2_max_frame_num_minus4 = 0 (frame_num is u(4))
    bw.write_ue(0); // pic_order_cnt_type = 0
    bw.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 = 0 (poc_lsb is u(4))
    bw.write_ue(1); // max_num_ref_frames = 1
    bw.write_bit(0); // gaps_in_frame_num_value_allowed_flag = 0
    bw.write_ue(mb_w - 1); // pic_width_in_mbs_minus1
    bw.write_ue(mb_h - 1); // pic_height_in_map_units_minus1
    bw.write_bit(1); // frame_mbs_only_flag = 1 (progressive)
    bw.write_bit(1); // direct_8x8_inference_flag = 1 (required for level >= 3.0)

    let crop_right = (mb_w * 16 - w) / 2;
    let crop_bottom = (mb_h * 16 - h) / 2;
    if crop_right == 0 && crop_bottom == 0 {
        bw.write_bit(0); // frame_cropping_flag = 0
    } else {
        bw.write_bit(1); // frame_cropping_flag = 1
        bw.write_ue(0); // frame_crop_left_offset
        bw.write_ue(crop_right);
        bw.write_ue(0); // frame_crop_top_offset
        bw.write_ue(crop_bottom);
    }
    bw.write_bit(0); // vui_parameters_present_flag = 0
    bw.write_rbsp_trailing_bits();
    bw.into_bytes()
}

fn build_h264_pps_rbsp() -> Vec<u8> {
    let mut bw = BitWriter::with_capacity(8);
    bw.write_ue(0); // pic_parameter_set_id = 0
    bw.write_ue(0); // seq_parameter_set_id = 0
    bw.write_bit(0); // entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0); // bottom_field_pic_order_in_frame_present_flag = 0
    bw.write_ue(0); // num_slice_groups_minus1 = 0
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1 = 0
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1 = 0
    bw.write_bit(0); // weighted_pred_flag = 0
    bw.write_bits(0, 2); // weighted_bipred_idc = 0
    bw.write_se(0); // pic_init_qp_minus26 = 0
    bw.write_se(0); // pic_init_qs_minus26 = 0
    bw.write_se(0); // chroma_qp_index_offset = 0
    bw.write_bit(0); // deblocking_filter_control_present_flag = 0
    bw.write_bit(0); // constrained_intra_pred_flag = 0
    bw.write_bit(0); // redundant_pic_cnt_present_flag = 0
    bw.write_rbsp_trailing_bits();
    bw.into_bytes()
}

/// Generate a complete, spec-compliant H.264 Baseline Annex-B IDR frame
/// (`SPS` + `PPS` + `IDR` slice using `I_PCM` macroblocks) from YUV 4:2:0 planes.
///
/// `y_plane` must have length `padded_w * padded_h`, and `cb_plane`/`cr_plane`
/// must each have length `(padded_w / 2) * (padded_h / 2)`, where
/// `padded_w = width.div_ceil(16) * 16` and `padded_h = height.div_ceil(16) * 16`.
pub fn generate_h264_ipcm_from_yuv420(
    width: u32,
    height: u32,
    idr_pic_id: u32,
    y_plane: &[u8],
    cb_plane: &[u8],
    cr_plane: &[u8],
) -> Vec<u8> {
    let w = width.max(16) & !1;
    let h = height.max(16) & !1;
    let mb_w = w.div_ceil(16) as usize;
    let mb_h = h.div_ceil(16) as usize;
    let stride_y = mb_w * 16;
    let stride_c = mb_w * 8;
    assert_eq!(y_plane.len(), stride_y * mb_h * 16);
    assert_eq!(cb_plane.len(), stride_c * mb_h * 8);
    assert_eq!(cr_plane.len(), stride_c * mb_h * 8);

    let sps_rbsp = build_h264_sps_rbsp(w, h);
    let pps_rbsp = build_h264_pps_rbsp();

    // IDR slice header + I_PCM macroblocks
    let est_slice = mb_w * mb_h * 386 + 32;
    let mut bw = BitWriter::with_capacity(est_slice);
    bw.write_ue(0); // first_mb_in_slice = 0
    bw.write_ue(7); // slice_type = 7 (all-I slice)
    bw.write_ue(0); // pic_parameter_set_id = 0
    bw.write_bits(0, 4); // frame_num = 0 (required for IDR)
    bw.write_ue(idr_pic_id & 1); // idr_pic_id alternates 0/1 across consecutive IDRs
    bw.write_bits(0, 4); // pic_order_cnt_lsb = 0
    bw.write_bit(0); // no_output_of_prior_pics_flag = 0
    bw.write_bit(0); // long_term_reference_flag = 0
    bw.write_se(0); // slice_qp_delta = 0

    for mb_y in 0..mb_h {
        let y_row_base = mb_y * 16;
        let c_row_base = mb_y * 8;
        for mb_x in 0..mb_w {
            bw.write_ue(25); // mb_type = 25 (I_PCM)
            bw.byte_align_zero(); // pcm_alignment_zero_bit

            let y_col = mb_x * 16;
            for r in 0..16 {
                let off = (y_row_base + r) * stride_y + y_col;
                bw.write_aligned_bytes(&y_plane[off..off + 16]);
            }

            let c_col = mb_x * 8;
            for r in 0..8 {
                let off = (c_row_base + r) * stride_c + c_col;
                bw.write_aligned_bytes(&cb_plane[off..off + 8]);
            }
            for r in 0..8 {
                let off = (c_row_base + r) * stride_c + c_col;
                bw.write_aligned_bytes(&cr_plane[off..off + 8]);
            }
        }
    }
    bw.write_rbsp_trailing_bits();
    let idr_rbsp = bw.into_bytes();

    let mut out = Vec::with_capacity(sps_rbsp.len() + pps_rbsp.len() + idr_rbsp.len() + 64);
    append_annexb_nal(0x67, &sps_rbsp, &mut out);
    append_annexb_nal(0x68, &pps_rbsp, &mut out);
    append_annexb_nal(0x65, &idr_rbsp, &mut out);
    out
}

/// Generate a complete H.264 Baseline Annex-B IDR frame (`SPS` + `PPS` + `I_PCM` IDR)
/// by evaluating `y_cb_cr_fn(x, y) -> (y, cb, cr)` for each pixel.
pub fn generate_h264_ipcm_frame<F>(width: u32, height: u32, y_cb_cr_fn: F) -> Vec<u8>
where
    F: Fn(u32, u32) -> (u8, u8, u8),
{
    generate_h264_ipcm_frame_with_id(width, height, 0, y_cb_cr_fn)
}

/// Same as [`generate_h264_ipcm_frame`] with an explicit `idr_pic_id` (alternate 0/1
/// when generating multi-frame sequences so decoders detect distinct IDR access units).
pub fn generate_h264_ipcm_frame_with_id<F>(
    width: u32,
    height: u32,
    idr_pic_id: u32,
    y_cb_cr_fn: F,
) -> Vec<u8>
where
    F: Fn(u32, u32) -> (u8, u8, u8),
{
    let w = width.max(16) & !1;
    let h = height.max(16) & !1;
    let pad_w = w.div_ceil(16) * 16;
    let pad_h = h.div_ceil(16) * 16;
    let stride_y = pad_w as usize;
    let stride_c = (pad_w / 2) as usize;

    let mut y_plane = vec![16u8; stride_y * pad_h as usize];
    let mut cb_plane = vec![128u8; stride_c * (pad_h / 2) as usize];
    let mut cr_plane = vec![128u8; stride_c * (pad_h / 2) as usize];

    for py in 0..pad_h {
        let sy = py.min(h - 1);
        for px in 0..pad_w {
            let sx = px.min(w - 1);
            let (yv, cb, cr) = y_cb_cr_fn(sx, sy);
            y_plane[py as usize * stride_y + px as usize] = yv;
            if (py & 1) == 0 && (px & 1) == 0 {
                let ci = (py as usize / 2) * stride_c + (px as usize / 2);
                cb_plane[ci] = cb;
                cr_plane[ci] = cr;
            }
        }
    }

    generate_h264_ipcm_from_yuv420(w, h, idr_pic_id, &y_plane, &cb_plane, &cr_plane)
}

/// Pure-Rust live animated H.264 Baseline `I_PCM` test-pattern generator.
///
/// Each channel receives a distinct background hue, a moving horizontal + vertical
/// animation bar, and a crisp bitmap overlay showing the channel number and stream
/// tag (`S`/`M`) so all 16 tiles in a multi-view grid are unmistakably distinct.
#[derive(Debug, Clone)]
pub struct MockVideoPattern {
    pub sub_width: u32,
    pub sub_height: u32,
    pub main_width: u32,
    pub main_height: u32,
}

impl Default for MockVideoPattern {
    fn default() -> Self {
        MockVideoPattern {
            sub_width: 320,
            sub_height: 192,
            main_width: 640,
            main_height: 368,
        }
    }
}

impl MockVideoPattern {
    /// Render one animated Annex-B H.264 Baseline `I_PCM` IDR frame for `(channel, stream_type, frame_idx)`.
    pub fn render_frame(&self, channel: u32, stream_type: StreamType, frame_idx: u32) -> Vec<u8> {
        let (w, h) = match stream_type {
            StreamType::Main => (self.main_width, self.main_height),
            StreamType::Sub | StreamType::Third => (self.sub_width, self.sub_height),
        };
        let w = (w.max(16).div_ceil(16)) * 16;
        let h = (h.max(16).div_ceil(16)) * 16;
        let stride_y = w as usize;
        let stride_c = (w / 2) as usize;

        // Distinct studio-range YCbCr palette per channel (16 vibrant hues)
        const PALETTE: [(u8, u8, u8); 16] = [
            (78, 178, 92),  // Deep cobalt blue
            (92, 108, 174), // Crimson
            (108, 92, 82),  // Emerald green
            (126, 72, 148), // Amber gold
            (88, 162, 162), // Violet
            (116, 152, 68), // Teal cyan
            (104, 88, 178), // Coral orange
            (96, 142, 104), // Slate steel
            (118, 118, 168), // Magenta rose
            (112, 82, 118), // Olive lime
            (84, 184, 116), // Royal indigo
            (124, 96, 156), // Terracotta
            (102, 164, 86), // Ocean turquoise
            (114, 134, 172), // Orchid plum
            (98, 102, 76),  // Forest pine
            (110, 128, 128), // Neutral graphite
        ];
        let (bg_y, bg_cb, bg_cr) = PALETTE[(channel as usize) % PALETTE.len()];

        let mut y_plane = vec![bg_y; stride_y * h as usize];
        let mut cb_plane = vec![bg_cb; stride_c * (h / 2) as usize];
        let mut cr_plane = vec![bg_cr; stride_c * (h / 2) as usize];

        // Subtle dark header band at the top for channel label contrast
        let band_h = (h / 4).min(64) as usize;
        let band_y = bg_y.saturating_sub(36).max(20);
        y_plane[..band_h * stride_y].fill(band_y);

        // Moving animated horizontal bar (sweeps top -> bottom)
        let hbar_h = ((h / 16).max(8) as usize) & !1;
        let hbar_y = (((frame_idx as usize * 6) + (channel as usize * 13)) % (h as usize - hbar_h))
            & !1;
        for row in hbar_y..hbar_y + hbar_h {
            let start = row * stride_y;
            y_plane[start..start + stride_y].fill(210);
        }
        for crow in (hbar_y / 2)..((hbar_y + hbar_h) / 2) {
            let start = crow * stride_c;
            cb_plane[start..start + stride_c].fill(96);
            cr_plane[start..start + stride_c].fill(164);
        }

        // Moving animated vertical bar (sweeps left -> right)
        let vbar_w = ((w / 16).max(10) as usize) & !1;
        let vbar_x = (((frame_idx as usize * 8) + (channel as usize * 23)) % (w as usize - vbar_w))
            & !1;
        for row in 0..h as usize {
            let start = row * stride_y + vbar_x;
            y_plane[start..start + vbar_w].fill(232);
        }
        for crow in 0..(h / 2) as usize {
            let start = crow * stride_c + (vbar_x / 2);
            cb_plane[start..start + (vbar_w / 2)].fill(128);
            cr_plane[start..start + (vbar_w / 2)].fill(128);
        }

        // Crisp bitmap label overlay ("CH33 S" or "CH33 M") in top-left corner
        let tag = match stream_type {
            StreamType::Main => 'M',
            StreamType::Sub => 'S',
            StreamType::Third => 'T',
        };
        let label = format!("CH{:02} {}", channel, tag);
        let scale = if w >= 640 { 4 } else { 2 };
        draw_bitmap_text(
            &mut y_plane,
            &mut cb_plane,
            &mut cr_plane,
            w as usize,
            h as usize,
            12,
            10,
            scale,
            &label,
        );

        generate_h264_ipcm_from_yuv420(w, h, frame_idx & 1, &y_plane, &cb_plane, &cr_plane)
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_bitmap_text(
    y_plane: &mut [u8],
    cb_plane: &mut [u8],
    cr_plane: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    scale: usize,
    text: &str,
) {
    let stride_c = w / 2;
    let mut cx = x0;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch);
        for (gy, row_bits) in glyph.iter().enumerate() {
            for gx in 0..5 {
                if (row_bits >> (4 - gx)) & 1 != 0 {
                    for sy in 0..scale {
                        let py = y0 + gy * scale + sy;
                        if py >= h {
                            continue;
                        }
                        for sx in 0..scale {
                            let px = cx + gx * scale + sx;
                            if px >= w {
                                continue;
                            }
                            y_plane[py * w + px] = 235;
                            let ci = (py / 2) * stride_c + (px / 2);
                            cb_plane[ci] = 128;
                            cr_plane[ci] = 128;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

// ============================================================================
// Mock TCP/8000 Hikvision NVR Server
// ============================================================================

/// Video payload source served by [`MockNvrServer`].
#[derive(Clone)]
pub enum MockVideoSource {
    /// Live animated pure-Rust H.264 Baseline `I_PCM` frames (default).
    H264IpcmPattern(MockVideoPattern),
    /// Fixed loop of Annex-B frames (useful for custom H.264 or H.265 test vectors).
    FixedFrames(Vec<Vec<u8>>),
    /// Custom per-channel, per-stream-type Annex-B frame loop generator.
    Callback(Arc<dyn Fn(u32, StreamType) -> Vec<Vec<u8>> + Send + Sync>),
}

/// Configuration for [`MockNvrServer`].
#[derive(Clone)]
pub struct MockNvrConfig {
    pub bind_addr: String,
    pub username: String,
    pub password: String,
    pub serial: String,
    pub start_channel: u32,
    pub channel_count: u32,
    /// Optional number of online/usable channels reported by channel discovery
    /// (`None` = all `channel_count` channels online).
    pub online_channels: Option<u32>,
    /// Channels that advertise PTZ capability and accept PTZ control/preset commands.
    pub ptz_channels: Vec<u32>,
    pub codec: Codec,
    pub fps: u32,
    pub video_source: MockVideoSource,
}

impl Default for MockNvrConfig {
    fn default() -> Self {
        MockNvrConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            username: "admin".to_string(),
            password: "12345".to_string(),
            serial: "DS-7832N-MOCK(DEMO)0001".to_string(),
            start_channel: 33,
            channel_count: 32,
            online_channels: None,
            ptz_channels: Vec::new(),
            codec: Codec::H264,
            fps: 15,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern::default()),
        }
    }
}

/// Recorded PTZ command received by [`MockNvrServer`] (for integration tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockPtzEvent {
    pub cmd_id: u32,
    pub channel: u32,
    pub value: i32,
    pub param: Option<u32>,
}

struct MockSession {
    s1_session: u32,
    s2_session: u32,
    aes_key: [u8; 16],
    created_at: Instant,
}

struct MockServerState {
    config: MockNvrConfig,
    password: Mutex<String>,
    stop: AtomicBool,
    active_streams: AtomicUsize,
    login_count: AtomicUsize,
    failed_login_count: AtomicUsize,
    stream_kick_epoch: AtomicU64,
    next_session_id: AtomicU32,
    sessions: Mutex<HashMap<[u8; 4], MockSession>>,
    ptz_events: Mutex<Vec<MockPtzEvent>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

struct ActiveStreamGuard {
    state: Arc<MockServerState>,
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        self.state.active_streams.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Clean-room in-process mock Hikvision NVR listening on TCP.
pub struct MockNvrServer {
    local_addr: SocketAddr,
    state: Arc<MockServerState>,
    accept_thread: Option<JoinHandle<()>>,
}

impl MockNvrServer {
    pub fn start(config: MockNvrConfig) -> Result<Self, Error> {
        let listener = TcpListener::bind(&config.bind_addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let initial_password = config.password.clone();
        let state = Arc::new(MockServerState {
            config,
            password: Mutex::new(initial_password),
            stop: AtomicBool::new(false),
            active_streams: AtomicUsize::new(0),
            login_count: AtomicUsize::new(0),
            failed_login_count: AtomicUsize::new(0),
            stream_kick_epoch: AtomicU64::new(0),
            next_session_id: AtomicU32::new(0x44e1_da57),
            sessions: Mutex::new(HashMap::new()),
            ptz_events: Mutex::new(Vec::new()),
            workers: Mutex::new(Vec::new()),
        });

        let accept_state = Arc::clone(&state);
        let accept_thread = thread::Builder::new()
            .name("hik-mock-nvr-accept".into())
            .spawn(move || accept_loop(listener, accept_state))
            .map_err(Error::Io)?;

        Ok(MockNvrServer {
            local_addr,
            state,
            accept_thread: Some(accept_thread),
        })
    }

    /// Listening address formatted as `"127.0.0.1:<port>"`.
    pub fn addr(&self) -> String {
        self.local_addr.to_string()
    }

    /// Number of currently active concurrent media streams.
    pub fn active_streams(&self) -> usize {
        self.state.active_streams.load(Ordering::SeqCst)
    }

    /// Total number of successful logins processed so far.
    pub fn login_count(&self) -> usize {
        self.state.login_count.load(Ordering::SeqCst)
    }

    /// Snapshot of PTZ commands received by this mock NVR.
    pub fn ptz_events(&self) -> Vec<MockPtzEvent> {
        self.state.ptz_events.lock().unwrap().clone()
    }

    /// Total number of rejected/failed login attempts processed so far.
    pub fn failed_login_count(&self) -> usize {
        self.state.failed_login_count.load(Ordering::SeqCst)
    }

    /// Update the server password at runtime (useful for testing auth-failure
    /// circuit breakers when credentials change mid-session).
    pub fn set_password(&self, new_password: impl Into<String>) {
        *self
            .state
            .password
            .lock()
            .expect("mock password lock poisoned") = new_password.into();
    }

    /// Drop all currently active media TCP connections mid-stream while keeping
    /// the server listening so clients can test automatic reconnect recovery.
    pub fn kick_active_streams(&self) {
        self.state.stream_kick_epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Clear all issued session tokens (useful for testing session expiration & relogin).
    pub fn invalidate_sessions(&self) {
        self.state
            .sessions
            .lock()
            .expect("mock sessions lock poisoned")
            .clear();
    }

    /// Stop the server and join all background threads cleanly.
    pub fn stop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        let workers = {
            let mut guard = self
                .state
                .workers
                .lock()
                .expect("mock workers lock poisoned");
            std::mem::take(&mut *guard)
        };
        for w in workers {
            let _ = w.join();
        }
    }
}

impl Drop for MockNvrServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn accept_loop(listener: TcpListener, state: Arc<MockServerState>) {
    while !state.stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let conn_state = Arc::clone(&state);
                if let Ok(handle) = thread::Builder::new()
                    .name("hik-mock-nvr-conn".into())
                    .spawn(move || handle_connection(stream, conn_state))
                {
                    let mut workers = state.workers.lock().expect("mock workers lock poisoned");
                    workers.retain(|h| !h.is_finished());
                    workers.push(handle);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                if state.stop.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn read_exact_stoppable(
    stream: &mut TcpStream,
    buf: &mut [u8],
    stop: &AtomicBool,
) -> io::Result<bool> {
    let mut off = 0;
    while off < buf.len() {
        if stop.load(Ordering::Relaxed) {
            return Ok(false);
        }
        match stream.read(&mut buf[off..]) {
            Ok(0) => return Ok(false),
            Ok(n) => off += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn read_length_prefixed(stream: &mut TcpStream, stop: &AtomicBool) -> io::Result<Option<Vec<u8>>> {
    let mut len_buf = [0u8; 4];
    if !read_exact_stoppable(stream, &mut len_buf, stop)? {
        return Ok(None);
    }
    let total = u32::from_be_bytes(len_buf) as usize;
    if !(16..=65536).contains(&total) {
        return Ok(None);
    }
    let mut full = vec![0u8; total];
    full[0..4].copy_from_slice(&len_buf);
    if !read_exact_stoppable(stream, &mut full[4..], stop)? {
        return Ok(None);
    }
    Ok(Some(full))
}

fn build_reply_frame(edge_session: u32, status: u32, cmd: u16, body: &[u8]) -> Vec<u8> {
    let total = (REPLY_HDR_LEN + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(&edge_session.to_be_bytes());
    out.extend_from_slice(&status.to_be_bytes());
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Build the realistic 108-byte magicless login-error reply observed on modern
/// Hikvision NVRs (`len = 0x6c = 108`, `[4..8] = 0`, `[8..12] = status`,
/// `[12..16] = 0`, 92-byte error body with optional retry/lockout fields at
/// `body[0x56..0x5c]`).
fn build_magicless_login_error(
    status: u32,
    retry_times_left: Option<u8>,
    lock_seconds_left: Option<u32>,
) -> Vec<u8> {
    let mut out = vec![0u8; 16 + 92];
    out[0..4].copy_from_slice(&(108u32).to_be_bytes());
    out[8..12].copy_from_slice(&status.to_be_bytes());
    // [12..16] intentionally stays [0, 0, 0, 0] (no 0x4b3d framing magic)
    if retry_times_left.is_some() || lock_seconds_left.is_some() {
        out[16 + 0x56] = 0x04;
        if let Some(retries) = retry_times_left {
            out[16 + 0x57] = retries;
        }
        if let Some(secs) = lock_seconds_left {
            out[16 + 0x58..16 + 0x5c].copy_from_slice(&secs.to_be_bytes());
        }
    }
    out
}

fn handle_connection(mut stream: TcpStream, state: Arc<MockServerState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let Ok(Some(first)) = read_length_prefixed(&mut stream, &state.stop) else {
        return;
    };

    // Distinguish Login request (cmd == 0x0105, magic == 0x4b3d at [18..20])
    // from v99 (`0x63`) command packets (preview stream, channel discovery).
    if first.len() >= REQUEST_HDR_LEN
        && u16::from_le_bytes([first[16], first[17]]) == CMD_LOGIN
        && u16::from_le_bytes([first[18], first[19]]) == MAGIC
    {
        handle_login(&mut stream, &first, &state);
    } else if first.len() == 44 && first[12..16] == [0x00, 0x03, 0x00, 0x00] {
        handle_stream(&mut stream, &first, &state);
    } else if first.len() >= 32 && first[4] == 0x63 {
        handle_v99_query(&mut stream, &first, &state);
    }
}

fn handle_login(stream: &mut TcpStream, c1: &[u8], state: &Arc<MockServerState>) {
    let body = &c1[REQUEST_HDR_LEN..];
    if body.len() < 4 + 32 + 16 + 140 || body[..4] != LOGIN_MARKER {
        let _ = stream.write_all(&build_reply_frame(0, 14, CMD_LOGIN, &[]));
        return;
    }

    let user_raw = &body[4..36];
    let user_end = user_raw.iter().position(|&b| b == 0).unwrap_or(user_raw.len());
    let username = String::from_utf8_lossy(&user_raw[..user_end]).to_string();

    let pubkey_der = &body[52..192];
    let Some(client_pub) = PublicKey::from_pkcs1_der(pubkey_der) else {
        let _ = stream.write_all(&build_reply_frame(0, 14, CMD_LOGIN, &[]));
        return;
    };

    let mut rng = Rng::from_entropy();
    let mut rand_bytes = [0u8; 16];
    rng.fill(&mut rand_bytes);
    let random_hex = hex(&rand_bytes); // 32 ASCII lowercase hex chars

    let mut salt_bytes = [0u8; 32];
    rng.fill(&mut salt_bytes);
    let salt_hex = hex(&salt_bytes); // 64 ASCII lowercase hex chars

    // Avoid 1-in-65536 coincidence where S1 body[2..4] == MAGIC.to_le_bytes(),
    // which frame::parse_frame inspects at offset [18..20] first.
    let rsa_blob = loop {
        let blob = client_pub.encrypt_pkcs1v15(random_hex.as_bytes(), &mut rng);
        if blob.len() == 128 && blob[2..4] != MAGIC.to_le_bytes() {
            break blob;
        }
    };

    let mut s1_body = Vec::with_capacity(128 + 64);
    s1_body.extend_from_slice(&rsa_blob);
    s1_body.extend_from_slice(salt_hex.as_bytes());

    let edge_session = state.next_session_id.fetch_add(1, Ordering::SeqCst);
    // Real Hikvision NVRs return status 0x0100_0063 (16777315) on S1 challenges.
    let s1 = build_reply_frame(edge_session, 0x0100_0063, CMD_LOGIN, &s1_body);
    if stream.write_all(&s1).is_err() {
        return;
    }

    // Read C2 credential block
    let Ok(Some(c2)) = read_length_prefixed(stream, &state.stop) else {
        return;
    };
    if c2.len() < REQUEST_HDR_LEN + 52
        || u16::from_le_bytes([c2[16], c2[17]]) != CMD_LOGIN
        || u16::from_le_bytes([c2[18], c2[19]]) != MAGIC
    {
        return;
    }
    let c2_body = &c2[REQUEST_HDR_LEN..];
    if c2_body[..4] != LOGIN_MARKER {
        let _ = stream.write_all(&build_magicless_login_error(3, Some(4), None));
        return;
    }
    let got_y1 = &c2_body[4..20];
    let got_y2 = &c2_body[36..52];

    let current_password = state
        .password
        .lock()
        .expect("mock password lock poisoned")
        .clone();
    let exp_y1 = user_code_with_random(&state.config.username, random_hex.as_bytes());
    let exp_y2 = password_proof(
        &state.config.username,
        &current_password,
        &s1_body,
        random_hex.as_bytes(),
    );

    let auth_ok = username == state.config.username
        && got_y1 == exp_y1
        && exp_y2.as_ref().map(|v| v.as_slice()) == Some(got_y2);

    if !auth_ok {
        state.failed_login_count.fetch_add(1, Ordering::SeqCst);
        let _ = stream.write_all(&build_magicless_login_error(3, Some(4), None));
        return;
    }

    // Issue session token matching real hardware: user_id = s1_session + f(client_mac).
    let s1_session = edge_session;
    let s2_session = state.next_session_id.fetch_add(1, Ordering::SeqCst);
    let user_id = expected_user_id_from_s1(s1_session, DEFAULT_CLIENT_MAC);
    let token = user_id.to_be_bytes();
    let mut aes_key = [0u8; 16];
    aes_key.copy_from_slice(&random_hex.as_bytes()[..16]);

    {
        let mut sessions = state.sessions.lock().expect("mock sessions lock poisoned");
        sessions.insert(
            token,
            MockSession {
                s1_session,
                s2_session,
                aes_key,
                created_at: Instant::now(),
            },
        );
    }
    state.login_count.fetch_add(1, Ordering::SeqCst);

    let mut s2_body = vec![0u8; 252];
    s2_body[..4].copy_from_slice(&token);
    let serial_bytes = state.config.serial.as_bytes();
    let serial_len = serial_bytes.len().min(48);
    s2_body[4..4 + serial_len].copy_from_slice(&serial_bytes[..serial_len]);
    s2_body[53] = 0; // byChanNum (analog)
    s2_body[54] = 1; // byStartChan
    s2_body[70] = state.config.start_channel as u8; // byStartDChan
    s2_body[78] = state.config.channel_count as u8; // byIPChanNum

    let s2 = build_reply_frame(s2_session, 1, CMD_LOGIN, &s2_body);
    if stream.write_all(&s2).is_err() {
        return;
    }

    // Keep control connection alive until client disconnects, server stops, or
    // legacy Device::open_stream sends a 44-byte stream request on the same socket.
    while !state.stop.load(Ordering::Relaxed) {
        match read_length_prefixed(stream, &state.stop) {
            Ok(Some(req)) => {
                if req.len() == 44 && req[12..16] == [0x00, 0x03, 0x00, 0x00] {
                    handle_stream(stream, &req, state);
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
}

fn build_error_reply_16(status: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&16u32.to_be_bytes());
    out[8..12].copy_from_slice(&status.to_be_bytes());
    let sum: u32 = out[8..16].iter().map(|&b| b as u32).sum();
    out[4..8].copy_from_slice(&sum.to_be_bytes());
    out
}

fn build_v99_reply(status: u32, flags: u32, body: &[u8]) -> Vec<u8> {
    let total = (16 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&status.to_be_bytes());
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(body);
    let sum: u32 = out[8..].iter().map(|&b| b as u32).sum();
    out[4..8].copy_from_slice(&sum.to_be_bytes());
    out
}

fn verify_v99_request(req: &[u8], state: &Arc<MockServerState>) -> Result<[u8; 16], u32> {
    let got_checksum = u32::from_be_bytes([req[8], req[9], req[10], req[11]]);
    let cmd = u32::from_be_bytes([req[12], req[13], req[14], req[15]]);
    let token = [req[20], req[21], req[22], req[23]];
    let mut client_mac = [0u8; 6];
    client_mac.copy_from_slice(&req[24..30]);

    let session_info = {
        let sessions = state.sessions.lock().expect("mock sessions lock poisoned");
        sessions.get(&token).map(|s| {
            (
                s.s1_session,
                s.s2_session,
                s.aes_key,
                s.created_at.elapsed().as_secs() as u32,
            )
        })
    };
    let Some((s1_session, s2_session, aes_key, elapsed_secs)) = session_info else {
        return Err(0x1e);
    };

    let user_id = u32::from_be_bytes(token);
    let base_folded = v99_command_checksum(user_id, s2_session, cmd, client_mac, aes_key, 0);
    let recovered_tick = got_checksum.wrapping_sub(base_folded);
    let expected_tick = s1_session.wrapping_add(elapsed_secs);
    if recovered_tick.abs_diff(expected_tick) > 60 {
        return Err(0x97);
    }
    Ok(aes_key)
}

fn handle_v99_query(stream: &mut TcpStream, req: &[u8], state: &Arc<MockServerState>) {
    let aes_key = match verify_v99_request(req, state) {
        Ok(k) => k,
        Err(status) => {
            let _ = stream.write_all(&build_error_reply_16(status));
            return;
        }
    };
    let cmd = u32::from_be_bytes([req[12], req[13], req[14], req[15]]);
    let online = state
        .config
        .online_channels
        .unwrap_or(state.config.channel_count)
        .min(state.config.channel_count);

    match cmd {
        CMD_GET_IPPARACFG_V40 => {
            let group_idx = if req.len() >= 36 {
                u32::from_be_bytes([req[32], req[33], req[34], req[35]])
            } else {
                0
            };
            let mut body = encode_ipparacfg_v40_mock(
                state.config.start_channel,
                state.config.channel_count,
                online,
                group_idx,
            );
            // Match real hardware: encrypt IPPARACFG_V40 payload in 16B AES-128-ECB blocks
            use aes::cipher::{BlockEncrypt, KeyInit};
            let cipher = aes::Aes128::new((&aes_key).into());
            let aligned = (body.len() / 16) * 16;
            for blk in body[..aligned].chunks_exact_mut(16) {
                cipher.encrypt_block(blk.into());
            }
            let reply = build_v99_reply(1, 0x0100_0000, &body);
            let _ = stream.write_all(&reply);
        }
        CMD_GET_DIGITAL_CHANNEL_STATE => {
            let body = encode_digital_channel_state_mock(online);
            let reply = build_v99_reply(1, 0, &body);
            let _ = stream.write_all(&reply);
        }
        crate::playback::CMD_GET_TIME => {
            let now = mock_device_now();
            let reply = build_v99_reply(1, 0, &now.to_be24());
            let _ = stream.write_all(&reply);
        }
        crate::playback::CMD_INQUIRY_RECORD_TIME_SPAN => {
            let now = mock_device_now();
            let begin = crate::playback::HikTime::day_start(now.year, now.month, now.day)
                .add_secs(-4 * 86_400 + 8 * 3600);
            let mut body = vec![0u8; 88];
            body[0..4].copy_from_slice(&88u32.to_be_bytes());
            body[4..28].copy_from_slice(&begin.to_be24());
            body[28..52].copy_from_slice(&now.to_be24());
            let reply = build_v99_reply(1, 0, &body);
            let _ = stream.write_all(&reply);
        }
        crate::playback::CMD_FIND_FILES => {
            handle_mock_find_files(stream, req);
        }
        crate::playback::CMD_PLAYBACK_BY_TIME => {
            handle_mock_playback(stream, req, state);
        }
        crate::ptz::CMD_GET_DEVICE_ABILITY => {
            let body = &req[32..];
            if body.len() >= 4
                && u32::from_be_bytes([body[0], body[1], body[2], body[3]])
                    == crate::ptz::DEVICE_ABILITY_INFO
            {
                let xml_in = String::from_utf8_lossy(&body[4..]);
                let ch = extract_mock_channel_no(&xml_in).unwrap_or(state.config.start_channel);
                let has_ptz = state.config.ptz_channels.contains(&ch);
                let xml_out = if has_ptz {
                    format!(
                        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                         <PTZAbility version=\"2.0\">\n\
                         <channelNO>{ch}</channelNO>\n\
                         <Preset><presetNum min=\"1\" max=\"300\"/></Preset>\n\
                         <ControlSpeed min=\"1\" max=\"7\"/>\n\
                         <Support3DPTZ>true</Support3DPTZ>\n\
                         </PTZAbility>\n"
                    )
                } else {
                    format!(
                        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
                         <PTZAbility version =\"2.0\">\n\
                         <channelNO>{ch}</channelNO>\n\
                         <Preset>\n\
                         <presetNum min=\"0\" max=\"0\"/>\n\
                         </Preset>\n\
                         <Support3DPTZ>false</Support3DPTZ>\n\
                         </PTZAbility>\n"
                    )
                };
                let reply = build_v99_reply(1, 0, xml_out.as_bytes());
                let _ = stream.write_all(&reply);
            } else {
                let _ = stream.write_all(&build_error_reply_16(17));
            }
        }
        crate::ptz::CMD_GET_PTZPOS | crate::ptz::CMD_GET_DECODERCFG_V30 => {
            let body = &req[32..];
            if body.len() >= 4 {
                let ch = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                if state.config.ptz_channels.contains(&ch) {
                    let reply = build_v99_reply(1, 0, &[0u8; 16]);
                    let _ = stream.write_all(&reply);
                } else {
                    let _ = stream.write_all(&build_error_reply_16(13));
                }
            } else {
                let _ = stream.write_all(&build_error_reply_16(17));
            }
        }
        crate::ptz::CMD_STD_XML_CONFIG => {
            let _ = stream.write_all(&build_error_reply_16(0x39));
        }
        crate::ptz::CMD_PTZ | crate::ptz::CMD_PTZ_WITH_SPEED => {
            let body = &req[32..];
            if body.len() >= 8 {
                let ch = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                let val = i32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let param = if body.len() >= 12 {
                    Some(u32::from_be_bytes([body[8], body[9], body[10], body[11]]))
                } else {
                    None
                };
                if state.config.ptz_channels.contains(&ch) {
                    state.ptz_events.lock().unwrap().push(MockPtzEvent {
                        cmd_id: cmd,
                        channel: ch,
                        value: val,
                        param,
                    });
                    let reply = build_v99_reply(1, 0, &[]);
                    let _ = stream.write_all(&reply);
                } else {
                    let _ = stream.write_all(&build_error_reply_16(13));
                }
            } else {
                let _ = stream.write_all(&build_error_reply_16(17));
            }
        }
        _ => {
            let _ = stream.write_all(&build_error_reply_16(7));
        }
    }
}

fn extract_mock_channel_no(xml: &str) -> Option<u32> {
    let start = xml.find("<channelNO>")? + "<channelNO>".len();
    let end = xml[start..].find("</channelNO>")?;
    xml[start..start + end].trim().parse().ok()
}

fn mock_device_now() -> crate::playback::HikTime {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_796_371_200);
    // Offset to local-like wall clock (UTC+8 fallback matches test environment nicely)
    crate::playback::HikTime::from_epoch_secs(secs + 8 * 3600)
}

fn mock_segments_for_range(
    channel: u32,
    start: crate::playback::HikTime,
    end: crate::playback::HikTime,
) -> Vec<crate::playback::RecordSegment> {
    use crate::playback::{HikTime, RecordSegment};
    let now = mock_device_now();
    let today_start = HikTime::day_start(now.year, now.month, now.day);
    let mut out = Vec::new();
    // Generate realistic motion/scheduled segments across the last 5 days with gaps between them.
    let windows: &[(u32, u32)] = &[
        (3600 + 15 * 60, 3600 + 16 * 60 + 30),
        (6 * 3600 + 30 * 60, 6 * 3600 + 32 * 60),
        (9 * 3600 + 5 * 60, 9 * 3600 + 7 * 60),
        (12 * 3600, 12 * 3600 + 2 * 60),
        (15 * 3600 + 10 * 60, 15 * 3600 + 12 * 60),
        (18 * 3600 + 45 * 60, 18 * 3600 + 47 * 60),
        (21 * 3600 + 20 * 60, 21 * 3600 + 22 * 60),
    ];
    for day_off in (0..5i64).rev() {
        let day = today_start.add_secs(-day_off * 86_400);
        for (idx, &(s_sec, e_sec)) in windows.iter().enumerate() {
            let seg_s = HikTime::from_day_and_secs(day.year, day.month, day.day, s_sec);
            let seg_e = HikTime::from_day_and_secs(day.year, day.month, day.day, e_sec);
            if seg_s > now {
                continue;
            }
            if seg_e >= start && seg_s <= end {
                let dur = seg_e.seconds_since(seg_s).max(1) as u32;
                out.push(RecordSegment {
                    file_name: format!("ch{:04}_mock_{:02}{:02}_{:02}", channel, day.month, day.day, idx + 1),
                    start: seg_s,
                    end: seg_e,
                    size_bytes: dur * 120_000,
                    file_type: 1,
                    locked: false,
                });
            }
        }
    }
    out
}

fn handle_mock_find_files(stream: &mut TcpStream, req: &[u8]) {
    use crate::playback::{HikTime, FIND_CODE_BATCH, FIND_CODE_DONE, FIND_CODE_SEARCHING};
    if req.len() < 116 {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    }
    let channel = u32::from_be_bytes([req[32], req[33], req[34], req[35]]);
    let Some(start) = HikTime::from_be24(&req[68..92]) else {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    };
    let Some(end) = HikTime::from_be24(&req[92..116]) else {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    };

    let segs = mock_segments_for_range(channel, start, end);
    // 1. 16-byte ACK
    let ack = build_v99_reply(1, 0, &[]);
    if stream.write_all(&ack).is_err() {
        return;
    }
    // 2. 8-byte ISFINDING
    let mut searching = [0u8; 8];
    searching[0..4].copy_from_slice(&8u32.to_be_bytes());
    searching[4..8].copy_from_slice(&FIND_CODE_SEARCHING.to_be_bytes());
    if stream.write_all(&searching).is_err() {
        return;
    }
    // 3. Batches of up to 10 × 80-byte records
    for chunk in segs.chunks(10) {
        let total_len = (12 + chunk.len() * 80) as u32;
        let mut batch = Vec::with_capacity(total_len as usize);
        batch.extend_from_slice(&total_len.to_be_bytes());
        batch.extend_from_slice(&FIND_CODE_BATCH.to_be_bytes());
        batch.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
        for seg in chunk {
            let mut rec = [0u8; 80];
            let nb = seg.file_name.as_bytes();
            let nlen = nb.len().min(31);
            rec[..nlen].copy_from_slice(&nb[..nlen]);
            rec[32..36].copy_from_slice(&(seg.start.to_epoch_secs() as u32).to_be_bytes());
            rec[36..40].copy_from_slice(&(seg.end.to_epoch_secs() as u32).to_be_bytes());
            rec[40..44].copy_from_slice(&seg.size_bytes.to_be_bytes());
            rec[44] = seg.file_type;
            rec[45] = u8::from(seg.locked);
            batch.extend_from_slice(&rec);
        }
        if stream.write_all(&batch).is_err() {
            return;
        }
    }
    // 4. 8-byte DONE
    let mut done = [0u8; 8];
    done[0..4].copy_from_slice(&8u32.to_be_bytes());
    done[4..8].copy_from_slice(&FIND_CODE_DONE.to_be_bytes());
    let _ = stream.write_all(&done);
}

fn handle_mock_playback(stream: &mut TcpStream, req: &[u8], state: &Arc<MockServerState>) {
    use crate::playback::{
        HikTime, CMD_PLAYBACK_START, PB_REC_EOF, PB_REC_IMKH_HEADER, PB_REC_PS_DATA,
        PB_REC_SIZE_HINT,
    };
    if req.len() < 84 {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    }
    let channel = u32::from_be_bytes([req[32], req[33], req[34], req[35]]);
    let Some(start) = HikTime::from_be24(&req[36..60]) else {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    };
    let Some(end) = HikTime::from_be24(&req[60..84]) else {
        let _ = stream.write_all(&build_error_reply_16(11));
        return;
    };
    let dur_secs = end.seconds_since(start).clamp(1, 30) as u32;

    // 1. Send 44-byte playback ACK matching real hardware
    let mut ack = vec![0u8; 44];
    ack[0..4].copy_from_slice(&44u32.to_be_bytes());
    ack[4..8].copy_from_slice(&0x2900_0000u32.to_be_bytes());
    ack[8..12].copy_from_slice(&1u32.to_be_bytes());
    ack[40..44].copy_from_slice(&40u32.to_be_bytes());
    if stream.write_all(&ack).is_err() {
        return;
    }

    // 2. Wait for PLAYSTART (0x0003_0103)
    let Ok(Some(start_pkt)) = read_length_prefixed(stream, &state.stop) else {
        return;
    };
    if start_pkt.len() < 32
        || u32::from_be_bytes([start_pkt[12], start_pkt[13], start_pkt[14], start_pkt[15]])
            != CMD_PLAYBACK_START
    {
        return;
    }

    let fps = state.config.fps.clamp(5, 15);
    let total_frames = (dur_secs * fps).clamp(10, 180);
    let ts_step = (90_000 / fps) as u64;

    // Build MPEG-PS packs containing animated H.264 I_PCM video + G.711A audio.
    let pat = match &state.config.video_source {
        MockVideoSource::H264IpcmPattern(p) => p.clone(),
        _ => MockVideoPattern::default(),
    };
    let mut ps_packs = Vec::with_capacity(total_frames as usize);
    let mut total_ps_bytes: u64 = 0;

    for f_idx in 0..total_frames {
        let frame = pat.render_frame(channel, StreamType::Sub, f_idx);
        let pts = u64::from(f_idx) * ts_step;
        let pts_b: [u8; 5] = [
            0x21 | (((pts >> 29) & 0x0e) as u8),
            ((pts >> 22) & 0xff) as u8,
            0x01 | (((pts >> 14) & 0xfe) as u8),
            ((pts >> 7) & 0xff) as u8,
            0x01 | (((pts << 1) & 0xfe) as u8),
        ];

        let mut pack = Vec::with_capacity(frame.len() + 512);
        // Pack header (14 bytes)
        pack.extend_from_slice(&[
            0x00, 0x00, 0x01, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xc3, 0xf8,
        ]);
        if f_idx == 0 {
            let psm_body: [u8; 18] = [
                0xe0, 0xff, 0x00, 0x00, 0x00, 0x08, 0x1b, 0xe0, 0x00, 0x00, 0x90, 0xc0, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00,
            ];
            pack.extend_from_slice(&[0x00, 0x00, 0x01, 0xbc]);
            pack.extend_from_slice(&(psm_body.len() as u16).to_be_bytes());
            pack.extend_from_slice(&psm_body);
        }
        // Video PES packets (chunked <= 60000 bytes per PES)
        for (ci, chunk) in frame.chunks(60_000).enumerate() {
            pack.extend_from_slice(&[0x00, 0x00, 0x01, 0xe0]);
            if ci == 0 {
                let plen = (3 + 5 + chunk.len()) as u16;
                pack.extend_from_slice(&plen.to_be_bytes());
                pack.extend_from_slice(&[0x80, 0x80, 0x05]);
                pack.extend_from_slice(&pts_b);
            } else {
                let plen = (3 + chunk.len()) as u16;
                pack.extend_from_slice(&plen.to_be_bytes());
                pack.extend_from_slice(&[0x80, 0x00, 0x00]);
            }
            pack.extend_from_slice(chunk);
        }
        // Audio PES (320 bytes quiet G.711A)
        let alen = (3 + 5 + 320) as u16;
        pack.extend_from_slice(&[0x00, 0x00, 0x01, 0xc0]);
        pack.extend_from_slice(&alen.to_be_bytes());
        pack.extend_from_slice(&[0x80, 0x80, 0x05]);
        pack.extend_from_slice(&pts_b);
        pack.extend_from_slice(&[0xd5u8; 320]);

        total_ps_bytes += pack.len() as u64;
        ps_packs.push(pack);
    }

    // 3. Send PB_REC_SIZE_HINT (16B) + PB_REC_IMKH_HEADER (64B)
    let mut hint = [0u8; 16];
    hint[0..4].copy_from_slice(&16u32.to_be_bytes());
    hint[4..8].copy_from_slice(&PB_REC_SIZE_HINT.to_be_bytes());
    hint[8..12].copy_from_slice(&(total_ps_bytes as u32).to_be_bytes());
    hint[12..16].copy_from_slice(&0x8000_0000u32.to_be_bytes());
    if stream.write_all(&hint).is_err() {
        return;
    }

    let mut imkh_rec = vec![0u8; 64];
    imkh_rec[0..4].copy_from_slice(&64u32.to_be_bytes());
    imkh_rec[4..8].copy_from_slice(&PB_REC_IMKH_HEADER.to_be_bytes());
    imkh_rec[8..12].copy_from_slice(&(total_ps_bytes as u32).to_be_bytes());
    imkh_rec[20..24].copy_from_slice(&40u32.to_be_bytes());
    imkh_rec[24..28].copy_from_slice(b"IMKH");
    imkh_rec[24 + 12..24 + 14].copy_from_slice(&0x7111u16.to_le_bytes()); // G.711A
    imkh_rec[24 + 14] = 1;
    imkh_rec[24 + 15] = 16;
    imkh_rec[24 + 16..24 + 20].copy_from_slice(&8000u32.to_le_bytes());
    if stream.write_all(&imkh_rec).is_err() {
        return;
    }

    // 4. Stream PS packs wrapped in PB_REC_PS_DATA (0x14) chunks with TCP backpressure tolerance.
    for pack in ps_packs {
        if state.stop.load(Ordering::Relaxed) {
            return;
        }
        for slice in pack.chunks(20_472) {
            let rlen = (8 + slice.len()) as u32;
            let mut rec = Vec::with_capacity(rlen as usize);
            rec.extend_from_slice(&rlen.to_be_bytes());
            rec.extend_from_slice(&PB_REC_PS_DATA.to_be_bytes());
            rec.extend_from_slice(slice);
            if !write_all_until_stop(stream, &rec, &state.stop) {
                return;
            }
        }
    }

    // 5. Send PB_REC_EOF (8B)
    let mut eof = [0u8; 8];
    eof[0..4].copy_from_slice(&8u32.to_be_bytes());
    eof[4..8].copy_from_slice(&PB_REC_EOF.to_be_bytes());
    let _ = write_all_until_stop(stream, &eof, &state.stop);
}

fn write_all_until_stop(stream: &mut TcpStream, mut data: &[u8], stop: &AtomicBool) -> bool {
    while !data.is_empty() {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        match stream.write(data) {
            Ok(0) => return false,
            Ok(n) => data = &data[n..],
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(_) => return false,
        }
    }
    true
}

fn handle_stream(stream: &mut TcpStream, req: &[u8], state: &Arc<MockServerState>) {
    if let Err(status) = verify_v99_request(req, state) {
        let _ = stream.write_all(&build_error_reply_16(status));
        return;
    }
    let channel = u32::from_be_bytes([req[32], req[33], req[34], req[35]]);
    let stream_type_raw = u32::from_be_bytes([req[36], req[37], req[38], req[39]]);

    let Some(stream_type) = StreamType::from_u32(stream_type_raw) else {
        return;
    };
    let end_channel = state.config.start_channel + state.config.channel_count;
    if channel < state.config.start_channel || channel >= end_channel {
        return;
    }

    state.active_streams.fetch_add(1, Ordering::SeqCst);
    let _guard = ActiveStreamGuard {
        state: Arc::clone(state),
    };

    // 1. Send 64-byte IMKH media header record (same layout as real Hikvision NVR).
    let header_rec = build_imkh_header_record();
    if stream.write_all(&header_rec).is_err() {
        return;
    }

    // 2. Prepare frame source.
    let fixed_loop: Option<Vec<Vec<u8>>> = match &state.config.video_source {
        MockVideoSource::H264IpcmPattern(_) => None,
        MockVideoSource::FixedFrames(frames) => Some(frames.clone()),
        MockVideoSource::Callback(cb) => Some(cb(channel, stream_type)),
    };
    let codec = state.config.codec;
    let fps = state.config.fps.max(1);
    let ts_step = (90_000u32 / fps).max(1);
    let frame_interval = Duration::from_secs_f64(1.0 / fps as f64);

    let mut seq: u16 = 1;
    let mut rtp_ts: u32 = 90_000u32.wrapping_add(channel.wrapping_mul(3600));
    let mut frame_idx: u32 = 0;
    let my_kick_epoch = state.stream_kick_epoch.load(Ordering::SeqCst);

    while !state.stop.load(Ordering::Relaxed)
        && state.stream_kick_epoch.load(Ordering::SeqCst) == my_kick_epoch
    {
        let frame_start = Instant::now();
        let annexb_frame: Vec<u8> = match (&state.config.video_source, &fixed_loop) {
            (MockVideoSource::H264IpcmPattern(pat), _) => {
                pat.render_frame(channel, stream_type, frame_idx)
            }
            (_, Some(frames)) if !frames.is_empty() => {
                frames[(frame_idx as usize) % frames.len()].clone()
            }
            _ => break,
        };

        let nals = split_annexb_nals(&annexb_frame);
        let mut wire_buf = Vec::with_capacity(annexb_frame.len() + nals.len() * 32);
        let last_nal_idx = nals.len().saturating_sub(1);
        for (nal_idx, nal) in nals.iter().enumerate() {
            let is_last_nal = nal_idx == last_nal_idx;
            packetize_nal_to_hik_chunks(
                codec,
                nal,
                rtp_ts,
                is_last_nal,
                &mut seq,
                &mut wire_buf,
            );
        }

        if stream.write_all(&wire_buf).is_err() {
            break;
        }

        frame_idx = frame_idx.wrapping_add(1);
        rtp_ts = rtp_ts.wrapping_add(ts_step);

        // Sleep remaining frame cadence in short slices so shutdown is responsive.
        while !state.stop.load(Ordering::Relaxed)
            && state.stream_kick_epoch.load(Ordering::SeqCst) == my_kick_epoch
        {
            let elapsed = frame_start.elapsed();
            if elapsed >= frame_interval {
                break;
            }
            let rem = frame_interval - elapsed;
            thread::sleep(rem.min(Duration::from_millis(15)));
        }
    }
}

fn build_imkh_header_record() -> Vec<u8> {
    let mut v = Vec::with_capacity(64);
    v.extend_from_slice(&64u32.to_be_bytes());
    v.extend_from_slice(&0x0000_034eu32.to_be_bytes());
    v.extend_from_slice(&1u32.to_be_bytes());
    v.extend_from_slice(&0u32.to_be_bytes());
    v.extend_from_slice(&40u32.to_be_bytes());
    v.extend_from_slice(MEDIA_MAGIC);
    // Keep same metadata bytes observed in captures (`[0x04, 0x00]` at IMKH+8)
    v.extend_from_slice(&[0x02, 0x01, 0x00, 0x00, 0x04, 0x00, 0x05, 0x00]);
    v.extend_from_slice(&[0u8; 24]);
    v.extend_from_slice(&[0x04, 0x00, 0x00, 0x00]);
    v.resize(64, 0);
    v
}

fn split_annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if i + 4 <= data.len()
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
            starts.push((i, 4));
            i += 4;
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push((i, 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let (pos, sc_len) = starts[idx];
        let body_start = pos + sc_len;
        let body_end = if idx + 1 < starts.len() {
            starts[idx + 1].0
        } else {
            data.len()
        };
        if body_start < body_end {
            out.push(&data[body_start..body_end]);
        }
    }
    out
}

fn push_hik_rtp_chunk(
    payload: &[u8],
    timestamp: u32,
    marker: bool,
    seq: &mut u16,
    out: &mut Vec<u8>,
) {
    let total = (4 + 12 + payload.len()) as u16;
    out.push(CHUNK_TYPE_STREAM);
    out.push(0x00);
    out.extend_from_slice(&total.to_le_bytes());

    out.push(0x80); // V=2, P=0, X=0, CC=0
    out.push(if marker { 0x80 | RTP_PT_VIDEO } else { RTP_PT_VIDEO });
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(&timestamp.to_be_bytes());
    out.extend_from_slice(&DEFAULT_SSRC.to_be_bytes());
    out.extend_from_slice(payload);
    *seq = seq.wrapping_add(1);
}

fn packetize_nal_to_hik_chunks(
    codec: Codec,
    nal: &[u8],
    timestamp: u32,
    is_last_nal: bool,
    seq: &mut u16,
    out: &mut Vec<u8>,
) {
    if nal.is_empty() {
        return;
    }
    if nal.len() <= MAX_RTP_PAYLOAD {
        push_hik_rtp_chunk(nal, timestamp, is_last_nal, seq, out);
        return;
    }

    match codec {
        Codec::H264 => {
            // RFC 6184 FU-A fragmentation
            let nal_hdr = nal[0];
            let fu_indicator = (nal_hdr & 0xe0) | 28;
            let nal_type = nal_hdr & 0x1f;
            let body = &nal[1..];
            let chunk_cap = MAX_RTP_PAYLOAD - 2;
            let total_chunks = body.len().div_ceil(chunk_cap);
            let mut pkt = Vec::with_capacity(MAX_RTP_PAYLOAD);

            for (idx, chunk) in body.chunks(chunk_cap).enumerate() {
                let is_start = idx == 0;
                let is_end = idx + 1 == total_chunks;
                let mut fu_hdr = nal_type;
                if is_start {
                    fu_hdr |= 0x80;
                }
                if is_end {
                    fu_hdr |= 0x40;
                }
                pkt.clear();
                pkt.push(fu_indicator);
                pkt.push(fu_hdr);
                pkt.extend_from_slice(chunk);
                push_hik_rtp_chunk(&pkt, timestamp, is_last_nal && is_end, seq, out);
            }
        }
        Codec::H265 => {
            // RFC 7798 FU fragmentation (type 49)
            if nal.len() < 2 {
                return;
            }
            let hdr0 = nal[0];
            let hdr1 = nal[1];
            let nal_type = (hdr0 >> 1) & 0x3f;
            let fu_hdr0 = (hdr0 & 0x81) | (49 << 1);
            let body = &nal[2..];
            let chunk_cap = MAX_RTP_PAYLOAD - 3;
            let total_chunks = body.len().div_ceil(chunk_cap);
            let mut pkt = Vec::with_capacity(MAX_RTP_PAYLOAD);

            for (idx, chunk) in body.chunks(chunk_cap).enumerate() {
                let is_start = idx == 0;
                let is_end = idx + 1 == total_chunks;
                let mut fu_hdr = nal_type;
                if is_start {
                    fu_hdr |= 0x80;
                }
                if is_end {
                    fu_hdr |= 0x40;
                }
                pkt.clear();
                pkt.push(fu_hdr0);
                pkt.push(hdr1);
                pkt.push(fu_hdr);
                pkt.extend_from_slice(chunk);
                push_hik_rtp_chunk(&pkt, timestamp, is_last_nal && is_end, seq, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preview::{
        ChannelKey, PreviewConfig, PreviewManager, SlotSpec, SlotState, MAX_PREVIEW_SLOTS,
    };
    use crate::session::{NvrConfig, NvrSession};

    struct BitReader<'a> {
        data: &'a [u8],
        bit_pos: usize,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            BitReader { data, bit_pos: 0 }
        }
        fn read_bit(&mut self) -> u32 {
            let byte = self.data[self.bit_pos / 8];
            let shift = 7 - (self.bit_pos % 8);
            self.bit_pos += 1;
            ((byte >> shift) & 1) as u32
        }
        fn read_bits(&mut self, n: usize) -> u32 {
            let mut v = 0;
            for _ in 0..n {
                v = (v << 1) | self.read_bit();
            }
            v
        }
        fn read_ue(&mut self) -> u32 {
            let mut zeros = 0;
            while self.read_bit() == 0 {
                zeros += 1;
            }
            let suffix = if zeros > 0 { self.read_bits(zeros) } else { 0 };
            ((1u32 << zeros) - 1) + suffix
        }
        fn read_se(&mut self) -> i32 {
            let v = self.read_ue();
            if v == 0 {
                0
            } else if v % 2 == 1 {
                v.div_ceil(2) as i32
            } else {
                -((v / 2) as i32)
            }
        }
        fn align_zero(&mut self) {
            while !self.bit_pos.is_multiple_of(8) {
                assert_eq!(self.read_bit(), 0, "pcm_alignment_zero_bit must be 0");
            }
        }
    }

    fn ebsp_to_rbsp(ebsp: &[u8]) -> Vec<u8> {
        let mut rbsp = Vec::with_capacity(ebsp.len());
        let mut zeros = 0u8;
        for &b in ebsp {
            if zeros == 2 && b == 0x03 {
                zeros = 0;
                continue;
            }
            rbsp.push(b);
            if b == 0x00 {
                zeros = (zeros + 1).min(2);
            } else {
                zeros = 0;
            }
        }
        rbsp
    }

    #[test]
    fn h264_ipcm_generator_produces_valid_spec_compliant_annexb() {
        // Test with pixels that intentionally include 0x00 bytes to exercise EBSP emulation prevention!
        let frame = generate_h264_ipcm_frame(32, 32, |x, y| {
            if y < 2 {
                (0, 0, 0) // triggers 0x00 0x00 0x03 emulation prevention!
            } else {
                (
                    ((x * 5 + y * 3) & 0xff) as u8,
                    128,
                    ((x + y) & 0xff) as u8,
                )
            }
        });

        let nals = split_annexb_nals(&frame);
        assert_eq!(nals.len(), 3, "expected SPS, PPS, IDR");
        assert_eq!(nals[0][0], 0x67, "NAL 0 must be SPS");
        assert_eq!(nals[1][0], 0x68, "NAL 1 must be PPS");
        assert_eq!(nals[2][0], 0x65, "NAL 2 must be IDR");

        // Verify NO forbidden 00 00 00 / 00 00 01 / 00 00 02 byte sequences exist inside any NAL!
        for (idx, nal) in nals.iter().enumerate() {
            for w in nal[1..].windows(3) {
                assert!(
                    !(w[0] == 0 && w[1] == 0 && w[2] <= 2),
                    "NAL {idx} contains unescaped start-code emulation sequence: {:02x?}",
                    w
                );
            }
        }

        // Verify canonical Baseline PPS bytes
        assert_eq!(nals[1], &[0x68, 0xce, 0x38, 0x80]);

        // Parse back SPS bit-by-bit
        let sps_rbsp = ebsp_to_rbsp(&nals[0][1..]);
        let mut br = BitReader::new(&sps_rbsp);
        assert_eq!(br.read_bits(8), 66); // profile_idc = Baseline
        assert_eq!(br.read_bits(8), 0xc0);
        let _level = br.read_bits(8);
        assert_eq!(br.read_ue(), 0); // sps_id
        assert_eq!(br.read_ue(), 0); // log2_max_frame_num_minus4
        assert_eq!(br.read_ue(), 0); // pic_order_cnt_type
        assert_eq!(br.read_ue(), 0); // log2_max_pic_order_cnt_lsb_minus4
        assert_eq!(br.read_ue(), 1); // max_num_ref_frames
        assert_eq!(br.read_bit(), 0); // gaps_in_frame_num
        assert_eq!(br.read_ue(), 1); // pic_width_in_mbs_minus1 (32/16 - 1 = 1)
        assert_eq!(br.read_ue(), 1); // pic_height_in_map_units_minus1 (32/16 - 1 = 1)
        assert_eq!(br.read_bit(), 1); // frame_mbs_only_flag
        assert_eq!(br.read_bit(), 1); // direct_8x8_inference_flag
        assert_eq!(br.read_bit(), 0); // frame_cropping_flag
        assert_eq!(br.read_bit(), 0); // vui_parameters_present_flag

        // Parse back IDR slice header & all 4 I_PCM macroblocks!
        let idr_rbsp = ebsp_to_rbsp(&nals[2][1..]);
        let mut sbr = BitReader::new(&idr_rbsp);
        assert_eq!(sbr.read_ue(), 0); // first_mb_in_slice
        assert_eq!(sbr.read_ue(), 7); // slice_type = I
        assert_eq!(sbr.read_ue(), 0); // pps_id
        assert_eq!(sbr.read_bits(4), 0); // frame_num = 0
        assert_eq!(sbr.read_ue(), 0); // idr_pic_id
        assert_eq!(sbr.read_bits(4), 0); // pic_order_cnt_lsb
        assert_eq!(sbr.read_bit(), 0); // no_output_of_prior_pics
        assert_eq!(sbr.read_bit(), 0); // long_term_reference
        assert_eq!(sbr.read_se(), 0); // slice_qp_delta
        for mb in 0..4 {
            assert_eq!(sbr.read_ue(), 25, "MB {mb} must be I_PCM (25)");
            sbr.align_zero();
            let byte_off = sbr.bit_pos / 8;
            if mb == 0 {
                // First 2 rows of MB 0 had Y = 0
                assert_eq!(&idr_rbsp[byte_off..byte_off + 32], &[0u8; 32]);
            }
            sbr.bit_pos += (256 + 64 + 64) * 8;
        }
        // rbsp_trailing_bits stop bit = 1
        assert_eq!(sbr.read_bit(), 1);
    }

    #[test]
    fn mock_nvr_login_success_and_auth_rejection() {
        let server = MockNvrServer::start(MockNvrConfig::default()).expect("start mock server");

        // Good credentials succeed
        let cfg = NvrConfig::new(server.addr(), "admin", "12345");
        let session = NvrSession::connect(cfg).expect("login should succeed");
        let snap = session.snapshot();
        assert_eq!(snap.login.serial, "DS-7832N-MOCK(DEMO)0001");
        assert_eq!(snap.login.inferred_channel_count(), Some(32));
        assert_eq!(snap.login.default_start_channel(), 33);
        assert_eq!(server.login_count(), 1);

        // Wrong password is rejected with Error::Auth via the realistic 108-byte magicless reply
        let bad_cfg = NvrConfig::new(server.addr(), "admin", "wrongpass");
        match NvrSession::connect(bad_cfg) {
            Err(Error::Auth(msg)) => {
                assert!(
                    msg.contains("wrong username or password"),
                    "unexpected auth error message: {msg}"
                );
                assert!(
                    msg.contains("remaining attempts: 4"),
                    "expected remaining attempts in error message: {msg}"
                );
            }
            other => panic!("expected Error::Auth, got {:?}", other),
        }

        // Wrong username is rejected with Error::Auth
        let bad_user = NvrConfig::new(server.addr(), "nobody", "12345");
        match NvrSession::connect(bad_user) {
            Err(Error::Auth(msg)) => {
                assert!(
                    msg.contains("wrong username or password"),
                    "unexpected auth error message: {msg}"
                );
            }
            other => panic!("expected Error::Auth, got {:?}", other),
        }
    }

    #[test]
    fn mock_nvr_h265_auto_detect_does_not_mis_sniff_imkh_header() {
        // Synthetic H.265 frame: VPS + SPS + PPS + large IDR_W_RADL (> 1350 bytes to test FU fragmentation!)
        let mut h265_idr = vec![0x26, 0x01];
        h265_idr.extend(std::iter::repeat_n(0xab, 2000));
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01, 0x0c, 0x01, 0xff]); // VPS
        frame.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0x60]); // SPS
        frame.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01, 0xc0, 0xf2, 0x10]); // PPS
        frame.extend_from_slice(&[0, 0, 0, 1]);
        frame.extend_from_slice(&h265_idr);

        let cfg = MockNvrConfig {
            codec: Codec::H265,
            fps: 20,
            video_source: MockVideoSource::FixedFrames(vec![frame]),
            ..Default::default()
        };
        let server = MockNvrServer::start(cfg).expect("start H.265 mock server");
        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");

        // Open with codec = None to verify RTP-based auto-sniffing detects H.265 (not H.264!)
        let mut stream = session
            .open_channel_stream(33, StreamType::Sub, None)
            .expect("open H.265 stream");
        let au = stream.next_access_unit().expect("receive H.265 AU");
        assert_eq!(stream.detect_codec(), Some(Codec::H265));
        assert_eq!(au.codec, Codec::H265);
        assert!(au.is_keyframe);
        assert!(stream.media_header().is_some());
        let nals = split_annexb_nals(&au.data);
        assert_eq!(nals.len(), 4, "VPS + SPS + PPS + reassembled IDR must all be preserved");
        assert_eq!(nals[0][0], 0x40);
        assert_eq!(nals[1][0], 0x42);
        assert_eq!(nals[2][0], 0x44);
        assert_eq!(nals[3], h265_idr.as_slice());
    }

    #[test]
    fn stream_cancel_handle_unblocks_reader_immediately() {
        let cfg = MockNvrConfig {
            fps: 1, // slow frame rate so reader blocks waiting for next frame
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        };
        let server = MockNvrServer::start(cfg).expect("start server");
        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");
        let mut stream = session
            .open_channel_stream(33, StreamType::Sub, None)
            .expect("open stream");

        // Read first frame so stream is established and next read will block ~1s
        let _ = stream.next_access_unit().expect("first AU");
        let cancel = stream.cancel_handle();

        let t0 = Instant::now();
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            cancel.cancel();
        });
        let res = stream.next_access_unit();
        stopper.join().unwrap();
        assert!(res.is_err(), "cancelled read must return Err");
        assert!(
            t0.elapsed() < Duration::from_millis(400),
            "cancellation should unblock promptly, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn sixteen_channel_simultaneous_substream_preview_and_page_flip() {
        // Use a compact 160x96 sub-stream I_PCM pattern in debug tests for snappy execution
        // while still exercising full FU-A fragmentation (>1350 bytes per IDR frame!).
        let mock_cfg = MockNvrConfig {
            fps: 12,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 160,
                sub_height: 96,
                main_width: 320,
                main_height: 192,
            }),
            ..Default::default()
        };
        let mut server = MockNvrServer::start(mock_cfg).expect("start mock NVR");
        let mut nvr_cfg = NvrConfig::new(server.addr(), "admin", "12345");
        nvr_cfg.relogin_cooldown = Duration::from_millis(200);

        let session = NvrSession::connect(nvr_cfg).expect("single shared NVR login");
        assert_eq!(server.login_count(), 1);

        let mut mgr = PreviewManager::new(PreviewConfig {
            max_slots: MAX_PREVIEW_SLOTS,
            au_queue_capacity: 6,
            dial_stagger: Duration::from_millis(10),
            max_concurrent_dials: 4,
            backoff_initial: Duration::from_millis(100),
            backoff_max: Duration::from_secs(1),
            max_reconnect_attempts: None,
        });
        mgr.register_nvr("demo", session);

        // --- Page 1: 16 simultaneous sub-streams (channels 33..48) ---
        let page1: Vec<Option<SlotSpec>> = (0..16)
            .map(|i| {
                let ch = 33 + i as u32;
                Some(SlotSpec {
                    key: ChannelKey {
                        nvr_id: "demo".to_string(),
                        channel: ch,
                        stream_type: StreamType::Sub,
                    },
                    label: format!("CH{:02}", ch),
                    codec_hint: None, // exercise RTP codec auto-detection across all 16 channels!
                })
            })
            .collect();

        let changed = mgr.reconcile_slots(&page1);
        assert_eq!(changed.len(), 16);

        // Wait up to 5 seconds for all 16 slots to reach Streaming and receive valid keyframes.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let all = mgr.all_telemetry();
            let ready = all
                .iter()
                .filter(|t| {
                    t.state == SlotState::Streaming
                        && t.codec == Some(Codec::H264)
                        && t.keyframes_rx >= 1
                        && t.access_units_rx >= 2
                })
                .count();
            if ready == 16 && server.active_streams() == 16 {
                break;
            }
            if Instant::now() >= deadline {
                panic!(
                    "only {ready}/16 slots streaming (server active_streams={}): {:?}",
                    server.active_streams(),
                    all
                );
            }
            thread::sleep(Duration::from_millis(25));
        }

        // Verify ONLY 1 login was performed for all 16 concurrent channels!
        assert_eq!(server.login_count(), 1);
        assert_eq!(server.active_streams(), 16);

        // Pop and validate a real H.264 keyframe AU from every single one of the 16 queues!
        let mut page1_gens = Vec::with_capacity(16);
        for slot_idx in 0..16 {
            let (gen_id, queue) = mgr.slot_stream(slot_idx).expect("slot queue present");
            page1_gens.push(gen_id);
            let au = queue
                .pop_timeout(Duration::from_secs(2))
                .expect("should receive AU from slot queue");
            assert_eq!(au.codec, Codec::H264);
            assert!(au.is_keyframe);
            let nals = split_annexb_nals(&au.data);
            assert!(
                nals.len() >= 3 && nals[0][0] == 0x67 && nals[1][0] == 0x68 && nals[2][0] == 0x65,
                "slot {slot_idx} keyframe must carry SPS+PPS+IDR"
            );
        }

        // Reconciling identical desired slots must be a complete no-op (zero restarts!).
        let no_change = mgr.reconcile_slots(&page1);
        assert!(no_change.is_empty(), "unchanged slots must not restart");
        for (slot_idx, &expected_gen) in page1_gens.iter().enumerate() {
            assert_eq!(mgr.slot_stream(slot_idx).unwrap().0, expected_gen);
        }

        // --- Page 2: Flip to channels 49..64 (keep slot 0 on ch 33 to verify partial diff!) ---
        let mut page2: Vec<Option<SlotSpec>> = (0..16)
            .map(|i| {
                let ch = if i == 0 { 33 } else { 49 + i as u32 - 1 };
                Some(SlotSpec {
                    key: ChannelKey {
                        nvr_id: "demo".to_string(),
                        channel: ch,
                        stream_type: StreamType::Sub,
                    },
                    label: format!("CH{:02}", ch),
                    codec_hint: None,
                })
            })
            .collect();
        // Verify 16 channels total (slot 0 kept on ch 33, slots 1..15 switched to ch 49..63)
        page2[15] = Some(SlotSpec {
            key: ChannelKey {
                nvr_id: "demo".to_string(),
                channel: 64,
                stream_type: StreamType::Sub,
            },
            label: "CH64".to_string(),
            codec_hint: None,
        });

        let flip_start = Instant::now();
        let changed_p2 = mgr.reconcile_slots(&page2);
        assert_eq!(changed_p2.len(), 15, "slot 0 must be kept intact, slots 1..15 flipped");
        assert!(!changed_p2.contains(&0));
        assert_eq!(
            mgr.slot_stream(0).unwrap().0,
            page1_gens[0],
            "slot 0 generation must remain unchanged"
        );
        assert!(
            flip_start.elapsed() < Duration::from_secs(2),
            "page flip should cancel old sockets promptly"
        );

        let deadline2 = Instant::now() + Duration::from_secs(5);
        loop {
            let all = mgr.all_telemetry();
            let ready = all
                .iter()
                .filter(|t| {
                    t.state == SlotState::Streaming
                        && t.codec == Some(Codec::H264)
                        && t.keyframes_rx >= 1
                })
                .count();
            if ready == 16 && server.active_streams() == 16 {
                break;
            }
            if Instant::now() >= deadline2 {
                panic!(
                    "page 2 only {ready}/16 streaming (active={}): {:?}",
                    server.active_streams(),
                    all
                );
            }
            thread::sleep(Duration::from_millis(25));
        }

        // Clean shutdown: stop all slots and verify server active_streams returns to 0 promptly.
        let stop_start = Instant::now();
        mgr.stop_all();
        assert!(
            stop_start.elapsed() < Duration::from_secs(2),
            "stop_all should join all 16 workers promptly"
        );

        let drain_deadline = Instant::now() + Duration::from_secs(2);
        while server.active_streams() > 0 && Instant::now() < drain_deadline {
            thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(server.active_streams(), 0);
        server.stop();
    }

    #[test]
    fn single_flight_relogin_prevents_stampede() {
        let server = MockNvrServer::start(MockNvrConfig::default()).expect("start mock NVR");
        let mut cfg = NvrConfig::new(server.addr(), "admin", "12345");
        cfg.relogin_cooldown = Duration::from_secs(5);
        let session = NvrSession::connect(cfg).expect("initial login");
        assert_eq!(server.login_count(), 1);
        let gen1 = session.snapshot().generation;

        server.invalidate_sessions();

        // Spawn 16 workers concurrently requesting relogin for the same failed generation!
        let mut handles = Vec::new();
        for _ in 0..16 {
            let s = session.clone();
            handles.push(thread::spawn(move || s.relogin_if_stale(gen1)));
        }
        let mut generations = Vec::new();
        for h in handles {
            let snap = h.join().unwrap().expect("all workers must get refreshed session");
            generations.push(snap.generation);
        }
        assert!(generations.iter().all(|&g| g == gen1 + 1));
        // Only ONE extra login happened across all 16 concurrent callers!
        assert_eq!(server.login_count(), 2);

        // Immediately requesting another relogin for gen1+1 must hit the cooldown!
        let err = session.relogin_if_stale(gen1 + 1);
        assert!(err.is_err(), "cooldown must block immediate back-to-back relogin");
        assert_eq!(server.login_count(), 2);
    }

    #[test]
    fn h264_ipcm_non_multiple_of_16_sets_cropping_flags() {
        let frame = generate_h264_ipcm_frame(320, 180, |_, _| (128, 128, 128));
        let nals = split_annexb_nals(&frame);
        assert_eq!(nals.len(), 3);
        let sps_rbsp = ebsp_to_rbsp(&nals[0][1..]);
        let mut br = BitReader::new(&sps_rbsp);
        assert_eq!(br.read_bits(8), 66);
        assert_eq!(br.read_bits(8), 0xc0);
        let _level = br.read_bits(8);
        assert_eq!(br.read_ue(), 0);
        assert_eq!(br.read_ue(), 0);
        assert_eq!(br.read_ue(), 0);
        assert_eq!(br.read_ue(), 0);
        assert_eq!(br.read_ue(), 1);
        assert_eq!(br.read_bit(), 0);
        assert_eq!(br.read_ue(), 19); // 320 / 16 - 1
        assert_eq!(br.read_ue(), 11); // ceil(180 / 16) - 1 = 12 - 1
        assert_eq!(br.read_bit(), 1); // frame_mbs_only_flag
        assert_eq!(br.read_bit(), 1); // direct_8x8_inference_flag
        assert_eq!(br.read_bit(), 1); // frame_cropping_flag = 1
        assert_eq!(br.read_ue(), 0); // left
        assert_eq!(br.read_ue(), 0); // right
        assert_eq!(br.read_ue(), 0); // top
        assert_eq!(br.read_ue(), 6); // bottom = (192 - 180) / 2 = 6
    }

    #[test]
    fn legacy_device_open_stream_buffers_and_sniffs_h265() {
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01, 0x0c, 0x01, 0xff]);
        frame.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0x60]);
        frame.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01, 0xc0, 0xf2, 0x10]);
        frame.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01, 0xaa, 0xbb, 0xcc]);

        let cfg = MockNvrConfig {
            codec: Codec::H265,
            fps: 20,
            video_source: MockVideoSource::FixedFrames(vec![frame]),
            ..Default::default()
        };
        let server = MockNvrServer::start(cfg).expect("start server");
        let opts = crate::proto::login::LoginOptions::default();
        let mut dev =
            crate::client::Device::login(&server.addr(), "admin", "12345", &opts).expect("login");
        let mut stream = dev
            .open_stream(33, StreamType::Sub.as_u32(), None)
            .expect("open legacy stream");
        let es = stream.next_es().expect("read ES").to_vec();
        assert_eq!(stream.detect_codec(), Some(Codec::H265));
        assert!(stream.media_header().is_some());
        let nals = split_annexb_nals(&es);
        assert!(
            nals.iter().any(|n| n[0] == 0x40),
            "initial VPS must be preserved after buffered sniff"
        );
    }

    #[test]
    fn preview_manager_handles_unknown_nvr_and_unregister() {
        let server = MockNvrServer::start(MockNvrConfig {
            fps: 15,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        })
        .expect("start server");
        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");

        let mut mgr = PreviewManager::new(PreviewConfig::default());
        let spec = vec![Some(SlotSpec {
            key: ChannelKey {
                nvr_id: "nvr-a".to_string(),
                channel: 33,
                stream_type: StreamType::Sub,
            },
            label: "CH33".to_string(),
            codec_hint: None,
        })];

        // Unknown NVR yields SlotState::Error
        mgr.reconcile_slots(&spec);
        assert!(matches!(mgr.slot_telemetry(0).state, SlotState::Error(_)));

        // Register NVR and reconcile -> slot starts streaming!
        mgr.register_nvr("nvr-a", session);
        let changed = mgr.reconcile_slots(&spec);
        assert_eq!(changed, vec![0]);

        let deadline = Instant::now() + Duration::from_secs(3);
        while mgr.slot_telemetry(0).state != SlotState::Streaming && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(mgr.slot_telemetry(0).state, SlotState::Streaming);

        // Unregistering stops active slots for that NVR
        mgr.unregister_nvr("nvr-a");
        assert_eq!(mgr.slot_telemetry(0).state, SlotState::Empty);
        assert!(mgr.slot_stream(0).is_none());
    }

    #[test]
    fn mock_nvr_rejects_bad_v99_checksum_with_0x97_and_unknown_token_with_0x1e() {
        let server = MockNvrServer::start(MockNvrConfig::default()).expect("start server");
        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");
        let snap = session.snapshot();

        // 1. Valid token, wrong v99 checksum [8..12] -> 16-byte status 0x97 reply
        let mut bad_csum = crate::client::build_stream_request_v99(&snap.v99_auth, 33, 1);
        bad_csum[8] ^= 0xff;
        let mut s1 = TcpStream::connect(server.addr()).expect("connect");
        s1.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s1.write_all(&bad_csum).unwrap();
        let mut rep1 = [0u8; 16];
        s1.read_exact(&mut rep1).expect("read 0x97 error reply");
        assert_eq!(u32::from_be_bytes([rep1[0], rep1[1], rep1[2], rep1[3]]), 16);
        assert_eq!(
            u32::from_be_bytes([rep1[8], rep1[9], rep1[10], rep1[11]]),
            0x97
        );

        // 2. Unknown token -> 16-byte status 0x1e reply
        let mut bad_tok = crate::client::build_stream_request_v99(&snap.v99_auth, 33, 1);
        bad_tok[20] ^= 0xff;
        let mut s2 = TcpStream::connect(server.addr()).expect("connect");
        s2.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s2.write_all(&bad_tok).unwrap();
        let mut rep2 = [0u8; 16];
        s2.read_exact(&mut rep2).expect("read 0x1e error reply");
        assert_eq!(u32::from_be_bytes([rep2[0], rep2[1], rep2[2], rep2[3]]), 16);
        assert_eq!(
            u32::from_be_bytes([rep2[8], rep2[9], rep2[10], rep2[11]]),
            0x1e
        );
    }

    #[test]
    fn session_discovers_and_filters_usable_channels_automatically() {
        let server = MockNvrServer::start(MockNvrConfig {
            start_channel: 33,
            channel_count: 32,
            online_channels: Some(12),
            ..Default::default()
        })
        .expect("start server");

        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");

        let all = session.discover_channels();
        assert_eq!(all.len(), 32);
        assert_eq!(all[0].channel, 33);
        assert_eq!(all[0].display_index, 1);
        assert!(all[0].online);
        assert_eq!(all[0].camera_ip.as_deref(), Some("10.0.0.1"));
        assert!(!all[12].online);

        let usable = session.usable_channels();
        assert_eq!(usable.len(), 12);
        assert_eq!(usable.first().unwrap().channel, 33);
        assert_eq!(usable.last().unwrap().channel, 44);
    }

    #[test]
    fn session_disconnect_cancels_active_streams_and_reconnect_recovers() {
        use crate::session::{SessionEvent, SessionState};

        let server = MockNvrServer::start(MockNvrConfig {
            fps: 1, // slow cadence so readers block awaiting the next frame
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        })
        .expect("start server");

        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("login");
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_clone = Arc::clone(&events);
        session.set_event_callback(Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        }));
        assert_eq!(session.state(), SessionState::Connected);
        assert!(session.is_connected());

        // Open 2 concurrent active streams
        let mut s1 = session
            .open_channel_stream(33, StreamType::Sub, None)
            .expect("open ch33");
        let mut s2 = session
            .open_channel_stream(34, StreamType::Sub, None)
            .expect("open ch34");
        let _ = s1.next_access_unit().expect("ch33 first AU");
        let _ = s2.next_access_unit().expect("ch34 first AU");
        assert_eq!(session.active_stream_count(), 2);

        let r1 = thread::spawn(move || s1.next_access_unit());
        let r2 = thread::spawn(move || s2.next_access_unit());
        thread::sleep(Duration::from_millis(30));

        // Explicit disconnect cancels ALL active streams immediately!
        let t0 = Instant::now();
        session.disconnect();
        let e1 = r1.join().unwrap().expect_err("s1 must abort");
        let e2 = r2.join().unwrap().expect_err("s2 must abort");
        assert!(e1.is_disconnected(), "expected Error::Disconnected, got {e1:?}");
        assert!(e2.is_disconnected(), "expected Error::Disconnected, got {e2:?}");
        assert!(t0.elapsed() < Duration::from_millis(500));
        assert!(session.is_disconnected());
        assert_eq!(session.state(), SessionState::Disconnected);
        assert_eq!(session.active_stream_count(), 0);

        // Subsequent operations fail fast with Error::Disconnected
        assert!(session
            .open_channel_stream(33, StreamType::Sub, None)
            .err()
            .expect("disconnected open must fail")
            .is_disconnected());
        assert!(session
            .v99_request(CMD_GET_DIGITAL_CHANNEL_STATE, &[])
            .expect_err("disconnected v99_request must fail")
            .is_disconnected());
        assert!(session
            .relogin_if_stale(1)
            .expect_err("disconnected relogin must fail")
            .is_disconnected());

        // Explicit reconnect restores Connected state and bumps generation
        let snap2 = session.reconnect().expect("explicit reconnect");
        assert_eq!(snap2.generation, 2);
        assert_eq!(session.state(), SessionState::Connected);
        assert!(session.is_connected());
        assert!(session.check_alive().is_ok());

        let mut s3 = session
            .open_channel_stream(33, StreamType::Sub, None)
            .expect("open stream after reconnect");
        assert!(s3.next_access_unit().is_ok());

        let evs = events.lock().unwrap();
        assert!(evs.iter().any(|e| matches!(e, SessionEvent::Disconnected { .. })));
        assert!(evs.iter().any(|e| matches!(e, SessionEvent::Reconnected { generation: 2, .. })));
    }

    #[test]
    fn v99_request_auto_relogins_on_expired_session() {
        let server = MockNvrServer::start(MockNvrConfig::default()).expect("start server");
        let mut cfg = NvrConfig::new(server.addr(), "admin", "12345");
        cfg.relogin_cooldown = Duration::from_millis(10);
        let session = NvrSession::connect(cfg).expect("login");
        assert_eq!(session.snapshot().generation, 1);

        // Simulate NVR reboot / session expiration -> old token gets 0x1e
        server.invalidate_sessions();
        assert!(session
            .check_alive()
            .expect_err("check_alive should detect expired session")
            .is_session_expired());

        // v99_request automatically refreshes session single-flight and retries once
        let state_bytes = session
            .v99_request(CMD_GET_DIGITAL_CHANNEL_STATE, &[])
            .expect("v99_request must auto-relogin and succeed");
        assert!(!state_bytes.is_empty());
        assert_eq!(session.snapshot().generation, 2);
        assert_eq!(server.login_count(), 2);
    }

    #[test]
    fn session_keepalive_monitor_detects_expiry_and_auto_relogins() {
        use crate::session::SessionEvent;

        let server = MockNvrServer::start(MockNvrConfig::default()).expect("start server");
        let mut cfg = NvrConfig::new(server.addr(), "admin", "12345")
            .with_keepalive(Duration::from_millis(60));
        cfg.relogin_cooldown = Duration::from_millis(20);

        let session = NvrSession::connect(cfg).expect("login");
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_clone = Arc::clone(&events);
        session.set_event_callback(Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        }));
        assert_eq!(session.snapshot().generation, 1);

        // Expire session on server; background keepalive should recover automatically
        server.invalidate_sessions();
        let deadline = Instant::now() + Duration::from_secs(3);
        while session.snapshot().generation < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(25));
        }
        assert_eq!(session.snapshot().generation, 2);
        assert!(session.is_connected());
        let evs = events.lock().unwrap();
        assert!(evs
            .iter()
            .any(|e| matches!(e, SessionEvent::Reconnected { generation: 2, .. })));
    }

    #[test]
    fn preview_slot_recovers_mid_stream_drop_emits_events_and_bumps_epoch() {
        use crate::preview::PreviewEvent;

        let server = MockNvrServer::start(MockNvrConfig {
            fps: 15,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        })
        .expect("start server");

        let mut nvr_cfg = NvrConfig::new(server.addr(), "admin", "12345");
        nvr_cfg.relogin_cooldown = Duration::from_millis(50);
        let session = NvrSession::connect(nvr_cfg).expect("login");

        let events: Arc<Mutex<Vec<PreviewEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_clone = Arc::clone(&events);

        let mut mgr = PreviewManager::new(PreviewConfig {
            max_slots: 4,
            au_queue_capacity: 4,
            dial_stagger: Duration::from_millis(10),
            max_concurrent_dials: 4,
            backoff_initial: Duration::from_millis(60),
            backoff_max: Duration::from_millis(200),
            max_reconnect_attempts: None,
        });
        mgr.set_event_callback(Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        }));
        mgr.register_nvr("nvr1", session);

        let specs = vec![Some(SlotSpec {
            key: ChannelKey {
                nvr_id: "nvr1".into(),
                channel: 33,
                stream_type: StreamType::Sub,
            },
            label: "CH33".into(),
            codec_hint: None,
        })];
        mgr.reconcile_slots(&specs);

        let (_gen, queue) = mgr.slot_stream(0).expect("slot queue");
        let (au0, ep0) = queue
            .pop_with_epoch_timeout(Duration::from_secs(3))
            .expect("initial AU");
        assert_eq!(ep0, 0);
        assert!(au0.is_keyframe);

        // Simulate mid-stream TCP drop + session expiry on the NVR!
        server.invalidate_sessions();
        server.kick_active_streams();

        // Wait until slot recovers with a bumped reconnect epoch and fresh keyframe!
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut recovered = None;
        while Instant::now() < deadline {
            if let Some((au, ep)) = queue.pop_with_epoch_timeout(Duration::from_millis(100)) {
                if ep >= 1 {
                    recovered = Some((au, ep));
                    break;
                }
            }
        }
        let (au1, ep1) = recovered.expect("must recover on epoch >= 1 after mid-stream drop");
        assert!(ep1 >= 1);
        assert!(au1.is_keyframe, "first AU after reconnect must be an IDR keyframe");

        let tel = mgr.slot_telemetry(0);
        assert_eq!(tel.state, SlotState::Streaming);
        assert!(tel.reconnect_count >= 1);

        let evs = events.lock().unwrap();
        assert!(evs.iter().any(|e| matches!(e, PreviewEvent::SlotConnected { slot: 0, .. })));
        assert!(evs.iter().any(|e| matches!(e, PreviewEvent::SlotDisconnected { slot: 0, .. })));
        assert!(evs.iter().any(|e| matches!(e, PreviewEvent::SlotReconnecting { slot: 0, .. })));
        assert!(evs.iter().any(|e| matches!(e, PreviewEvent::SlotReconnected { slot: 0, .. })));
    }

    #[test]
    fn preview_auth_failure_circuit_breaker_halts_all_slots_and_prevents_lockout() {
        use crate::preview::PreviewEvent;
        use crate::session::{SessionEvent, SessionState};

        let server = MockNvrServer::start(MockNvrConfig {
            fps: 15,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        })
        .expect("start server");

        let mut nvr_cfg = NvrConfig::new(server.addr(), "admin", "12345");
        nvr_cfg.relogin_cooldown = Duration::from_millis(50);
        let session = NvrSession::connect(nvr_cfg).expect("login");

        let sess_events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let se_clone = Arc::clone(&sess_events);
        session.set_event_callback(Arc::new(move |ev| {
            se_clone.lock().unwrap().push(ev);
        }));

        let prev_events: Arc<Mutex<Vec<PreviewEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let pe_clone = Arc::clone(&prev_events);

        let mut mgr = PreviewManager::new(PreviewConfig {
            max_slots: 4,
            au_queue_capacity: 4,
            dial_stagger: Duration::from_millis(5),
            max_concurrent_dials: 4,
            backoff_initial: Duration::from_millis(50),
            backoff_max: Duration::from_millis(100),
            max_reconnect_attempts: None,
        });
        mgr.set_event_callback(Arc::new(move |ev| {
            pe_clone.lock().unwrap().push(ev);
        }));
        mgr.register_nvr("nvr1", session.clone());

        let specs: Vec<Option<SlotSpec>> = (0..4)
            .map(|i| {
                Some(SlotSpec {
                    key: ChannelKey {
                        nvr_id: "nvr1".into(),
                        channel: 33 + i as u32,
                        stream_type: StreamType::Sub,
                    },
                    label: format!("CH{}", 33 + i),
                    codec_hint: None,
                })
            })
            .collect();
        mgr.reconcile_slots(&specs);

        // Wait until all 4 slots are streaming
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if mgr
                .all_telemetry()
                .iter()
                .all(|t| t.state == SlotState::Streaming)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(mgr.all_telemetry().iter().all(|t| t.state == SlotState::Streaming));

        // Change NVR password + expire sessions + drop streams -> all 4 slots fail at once
        server.set_password("new-secret");
        server.invalidate_sessions();
        server.kick_active_streams();

        // All 4 slots MUST settle into terminal SlotState::Error and stop retrying!
        let err_deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < err_deadline {
            if mgr
                .all_telemetry()
                .iter()
                .all(|t| matches!(t.state, SlotState::Error(_)))
            {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        for i in 0..4 {
            assert!(
                matches!(mgr.slot_telemetry(i).state, SlotState::Error(_)),
                "slot {i} should halt in SlotState::Error, got {:?}",
                mgr.slot_telemetry(i).state
            );
        }
        assert!(matches!(session.state(), SessionState::AuthFailed(_)));

        // Wait past several backoff windows and verify failed_login_count stays at 1 (no lockout!).
        thread::sleep(Duration::from_millis(300));
        assert_eq!(
            server.failed_login_count(),
            1,
            "auth circuit breaker must prevent repeated failed logins"
        );
        assert!(sess_events
            .lock()
            .unwrap()
            .iter()
            .any(|e| matches!(e, SessionEvent::AuthFailed { .. })));
        assert!(prev_events
            .lock()
            .unwrap()
            .iter()
            .any(|e| matches!(e, PreviewEvent::SlotError { .. })));

        // Recover explicitly by supplying the updated password + restarting slots!
        let snap2 = session
            .reconnect_with_credentials("admin", "new-secret")
            .expect("reconnect with updated credentials");
        assert_eq!(snap2.generation, 2);
        assert_eq!(session.state(), SessionState::Connected);

        let restarted = mgr.restart_nvr_slots("nvr1");
        assert_eq!(restarted.len(), 4);
        let rec_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < rec_deadline {
            if mgr
                .all_telemetry()
                .iter()
                .all(|t| t.state == SlotState::Streaming)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(mgr.all_telemetry().iter().all(|t| t.state == SlotState::Streaming));
    }

    #[test]
    fn preview_slot_stops_after_max_reconnect_attempts() {
        let mut server = MockNvrServer::start(MockNvrConfig {
            fps: 15,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 64,
                sub_height: 64,
                main_width: 64,
                main_height: 64,
            }),
            ..Default::default()
        })
        .expect("start server");

        let mut nvr_cfg = NvrConfig::new(server.addr(), "admin", "12345");
        nvr_cfg.connect_timeout = Duration::from_millis(150);
        nvr_cfg.read_timeout = Duration::from_millis(200);
        nvr_cfg.relogin_cooldown = Duration::from_millis(50);
        let session = NvrSession::connect(nvr_cfg).expect("login");

        let mut mgr = PreviewManager::new(PreviewConfig {
            max_slots: 1,
            au_queue_capacity: 4,
            dial_stagger: Duration::from_millis(5),
            max_concurrent_dials: 1,
            backoff_initial: Duration::from_millis(40),
            backoff_max: Duration::from_millis(80),
            max_reconnect_attempts: Some(2),
        });
        mgr.register_nvr("nvr1", session);
        mgr.reconcile_slots(&[Some(SlotSpec {
            key: ChannelKey {
                nvr_id: "nvr1".into(),
                channel: 33,
                stream_type: StreamType::Sub,
            },
            label: "CH33".into(),
            codec_hint: None,
        })]);

        let deadline = Instant::now() + Duration::from_secs(2);
        while mgr.slot_telemetry(0).state != SlotState::Streaming && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(mgr.slot_telemetry(0).state, SlotState::Streaming);

        // Shut down mock server permanently; slot must exhaust 2 retries and stop in Error.
        server.stop();
        let err_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < err_deadline {
            if matches!(mgr.slot_telemetry(0).state, SlotState::Error(_)) {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        match mgr.slot_telemetry(0).state {
            SlotState::Error(msg) => {
                assert!(
                    msg.contains("max reconnect attempts reached"),
                    "unexpected error: {msg}"
                );
            }
            other => panic!("expected terminal SlotState::Error, got {other:?}"),
        }
    }

    #[test]
    fn mock_nvr_record_search_playback_and_mp4_download_end_to_end() {
        use crate::playback::{DownloadFormat, HikTime};

        let mut server = MockNvrServer::start(MockNvrConfig {
            fps: 10,
            video_source: MockVideoSource::H264IpcmPattern(MockVideoPattern {
                sub_width: 160,
                sub_height: 128,
                main_width: 320,
                main_height: 192,
            }),
            ..Default::default()
        })
        .expect("start mock server");

        let session =
            NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345")).expect("login");

        let now = session.device_time().expect("device_time");
        assert!(now.year >= 2020);

        let span = session
            .record_time_span(33)
            .expect("record_time_span")
            .expect("should report non-empty span");
        assert!(span.begin < span.end);

        let days = session
            .find_recorded_days_in_month(33, now.year, now.month)
            .expect("find_recorded_days_in_month");
        assert!(!days.is_empty(), "expected recorded days in current month");

        let yday = HikTime::day_start(now.year, now.month, now.day).prev_day();
        let segs = session
            .find_records(
                33,
                HikTime::day_start(yday.year, yday.month, yday.day),
                HikTime::day_end(yday.year, yday.month, yday.day),
            )
            .expect("find_records");
        assert!(!segs.is_empty(), "expected mock segments yesterday");

        // 1. Playback stream: read frames & audio until EOF
        let seg = &segs[0];
        let mut pb = session
            .open_playback_stream(33, seg.start, seg.start.add_secs(2))
            .expect("open_playback_stream");
        let mut vframes = 0usize;
        let mut aframes = 0usize;
        let mut aud_tmp = Vec::new();
        while let Some(pau) = pb.next_access_unit().expect("next_access_unit") {
            assert_eq!(pau.au.codec, Codec::H264);
            vframes += 1;
            aud_tmp.clear();
            pb.drain_audio_frames(&mut aud_tmp);
            aframes += aud_tmp.len();
        }
        assert!(
            vframes >= 10,
            "expected >= 10 playback video frames, got {vframes} (bytes_rx={}, hint={:?}, aframes={aframes})",
            pb.bytes_rx(),
            pb.total_size_hint()
        );
        assert!(aframes >= 10, "expected >= 10 playback audio frames, got {aframes}");

        // 2. Download clip as playable MP4
        let out_path = std::env::temp_dir().join("hik_rs_mock_playback_test.mp4");
        let mut last_frac = 0.0f32;
        let stats = session
            .download_clip(
                33,
                seg.start,
                seg.start.add_secs(2),
                &out_path,
                DownloadFormat::Mp4,
                None,
                |p| {
                    if let Some(f) = p.fraction() {
                        last_frac = f;
                    }
                },
            )
            .expect("download_clip MP4");
        assert!(
            stats.video_frames >= 10,
            "expected >= 10 mp4 video frames, got {:?} (vframes_part1={vframes}, last_frac={last_frac})",
            stats
        );
        assert!(stats.audio_frames >= 10);
        assert!(last_frac > 0.5);
        let mp4_bytes = std::fs::read(&out_path).expect("read downloaded mp4");
        let _ = std::fs::remove_file(&out_path);
        assert_eq!(&mp4_bytes[4..8], b"ftyp");
        assert!(mp4_bytes.windows(4).any(|w| w == b"moov"));
        assert!(mp4_bytes.windows(4).any(|w| w == b"avc1"));
        assert!(mp4_bytes.windows(4).any(|w| w == b"alaw"));

        server.stop();
    }

    #[test]
    fn mock_nvr_ptz_capability_control_and_preset_end_to_end() {
        use crate::ptz::{
            PtzCommand, PtzPresetAction, CMD_PTZ, CMD_PTZ_WITH_SPEED,
        };

        let mut server = MockNvrServer::start(MockNvrConfig {
            channel_count: 4,
            ptz_channels: vec![33, 35],
            ..Default::default()
        })
        .expect("start mock nvr");
        let session = NvrSession::connect(NvrConfig::new(server.addr(), "admin", "12345"))
            .expect("connect mock nvr");

        // PTZ-capable channel 33
        let cap33 = session.ptz_capability(33).expect("ptz_capability ch33");
        assert!(cap33.supported);
        assert!(cap33.pan_tilt);
        assert!(cap33.zoom);
        assert!(cap33.presets);
        assert_eq!(cap33.max_presets, 300);
        assert!(cap33.support_3d_ptz);

        // Non-PTZ channel 34
        let cap34 = session.ptz_capability(34).expect("ptz_capability ch34");
        assert!(!cap34.supported);
        assert!(!cap34.pan_tilt);
        assert_eq!(cap34.max_presets, 0);

        // Control start + stop with speed on ch 33
        session
            .ptz_control(33, PtzCommand::TiltUp, false, Some(5))
            .expect("ptz start");
        session
            .ptz_control(33, PtzCommand::TiltUp, true, Some(5))
            .expect("ptz stop");
        session
            .ptz_preset(33, PtzPresetAction::Goto, 3)
            .expect("ptz preset goto");
        // Non-PTZ channel rejects PTZ commands
        assert!(session
            .ptz_control(34, PtzCommand::PanLeft, false, Some(4))
            .is_err());

        let events = server.ptz_events();
        assert_eq!(
            events,
            vec![
                MockPtzEvent {
                    cmd_id: CMD_PTZ_WITH_SPEED,
                    channel: 33,
                    value: 21,
                    param: Some(5),
                },
                MockPtzEvent {
                    cmd_id: CMD_PTZ_WITH_SPEED,
                    channel: 33,
                    value: -22,
                    param: Some(5),
                },
                MockPtzEvent {
                    cmd_id: CMD_PTZ,
                    channel: 33,
                    value: 39,
                    param: Some(3),
                },
            ]
        );

        server.stop();
    }
}
