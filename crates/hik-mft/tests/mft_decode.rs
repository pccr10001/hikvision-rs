//! End-to-end Windows Media Foundation MFT decoder tests using a 100% pure-Rust
//! H.264 Constrained Baseline Annex-B I_PCM bitstream generator (zero external tools).

use std::sync::Arc;
use std::thread;

use hik_mft::{DecodedFrame, DecoderBackend, DecoderConfig, MftDecoder, MftError, MftRuntime, VideoCodec};

/// Bitstream writer supporting unsigned Exp-Golomb `ue(v)` and signed `se(v)` coding.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn write_bit(&mut self, bit: u8) {
        self.cur = (self.cur << 1) | (bit & 1);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit(((val >> shift) & 1) as u8);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code_num = val + 1;
        let leading_zeros = (31 - code_num.leading_zeros()) as u8;
        for _ in 0..leading_zeros {
            self.write_bit(0);
        }
        self.write_bits(code_num, leading_zeros + 1);
    }

    fn write_se(&mut self, val: i32) {
        let mapped = if val <= 0 {
            (-2 * val) as u32
        } else {
            (2 * val - 1) as u32
        };
        self.write_ue(mapped);
    }

    fn align_zero(&mut self) {
        while self.bits_in_cur != 0 {
            self.write_bit(0);
        }
    }

    fn write_bytes_aligned(&mut self, data: &[u8]) {
        debug_assert_eq!(self.bits_in_cur, 0);
        self.bytes.extend_from_slice(data);
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.write_bit(1); // rbsp_stop_one_bit
        self.align_zero();
        self.bytes
    }
}

/// Wraps an RBSP payload into an Annex-B NALU (`00 00 00 01`, header, emulation-prevented RBSP).
fn push_annex_b_nalu(dst: &mut Vec<u8>, nal_header: u8, rbsp: &[u8]) {
    dst.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, nal_header]);
    let mut zeros = 0u8;
    for &b in rbsp {
        if zeros >= 2 && b <= 0x03 {
            dst.push(0x03);
            zeros = 0;
        }
        dst.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
}

/// Generates a Constrained Baseline H.264 SPS NALU for `display_w x display_h`
/// (automatically encoding macroblock-aligned coded size + SPS frame cropping offsets).
fn encode_sps(display_w: u32, display_h: u32) -> Vec<u8> {
    assert!(display_w.is_multiple_of(2) && display_h.is_multiple_of(2));
    let mb_w = display_w.div_ceil(16);
    let mb_h = display_h.div_ceil(16);
    let coded_w = mb_w * 16;
    let coded_h = mb_h * 16;

    let mut bw = BitWriter::new();
    bw.write_bits(66, 8); // profile_idc = Baseline (66)
    bw.write_bits(0xC0, 8); // constraint_set0=1, constraint_set1=1 (Constrained Baseline)
    bw.write_bits(31, 8); // level_idc = 3.1
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_ue(0); // log2_max_frame_num_minus4 (frame_num = 4 bits)
    bw.write_ue(0); // pic_order_cnt_type = 0
    bw.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 (poc_lsb = 4 bits)
    bw.write_ue(1); // max_num_ref_frames = 1
    bw.write_bit(0); // gaps_in_frame_num_value_allowed_flag
    bw.write_ue(mb_w - 1); // pic_width_in_mbs_minus1
    bw.write_ue(mb_h - 1); // pic_height_in_map_units_minus1
    bw.write_bit(1); // frame_mbs_only_flag = 1 (progressive)
    bw.write_bit(1); // direct_8x8_inference_flag = 1

    if coded_w != display_w || coded_h != display_h {
        bw.write_bit(1); // frame_cropping_flag = 1
        bw.write_ue(0); // frame_crop_left_offset
        bw.write_ue((coded_w - display_w) / 2); // frame_crop_right_offset
        bw.write_ue(0); // frame_crop_top_offset
        bw.write_ue((coded_h - display_h) / 2); // frame_crop_bottom_offset
    } else {
        bw.write_bit(0); // frame_cropping_flag = 0
    }

    bw.write_bit(0); // vui_parameters_present_flag = 0
    bw.finish_rbsp()
}

/// Generates a Baseline H.264 PPS NALU (CAVLC, deblocking control enabled).
fn encode_pps() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_ue(0); // seq_parameter_set_id
    bw.write_bit(0); // entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0); // bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0); // num_slice_groups_minus1
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_bit(0); // weighted_pred_flag
    bw.write_bits(0, 2); // weighted_bipred_idc
    bw.write_se(0); // pic_init_qp_minus26
    bw.write_se(0); // pic_init_qs_minus26
    bw.write_se(0); // chroma_qp_index_offset
    bw.write_bit(1); // deblocking_filter_control_present_flag = 1
    bw.write_bit(0); // constrained_intra_pred_flag
    bw.write_bit(0); // redundant_pic_cnt_present_flag
    bw.finish_rbsp()
}

/// Generates an IDR slice NALU using `I_PCM` (`mb_type = 25`) macroblocks filled from
/// a per-macroblock `(Y, U, V)` callback `color_for_mb(mb_x, mb_y) -> (u8, u8, u8)`.
fn encode_idr_ipcm_slice(
    display_w: u32,
    display_h: u32,
    idr_pic_id: u32,
    color_for_mb: impl Fn(u32, u32) -> (u8, u8, u8),
) -> Vec<u8> {
    let mb_w = display_w.div_ceil(16);
    let mb_h = display_h.div_ceil(16);

    let mut bw = BitWriter::new();
    // Slice header
    bw.write_ue(0); // first_mb_in_slice
    bw.write_ue(7); // slice_type = 7 (All-I)
    bw.write_ue(0); // pic_parameter_set_id
    bw.write_bits(0, 4); // frame_num = 0 (required for IDR)
    bw.write_ue(idr_pic_id & 0xFFFF); // idr_pic_id (must differ between consecutive IDRs)
    bw.write_bits(0, 4); // pic_order_cnt_lsb = 0
    bw.write_bit(0); // dec_ref_pic_marking: no_output_of_prior_pics_flag
    bw.write_bit(0); // dec_ref_pic_marking: long_term_reference_flag
    bw.write_se(0); // slice_qp_delta
    bw.write_ue(1); // disable_deblocking_filter_idc = 1 (no deblocking)

    // Macroblocks (I_PCM = mb_type 25)
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let (y, u, v) = color_for_mb(mb_x, mb_y);
            bw.write_ue(25); // I_PCM
            bw.align_zero(); // pcm_alignment_zero_bit
            let y_block = [y; 256];
            let u_block = [u; 64];
            let v_block = [v; 64];
            bw.write_bytes_aligned(&y_block);
            bw.write_bytes_aligned(&u_block);
            bw.write_bytes_aligned(&v_block);
        }
    }

    bw.finish_rbsp()
}

/// Builds a complete Annex-B Access Unit (SPS + PPS + IDR I_PCM slice) with 4 vertical
/// BT.601 limited-range color bars: Red, Green, Blue, White.
fn build_h264_color_bars_au(width: u32, height: u32, frame_idx: u32) -> Vec<u8> {
    let mb_w = width.div_ceil(16);
    let quarter = (mb_w / 4).max(1);

    // Limited-range BT.601 YCbCr triplets:
    const RED: (u8, u8, u8) = (81, 90, 240);
    const GREEN: (u8, u8, u8) = (145, 54, 34);
    const BLUE: (u8, u8, u8) = (41, 240, 110);
    const WHITE: (u8, u8, u8) = (235, 128, 128);

    let mut au = Vec::with_capacity((mb_w * height.div_ceil(16) * 390) as usize);
    let sps = encode_sps(width, height);
    let pps = encode_pps();
    let slice = encode_idr_ipcm_slice(width, height, frame_idx, |mb_x, _mb_y| {
        if mb_x < quarter {
            RED
        } else if mb_x < quarter * 2 {
            GREEN
        } else if mb_x < quarter * 3 {
            BLUE
        } else {
            WHITE
        }
    });

    push_annex_b_nalu(&mut au, 0x67, &sps);
    push_annex_b_nalu(&mut au, 0x68, &pps);
    push_annex_b_nalu(&mut au, 0x65, &slice);
    au
}

fn verify_color_bars_frame(frame: &DecodedFrame, expected_w: u32, expected_h: u32) {
    assert_eq!(frame.width, expected_w);
    assert_eq!(frame.height, expected_h);
    assert_eq!(frame.rgba.len(), (expected_w * expected_h * 4) as usize);

    let sample_y = expected_h / 2;
    let quarter_px = ((expected_w.div_ceil(16) / 4).max(1)) * 16;

    // Sample well inside each vertical color bar to avoid edge ambiguities.
    let checks = [
        ("red", quarter_px / 2, [255u8, 0, 0, 255]),
        ("green", quarter_px + quarter_px / 2, [0, 255, 0, 255]),
        ("blue", quarter_px * 2 + quarter_px / 2, [0, 0, 255, 255]),
        ("white", quarter_px * 3 + quarter_px / 2, [255, 255, 255, 255]),
    ];

    for (name, x, expected) in checks {
        let idx = ((sample_y * expected_w + x) * 4) as usize;
        let px = &frame.rgba[idx..idx + 4];
        assert_eq!(px[3], 255, "{name}: alpha must be 255");
        for c in 0..3 {
            let diff = px[c].abs_diff(expected[c]);
            assert!(
                diff <= 12,
                "{name} at ({x},{sample_y}): channel {c} got {:?}, expected {:?}",
                px,
                expected
            );
        }
    }
}

#[test]
fn decode_h264_default_backend_640x360_cropped_and_buffer_recycling() {
    let rt = MftRuntime::global().expect("MftRuntime::global() failed");
    println!("MftRuntime::has_d3d11() = {}", rt.has_d3d11());

    let mut dec = MftDecoder::with_runtime(rt, VideoCodec::H264, DecoderConfig::default())
        .expect("H.264 MftDecoder::new failed");
    assert_eq!(dec.codec(), VideoCodec::H264);
    println!("H.264 default backend: {:?}", dec.backend());

    let width = 640u32;
    let height = 360u32; // Coded 640x368 cropped via SPS frame_crop_bottom_offset = 4!
    let total_input = 20u32;

    let mut decoded_count = 0usize;
    let mut batch = Vec::new();
    let mut last_frame: Option<DecodedFrame> = None;

    for i in 0..total_input {
        let au = build_h264_color_bars_au(width, height, i);
        let pts = i as i64 * 333_333; // ~30 fps in 100ns units
        dec.decode_access_unit(&au, pts, true, &mut batch)
            .expect("decode_access_unit failed");

        for frame in batch.drain(..) {
            verify_color_bars_frame(&frame, width, height);
            decoded_count += 1;
            if let Some(prev) = last_frame.replace(frame) {
                dec.recycle_buffer(prev.rgba);
            }
        }
    }

    dec.drain(&mut batch).expect("drain failed");
    for frame in batch.drain(..) {
        verify_color_bars_frame(&frame, width, height);
        decoded_count += 1;
        if let Some(prev) = last_frame.replace(frame) {
            dec.recycle_buffer(prev.rgba);
        }
    }

    println!(
        "H.264 default backend decoded {decoded_count}/{total_input} frames, final backend={:?}, dimensions={:?}",
        dec.backend(),
        dec.dimensions()
    );
    assert!(
        decoded_count >= 15,
        "expected >= 15 decoded frames, got {decoded_count}"
    );
    assert_eq!(dec.dimensions(), Some((width, height)));
}

#[test]
fn decode_h264_software_backend_and_flush_resync() {
    let cfg = DecoderConfig {
        prefer_hardware: false,
        low_latency: true,
    };
    let mut dec = MftDecoder::new(VideoCodec::H264, cfg).expect("H.264 software decoder failed");
    println!("H.264 software backend: {:?}", dec.backend());
    assert!(
        matches!(dec.backend(), DecoderBackend::Software(_)),
        "expected Software backend when prefer_hardware=false, got {:?}",
        dec.backend()
    );

    let width = 320u32;
    let height = 192u32;
    let mut frames = Vec::new();

    for i in 0..6u32 {
        let au = build_h264_color_bars_au(width, height, i);
        dec.decode_access_unit(&au, i as i64 * 400_000, true, &mut frames)
            .expect("software decode before flush failed");
    }
    dec.drain(&mut frames).expect("drain before flush failed");
    let before_flush = frames.len();
    assert!(
        before_flush >= 5,
        "expected >= 5 frames before flush, got {before_flush}"
    );
    for f in &frames {
        verify_color_bars_frame(f, width, height);
    }

    // Flush and decode another sequence cleanly.
    dec.flush().expect("flush failed");
    frames.clear();

    for i in 10..16u32 {
        let au = build_h264_color_bars_au(width, height, i);
        dec.decode_access_unit(&au, i as i64 * 400_000, true, &mut frames)
            .expect("software decode after flush failed");
    }
    dec.drain(&mut frames).expect("drain after flush failed");
    assert!(
        frames.len() >= 5,
        "expected >= 5 frames after flush, got {}",
        frames.len()
    );
    for f in &frames {
        verify_color_bars_frame(f, width, height);
    }
}

#[test]
fn decode_h264_16_parallel_streams() {
    let width = 640u32;
    let height = 360u32;
    let frames_per_stream = 20u32;

    // Pre-generate 20 pure-Rust H.264 Annex-B Access Units shared across all 16 streams.
    let stream_aus: Arc<Vec<Vec<u8>>> = Arc::new(
        (0..frames_per_stream)
            .map(|i| build_h264_color_bars_au(width, height, i))
            .collect(),
    );

    let mut handles = Vec::with_capacity(16);
    for ch in 0..16usize {
        let aus = Arc::clone(&stream_aus);
        handles.push(thread::spawn(move || {
            let mut dec = MftDecoder::new(VideoCodec::H264, DecoderConfig::default())
                .unwrap_or_else(|e| panic!("channel {ch}: MftDecoder::new failed: {e}"));

            let mut decoded = 0usize;
            let mut out = Vec::new();

            for (idx, au) in aus.iter().enumerate() {
                dec.decode_access_unit(au, idx as i64 * 333_333, true, &mut out)
                    .unwrap_or_else(|e| panic!("channel {ch} frame {idx}: decode failed: {e}"));
                for f in out.drain(..) {
                    verify_color_bars_frame(&f, width, height);
                    decoded += 1;
                    dec.recycle_buffer(f.rgba);
                }
            }

            dec.drain(&mut out)
                .unwrap_or_else(|e| panic!("channel {ch}: drain failed: {e}"));
            for f in out.drain(..) {
                verify_color_bars_frame(&f, width, height);
                decoded += 1;
                dec.recycle_buffer(f.rgba);
            }

            assert!(
                decoded >= 15,
                "channel {ch}: expected >= 15 frames, got {decoded}"
            );
            (ch, dec.backend().clone(), decoded)
        }));
    }

    let mut hw_count = 0usize;
    let mut sw_count = 0usize;
    for h in handles {
        let (ch, backend, decoded) = h.join().expect("decoder thread panicked");
        match &backend {
            DecoderBackend::HardwareD3D11(_) => hw_count += 1,
            DecoderBackend::Software(_) => sw_count += 1,
        }
        println!("channel {ch:02}: decoded={decoded}/{frames_per_stream}, backend={backend:?}");
    }
    println!("16-stream parallel decode summary: HW={hw_count}, SW={sw_count}");
    assert_eq!(hw_count + sw_count, 16);
}

/// Standard ITU-T H.265 Table 9-40 `rangeTabLps[pStateIdx][qRangeIdx]`.
const HEVC_RANGE_TAB_LPS: [[u16; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158],  [90, 110, 130, 150],  [85, 104, 123, 142],  [81, 99, 117, 135],
    [77, 94, 111, 128],   [73, 89, 105, 122],   [69, 85, 100, 116],   [66, 80, 95, 110],
    [62, 76, 90, 104],    [59, 72, 86, 99],     [56, 69, 81, 94],     [53, 65, 77, 89],
    [51, 62, 73, 85],     [48, 59, 69, 80],     [46, 56, 66, 76],     [43, 53, 63, 72],
    [41, 50, 59, 69],     [39, 48, 56, 65],     [37, 45, 54, 62],     [35, 43, 51, 59],
    [33, 41, 48, 56],     [32, 39, 46, 53],     [30, 37, 43, 50],     [29, 35, 41, 48],
    [27, 33, 39, 45],     [26, 31, 37, 43],     [24, 30, 35, 41],     [23, 28, 33, 39],
    [22, 27, 32, 37],     [21, 26, 30, 35],     [20, 24, 29, 33],     [19, 23, 27, 31],
    [18, 22, 26, 30],     [17, 21, 25, 28],     [16, 20, 23, 27],     [15, 19, 22, 25],
    [14, 18, 21, 24],     [14, 17, 20, 23],     [13, 16, 19, 22],     [12, 15, 18, 21],
    [12, 14, 17, 20],     [11, 14, 16, 19],     [11, 13, 15, 18],     [10, 12, 15, 17],
    [10, 12, 14, 16],     [9, 11, 13, 15],      [9, 11, 12, 14],      [8, 10, 12, 14],
    [8, 9, 11, 13],       [7, 9, 11, 12],       [7, 9, 10, 12],       [7, 8, 10, 11],
    [6, 8, 9, 11],        [6, 7, 9, 10],        [6, 7, 8, 9],         [2, 2, 2, 2],
];

struct HevcCabacEncoder<'a> {
    bw: &'a mut BitWriter,
    low: u32,
    range: u32,
    bits_outstanding: u32,
    first_bit: bool,
}

impl<'a> HevcCabacEncoder<'a> {
    fn new(bw: &'a mut BitWriter) -> Self {
        Self {
            bw,
            low: 0,
            range: 510,
            bits_outstanding: 0,
            first_bit: true,
        }
    }

    fn reset_engine(&mut self) {
        self.low = 0;
        self.range = 510;
        self.bits_outstanding = 0;
        self.first_bit = true;
    }

    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.bw.write_bit(bit);
        }
        while self.bits_outstanding > 0 {
            self.bw.write_bit(1 - bit);
            self.bits_outstanding -= 1;
        }
    }

    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn encode_bin_mps_only(&mut self, p_state: &mut usize) {
        let q_range_idx = ((self.range >> 6) & 3) as usize;
        let lps = HEVC_RANGE_TAB_LPS[*p_state][q_range_idx] as u32;
        self.range -= lps;
        // bin == valMPS (always 1 for PART_2Nx2N with initValue=184, SliceQpY=26)
        if *p_state < 62 {
            *p_state += 1;
        }
        self.renorm();
    }

    fn encode_terminate(&mut self, bin: u8, write_stop_bit: bool) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.bw.write_bit(((self.low >> 8) & 1) as u8);
            if write_stop_bit {
                self.bw.write_bit(1);
            }
            self.bw.align_zero();
        } else {
            self.renorm();
        }
    }
}

fn push_hevc_nalu(dst: &mut Vec<u8>, nal_unit_type: u8, rbsp: &[u8]) {
    dst.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, nal_unit_type << 1, 0x01]);
    let mut zeros = 0u8;
    for &b in rbsp {
        if zeros >= 2 && b <= 0x03 {
            dst.push(0x03);
            zeros = 0;
        }
        dst.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
}

fn write_hevc_ptl(bw: &mut BitWriter) {
    bw.write_bits(0, 2); // general_profile_space
    bw.write_bit(0); // general_tier_flag
    bw.write_bits(1, 5); // general_profile_idc = Main (1)
    bw.write_bits(1 << 30, 32); // general_profile_compatibility_flag[1] = 1
    bw.write_bit(1); // general_progressive_source_flag
    bw.write_bit(0); // general_interlaced_source_flag
    bw.write_bit(0); // general_non_packed_constraint_flag
    bw.write_bit(1); // general_frame_only_constraint_flag
    bw.write_bits(0, 32); // general_reserved_zero_44bits (hi)
    bw.write_bits(0, 12); // general_reserved_zero_44bits (lo)
    bw.write_bits(93, 8); // general_level_idc = Level 3.1 (93)
}

fn encode_hevc_vps() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(0, 4); // vps_video_parameter_set_id
    bw.write_bit(1); // vps_base_layer_internal_flag
    bw.write_bit(1); // vps_base_layer_available_flag
    bw.write_bits(0, 6); // vps_max_layers_minus1
    bw.write_bits(0, 3); // vps_max_sub_layers_minus1
    bw.write_bit(1); // vps_temporal_id_nesting_flag
    bw.write_bits(0xFFFF, 16); // vps_reserved_0xffff_16bits
    write_hevc_ptl(&mut bw);
    bw.write_bit(0); // vps_sub_layer_ordering_info_present_flag
    bw.write_ue(1); // vps_max_dec_pic_buffering_minus1[0]
    bw.write_ue(0); // vps_max_num_reorder_pics[0]
    bw.write_ue(0); // vps_max_latency_increase_plus1[0]
    bw.write_bits(0, 6); // vps_max_layer_id
    bw.write_ue(0); // vps_num_layer_sets_minus1
    bw.write_bit(0); // vps_timing_info_present_flag
    bw.write_bit(0); // vps_extension_flag
    bw.finish_rbsp()
}

fn encode_hevc_sps(display_w: u32, display_h: u32) -> Vec<u8> {
    let ctb_w = display_w.div_ceil(16);
    let ctb_h = display_h.div_ceil(16);
    let coded_w = ctb_w * 16;
    let coded_h = ctb_h * 16;

    let mut bw = BitWriter::new();
    bw.write_bits(0, 4); // sps_video_parameter_set_id
    bw.write_bits(0, 3); // sps_max_sub_layers_minus1
    bw.write_bit(1); // sps_temporal_id_nesting_flag
    write_hevc_ptl(&mut bw);
    bw.write_ue(0); // sps_seq_parameter_set_id
    bw.write_ue(1); // chroma_format_idc = 1 (4:2:0)
    bw.write_ue(coded_w);
    bw.write_ue(coded_h);
    if coded_w != display_w || coded_h != display_h {
        bw.write_bit(1); // conformance_window_flag
        bw.write_ue(0);
        bw.write_ue((coded_w - display_w) / 2);
        bw.write_ue(0);
        bw.write_ue((coded_h - display_h) / 2);
    } else {
        bw.write_bit(0);
    }
    bw.write_ue(0); // bit_depth_luma_minus8
    bw.write_ue(0); // bit_depth_chroma_minus8
    bw.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    bw.write_bit(0); // sps_sub_layer_ordering_info_present_flag
    bw.write_ue(1); // sps_max_dec_pic_buffering_minus1[0]
    bw.write_ue(0); // sps_max_num_reorder_pics[0]
    bw.write_ue(0); // sps_max_latency_increase_plus1[0]
    bw.write_ue(1); // log2_min_luma_coding_block_size_minus3 (MinCb = 16)
    bw.write_ue(0); // log2_diff_max_min_luma_coding_block_size (Ctb = 16)
    bw.write_ue(0); // log2_min_luma_transform_block_size_minus2 (MinTb = 4)
    bw.write_ue(2); // log2_diff_max_min_luma_transform_block_size (MaxTb = 16)
    bw.write_ue(0); // max_transform_hierarchy_depth_inter
    bw.write_ue(0); // max_transform_hierarchy_depth_intra
    bw.write_bit(0); // scaling_list_enabled_flag
    bw.write_bit(0); // amp_enabled_flag
    bw.write_bit(0); // sample_adaptive_offset_enabled_flag
    bw.write_bit(1); // pcm_enabled_flag = 1
    bw.write_bits(7, 4); // pcm_sample_bit_depth_luma_minus1
    bw.write_bits(7, 4); // pcm_sample_bit_depth_chroma_minus1
    bw.write_ue(1); // log2_min_pcm_luma_coding_block_size_minus3 (16)
    bw.write_ue(0); // log2_diff_max_min_pcm_luma_coding_block_size (16)
    bw.write_bit(1); // pcm_loop_filter_disabled_flag
    bw.write_ue(0); // num_short_term_ref_pic_sets
    bw.write_bit(0); // long_term_ref_pics_present_flag
    bw.write_bit(0); // sps_temporal_mvp_enabled_flag
    bw.write_bit(0); // strong_intra_smoothing_enabled_flag
    bw.write_bit(0); // vui_parameters_present_flag
    bw.write_bit(0); // sps_extension_present_flag
    bw.finish_rbsp()
}

fn encode_hevc_pps() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_ue(0); // pps_pic_parameter_set_id
    bw.write_ue(0); // pps_seq_parameter_set_id
    bw.write_bit(0); // dependent_slice_segments_enabled_flag
    bw.write_bit(0); // output_flag_present_flag
    bw.write_bits(0, 3); // num_extra_slice_header_bits
    bw.write_bit(0); // sign_data_hiding_enabled_flag
    bw.write_bit(0); // cabac_init_present_flag
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_se(0); // init_qp_minus26 (SliceQpY = 26)
    bw.write_bit(0); // constrained_intra_pred_flag
    bw.write_bit(0); // transform_skip_enabled_flag
    bw.write_bit(0); // cu_qp_delta_enabled_flag
    bw.write_se(0); // pps_cb_qp_offset
    bw.write_se(0); // pps_cr_qp_offset
    bw.write_bit(0); // pps_slice_chroma_qp_offsets_present_flag
    bw.write_bit(0); // weighted_pred_flag
    bw.write_bit(0); // weighted_bipred_flag
    bw.write_bit(0); // transquant_bypass_enabled_flag
    bw.write_bit(0); // tiles_enabled_flag
    bw.write_bit(0); // entropy_coding_sync_enabled_flag
    bw.write_bit(0); // pps_loop_filter_across_slices_enabled_flag
    bw.write_bit(1); // deblocking_filter_control_present_flag
    bw.write_bit(0); // deblocking_filter_override_enabled_flag
    bw.write_bit(1); // pps_deblocking_filter_disabled_flag
    bw.write_bit(0); // pps_scaling_list_data_present_flag
    bw.write_bit(0); // lists_modification_present_flag
    bw.write_ue(0); // log2_parallel_merge_level_minus2
    bw.write_bit(0); // slice_segment_header_extension_present_flag
    bw.write_bit(0); // pps_extension_present_flag
    bw.finish_rbsp()
}

fn build_h265_color_bars_au(width: u32, height: u32) -> Vec<u8> {
    let ctb_w = width.div_ceil(16);
    let ctb_h = height.div_ceil(16);
    let quarter = (ctb_w / 4).max(1);
    let total_ctus = ctb_w * ctb_h;

    const RED: (u8, u8, u8) = (81, 90, 240);
    const GREEN: (u8, u8, u8) = (145, 54, 34);
    const BLUE: (u8, u8, u8) = (41, 240, 110);
    const WHITE: (u8, u8, u8) = (235, 128, 128);

    let mut bw = BitWriter::new();
    // Slice segment header (IDR_W_RADL = 19, I-slice)
    bw.write_bit(1); // first_slice_segment_in_pic_flag
    bw.write_bit(0); // no_output_of_prior_pics_flag
    bw.write_ue(0); // slice_pic_parameter_set_id
    bw.write_ue(2); // slice_type = 2 (I)
    bw.write_se(0); // slice_qp_delta = 0 -> SliceQpY = 26
    // byte_alignment()
    bw.write_bit(1);
    bw.align_zero();

    // CABAC slice segment data: part_mode (initValue=184, QP=26 -> pStateIdx=0, valMPS=1)
    let mut part_mode_state = 0usize;
    let mut cabac = HevcCabacEncoder::new(&mut bw);
    for idx in 0..total_ctus {
        let ctb_x = idx % ctb_w;
        let (y, u, v) = if ctb_x < quarter {
            RED
        } else if ctb_x < quarter * 2 {
            GREEN
        } else if ctb_x < quarter * 3 {
            BLUE
        } else {
            WHITE
        };

        cabac.encode_bin_mps_only(&mut part_mode_state); // part_mode = PART_2Nx2N (1)
        cabac.encode_terminate(1, true); // pcm_flag = 1 + alignment_bit_equal_to_one + align_zero
        cabac.bw.write_bytes_aligned(&[y; 256]);
        cabac.bw.write_bytes_aligned(&[u; 64]);
        cabac.bw.write_bytes_aligned(&[v; 64]);
        cabac.reset_engine();

        let is_last = idx + 1 == total_ctus;
        cabac.encode_terminate(if is_last { 1 } else { 0 }, true); // end_of_slice_segment_flag
    }
    let slice_rbsp = bw.bytes;

    let mut au = Vec::with_capacity((total_ctus * 392) as usize);
    push_hevc_nalu(&mut au, 32, &encode_hevc_vps());
    push_hevc_nalu(&mut au, 33, &encode_hevc_sps(width, height));
    push_hevc_nalu(&mut au, 34, &encode_hevc_pps());
    push_hevc_nalu(&mut au, 19, &slice_rbsp);
    au
}

#[test]
fn probe_and_decode_h265_if_available() {
    match MftDecoder::new(VideoCodec::H265, DecoderConfig::default()) {
        Ok(mut dec) => {
            assert_eq!(dec.codec(), VideoCodec::H265);
            assert_eq!(
                dec.dimensions(),
                None,
                "dimensions should be None before decoding real stream SPS"
            );
            println!("H.265 default backend available: {:?}", dec.backend());

            let width = 640u32;
            let height = 360u32; // Coded 640x368 cropped via HEVC conformance_window_flag = 1!
            let au = build_h265_color_bars_au(width, height);
            let mut frames = Vec::new();
            for i in 0..6i64 {
                dec.decode_access_unit(&au, i * 333_333, true, &mut frames)
                    .expect("H.265 decode_access_unit failed");
            }
            dec.drain(&mut frames).expect("H.265 drain failed");
            println!(
                "H.265 HW decoded {}/6 frames, final backend={:?}, dimensions={:?}",
                frames.len(),
                dec.backend(),
                dec.dimensions()
            );
            assert_eq!(dec.dimensions(), Some((width, height)));
            assert!(
                frames.len() >= 5,
                "expected >= 5 H.265 decoded frames, got {}",
                frames.len()
            );
            for f in &frames {
                verify_color_bars_frame(f, width, height);
            }
            dec.flush().expect("H.265 flush failed");
        }
        Err(MftError::NotAvailable(msg)) => {
            println!("H.265 MFT not installed on this machine (graceful skip): {msg}");
            return;
        }
        Err(e) => {
            panic!("unexpected H.265 initialization error: {e}");
        }
    }

    // Also verify software mode when H.265 MFT is installed.
    let sw_cfg = DecoderConfig {
        prefer_hardware: false,
        low_latency: true,
    };
    if let Ok(mut sw_dec) = MftDecoder::new(VideoCodec::H265, sw_cfg) {
        println!("H.265 software backend available: {:?}", sw_dec.backend());
        assert!(matches!(sw_dec.backend(), DecoderBackend::Software(_)));
        let width = 320u32;
        let height = 192u32;
        let au = build_h265_color_bars_au(width, height);
        let mut frames = Vec::new();
        for i in 0..4i64 {
            sw_dec
                .decode_access_unit(&au, i * 333_333, true, &mut frames)
                .expect("H.265 SW decode_access_unit failed");
        }
        sw_dec.drain(&mut frames).expect("H.265 SW drain failed");
        println!(
            "H.265 SW decoded {}/4 frames, dimensions={:?}",
            frames.len(),
            sw_dec.dimensions()
        );
        assert!(frames.len() >= 3);
        for f in &frames {
            verify_color_bars_frame(f, width, height);
        }
    }
}
