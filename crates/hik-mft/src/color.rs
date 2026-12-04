//! Fast, accurate integer YUV/BGRA to RGBA8 conversion with stride and display-aperture cropping.

use crate::MftError;

/// Display aperture crop rectangle inside a coded video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl CropRect {
    /// Full-frame crop rectangle `(0, 0, width, height)`.
    #[inline]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    /// Clamps this rectangle so it fits within `coded_width x coded_height`.
    pub fn clamp(self, coded_width: u32, coded_height: u32) -> Self {
        let x = self.x.min(coded_width);
        let y = self.y.min(coded_height);
        let max_w = coded_width.saturating_sub(x);
        let max_h = coded_height.saturating_sub(y);
        let width = if self.width == 0 {
            max_w
        } else {
            self.width.min(max_w)
        };
        let height = if self.height == 0 {
            max_h
        } else {
            self.height.min(max_h)
        };
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Color primaries / YCbCr matrix for limited-range video to full-range sRGB conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMatrix {
    /// ITU-R BT.601 (SD streams, e.g. sub-streams < 720p).
    Bt601,
    /// ITU-R BT.709 (HD streams >= 720p).
    Bt709,
}

impl ColorMatrix {
    /// Picks BT.709 for HD (>= 1280x720) and BT.601 for SD.
    #[inline]
    pub const fn for_resolution(width: u32, height: u32) -> Self {
        if width >= 1280 || height >= 720 {
            Self::Bt709
        } else {
            Self::Bt601
        }
    }

    /// Fixed-point 16-bit (scale = 65536) coefficients for limited-range YCbCr -> RGB.
    ///
    /// Returns `(y_coeff, rv_coeff, gu_coeff, gv_coeff, bu_coeff)` where:
    /// - `R = (y_coeff * (Y - 16) + rv_coeff * (V - 128) + 32768) >> 16`
    /// - `G = (y_coeff * (Y - 16) - gu_coeff * (U - 128) - gv_coeff * (V - 128) + 32768) >> 16`
    /// - `B = (y_coeff * (Y - 16) + bu_coeff * (U - 128) + 32768) >> 16`
    #[inline]
    const fn coeffs(self) -> (i32, i32, i32, i32, i32) {
        match self {
            // Limited-range BT.601:
            // Y: 255/219 = 1.16438356 -> 76309
            // RV: 1.59602679 -> 104597
            // GU: 0.39176229 -> 25675
            // GV: 0.81296765 -> 53279
            // BU: 2.01723214 -> 132201
            Self::Bt601 => (76309, 104597, 25675, 53279, 132201),
            // Limited-range BT.709:
            // Y: 255/219 = 1.16438356 -> 76309
            // RV: 1.79274107 -> 117489
            // GU: 0.21324861 -> 13975
            // GV: 0.53290933 -> 34925
            // BU: 2.11240179 -> 138438
            Self::Bt709 => (76309, 117489, 13975, 34925, 138438),
        }
    }
}

#[inline(always)]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn row_offset(row: usize, plane_height: usize, stride: isize) -> usize {
    if stride >= 0 {
        row * (stride as usize)
    } else {
        let abs_stride = stride.unsigned_abs();
        (plane_height - 1 - row) * abs_stride
    }
}

/// Converts an NV12 frame (separate Y and interleaved UV planes) into RGBA8,
/// applying display-aperture cropping and BT.601/BT.709 color conversion.
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_rgba(
    y_plane: &[u8],
    y_stride: isize,
    uv_plane: &[u8],
    uv_stride: isize,
    coded_width: u32,
    coded_height: u32,
    crop: CropRect,
    matrix: ColorMatrix,
    dst: &mut Vec<u8>,
) -> Result<(), MftError> {
    let crop = crop.clamp(coded_width, coded_height);
    if crop.width == 0 || crop.height == 0 {
        return Err(MftError::InvalidInput("empty NV12 crop rectangle".into()));
    }
    if y_stride == 0 || uv_stride == 0 {
        return Err(MftError::InvalidInput("zero NV12 stride".into()));
    }

    let y_abs_stride = y_stride.unsigned_abs();
    let uv_abs_stride = uv_stride.unsigned_abs();
    let coded_h = coded_height as usize;
    let uv_h = coded_h.div_ceil(2);
    let crop_x = crop.x as usize;
    let crop_y = crop.y as usize;
    let crop_w = crop.width as usize;
    let crop_h = crop.height as usize;

    // Validate minimum plane lengths up front so inner loops stay bounds-safe.
    let min_y_row_end = crop_x + crop_w;
    let min_uv_row_end = ((crop_x + crop_w).div_ceil(2)) * 2;
    if y_abs_stride < min_y_row_end {
        return Err(MftError::InvalidInput(format!(
            "NV12 Y stride {} smaller than required width {}",
            y_abs_stride, min_y_row_end
        )));
    }
    if uv_abs_stride < min_uv_row_end {
        return Err(MftError::InvalidInput(format!(
            "NV12 UV stride {} smaller than required width {}",
            uv_abs_stride, min_uv_row_end
        )));
    }

    let max_y_row = crop_y + crop_h - 1;
    let last_y_start = if y_stride >= 0 {
        row_offset(max_y_row, coded_h, y_stride)
    } else {
        row_offset(0, coded_h, y_stride)
    };
    if last_y_start + min_y_row_end > y_plane.len() {
        return Err(MftError::InvalidInput(format!(
            "NV12 Y plane too small: len={}, need={}",
            y_plane.len(),
            last_y_start + min_y_row_end
        )));
    }

    let max_uv_row = (crop_y + crop_h - 1) / 2;
    if max_uv_row >= uv_h {
        return Err(MftError::InvalidInput(
            "NV12 crop exceeds UV plane height".into(),
        ));
    }
    let last_uv_start = if uv_stride >= 0 {
        row_offset(max_uv_row, uv_h, uv_stride)
    } else {
        row_offset(0, uv_h, uv_stride)
    };
    if last_uv_start + min_uv_row_end > uv_plane.len() {
        return Err(MftError::InvalidInput(format!(
            "NV12 UV plane too small: len={}, need={}",
            uv_plane.len(),
            last_uv_start + min_uv_row_end
        )));
    }

    let out_len = crop_w * crop_h * 4;
    // Avoid zero-filling 12 MB+ RGBA buffers before overwriting every byte.
    dst.clear();
    dst.reserve(out_len);
    let dst_ptr = dst.as_mut_ptr();

    let (y_c, rv_c, gu_c, gv_c, bu_c) = matrix.coeffs();

    for dy in 0..crop_h {
        let sy = crop_y + dy;
        let y_off = row_offset(sy, coded_h, y_stride);
        let uv_off = row_offset(sy >> 1, uv_h, uv_stride);

        let y_row = &y_plane[y_off + crop_x..y_off + crop_x + crop_w];
        let uv_row = &uv_plane[uv_off..uv_off + min_uv_row_end];
        let out_row_ptr = unsafe { dst_ptr.add(dy * crop_w * 4) };

        let mut dx = 0usize;

        // If crop_x is odd, align the paired 2-pixel / 8-pixel loops with a single pixel first.
        if (crop_x & 1) == 1 && dx < crop_w {
            let uv_idx = (crop_x >> 1) * 2;
            let u = uv_row[uv_idx] as i32 - 128;
            let v = uv_row[uv_idx + 1] as i32 - 128;
            let y0 = y_c * (y_row[0] as i32 - 16) + 32768;
            unsafe {
                *out_row_ptr = clamp_u8((y0 + rv_c * v) >> 16);
                *out_row_ptr.add(1) = clamp_u8((y0 - gu_c * u - gv_c * v) >> 16);
                *out_row_ptr.add(2) = clamp_u8((y0 + bu_c * u) >> 16);
                *out_row_ptr.add(3) = 255;
            }
            dx = 1;
        }

        // Fast x86_64 SSE2 SIMD path: converts 8 pixels (32 RGBA bytes) per iteration
        // using Q13 `_mm_mulhi_epi16` fixed-point math (zero overflow, exact black/white).
        #[cfg(target_arch = "x86_64")]
        if dx + 8 <= crop_w {
            let simd_pixels = ((crop_w - dx) / 8) * 8;
            unsafe {
                nv12_row_sse2(
                    y_row.as_ptr().add(dx),
                    uv_row.as_ptr().add(((crop_x + dx) >> 1) * 2),
                    out_row_ptr.add(dx * 4),
                    simd_pixels,
                    matrix,
                );
            }
            dx += simd_pixels;
        }

        // Scalar 2-pixel tail loop sharing one chroma sample per horizontal pair.
        while dx + 1 < crop_w {
            let sx = crop_x + dx;
            let uv_idx = (sx >> 1) * 2;
            let u = uv_row[uv_idx] as i32 - 128;
            let v = uv_row[uv_idx + 1] as i32 - 128;

            let r_delta = rv_c * v;
            let g_delta = -gu_c * u - gv_c * v;
            let b_delta = bu_c * u;

            let y0 = y_c * (y_row[dx] as i32 - 16) + 32768;
            let y1 = y_c * (y_row[dx + 1] as i32 - 16) + 32768;

            let o = dx * 4;
            unsafe {
                *out_row_ptr.add(o) = clamp_u8((y0 + r_delta) >> 16);
                *out_row_ptr.add(o + 1) = clamp_u8((y0 + g_delta) >> 16);
                *out_row_ptr.add(o + 2) = clamp_u8((y0 + b_delta) >> 16);
                *out_row_ptr.add(o + 3) = 255;

                *out_row_ptr.add(o + 4) = clamp_u8((y1 + r_delta) >> 16);
                *out_row_ptr.add(o + 5) = clamp_u8((y1 + g_delta) >> 16);
                *out_row_ptr.add(o + 6) = clamp_u8((y1 + b_delta) >> 16);
                *out_row_ptr.add(o + 7) = 255;
            }

            dx += 2;
        }

        // Trailing odd pixel.
        if dx < crop_w {
            let sx = crop_x + dx;
            let uv_idx = (sx >> 1) * 2;
            let u = uv_row[uv_idx] as i32 - 128;
            let v = uv_row[uv_idx + 1] as i32 - 128;
            let y0 = y_c * (y_row[dx] as i32 - 16) + 32768;
            let o = dx * 4;
            unsafe {
                *out_row_ptr.add(o) = clamp_u8((y0 + rv_c * v) >> 16);
                *out_row_ptr.add(o + 1) = clamp_u8((y0 - gu_c * u - gv_c * v) >> 16);
                *out_row_ptr.add(o + 2) = clamp_u8((y0 + bu_c * u) >> 16);
                *out_row_ptr.add(o + 3) = 255;
            }
        }
    }

    // SAFETY: every byte in `0..out_len` (`crop_h` rows * `crop_w * 4` bytes) has been written.
    unsafe {
        dst.set_len(out_len);
    }

    Ok(())
}

/// SSE2 8-pixel-per-iteration NV12 -> RGBA8 row converter (`count` must be a multiple of 8
/// and `y_ptr` / `uv_ptr` / `out_ptr` must be valid for `count` / `count` / `count * 4` bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn nv12_row_sse2(
    mut y_ptr: *const u8,
    mut uv_ptr: *const u8,
    mut out_ptr: *mut u8,
    count: usize,
    matrix: ColorMatrix,
) {
    use std::arch::x86_64::*;

    let (k_y_s, k_rv_s, k_gu_s, k_gv_s, k_bu_s): (i16, i16, i16, i16, i16) = match matrix {
        ColorMatrix::Bt601 => (9539, 13075, 3209, 6660, 16525),
        ColorMatrix::Bt709 => (9539, 14686, 1747, 4366, 17305),
    };

    let zero = _mm_setzero_si128();
    let c16 = _mm_set1_epi16(16);
    let c128 = _mm_set1_epi16(128);
    let c8 = _mm_set1_epi16(8);
    let mask_lo16 = _mm_set1_epi32(0x0000_FFFF);
    let alpha_ff = _mm_set1_epi8(-1i8);

    let k_y = _mm_set1_epi16(k_y_s);
    let k_rv = _mm_set1_epi16(k_rv_s);
    let k_gu = _mm_set1_epi16(k_gu_s);
    let k_gv = _mm_set1_epi16(k_gv_s);
    let k_bu = _mm_set1_epi16(k_bu_s);

    let mut remaining = count;
    while remaining >= 8 {
        let y_u8 = _mm_loadl_epi64(y_ptr as *const __m128i);
        let uv_u8 = _mm_loadl_epi64(uv_ptr as *const __m128i);

        let y16 = _mm_unpacklo_epi8(y_u8, zero);
        let uv16 = _mm_unpacklo_epi8(uv_u8, zero);

        // Duplicate interleaved [U0, V0, U1, V1, U2, V2, U3, V3] ->
        // u_dup = [U0, U0, U1, U1, U2, U2, U3, U3], v_dup = [V0, V0, V1, V1, V2, V2, V3, V3]
        let u_lo = _mm_and_si128(uv16, mask_lo16);
        let u_dup = _mm_or_si128(u_lo, _mm_slli_epi32(u_lo, 16));
        let v_lo = _mm_srli_epi32(uv16, 16);
        let v_dup = _mm_or_si128(v_lo, _mm_slli_epi32(v_lo, 16));

        let y_s = _mm_slli_epi16(_mm_sub_epi16(y16, c16), 7);
        let u_s = _mm_slli_epi16(_mm_sub_epi16(u_dup, c128), 7);
        let v_s = _mm_slli_epi16(_mm_sub_epi16(v_dup, c128), 7);

        let y_t = _mm_add_epi16(_mm_mulhi_epi16(y_s, k_y), c8);
        let r = _mm_srai_epi16(_mm_add_epi16(y_t, _mm_mulhi_epi16(v_s, k_rv)), 4);
        let g = _mm_srai_epi16(
            _mm_sub_epi16(
                _mm_sub_epi16(y_t, _mm_mulhi_epi16(u_s, k_gu)),
                _mm_mulhi_epi16(v_s, k_gv),
            ),
            4,
        );
        let b = _mm_srai_epi16(_mm_add_epi16(y_t, _mm_mulhi_epi16(u_s, k_bu)), 4);

        let r8 = _mm_packus_epi16(r, r);
        let g8 = _mm_packus_epi16(g, g);
        let b8 = _mm_packus_epi16(b, b);

        let rg = _mm_unpacklo_epi8(r8, g8);
        let ba = _mm_unpacklo_epi8(b8, alpha_ff);

        let rgba0 = _mm_unpacklo_epi16(rg, ba);
        let rgba1 = _mm_unpackhi_epi16(rg, ba);

        _mm_storeu_si128(out_ptr as *mut __m128i, rgba0);
        _mm_storeu_si128(out_ptr.add(16) as *mut __m128i, rgba1);

        y_ptr = y_ptr.add(8);
        uv_ptr = uv_ptr.add(8);
        out_ptr = out_ptr.add(32);
        remaining -= 8;
    }
}

/// Converts a planar 4:2:0 IYUV (I420) frame into RGBA8.
///
/// For YV12, pass the V plane as `u_plane` and the U plane as `v_plane` (Wait: YV12 has V first
/// then U, so pass the actual U plane as `u_plane` and actual V plane as `v_plane`).
#[allow(clippy::too_many_arguments)]
pub fn iyuv_to_rgba(
    y_plane: &[u8],
    y_stride: isize,
    u_plane: &[u8],
    u_stride: isize,
    v_plane: &[u8],
    v_stride: isize,
    coded_width: u32,
    coded_height: u32,
    crop: CropRect,
    matrix: ColorMatrix,
    dst: &mut Vec<u8>,
) -> Result<(), MftError> {
    let crop = crop.clamp(coded_width, coded_height);
    if crop.width == 0 || crop.height == 0 {
        return Err(MftError::InvalidInput("empty IYUV crop rectangle".into()));
    }
    if y_stride == 0 || u_stride == 0 || v_stride == 0 {
        return Err(MftError::InvalidInput("zero IYUV stride".into()));
    }

    let y_abs_stride = y_stride.unsigned_abs();
    let u_abs_stride = u_stride.unsigned_abs();
    let v_abs_stride = v_stride.unsigned_abs();
    let coded_h = coded_height as usize;
    let uv_h = coded_h.div_ceil(2);
    let crop_x = crop.x as usize;
    let crop_y = crop.y as usize;
    let crop_w = crop.width as usize;
    let crop_h = crop.height as usize;

    let min_y_row_end = crop_x + crop_w;
    let min_uv_row_end = (crop_x + crop_w).div_ceil(2);
    if y_abs_stride < min_y_row_end
        || u_abs_stride < min_uv_row_end
        || v_abs_stride < min_uv_row_end
    {
        return Err(MftError::InvalidInput(
            "IYUV stride smaller than cropped frame dimensions".into(),
        ));
    }

    let max_y_row = crop_y + crop_h - 1;
    let last_y_start = if y_stride >= 0 {
        row_offset(max_y_row, coded_h, y_stride)
    } else {
        row_offset(0, coded_h, y_stride)
    };
    if last_y_start + min_y_row_end > y_plane.len() {
        return Err(MftError::InvalidInput("IYUV Y plane too small".into()));
    }

    let max_uv_row = (crop_y + crop_h - 1) / 2;
    if max_uv_row >= uv_h {
        return Err(MftError::InvalidInput(
            "IYUV crop exceeds chroma plane height".into(),
        ));
    }
    let last_u_start = if u_stride >= 0 {
        row_offset(max_uv_row, uv_h, u_stride)
    } else {
        row_offset(0, uv_h, u_stride)
    };
    let last_v_start = if v_stride >= 0 {
        row_offset(max_uv_row, uv_h, v_stride)
    } else {
        row_offset(0, uv_h, v_stride)
    };
    if last_u_start + min_uv_row_end > u_plane.len()
        || last_v_start + min_uv_row_end > v_plane.len()
    {
        return Err(MftError::InvalidInput(
            "IYUV U/V plane too small".into(),
        ));
    }

    let out_len = crop_w * crop_h * 4;
    dst.resize(out_len, 0);

    let (y_c, rv_c, gu_c, gv_c, bu_c) = matrix.coeffs();

    for dy in 0..crop_h {
        let sy = crop_y + dy;
        let y_off = row_offset(sy, coded_h, y_stride);
        let u_off = row_offset(sy >> 1, uv_h, u_stride);
        let v_off = row_offset(sy >> 1, uv_h, v_stride);

        let y_row = &y_plane[y_off + crop_x..y_off + crop_x + crop_w];
        let u_row = &u_plane[u_off..u_off + min_uv_row_end];
        let v_row = &v_plane[v_off..v_off + min_uv_row_end];
        let out_row = &mut dst[dy * crop_w * 4..(dy + 1) * crop_w * 4];

        let mut dx = 0usize;

        if (crop_x & 1) == 1 && dx < crop_w {
            let uv_idx = crop_x >> 1;
            let u = u_row[uv_idx] as i32 - 128;
            let v = v_row[uv_idx] as i32 - 128;
            let y0 = y_c * (y_row[0] as i32 - 16) + 32768;
            out_row[0] = clamp_u8((y0 + rv_c * v) >> 16);
            out_row[1] = clamp_u8((y0 - gu_c * u - gv_c * v) >> 16);
            out_row[2] = clamp_u8((y0 + bu_c * u) >> 16);
            out_row[3] = 255;
            dx = 1;
        }

        while dx + 1 < crop_w {
            let uv_idx = (crop_x + dx) >> 1;
            let u = u_row[uv_idx] as i32 - 128;
            let v = v_row[uv_idx] as i32 - 128;

            let r_delta = rv_c * v;
            let g_delta = -gu_c * u - gv_c * v;
            let b_delta = bu_c * u;

            let y0 = y_c * (y_row[dx] as i32 - 16) + 32768;
            let y1 = y_c * (y_row[dx + 1] as i32 - 16) + 32768;

            let o = dx * 4;
            out_row[o] = clamp_u8((y0 + r_delta) >> 16);
            out_row[o + 1] = clamp_u8((y0 + g_delta) >> 16);
            out_row[o + 2] = clamp_u8((y0 + b_delta) >> 16);
            out_row[o + 3] = 255;

            out_row[o + 4] = clamp_u8((y1 + r_delta) >> 16);
            out_row[o + 5] = clamp_u8((y1 + g_delta) >> 16);
            out_row[o + 6] = clamp_u8((y1 + b_delta) >> 16);
            out_row[o + 7] = 255;

            dx += 2;
        }

        if dx < crop_w {
            let uv_idx = (crop_x + dx) >> 1;
            let u = u_row[uv_idx] as i32 - 128;
            let v = v_row[uv_idx] as i32 - 128;
            let y0 = y_c * (y_row[dx] as i32 - 16) + 32768;
            let o = dx * 4;
            out_row[o] = clamp_u8((y0 + rv_c * v) >> 16);
            out_row[o + 1] = clamp_u8((y0 - gu_c * u - gv_c * v) >> 16);
            out_row[o + 2] = clamp_u8((y0 + bu_c * u) >> 16);
            out_row[o + 3] = 255;
        }
    }

    Ok(())
}

/// Converts a BGRA/BGRX (`MFVideoFormat_RGB32` / `DXGI_FORMAT_B8G8R8A8_UNORM`) frame into RGBA8,
/// supporting both positive (top-down) and negative (bottom-up) strides and display-aperture crop.
pub fn bgra_to_rgba(
    src: &[u8],
    src_stride: isize,
    coded_width: u32,
    coded_height: u32,
    crop: CropRect,
    dst: &mut Vec<u8>,
) -> Result<(), MftError> {
    let crop = crop.clamp(coded_width, coded_height);
    if crop.width == 0 || crop.height == 0 {
        return Err(MftError::InvalidInput("empty BGRA crop rectangle".into()));
    }
    if src_stride == 0 {
        return Err(MftError::InvalidInput("zero BGRA stride".into()));
    }

    let abs_stride = src_stride.unsigned_abs();
    let coded_h = coded_height as usize;
    let crop_x = crop.x as usize;
    let crop_y = crop.y as usize;
    let crop_w = crop.width as usize;
    let crop_h = crop.height as usize;

    let min_row_bytes = (crop_x + crop_w) * 4;
    if abs_stride < min_row_bytes {
        return Err(MftError::InvalidInput(format!(
            "BGRA stride {} smaller than required bytes {}",
            abs_stride, min_row_bytes
        )));
    }

    let max_row = crop_y + crop_h - 1;
    let last_start = if src_stride >= 0 {
        row_offset(max_row, coded_h, src_stride)
    } else {
        row_offset(0, coded_h, src_stride)
    };
    if last_start + min_row_bytes > src.len() {
        return Err(MftError::InvalidInput("BGRA buffer too small".into()));
    }

    dst.resize(crop_w * crop_h * 4, 0);

    for dy in 0..crop_h {
        let sy = crop_y + dy;
        let off = row_offset(sy, coded_h, src_stride) + crop_x * 4;
        let src_row = &src[off..off + crop_w * 4];
        let out_row = &mut dst[dy * crop_w * 4..(dy + 1) * crop_w * 4];

        for (s, d) in src_row.chunks_exact(4).zip(out_row.chunks_exact_mut(4)) {
            d[0] = s[2]; // R
            d[1] = s[1]; // G
            d[2] = s[0]; // B
            d[3] = 255; // Opaque alpha (RGB32/BGRX X byte is undefined)
        }
    }

    Ok(())
}

/// Copies and crops an RGBA8 (`DXGI_FORMAT_R8G8B8A8_UNORM`) surface into a tightly packed RGBA8 buffer.
#[allow(dead_code)]
pub fn rgba_copy_crop(
    src: &[u8],
    src_stride: isize,
    coded_width: u32,
    coded_height: u32,
    crop: CropRect,
    dst: &mut Vec<u8>,
) -> Result<(), MftError> {
    let crop = crop.clamp(coded_width, coded_height);
    if crop.width == 0 || crop.height == 0 {
        return Err(MftError::InvalidInput("empty RGBA crop rectangle".into()));
    }
    if src_stride == 0 {
        return Err(MftError::InvalidInput("zero RGBA stride".into()));
    }

    let abs_stride = src_stride.unsigned_abs();
    let coded_h = coded_height as usize;
    let crop_x = crop.x as usize;
    let crop_y = crop.y as usize;
    let crop_w = crop.width as usize;
    let crop_h = crop.height as usize;

    let min_row_bytes = (crop_x + crop_w) * 4;
    if abs_stride < min_row_bytes {
        return Err(MftError::InvalidInput(
            "RGBA stride smaller than required width".into(),
        ));
    }

    let max_row = crop_y + crop_h - 1;
    let last_start = if src_stride >= 0 {
        row_offset(max_row, coded_h, src_stride)
    } else {
        row_offset(0, coded_h, src_stride)
    };
    if last_start + min_row_bytes > src.len() {
        return Err(MftError::InvalidInput("RGBA buffer too small".into()));
    }

    dst.resize(crop_w * crop_h * 4, 0);

    for dy in 0..crop_h {
        let sy = crop_y + dy;
        let off = row_offset(sy, coded_h, src_stride) + crop_x * 4;
        let src_row = &src[off..off + crop_w * 4];
        let out_row = &mut dst[dy * crop_w * 4..(dy + 1) * crop_w * 4];
        out_row.copy_from_slice(src_row);
        for px in out_row.chunks_exact_mut(4) {
            px[3] = 255;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rgba_near(actual: &[u8], expected: [u8; 4], tol: u8, label: &str) {
        assert_eq!(actual[3], expected[3], "{label}: alpha mismatch");
        for c in 0..3 {
            let diff = actual[c].abs_diff(expected[c]);
            assert!(
                diff <= tol,
                "{label}: channel {c} actual={} expected={} (tol={tol})",
                actual[c],
                expected[c]
            );
        }
    }

    fn make_solid_nv12(
        w: usize,
        h: usize,
        y_stride: usize,
        uv_stride: usize,
        y: u8,
        u: u8,
        v: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut y_plane = vec![0xAA; y_stride * h];
        for row in 0..h {
            for col in 0..w {
                y_plane[row * y_stride + col] = y;
            }
        }
        let uv_h = h.div_ceil(2);
        let mut uv_plane = vec![0x55; uv_stride * uv_h];
        for row in 0..uv_h {
            for col in 0..w.div_ceil(2) {
                uv_plane[row * uv_stride + col * 2] = u;
                uv_plane[row * uv_stride + col * 2 + 1] = v;
            }
        }
        (y_plane, uv_plane)
    }

    #[test]
    fn nv12_bt601_primaries_exact() {
        // Standard limited-range BT.601 YCbCr values:
        // Black: (16, 128, 128) -> (0, 0, 0)
        // White: (235, 128, 128) -> (255, 255, 255)
        // Red:   (81, 90, 240)   -> (255, 0, 0)
        // Green: (145, 54, 34)   -> (0, 255, 0)
        // Blue:  (41, 240, 110)  -> (0, 0, 255)
        let cases = [
            ("black", (16, 128, 128), [0, 0, 0, 255], 0),
            ("white", (235, 128, 128), [255, 255, 255, 255], 0),
            ("red", (81, 90, 240), [255, 0, 0, 255], 2),
            ("green", (145, 54, 34), [0, 255, 0, 255], 2),
            ("blue", (41, 240, 110), [0, 0, 255, 255], 2),
        ];

        let mut dst = Vec::new();
        for (name, (y, u, v), expected, tol) in cases {
            let (yp, uvp) = make_solid_nv12(4, 4, 8, 8, y, u, v);
            nv12_to_rgba(
                &yp,
                8,
                &uvp,
                8,
                4,
                4,
                CropRect::full(4, 4),
                ColorMatrix::Bt601,
                &mut dst,
            )
            .unwrap();
            assert_eq!(dst.len(), 4 * 4 * 4);
            for px in dst.chunks_exact(4) {
                assert_rgba_near(px, expected, tol, name);
            }
        }
    }

    #[test]
    fn nv12_bt709_primaries_exact() {
        // Standard limited-range BT.709 YCbCr values:
        // Black: (16, 128, 128)  -> (0, 0, 0)
        // White: (235, 128, 128) -> (255, 255, 255)
        // Red:   (63, 102, 240)  -> (255, 0, 0)
        // Green: (173, 42, 26)   -> (0, 255, 0)
        // Blue:  (32, 240, 118)  -> (0, 0, 255)
        let cases = [
            ("bt709-black", (16, 128, 128), [0, 0, 0, 255], 0),
            ("bt709-white", (235, 128, 128), [255, 255, 255, 255], 0),
            ("bt709-red", (63, 102, 240), [255, 0, 0, 255], 2),
            ("bt709-green", (173, 42, 26), [0, 255, 0, 255], 2),
            ("bt709-blue", (32, 240, 118), [0, 0, 255, 255], 2),
        ];

        let mut dst = Vec::new();
        for (name, (y, u, v), expected, tol) in cases {
            let (yp, uvp) = make_solid_nv12(4, 4, 16, 16, y, u, v);
            nv12_to_rgba(
                &yp,
                16,
                &uvp,
                16,
                4,
                4,
                CropRect::full(4, 4),
                ColorMatrix::Bt709,
                &mut dst,
            )
            .unwrap();
            for px in dst.chunks_exact(4) {
                assert_rgba_near(px, expected, tol, name);
            }
        }
    }

    #[test]
    fn nv12_padded_stride_and_aperture_crop() {
        // Coded 16x16 with stride 24; fill outer border with black (Y=16) and
        // inner aperture (x=3, y=2, w=9, h=10) with white (Y=235, U=128, V=128).
        let coded_w = 16usize;
        let coded_h = 16usize;
        let y_stride = 24usize;
        let uv_stride = 24usize;

        let mut y_plane = vec![16u8; y_stride * coded_h];
        let uv_plane = vec![128u8; uv_stride * (coded_h / 2)];

        for row in 2..12 {
            for col in 3..12 {
                y_plane[row * y_stride + col] = 235;
            }
        }

        let mut dst = Vec::new();
        nv12_to_rgba(
            &y_plane,
            y_stride as isize,
            &uv_plane,
            uv_stride as isize,
            coded_w as u32,
            coded_h as u32,
            CropRect {
                x: 3,
                y: 2,
                width: 9,
                height: 10,
            },
            ColorMatrix::Bt601,
            &mut dst,
        )
        .unwrap();

        assert_eq!(dst.len(), 9 * 10 * 4);
        for px in dst.chunks_exact(4) {
            assert_eq!(px, &[255, 255, 255, 255]);
        }
    }

    #[test]
    fn nv12_wide_simd_primaries_and_extremes() {
        // Width 34 exercises 4 full 8-pixel SSE2 blocks + 2-pixel scalar tail,
        // plus extreme (Y=255, U=255, V=255) and (Y=0, U=0, V=0) to prove zero i16 wrap.
        let cases = [
            ("bt601-black", ColorMatrix::Bt601, (16, 128, 128), [0, 0, 0, 255], 0),
            ("bt601-white", ColorMatrix::Bt601, (235, 128, 128), [255, 255, 255, 255], 0),
            ("bt601-red", ColorMatrix::Bt601, (81, 90, 240), [255, 0, 0, 255], 2),
            ("bt601-green", ColorMatrix::Bt601, (145, 54, 34), [0, 255, 0, 255], 2),
            ("bt601-blue", ColorMatrix::Bt601, (41, 240, 110), [0, 0, 255, 255], 2),
            ("bt709-black", ColorMatrix::Bt709, (16, 128, 128), [0, 0, 0, 255], 0),
            ("bt709-white", ColorMatrix::Bt709, (235, 128, 128), [255, 255, 255, 255], 0),
            ("bt709-red", ColorMatrix::Bt709, (63, 102, 240), [255, 0, 0, 255], 2),
            ("bt709-green", ColorMatrix::Bt709, (173, 42, 26), [0, 255, 0, 255], 2),
            ("bt709-blue", ColorMatrix::Bt709, (32, 240, 118), [0, 0, 255, 255], 2),
            ("extreme-max", ColorMatrix::Bt709, (255, 255, 255), [255, 180, 255, 255], 30),
            ("extreme-min", ColorMatrix::Bt709, (0, 0, 0), [0, 74, 0, 255], 30),
        ];
        let mut dst = Vec::new();
        for (name, matrix, (y, u, v), expected, tol) in cases {
            let (yp, uvp) = make_solid_nv12(34, 4, 48, 48, y, u, v);
            nv12_to_rgba(&yp, 48, &uvp, 48, 34, 4, CropRect::full(34, 4), matrix, &mut dst).unwrap();
            assert_eq!(dst.len(), 34 * 4 * 4);
            for px in dst.chunks_exact(4) {
                assert_rgba_near(px, expected, tol, name);
            }
        }
    }

    #[test]
    fn iyuv_primaries_and_crop() {
        // 8x8 coded, crop to 6x4 at (1, 2) with odd crop_x and padded strides.
        let y_stride = 16usize;
        let uv_stride = 8usize;
        let coded_h = 8usize;

        let mut y_plane = vec![16u8; y_stride * coded_h];
        let u_plane = vec![54u8; uv_stride * (coded_h / 2)];
        let v_plane = vec![34u8; uv_stride * (coded_h / 2)];

        for row in 2..6 {
            for col in 1..7 {
                y_plane[row * y_stride + col] = 145; // BT.601 green
            }
        }

        let mut dst = Vec::new();
        iyuv_to_rgba(
            &y_plane,
            y_stride as isize,
            &u_plane,
            uv_stride as isize,
            &v_plane,
            uv_stride as isize,
            8,
            8,
            CropRect {
                x: 1,
                y: 2,
                width: 6,
                height: 4,
            },
            ColorMatrix::Bt601,
            &mut dst,
        )
        .unwrap();

        assert_eq!(dst.len(), 6 * 4 * 4);
        for px in dst.chunks_exact(4) {
            assert_rgba_near(px, [0, 255, 0, 255], 2, "iyuv-green");
        }
    }

    #[test]
    fn bgra_positive_and_negative_stride() {
        // 2x2 image:
        // Top row (visual row 0):    Red (B=0, G=0, R=255, X=0), Green (B=0, G=255, R=0, X=0)
        // Bottom row (visual row 1): Blue (B=255, G=0, R=0, X=0), White (B=255, G=255, R=255, X=0)
        // Stride = 12 bytes (4 bytes padding per row).
        let top_down: Vec<u8> = vec![
            0, 0, 255, 0, 0, 255, 0, 0, 9, 9, 9, 9, // row 0
            255, 0, 0, 0, 255, 255, 255, 0, 9, 9, 9, 9, // row 1
        ];
        let mut dst = Vec::new();
        bgra_to_rgba(&top_down, 12, 2, 2, CropRect::full(2, 2), &mut dst).unwrap();
        assert_eq!(
            dst,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, // row 0
                0, 0, 255, 255, 255, 255, 255, 255, // row 1
            ]
        );

        // Bottom-up (negative stride = -12): row 1 is stored first in memory, row 0 second.
        let bottom_up: Vec<u8> = vec![
            255, 0, 0, 0, 255, 255, 255, 0, 9, 9, 9, 9, // visual row 1
            0, 0, 255, 0, 0, 255, 0, 0, 9, 9, 9, 9, // visual row 0
        ];
        dst.clear();
        bgra_to_rgba(&bottom_up, -12, 2, 2, CropRect::full(2, 2), &mut dst).unwrap();
        assert_eq!(
            dst,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, // row 0
                0, 0, 255, 255, 255, 255, 255, 255, // row 1
            ]
        );
    }
}
