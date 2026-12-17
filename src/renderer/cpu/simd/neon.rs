//! NEON kernels, 8 pixels per iteration. u16 lanes never overflow:
//! every product is (<=255)*(<=255) <= 65025 and div255's intermediate
//! stays <= 65407.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use core::arch::aarch64::{
  float32x4_t, uint16x8_t, uint32x4_t, uint8x16_t, uint8x8_t, uint8x8x4_t, vabsq_f32, vaddhn_high_u16, vaddhn_u16, vaddq_f32, vaddq_u16, vaddq_u8, vandq_u32, vbslq_u32, vceqq_u16, vcgeq_f32,
  vcltq_f32, vcombine_u64, vcombine_u8, vcreate_u64, vcvtnq_u32_f32, vcvtq_u32_f32, vdup_n_u8, vdupq_n_f32, vdupq_n_u16, vdupq_n_u32, vdupq_n_u8, vfmaq_f32, vget_lane_u64,
  vget_low_u8, vgetq_lane_f32, vgetq_lane_u32, vld1_u8, vld1q_f32, vld1q_u32, vld1q_u8, vld1q_u8_x4, vld4_u8, vmaxq_f32, vmaxq_u16, vmaxvq_u32, vminq_f32, vminq_u16, vminvq_u16, vminvq_u32,
  vmlsl_u8, vmovl_high_u8, vmovl_u8, vmovn_u16, vmovn_u32, vmulq_f32, vmulq_u16, vmull_high_u8, vmull_u8, vnegq_f32, vorrq_u32, vqadd_u8, vqaddq_u8, vqtbl1_u8, vqtbl1q_u8, vqtbl4q_u8,
  vreinterpret_u64_u16, vreinterpret_u8_u64, vreinterpretq_u32_u8, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vrshrn_high_n_u16, vrshrn_n_u16, vrshrq_n_u16, vrsraq_n_u16, vshll_n_u8,
  vshlq_n_u32, vshrn_high_n_u16, vshrn_n_u16, vsqrtq_f32, vst1_u8, vst1q_u32, vst1q_u8, vst4_u8, vsub_u8, vsubq_f32, vsubq_u16, vsubq_u32, vsubq_u8,
};

/// Exact `(n + 127) / 255` on u16 lanes for all `n = a * b` (`0 <= a, b <= 255`).
/// Uses 2 ARM64 rounding-shift instructions (`ursra #8` + `urshr #8`) with zero
/// constant registers; exhaustively verified 0 / 65,536 mismatches.
#[inline]
#[target_feature(enable = "neon")]
fn div255_round(n: uint16x8_t) -> uint16x8_t {
  vrshrq_n_u16::<8>(vrsraq_n_u16::<8>(n, n))
}

/// Exact `(n + 127) / 255` narrowing directly to `u8` (`ursra #8` + `rshrn #8`).
#[inline]
#[target_feature(enable = "neon")]
fn div255_round_u8(n: uint16x8_t) -> uint8x8_t {
  vrshrn_n_u16::<8>(vrsraq_n_u16::<8>(n, n))
}

/// Exact `(n + 127) / 255` narrowing directly into the high 8 lanes of `lo` (`ursra #8` + `rshrn2 #8`).
#[inline]
#[target_feature(enable = "neon")]
fn div255_round_high_u8(lo: uint8x8_t, hi: uint16x8_t) -> uint8x16_t {
  vrshrn_high_n_u16::<8>(lo, vrsraq_n_u16::<8>(hi, hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn alpha_unpack(v: uint8x16_t) -> (uint16x8_t, uint16x8_t) {
  (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v))
}

#[inline]
#[target_feature(enable = "neon")]
fn alpha_pack(lo: uint16x8_t, hi: uint16x8_t) -> uint8x16_t {
  vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn alpha_over16(dst: uint8x16_t, src_lo: uint8x8_t, src_hi: uint8x8_t) -> uint8x16_t {
  let c256 = vdupq_n_u16(256);
  let inv_lo = vsubq_u16(c256, vmovl_u8(src_lo));
  let inv_hi = vsubq_u16(c256, vmovl_u8(src_hi));
  let att_lo = vshrn_n_u16::<8>(vmulq_u16(vmovl_u8(vget_low_u8(dst)), inv_lo));
  let att = vshrn_high_n_u16::<8>(att_lo, vmulq_u16(vmovl_high_u8(dst), inv_hi));
  vqaddq_u8(vcombine_u8(src_lo, src_hi), att)
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_blend_solid_neon(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  let alpha_q = vdupq_n_u8(alpha);
  let alpha_d = vget_low_u8(alpha_q);
  for (dst, coverage) in dst.chunks_exact_mut(16).zip(coverage.chunks_exact(16)) {
    if u128::from_ne_bytes(coverage.try_into().unwrap_or([0; 16])) == 0 {
      continue;
    }
    // SAFETY: `chunks_exact_mut(16)` / `chunks_exact(16)` yield slices of exactly 16 bytes, so each 16-byte `vld1q_u8` stays in bounds (u8 loads have no alignment requirement).
    #[allow(unsafe_code)]
    let (d, c) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(coverage.as_ptr())) };
    let sl = div255_round_u8(vmull_u8(vget_low_u8(c), alpha_d));
    let sh = div255_round_u8(vmull_high_u8(c, alpha_q));
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above; it is a unique `&mut` borrow.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), alpha_over16(d, sl, sh))
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_blend_product_neon(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  for ((dst, lhs), rhs) in dst.chunks_exact_mut(16).zip(lhs.chunks_exact(16)).zip(rhs.chunks_exact(16)) {
    if u128::from_ne_bytes(lhs.try_into().unwrap_or([0; 16])) == 0 || u128::from_ne_bytes(rhs.try_into().unwrap_or([0; 16])) == 0 {
      continue;
    }
    // SAFETY: all three slices come from `chunks_exact{_mut}(16)` and hold exactly 16 bytes each.
    #[allow(unsafe_code)]
    let (d, l, r) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(lhs.as_ptr()), vld1q_u8(rhs.as_ptr())) };
    let sl = div255_round_u8(vmull_u8(vget_low_u8(l), vget_low_u8(r)));
    let sh = div255_round_u8(vmull_high_u8(l, r));
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above; it is a unique `&mut` borrow.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), alpha_over16(d, sl, sh))
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_blend_uniform_neon(dst: &mut [u8], source: u8) {
  if source == 0 {
    return;
  }
  let s = vdupq_n_u8(source);
  let inv8 = vdupq_n_u8((256 - u16::from(source)) as u8);
  let inv8_lo = vget_low_u8(inv8);
  for dst in dst.chunks_exact_mut(16) {
    // SAFETY: `dst` comes from `chunks_exact_mut(16)` and holds exactly 16 bytes.
    #[allow(unsafe_code)]
    let d = unsafe { vld1q_u8(dst.as_ptr()) };
    let att_lo = vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d), inv8_lo));
    let att = vshrn_high_n_u16::<8>(att_lo, vmull_high_u8(d, inv8));
    // SAFETY: same 16-byte exact chunk as the load above.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), vqaddq_u8(s, att))
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_composite_over_neon(dst: &mut [u8], src: &[u8], opacity: u8) {
  let op_q = vdupq_n_u8(opacity);
  let op_d = vget_low_u8(op_q);
  for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
    if u128::from_ne_bytes(src.try_into().unwrap_or([0; 16])) == 0 {
      continue;
    }
    // SAFETY: both slices come from `chunks_exact{_mut}(16)` and hold exactly 16 bytes each.
    #[allow(unsafe_code)]
    let (d, s) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(src.as_ptr())) };
    let sl = div255_round_u8(vmull_u8(vget_low_u8(s), op_d));
    let sh = div255_round_u8(vmull_high_u8(s, op_q));
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), alpha_over16(d, sl, sh))
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_multiply_neon(dst: &mut [u8], factors: &[u8]) {
  for (dst, factors) in dst.chunks_exact_mut(16).zip(factors.chunks_exact(16)) {
    // SAFETY: both slices come from `chunks_exact{_mut}(16)` and hold exactly 16 bytes each.
    #[allow(unsafe_code)]
    let (d, f) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(factors.as_ptr())) };
    let lo = div255_round_u8(vmull_u8(vget_low_u8(d), vget_low_u8(f)));
    let out = div255_round_high_u8(lo, vmull_high_u8(d, f));
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), out)
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_matte_neon(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  let opacity = vdupq_n_u16(u16::from(opacity));
  let full = vdupq_n_u16(255);
  for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
    // SAFETY: both slices come from `chunks_exact{_mut}(16)` and hold exactly 16 bytes each.
    #[allow(unsafe_code)]
    let (d, s) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(src.as_ptr())) };
    let (dl, dh) = alpha_unpack(d);
    let (sl, sh) = alpha_unpack(s);
    let mut fl = div255_round(vmulq_u16(sl, opacity));
    let mut fh = div255_round(vmulq_u16(sh, opacity));
    if inverted {
      fl = vsubq_u16(full, fl);
      fh = vsubq_u16(full, fh);
    }
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), alpha_pack(div255_round(vmulq_u16(dl, fl)), div255_round(vmulq_u16(dh, fh))))
    };
  }
}

#[target_feature(enable = "neon")]
pub(super) fn alpha_mask_combine_neon(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  let opacity = vdupq_n_u16(u16::from(opacity));
  let full = vdupq_n_u16(255);
  for (dst, src) in dst.chunks_exact_mut(16).zip(src.chunks_exact(16)) {
    // SAFETY: both slices come from `chunks_exact{_mut}(16)` and hold exactly 16 bytes each.
    #[allow(unsafe_code)]
    let (d, s) = unsafe { (vld1q_u8(dst.as_ptr()), vld1q_u8(src.as_ptr())) };
    let (dl, dh) = alpha_unpack(d);
    let (mut sl, mut sh) = alpha_unpack(s);
    if inverted {
      sl = vsubq_u16(full, sl);
      sh = vsubq_u16(full, sh);
    }
    let cl = div255_round(vmulq_u16(sl, opacity));
    let ch = div255_round(vmulq_u16(sh, opacity));
    let combine = |old, contribution| match mode {
      b's' => div255_round(vmulq_u16(old, vsubq_u16(full, contribution))),
      b'i' => div255_round(vmulq_u16(old, contribution)),
      b'f' => vsubq_u16(vmaxq_u16(old, contribution), vminq_u16(old, contribution)),
      _ => vaddq_u16(contribution, div255_round(vmulq_u16(vsubq_u16(full, contribution), old))),
    };
    // SAFETY: `dst` is the same 16-byte exact chunk loaded above.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u8(dst.as_mut_ptr(), alpha_pack(combine(dl, cl), combine(dh, ch)))
    };
  }
}

/// 4-lane radial gradient LUT fill for full-coverage runs using NEON FMA
/// (`vfmaq_f32`) and pre-scaled `inv_r * scale` (7 FP ops vs 11 per 4px).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) fn radial_lut_fill_neon(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let kv = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let dav = vdupq_n_f32(da);
  let dbv = vdupq_n_f32(db);
  let ddx0v = vdupq_n_f32(dd0x);
  let ddy0v = vdupq_n_f32(dd0y);
  let mut kf = kv;
  let four = vdupq_n_f32(4.0);
  let half = vdupq_n_f32(0.5);
  let max_x = x_start.abs() + (out.len() as f32);
  let all_finite = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && inv_r.is_finite()
    && inv_r.abs() < 1e15
    && (dd0x.abs() + max_x * da.abs()) < 1e15
    && (dd0y.abs() + max_x * db.abs()) < 1e15;
  let k_scale = inv_r * scale;
  let scaled_finite = all_finite && k_scale > 0.0 && k_scale < 1e12 && (dd0x.abs() + max_x * da.abs()) * k_scale < 1e15 && (dd0y.abs() + max_x * db.abs()) * k_scale < 1e15;
  if scaled_finite {
    let lut_ptr = lut.as_ptr();
    let max_sv = vdupq_n_f32(scale);
    let sda = da * k_scale;
    let sdb = db * k_scale;
    let sx0_val = (dd0x + x_start * da) * k_scale;
    let sy0_val = (dd0y + x_start * db) * k_scale;
    // SAFETY: `lanes` is a 16-byte readable array.
    #[allow(unsafe_code)]
    let lanes_v = unsafe { vld1q_f32(lanes.as_ptr()) };
    let mut sx0 = vfmaq_f32(vdupq_n_f32(sx0_val), lanes_v, vdupq_n_f32(sda));
    let step4_x = vdupq_n_f32(4.0 * sda);
    let step8_x = vdupq_n_f32(8.0 * sda);
    if db == 0.0 {
      let sy_sq = vdupq_n_f32(sy0_val * sy0_val);
      let mut sx1 = vaddq_f32(sx0, step4_x);
      let mut chunks8 = out.chunks_exact_mut(8);
      for chunk in &mut chunks8 {
        let sq0 = vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0));
        let sq1 = vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1));
        let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
        let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
        let (c0, c1) = chunk.split_at_mut(4);
        // SAFETY: `c0`/`c1` are the 4-element halves of an 8-element exact chunk (resp. `dpx` is an
        // 8-element exact chunk); `lut.len() == 1024` (checked in `all_finite`) and the gather masks
        // every lane with `& 1023` (FCVTNU additionally maps NaN to 0 and `vmin` caps at `scale <= 1023`).
        #[allow(unsafe_code)]
        unsafe {
          gather4_unchecked_1024(lut_ptr, idx0, c0);
          gather4_unchecked_1024(lut_ptr, idx1, c1);
        }
        sx0 = vaddq_f32(sx0, step8_x);
        sx1 = vaddq_f32(sx1, step8_x);
      }
      for chunk in chunks8.into_remainder().chunks_exact_mut(4) {
        let sq = vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0));
        let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
        // SAFETY: `chunk` is a 4-element piece of `chunks_exact_mut(4)`; `lut_ptr = lut.as_ptr()` with `lut.len() == 1024` (checked in `all_finite`), and `gather4_unchecked_1024` masks every lane with `& 1023`.
        #[allow(unsafe_code)]
        unsafe {
          gather4_unchecked_1024(lut_ptr, idx, chunk);
        }
        sx0 = vaddq_f32(sx0, step4_x);
      }
      return;
    }
    let mut sy0 = vfmaq_f32(vdupq_n_f32(sy0_val), lanes_v, vdupq_n_f32(sdb));
    let step4_y = vdupq_n_f32(4.0 * sdb);
    let step8_y = vdupq_n_f32(8.0 * sdb);
    let mut sx1 = vaddq_f32(sx0, step4_x);
    let mut sy1 = vaddq_f32(sy0, step4_y);
    let mut chunks8 = out.chunks_exact_mut(8);
    for chunk in &mut chunks8 {
      let sq0 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
      let sq1 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1));
      let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
      let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
      let (c0, c1) = chunk.split_at_mut(4);
      // SAFETY: `c0`/`c1` are the two 4-element halves of an 8-element exact chunk; `lut_ptr = lut.as_ptr()` with `lut.len() == 1024` (checked in `all_finite`); every lane is masked with `& 1023` inside the gather.
      #[allow(unsafe_code)]
      unsafe {
        gather4_unchecked_1024(lut_ptr, idx0, c0);
        gather4_unchecked_1024(lut_ptr, idx1, c1);
      }
      sx0 = vaddq_f32(sx0, step8_x);
      sx1 = vaddq_f32(sx1, step8_x);
      sy0 = vaddq_f32(sy0, step8_y);
      sy1 = vaddq_f32(sy1, step8_y);
    }
    for chunk in chunks8.into_remainder().chunks_exact_mut(4) {
      let sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
      let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
      // SAFETY: `chunk` is a 4-element piece of `chunks_exact_mut(4)`; `lut.len() == 1024` (checked in `all_finite`); lanes are masked with `& 1023` inside the gather.
      #[allow(unsafe_code)]
      unsafe {
        gather4_unchecked_1024(lut_ptr, idx, chunk);
      }
      sx0 = vaddq_f32(sx0, step4_x);
      sy0 = vaddq_f32(sy0, step4_y);
    }
    return;
  }
  let inv_rv = vdupq_n_f32(inv_r);
  let scalev = vdupq_n_f32(scale);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let sentinel = vdupq_n_u32(u32::MAX);
  for chunk in out.chunks_exact_mut(4) {
    let ddx = vfmaq_f32(ddx0v, kf, dav);
    let ddy = vfmaq_f32(ddy0v, kf, dbv);
    let gg = vfmaq_f32(vmulq_f32(ddy, ddy), ddx, ddx);
    let t = vmulq_f32(vsqrtq_f32(gg), inv_rv);
    let tc = vminq_f32(vmaxq_f32(t, zero), one);
    let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
    let finite = vcltq_f32(vabsq_f32(t), vdupq_n_f32(f32::INFINITY));
    let idx = vbslq_u32(finite, idx, sentinel);
    gather4(lut, idx, chunk);
    kf = vaddq_f32(kf, four);
  }
}

/// 8-wide unrolled linear gradient LUT fill using pre-scaled `vfmaq_f32`
/// (`ts = (row_base * scale + 0.5) + X * (dt * scale)` — 4 FP ops per 4px).
#[target_feature(enable = "neon")]
pub(super) fn linear_lut_fill_neon(out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let mut kf = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let four = vdupq_n_f32(4.0);
  let half = vdupq_n_f32(0.5);
  let s_base = row_base * scale;
  let s_dt = dt * scale;
  let s_start = s_base + x_start * s_dt;
  let s_end = s_base + (x_start + out.len() as f32) * s_dt;
  if lut.len() == 1024 && scale >= 0.0 && scale <= 1023.0 && s_base.is_finite() && s_dt.is_finite() && s_start.is_finite() && s_end.is_finite() {
    let mut work = out;
    let mut cur_s = s_start;
    if work.len() >= 16 && s_dt != 0.0 {
      if s_dt > 0.0 {
        if cur_s < 0.0 {
          let n_lo = ((-cur_s) / s_dt).floor().max(0.0).min(work.len() as f32) as usize;
          if n_lo >= 8 {
            super::fill_u32_fast(&mut work[..n_lo], lut[0]);
            work = &mut work[n_lo..];
            cur_s += (n_lo as f32) * s_dt;
          }
        }
        let end_s = cur_s + (work.len() as f32) * s_dt;
        if end_s > scale && !work.is_empty() {
          let n_mid = ((scale - cur_s) / s_dt).ceil().max(0.0).min(work.len() as f32) as usize;
          if work.len() - n_mid >= 8 {
            super::fill_u32_fast(&mut work[n_mid..], lut[scale as usize]);
            work = &mut work[..n_mid];
          }
        }
      } else {
        if cur_s > scale {
          let n_hi = ((cur_s - scale) / (-s_dt)).floor().max(0.0).min(work.len() as f32) as usize;
          if n_hi >= 8 {
            super::fill_u32_fast(&mut work[..n_hi], lut[scale as usize]);
            work = &mut work[n_hi..];
            cur_s += (n_hi as f32) * s_dt;
          }
        }
        let end_s = cur_s + (work.len() as f32) * s_dt;
        if end_s < 0.0 && !work.is_empty() {
          let n_mid = (cur_s / (-s_dt)).ceil().max(0.0).min(work.len() as f32) as usize;
          if work.len() - n_mid >= 8 {
            super::fill_u32_fast(&mut work[n_mid..], lut[0]);
            work = &mut work[..n_mid];
          }
        }
      }
    }
    if work.is_empty() {
      return;
    }
    let lut_ptr = lut.as_ptr();
    let zero_v = vdupq_n_f32(0.0);
    let max_sv = vdupq_n_f32(scale);
    let step4 = vdupq_n_f32(4.0 * s_dt);
    let step8 = vdupq_n_f32(8.0 * s_dt);
    // SAFETY: `lanes` is a 16-byte readable array.
    #[allow(unsafe_code)]
    let lanes_v = unsafe { vld1q_f32(lanes.as_ptr()) };
    let mut st0 = vfmaq_f32(vdupq_n_f32(cur_s), lanes_v, vdupq_n_f32(s_dt));
    let mut st1 = vaddq_f32(st0, step4);
    let mut chunks8 = work.chunks_exact_mut(8);
    for chunk in &mut chunks8 {
      let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
      let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_v), max_sv));
      let (c0, c1) = chunk.split_at_mut(4);
      // SAFETY: `c0`/`c1` are the 4-element halves of an 8-element exact chunk; `lut.len() == 1024` was
      // checked above and the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        gather4_unchecked_1024(lut_ptr, idx0, c0);
        gather4_unchecked_1024(lut_ptr, idx1, c1);
      }
      st0 = vaddq_f32(st0, step8);
      st1 = vaddq_f32(st1, step8);
    }
    let mut tail = chunks8.into_remainder();
    if tail.len() >= 4 {
      let (c4, rest) = tail.split_at_mut(4);
      let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
      // SAFETY: `c4` holds exactly 4 elements (`split_at_mut(4)` with `tail.len() >= 4`); `lut.len() == 1024` was checked above and the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        gather4_unchecked_1024(lut_ptr, idx, c4);
      }
      cur_s = vgetq_lane_f32::<0>(st0) + 4.0 * s_dt;
      tail = rest;
    } else if !tail.is_empty() {
      cur_s = vgetq_lane_f32::<0>(st0);
    }
    for d in tail {
      let idx = (cur_s.clamp(0.0, scale) + 0.5) as usize;
      // SAFETY: `idx <= scale <= 1023 < lut.len() == 1024`.
      #[allow(unsafe_code)]
      unsafe {
        *d = *lut_ptr.add(idx);
      }
      cur_s += s_dt;
    }
    return;
  }
  let t0v = vdupq_n_f32(row_base);
  let dtv = vdupq_n_f32(dt);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scalev = vdupq_n_f32(scale);
  let inf = vdupq_n_f32(f32::INFINITY);
  let sentinel = vdupq_n_u32(u32::MAX);
  for chunk in out.chunks_exact_mut(4) {
    let t = vfmaq_f32(t0v, kf, dtv);
    let tc = vminq_f32(vmaxq_f32(t, zero), one);
    let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
    let finite = vcltq_f32(vabsq_f32(t), inf);
    let idx = vbslq_u32(finite, idx, sentinel);
    gather4(lut, idx, chunk);
    kf = vaddq_f32(kf, four);
  }
}

/// 4-lane focal (highlight) radial LUT fill with Horner NEON FMA.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) fn focal_lut_fill_neon(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let mut kf = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (vdupq_n_f32(b0), vdupq_n_f32(db));
  let (d0v, d1v, d2v) = (vdupq_n_f32(d0), vdupq_n_f32(d1), vdupq_n_f32(d2));
  let inv2av = vdupq_n_f32(inv2a);
  let four = vdupq_n_f32(4.0);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let half = vdupq_n_f32(0.5);
  let scalev = vdupq_n_f32(scale);
  let max_x = x_start.abs() + (out.len() as f32);
  let max_b = b0.abs() + max_x * db.abs();
  let max_det = d0.abs() + max_x * (d1.abs() + max_x * d2.abs());
  let det_min_pos = if d2 > 0.0 {
    let d_min = (d0 as f64) - ((d1 as f64) * (d1 as f64)) / (4.0 * (d2 as f64));
    d_min > 1e-3 * (max_det as f64) + 1e-6
  } else {
    d2 == 0.0 && d1 == 0.0 && d0 > 0.0
  };
  let all_valid_pos = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && a > 1e-9
    && r >= 0.0
    && r.is_finite()
    && inv2a > 0.0
    && inv2a < 1e18
    && max_b < 1e18
    && max_det < 1e35
    && det_min_pos;
  if all_valid_pos {
    let lut_ptr = lut.as_ptr();
    for chunk in out.chunks_exact_mut(4) {
      let b = vfmaq_f32(b0v, kf, dbv);
      let det = vfmaq_f32(d0v, kf, vfmaq_f32(d1v, kf, d2v));
      let root = vmulq_f32(vaddq_f32(vnegq_f32(b), vsqrtq_f32(det)), inv2av);
      let tc = vminq_f32(vmaxq_f32(root, zero), one);
      let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
      let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
      // SAFETY: `lut.len() == 1024`; `& 1023` keeps all 4 offsets in bounds.
      #[allow(unsafe_code)]
      unsafe {
        chunk[0] = *lut_ptr.add((k as usize) & 1023);
        chunk[1] = *lut_ptr.add(((k >> 16) as usize) & 1023);
        chunk[2] = *lut_ptr.add(((k >> 32) as usize) & 1023);
        chunk[3] = *lut_ptr.add(((k >> 48) as usize) & 1023);
      }
      kf = vaddq_f32(kf, four);
    }
    return;
  }
  let rv = vdupq_n_f32(r);
  let inf = vdupq_n_f32(f32::INFINITY);
  let sentinel = vdupq_n_u32(u32::MAX);
  let inv2a_pos = inv2a >= 0.0;
  for chunk in out.chunks_exact_mut(4) {
    let b = vfmaq_f32(b0v, kf, dbv);
    let det = vfmaq_f32(d0v, kf, vfmaq_f32(d1v, kf, d2v));
    let sq = vsqrtq_f32(det);
    let nb = vnegq_f32(b);
    let num = if inv2a_pos { vaddq_f32(nb, sq) } else { vsubq_f32(nb, sq) };
    let root = vmulq_f32(num, inv2av);
    let valid = vandq_u32(vandq_u32(vcgeq_f32(det, zero), vcgeq_f32(vmulq_f32(rv, root), zero)), vcltq_f32(vabsq_f32(root), inf));
    let tc = vminq_f32(vmaxq_f32(root, zero), one);
    let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
    let idx = vbslq_u32(valid, idx, sentinel);
    gather4(lut, idx, chunk);
    kf = vaddq_f32(kf, four);
  }
}

/// Exact `sat_add(s, (d * (256 - a)) >> 8)` on 8 `u8` lanes using `shll #8` +
/// `umlsl` (eliminates `vmovl(a)`, `256 - a`, and the `c256` register).
#[inline]
#[target_feature(enable = "neon")]
fn over_u8_by_alpha(d: uint8x8_t, s: uint8x8_t, a: uint8x8_t) -> uint8x8_t {
  vqadd_u8(s, vshrn_n_u16::<8>(vmlsl_u8(vshll_n_u8::<8>(d), d, a)))
}

#[inline]
#[target_feature(enable = "neon")]
fn blend_uniform_8_neon(d8: &mut [u32], src16: uint8x16_t, inv8: uint8x16_t) {
  // Length guard (L5): callers pass 8-element pieces of exact chunks, so this folds away.
  let Some(d8) = d8.first_chunk_mut::<8>() else {
    return;
  };
  let p = d8.as_mut_ptr().cast::<u8>();
  let inv8_lo = vget_low_u8(inv8);
  // SAFETY: `d8: &mut [u32; 8]` provides exactly 32 readable/writable bytes at `p`.
  #[allow(unsafe_code)]
  unsafe {
    let d0 = vld1q_u8(p);
    let d1 = vld1q_u8(p.add(16));
    let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
    let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
    vst1q_u8(p, vqaddq_u8(src16, a0));
    vst1q_u8(p.add(16), vqaddq_u8(src16, a1));
  }
}

#[inline]
#[target_feature(enable = "neon")]
fn blend_solid_8_neon(dpx: &mut [u32], cpx: &[u8], sr: uint8x8_t, sg: uint8x8_t, sb: uint8x8_t, sa: uint8x8_t) {
  // Length guard (L5): callers pass 8-element pieces of exact chunks, so this folds away.
  let (Some(dpx), Some(cpx)) = (dpx.first_chunk_mut::<8>(), cpx.first_chunk::<8>()) else {
    return;
  };
  // SAFETY: `dpx: &mut [u32; 8]` is 32 readable bytes and `cpx: &[u8; 8]` is 8 readable bytes.
  #[allow(unsafe_code)]
  let (planes, c) = unsafe { (vld4_u8(dpx.as_ptr().cast::<u8>()), vld1_u8(cpx.as_ptr())) };
  let ca_u8 = div255_round_u8(vmull_u8(c, sa));
  let s_r = div255_round_u8(vmull_u8(sr, ca_u8));
  let s_g = div255_round_u8(vmull_u8(sg, ca_u8));
  let s_b = div255_round_u8(vmull_u8(sb, ca_u8));
  let out = uint8x8x4_t(
    over_u8_by_alpha(planes.0, s_r, ca_u8),
    over_u8_by_alpha(planes.1, s_g, ca_u8),
    over_u8_by_alpha(planes.2, s_b, ca_u8),
    over_u8_by_alpha(planes.3, ca_u8, ca_u8),
  );
  // SAFETY: same 32-byte `[u32; 8]` span as the load above.
  #[allow(unsafe_code)]
  unsafe {
    vst4_u8(dpx.as_mut_ptr().cast::<u8>(), out)
  };
}

#[target_feature(enable = "neon")]
pub(super) fn fill_span_solid_neon(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
  let sa = sa.min(255);
  if sa == 0 {
    return;
  }
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let packed_full = crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa);
  let src16 = vreinterpretq_u8_u32(vdupq_n_u32(packed_full));
  let inv1 = vdupq_n_u8((256 - sa) as u8);
  let (srv, sgv, sbv, sav) = (vdup_n_u8(sr as u8), vdup_n_u8(sg as u8), vdup_n_u8(sb as u8), vdup_n_u8(sa as u8));
  let mut d_chunks = dst.chunks_exact_mut(16);
  let mut c_chunks = cov.chunks_exact(16);
  for (d16, c16) in (&mut d_chunks).zip(&mut c_chunks) {
    let bits = u128::from_ne_bytes(c16.try_into().unwrap_or([0; 16]));
    if bits == 0 {
      continue;
    }
    let (d0, d1) = d16.split_at_mut(8);
    if bits == u128::MAX {
      blend_uniform_8_neon(d0, src16, inv1);
      blend_uniform_8_neon(d1, src16, inv1);
      continue;
    }
    let (c0, c1) = c16.split_at(8);
    let lo = bits as u64;
    if lo == u64::MAX {
      blend_uniform_8_neon(d0, src16, inv1);
    } else if lo != 0 {
      blend_solid_8_neon(d0, c0, srv, sgv, sbv, sav);
    }
    let hi = (bits >> 64) as u64;
    if hi == u64::MAX {
      blend_uniform_8_neon(d1, src16, inv1);
    } else if hi != 0 {
      blend_solid_8_neon(d1, c1, srv, sgv, sbv, sav);
    }
  }
  for (d8, c8) in d_chunks.into_remainder().chunks_exact_mut(8).zip(c_chunks.remainder().chunks_exact(8)) {
    let bits = u64::from_ne_bytes(c8.try_into().unwrap_or([0; 8]));
    if bits == 0 {
      continue;
    }
    if bits == u64::MAX {
      blend_uniform_8_neon(d8, src16, inv1);
    } else {
      blend_solid_8_neon(d8, c8, srv, sgv, sbv, sav);
    }
  }
}

/// Branchless 8-pixel NEON opaque-source blend (`sa == 255`, so `ca == cov`
/// directly). Uses `umull` + 2-insn `div255_round_u8` (`ursra`+`rshrn`) +
/// `shll #8`/`umlsl`/`shrn`/`uqadd`.
#[inline]
#[target_feature(enable = "neon")]
fn blend_opaque_8_neon(dpx: &mut [u32], cpx: &[u8], sr: uint8x8_t, sg: uint8x8_t, sb: uint8x8_t) {
  // Length guard (L5): callers pass 8-element pieces of exact chunks, so this folds away.
  let (Some(dpx), Some(cpx)) = (dpx.first_chunk_mut::<8>(), cpx.first_chunk::<8>()) else {
    return;
  };
  // SAFETY: `dpx: &mut [u32; 8]` is 32 readable bytes and `cpx: &[u8; 8]` is 8 readable bytes.
  #[allow(unsafe_code)]
  let (planes, c) = unsafe { (vld4_u8(dpx.as_ptr().cast::<u8>()), vld1_u8(cpx.as_ptr())) };
  let s_r = div255_round_u8(vmull_u8(sr, c));
  let s_g = div255_round_u8(vmull_u8(sg, c));
  let s_b = div255_round_u8(vmull_u8(sb, c));
  let out = uint8x8x4_t(
    over_u8_by_alpha(planes.0, s_r, c),
    over_u8_by_alpha(planes.1, s_g, c),
    over_u8_by_alpha(planes.2, s_b, c),
    over_u8_by_alpha(planes.3, c, c),
  );
  // SAFETY: same 32-byte span as the load above.
  #[allow(unsafe_code)]
  unsafe {
    vst4_u8(dpx.as_mut_ptr().cast::<u8>(), out)
  };
}

/// Packed 4-pixel opaque-source blend (`sa == 255`): uses `vqtbl1q_u8` +
/// `umull`/`umull2`/`addhn`/`addhn2`/`sub`/`uqadd` without `vld4`/`vst4` or `ext`.
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 16 bytes (4 pixels) and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn blend_opaque_4_packed_neon(dst_ptr: *mut u8, cov4: u32, rgba_src16: uint8x16_t, idx_tbl: uint8x16_t, c255: uint16x8_t) {
  let c_vec = vreinterpretq_u8_u32(vdupq_n_u32(cov4));
  let ca16 = vqtbl1q_u8(c_vec, idx_tbl);
  let ca_lo = vget_low_u8(ca16);
  let s_lo = div255_round_u8(vmull_u8(vget_low_u8(rgba_src16), ca_lo));
  let src_premul = div255_round_high_u8(s_lo, vmull_high_u8(rgba_src16, ca16));
  // SAFETY: caller guarantees `dst_ptr` has 16 writable bytes (4 pixels).
  unsafe {
    let dv = vld1q_u8(dst_ptr);
    let sub_lo = vaddhn_u16(vmull_u8(vget_low_u8(dv), ca_lo), c255);
    let sub = vaddhn_high_u16(sub_lo, vmull_high_u8(dv, ca16), c255);
    vst1q_u8(dst_ptr, vqaddq_u8(src_premul, vsubq_u8(dv, sub)));
  }
}

/// Packed 4-pixel translucent uniform-coverage (`cov == 255`, `1 <= sa <= 255`) source-over.
/// Since `sa >= 1`, `256 - sa <= 255` fits in `u8`, emitting 5 NEON insns
/// (`umull, umull2, shrn, shrn2, uqadd`) with zero `vmovl`/`ushll`.
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 16 bytes (4 pixels) and not aliased by a live reference.
/// `inv8_full` is not a memory precondition (it only affects the computed color).
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn blend_uniform_4_packed_neon(dst_ptr: *mut u8, src_full16: uint8x16_t, inv8_full: uint8x16_t) {
  // SAFETY: Caller guarantees `dst_ptr` points to 16 writable bytes and `inv8_full == 256 - sa` (`1 <= sa <= 255`).
  unsafe {
    let d0 = vld1q_u8(dst_ptr);
    let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), vget_low_u8(inv8_full))), vmull_high_u8(d0, inv8_full));
    vst1q_u8(dst_ptr, vqaddq_u8(src_full16, a0));
  }
}

/// Packed 2-pixel opaque-source blend (`sa == 255`) using 64-bit NEON (`uint8x8_t`).
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 8 bytes (2 pixels) and not aliased by a live reference.
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn blend_opaque_2_packed_neon(dst_ptr: *mut u8, cov2: u16, rgba_src_lo: uint8x8_t, idx_tbl: uint8x16_t, c255: uint16x8_t) {
  let ca_lo = vqtbl1_u8(vreinterpretq_u8_u32(vdupq_n_u32(u32::from(cov2))), vget_low_u8(idx_tbl));
  let src_premul = div255_round_u8(vmull_u8(rgba_src_lo, ca_lo));
  // SAFETY: Caller guarantees `dst_ptr` points to 8 writable bytes (2 pixels).
  unsafe {
    let dv = vld1_u8(dst_ptr);
    let sub = vaddhn_u16(vmull_u8(dv, ca_lo), c255);
    vst1_u8(dst_ptr, vqadd_u8(src_premul, vsub_u8(dv, sub)));
  }
}

/// Packed 2-pixel translucent uniform-coverage (`1 <= sa <= 255`) source-over.
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 8 bytes (2 pixels) and not aliased by a live reference.
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn blend_uniform_2_packed_neon(dst_ptr: *mut u8, src_full8: uint8x8_t, inv8_lo: uint8x8_t) {
  // SAFETY: Caller guarantees `dst_ptr` points to 8 writable bytes (2 pixels).
  unsafe {
    let dv = vld1_u8(dst_ptr);
    let a0 = vshrn_n_u16::<8>(vmull_u8(dv, inv8_lo));
    vst1_u8(dst_ptr, vqadd_u8(src_full8, a0));
  }
}

/// Packed 2-pixel translucent variable-coverage blend (`1 <= sa <= 255`) using 64-bit NEON.
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 8 bytes (2 pixels) and not aliased by a live reference.
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn blend_translucent_2_packed_neon(dst_ptr: *mut u8, cov2: u16, sa_d: uint8x8_t, rgba_src_lo: uint8x8_t, idx_tbl: uint8x16_t, c255: uint16x8_t) {
  let cov_bytes = vreinterpretq_u8_u32(vdupq_n_u32(u32::from(cov2)));
  let ca_d = div255_round_u8(vmull_u8(vget_low_u8(cov_bytes), sa_d));
  let ca_lo = vqtbl1_u8(vcombine_u8(ca_d, ca_d), vget_low_u8(idx_tbl));
  let src_premul = div255_round_u8(vmull_u8(rgba_src_lo, ca_lo));
  // SAFETY: Caller guarantees `dst_ptr` points to 8 writable bytes (2 pixels).
  unsafe {
    let dv = vld1_u8(dst_ptr);
    let sub = vaddhn_u16(vmull_u8(dv, ca_lo), c255);
    vst1_u8(dst_ptr, vqadd_u8(src_premul, vsub_u8(dv, sub)));
  }
}

/// Scales 4 packed `cov` bytes by `sa_d` (`ca = (cov * sa + 127) / 255`) and blends 4 pixels.
///
/// # Safety
/// `dst_ptr` must be valid for reads and writes of 16 bytes (4 pixels) and not aliased by a live reference.
#[inline]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn blend_translucent_4_packed_neon(dst_ptr: *mut u8, cov_u32: u32, sa_d: uint8x8_t, rgba_src16: uint8x16_t, idx_tbl: uint8x16_t, c255: uint16x8_t) {
  // SAFETY: Caller guarantees `dst_ptr` points to 16 writable bytes.
  unsafe {
    let cov_bytes = vreinterpretq_u8_u32(vdupq_n_u32(cov_u32));
    let ca_d = div255_round_u8(vmull_u8(vget_low_u8(cov_bytes), sa_d));
    let ca_q = vcombine_u8(ca_d, ca_d);
    let ca_exp = vqtbl1q_u8(ca_q, idx_tbl);
    let ca_lo = vget_low_u8(ca_exp);
    let src_lo = div255_round_u8(vmull_u8(vget_low_u8(rgba_src16), ca_lo));
    let src_premul = div255_round_high_u8(src_lo, vmull_high_u8(rgba_src16, ca_exp));
    let dv = vld1q_u8(dst_ptr);
    let sub_lo = vaddhn_u16(vmull_u8(vget_low_u8(dv), ca_lo), c255);
    let sub = vaddhn_high_u16(sub_lo, vmull_high_u8(dv, ca_exp), c255);
    vst1q_u8(dst_ptr, vqaddq_u8(src_premul, vsubq_u8(dv, sub)));
  }
}

/// Hoisted per-shape solid coverage-row replay on ARM64 (both `OPAQUE=true` and
/// translucent `OPAQUE=false`): computes NEON color constants ONCE for the entire
/// shape instead of once per row, handles 16px/8px/4px/2px runs with packed NEON (no
/// `vld4`/`vst4`), and returns dirty bounds `(min_x, max_x, min_y, max_y)`.
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_cov_rows_solid_neon<const OPAQUE: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  track_rows: bool,

  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  if w == 0 || h == 0 || rows.is_empty() || (!OPAQUE && sa == 0) {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let sa = sa.min(255);
  let h_eff = h.min(pixels.len() / w);
  let color = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let color2 = u64::from(color) | (u64::from(color) << 32);
  let color4 = vdupq_n_u32(color);
  let rgba_src16 = vreinterpretq_u8_u32(color4);
  let rgba_src_lo = vget_low_u8(rgba_src16);
  let c255 = vdupq_n_u16(255);
  let idx_arr: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
  // SAFETY: `idx_arr` is a 16-byte stack array.
  #[allow(unsafe_code)]
  let idx_tbl = unsafe { vld1q_u8(idx_arr.as_ptr()) };
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let sa_d = vdup_n_u8(sa as u8);
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let src_full16 = vreinterpretq_u8_u32(vdupq_n_u32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa)));
  let inv1_full = vdupq_n_u8((256 - sa) as u8);
  let px_base = pixels.as_mut_ptr();
  let data_ptr = data.as_ptr();
  let data_len = data.len();
  let mut off = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    // On 64-bit aarch64, `x0` and `len` were widened from `u32`, so `x0 + len` cannot overflow `usize`.
    let x1 = x0 + len;
    if y >= h_eff || x1 > w || len > data_len - off {
      break;
    }
    let cur_off = off;
    off += len;
    if len == 0 {
      continue;
    }
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if track_rows {
      on_row(y, x0, x1);
    }
    // SAFETY: `y < h_eff <= pixels.len() / w`, `x0 + len <= w`, and `cur_off + len <= data_len`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(y * w + x0);
      let mut cp = data_ptr.add(cur_off);
      let mut rem = len;
      if rem >= 16 {
        let mut n16 = rem >> 4;
        rem &= 15;
        while n16 != 0 {
          let b0 = cp.cast::<u64>().read_unaligned();
          let b1 = cp.add(8).cast::<u64>().read_unaligned();
          if (b0 | b1) != 0 {
            if (b0 & b1) == u64::MAX {
              if OPAQUE {
                vst1q_u32(dp, color4);
                vst1q_u32(dp.add(4), color4);
                vst1q_u32(dp.add(8), color4);
                vst1q_u32(dp.add(12), color4);
              } else {
                blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
                blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
                blend_uniform_4_packed_neon(dp.add(8).cast::<u8>(), src_full16, inv1_full);
                blend_uniform_4_packed_neon(dp.add(12).cast::<u8>(), src_full16, inv1_full);
              }
            } else {
              if b0 == u64::MAX {
                if OPAQUE {
                  vst1q_u32(dp, color4);
                  vst1q_u32(dp.add(4), color4);
                } else {
                  blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
                  blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
                }
              } else if b0 != 0 {
                let c0 = b0 as u32;
                if c0 == u32::MAX {
                  if OPAQUE {
                    vst1q_u32(dp, color4);
                  } else {
                    blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
                  }
                } else if c0 != 0 {
                  if OPAQUE {
                    blend_opaque_4_packed_neon(dp.cast::<u8>(), c0, rgba_src16, idx_tbl, c255);
                  } else {
                    blend_translucent_4_packed_neon(dp.cast::<u8>(), c0, sa_d, rgba_src16, idx_tbl, c255);
                  }
                }
                let c1 = (b0 >> 32) as u32;
                if c1 == u32::MAX {
                  if OPAQUE {
                    vst1q_u32(dp.add(4), color4);
                  } else {
                    blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
                  }
                } else if c1 != 0 {
                  if OPAQUE {
                    blend_opaque_4_packed_neon(dp.add(4).cast::<u8>(), c1, rgba_src16, idx_tbl, c255);
                  } else {
                    blend_translucent_4_packed_neon(dp.add(4).cast::<u8>(), c1, sa_d, rgba_src16, idx_tbl, c255);
                  }
                }
              }
              if b1 == u64::MAX {
                if OPAQUE {
                  vst1q_u32(dp.add(8), color4);
                  vst1q_u32(dp.add(12), color4);
                } else {
                  blend_uniform_4_packed_neon(dp.add(8).cast::<u8>(), src_full16, inv1_full);
                  blend_uniform_4_packed_neon(dp.add(12).cast::<u8>(), src_full16, inv1_full);
                }
              } else if b1 != 0 {
                let c2 = b1 as u32;
                if c2 == u32::MAX {
                  if OPAQUE {
                    vst1q_u32(dp.add(8), color4);
                  } else {
                    blend_uniform_4_packed_neon(dp.add(8).cast::<u8>(), src_full16, inv1_full);
                  }
                } else if c2 != 0 {
                  if OPAQUE {
                    blend_opaque_4_packed_neon(dp.add(8).cast::<u8>(), c2, rgba_src16, idx_tbl, c255);
                  } else {
                    blend_translucent_4_packed_neon(dp.add(8).cast::<u8>(), c2, sa_d, rgba_src16, idx_tbl, c255);
                  }
                }
                let c3 = (b1 >> 32) as u32;
                if c3 == u32::MAX {
                  if OPAQUE {
                    vst1q_u32(dp.add(12), color4);
                  } else {
                    blend_uniform_4_packed_neon(dp.add(12).cast::<u8>(), src_full16, inv1_full);
                  }
                } else if c3 != 0 {
                  if OPAQUE {
                    blend_opaque_4_packed_neon(dp.add(12).cast::<u8>(), c3, rgba_src16, idx_tbl, c255);
                  } else {
                    blend_translucent_4_packed_neon(dp.add(12).cast::<u8>(), c3, sa_d, rgba_src16, idx_tbl, c255);
                  }
                }
              }
            }
          }
          dp = dp.add(16);
          cp = cp.add(16);
          n16 -= 1;
        }
        if rem == 0 {
          continue;
        }
      }
      if rem >= 8 {
        let b0 = cp.cast::<u64>().read_unaligned();
        if b0 == u64::MAX {
          if OPAQUE {
            vst1q_u32(dp, color4);
            vst1q_u32(dp.add(4), color4);
          } else {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
            blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
          }
        } else if b0 != 0 {
          let c0 = b0 as u32;
          if c0 == u32::MAX {
            if OPAQUE {
              vst1q_u32(dp, color4);
            } else {
              blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
            }
          } else if c0 != 0 {
            if OPAQUE {
              blend_opaque_4_packed_neon(dp.cast::<u8>(), c0, rgba_src16, idx_tbl, c255);
            } else {
              blend_translucent_4_packed_neon(dp.cast::<u8>(), c0, sa_d, rgba_src16, idx_tbl, c255);
            }
          }
          let c1 = (b0 >> 32) as u32;
          if c1 == u32::MAX {
            if OPAQUE {
              vst1q_u32(dp.add(4), color4);
            } else {
              blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
            }
          } else if c1 != 0 {
            if OPAQUE {
              blend_opaque_4_packed_neon(dp.add(4).cast::<u8>(), c1, rgba_src16, idx_tbl, c255);
            } else {
              blend_translucent_4_packed_neon(dp.add(4).cast::<u8>(), c1, sa_d, rgba_src16, idx_tbl, c255);
            }
          }
        }
        rem -= 8;
        if rem == 0 {
          continue;
        }
        dp = dp.add(8);
        cp = cp.add(8);
      }
      // Short-row / tail path (`rem in 1..=7`, dominant at 64px/320px):
      // early-continues on exact completion and avoids unpredictable AA-edge branches.
      if rem >= 4 {
        let bits = cp.cast::<u32>().read_unaligned();
        if bits == u32::MAX {
          if OPAQUE {
            vst1q_u32(dp, color4);
          } else {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
          }
        } else if bits != 0 {
          if OPAQUE {
            blend_opaque_4_packed_neon(dp.cast::<u8>(), bits, rgba_src16, idx_tbl, c255);
          } else {
            blend_translucent_4_packed_neon(dp.cast::<u8>(), bits, sa_d, rgba_src16, idx_tbl, c255);
          }
        }
        rem -= 4;
        if rem == 0 {
          continue;
        }
        dp = dp.add(4);
        cp = cp.add(4);
      }
      if rem >= 2 {
        let c2 = cp.cast::<u16>().read_unaligned();
        if c2 == u16::MAX {
          if OPAQUE {
            dp.cast::<u64>().write_unaligned(color2);
          } else {
            blend_uniform_2_packed_neon(dp.cast::<u8>(), vget_low_u8(src_full16), vget_low_u8(inv1_full));
          }
        } else if OPAQUE {
          // `blend_opaque_2_packed_neon` is bit-exact for `c2 == 0` too, saving an
          // unpredictable branch on trimmed coverage rows at 64px.
          blend_opaque_2_packed_neon(dp.cast::<u8>(), c2, rgba_src_lo, idx_tbl, c255);
        } else if c2 != 0 {
          blend_translucent_2_packed_neon(dp.cast::<u8>(), c2, sa_d, rgba_src_lo, idx_tbl, c255);
        }
        rem -= 2;
        if rem == 0 {
          continue;
        }
        dp = dp.add(2);
        cp = cp.add(2);
      }
      // `rem == 1`: branchless SWAR for `OPAQUE` (bit-exact for `c == 0` and `c == 255`)
      // eliminates AA-edge branch mispredictions on ARM64.
      let c = *cp;
      if OPAQUE {
        let ca = u32::from(c);
        let s_rb = super::div255_round_pair(rb_src, ca);
        let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
        *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
      } else if c != 0 {
        let ca = (u32::from(c) * sa + 127) / 255;
        if ca != 0 {
          let s_rb = super::div255_round_pair(rb_src, ca);
          let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
          *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
        }
      }
    }
  }
  (min_x, max_x, min_y, max_y)
}

/// Hoisted per-shape solid span replay (`PlaneData::Spans`) on ARM64: keeps
/// NEON color registers live across all spans and eliminates per-span call overhead.
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_spans_solid_neon<const OPAQUE: bool>(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  sr: u32,
  sg: u32,
  sb: u32,
  sa: u32,
  track_rows: bool,

  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  if (!OPAQUE && sa == 0) || w == 0 {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  // The raw-pointer writes below rely on `h * w <= pixels.len()`; enforce it here.
  let h = h.min(pixels.len() / w);
  let sa = sa.min(255);
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid2 = u64::from(solid) | (u64::from(solid) << 32);
  let color4 = vdupq_n_u32(solid);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let src_full16 = vreinterpretq_u8_u32(vdupq_n_u32(crate::pixel::pack_premultiplied_rgba(s_r_full, s_g_full, s_b_full, sa)));
  let inv1_full = vdupq_n_u8((256 - sa) as u8);
  let px_ptr = pixels.as_mut_ptr();
  let mut cur_y = usize::MAX;
  let mut row_base = 0usize;
  let mut cur_x0 = usize::MAX;
  let mut cur_x1 = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;
  for &s in spans {
    let y = (s >> 44) as usize;
    let x0 = ((s >> 24) & 0xf_ffff) as usize;
    let len = ((s >> 8) & 0xffff) as usize;
    let cov = (s & 0xff) as u8;
    if y != cur_y {
      if track_rows && cur_y != usize::MAX {
        on_row(cur_y, cur_x0, cur_x1);
      }
      if y >= h {
        cur_y = usize::MAX;
        break;
      }
      cur_y = y;
      row_base = y * w;
      cur_x0 = x0;
      cur_x1 = x0 + len;
      min_y = min_y.min(y);
      max_y = max_y.max(y);
      min_x = min_x.min(x0);
    } else {
      cur_x1 = x0 + len;
    }
    if len == 0 {
      continue;
    }
    if x0.saturating_add(len) > w {
      break;
    }
    max_x = max_x.max(x0 + len);
    if cov == 0 {
      continue;
    }
    // SAFETY: `y < h <= pixels.len() / w` and `x0 + len <= w`, so `row_base + x0 + len <= pixels.len()`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_ptr.add(row_base + x0);
      let mut rem = len;
      if cov == 255 {
        if OPAQUE {
          if rem >= 32 {
            let end = dp.add(rem);
            let end32 = dp.add(rem - 32);
            while dp <= end32 {
              vst1q_u32(dp, color4);
              vst1q_u32(dp.add(4), color4);
              vst1q_u32(dp.add(8), color4);
              vst1q_u32(dp.add(12), color4);
              vst1q_u32(dp.add(16), color4);
              vst1q_u32(dp.add(20), color4);
              vst1q_u32(dp.add(24), color4);
              vst1q_u32(dp.add(28), color4);
              dp = dp.add(32);
            }
            let end16 = end.sub(16);
            if dp <= end16 {
              vst1q_u32(dp, color4);
              vst1q_u32(dp.add(4), color4);
              vst1q_u32(dp.add(8), color4);
              vst1q_u32(dp.add(12), color4);
              dp = dp.add(16);
            }
            if dp < end {
              vst1q_u32(end16, color4);
              vst1q_u32(end16.add(4), color4);
              vst1q_u32(end16.add(8), color4);
              vst1q_u32(end16.add(12), color4);
            }
          } else if rem >= 16 {
            let tail = dp.add(rem - 16);
            vst1q_u32(dp, color4);
            vst1q_u32(dp.add(4), color4);
            vst1q_u32(dp.add(8), color4);
            vst1q_u32(dp.add(12), color4);
            vst1q_u32(tail, color4);
            vst1q_u32(tail.add(4), color4);
            vst1q_u32(tail.add(8), color4);
            vst1q_u32(tail.add(12), color4);
          } else if rem >= 8 {
            let tail = dp.add(rem - 8);
            vst1q_u32(dp, color4);
            vst1q_u32(dp.add(4), color4);
            vst1q_u32(tail, color4);
            vst1q_u32(tail.add(4), color4);
          } else if rem >= 4 {
            vst1q_u32(dp, color4);
            vst1q_u32(dp.add(rem - 4), color4);
          } else if rem >= 2 {
            dp.cast::<u64>().write_unaligned(solid2);
            dp.add(rem - 2).cast::<u64>().write_unaligned(solid2);
          } else {
            *dp = solid;
          }
        } else {
          while rem >= 8 {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
            blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src_full16, inv1_full);
            dp = dp.add(8);
            rem -= 8;
          }
          if rem >= 4 {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src_full16, inv1_full);
            dp = dp.add(4);
            rem -= 4;
          }
          if rem > 0 {
            let s_rb = super::div255_round_pair(rb_src, sa);
            let s_ga_hi = super::div255_round_pair_hi(ga_src, sa);
            let inv = 256 - sa;
            while rem > 0 {
              *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv);
              dp = dp.add(1);
              rem -= 1;
            }
          }
        }
      } else {
        let ca = if OPAQUE { u32::from(cov) } else { (u32::from(cov) * sa + 127) / 255 };
        if ca == 0 {
          continue;
        }
        if rem == 1 {
          let s_rb = super::div255_round_pair(rb_src, ca);
          let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
          *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
          continue;
        }
        if rem >= 4 {
          let s_r = (sr * ca + 127) / 255;
          let s_g = (sg * ca + 127) / 255;
          let s_b = (sb * ca + 127) / 255;
          let src16 = vreinterpretq_u8_u32(vdupq_n_u32(crate::pixel::pack_premultiplied_rgba(s_r, s_g, s_b, ca)));
          let inv1 = vdupq_n_u8((256 - ca.min(255)) as u8);
          while rem >= 8 {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src16, inv1);
            blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src16, inv1);
            dp = dp.add(8);
            rem -= 8;
          }
          if rem >= 4 {
            blend_uniform_4_packed_neon(dp.cast::<u8>(), src16, inv1);
            dp = dp.add(4);
            rem -= 4;
          }
        }
        if rem > 0 {
          let s_rb = super::div255_round_pair(rb_src, ca);
          let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
          let inv = 256 - ca;
          while rem > 0 {
            *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv);
            dp = dp.add(1);
            rem -= 1;
          }
        }
      }
    }
  }
  if track_rows && cur_y != usize::MAX {
    on_row(cur_y, cur_x0, cur_x1);
  }
  (min_x, max_x, min_y, max_y)
}

#[target_feature(enable = "neon")]
pub(super) fn fill_span_opaque_neon(dst: &mut [u32], cov: &[u8], color: u32, sr: u32, sg: u32, sb: u32) {
  let color4 = vdupq_n_u32(color);
  let srv = vdup_n_u8(sr as u8);
  let sgv = vdup_n_u8(sg as u8);
  let sbv = vdup_n_u8(sb as u8);
  let mut d_chunks = dst.chunks_exact_mut(16);
  let mut c_chunks = cov.chunks_exact(16);
  for (d16, c16) in (&mut d_chunks).zip(&mut c_chunks) {
    let bits = u128::from_ne_bytes(c16.try_into().unwrap_or([0; 16]));
    if bits == 0 {
      continue;
    }
    if bits == u128::MAX {
      // SAFETY: `d16` is 16 writable u32s (64 bytes).
      #[allow(unsafe_code)]
      unsafe {
        let p = d16.as_mut_ptr();
        vst1q_u32(p, color4);
        vst1q_u32(p.add(4), color4);
        vst1q_u32(p.add(8), color4);
        vst1q_u32(p.add(12), color4);
      }
      continue;
    }
    let (d0, d1) = d16.split_at_mut(8);
    let (c0, c1) = c16.split_at(8);
    let lo = bits as u64;
    if lo == u64::MAX {
      // SAFETY: `d0` is 8 writable u32s (32 bytes).
      #[allow(unsafe_code)]
      unsafe {
        let p = d0.as_mut_ptr();
        vst1q_u32(p, color4);
        vst1q_u32(p.add(4), color4);
      }
    } else if lo != 0 {
      blend_opaque_8_neon(d0, c0, srv, sgv, sbv);
    }
    let hi = (bits >> 64) as u64;
    if hi == u64::MAX {
      // SAFETY: `d1` is 8 writable u32s (32 bytes).
      #[allow(unsafe_code)]
      unsafe {
        let p = d1.as_mut_ptr();
        vst1q_u32(p, color4);
        vst1q_u32(p.add(4), color4);
      }
    } else if hi != 0 {
      blend_opaque_8_neon(d1, c1, srv, sgv, sbv);
    }
  }
  for (d8, c8) in d_chunks.into_remainder().chunks_exact_mut(8).zip(c_chunks.remainder().chunks_exact(8)) {
    let bits = u64::from_ne_bytes(c8.try_into().unwrap_or([0; 8]));
    if bits == 0 {
      continue;
    }
    if bits == u64::MAX {
      // SAFETY: `d8` is 8 writable u32s (32 bytes).
      #[allow(unsafe_code)]
      unsafe {
        let p = d8.as_mut_ptr();
        vst1q_u32(p, color4);
        vst1q_u32(p.add(4), color4);
      }
    } else {
      blend_opaque_8_neon(d8, c8, srv, sgv, sbv);
    }
  }
}

/// Packed (no `ld4`/`st4`!) uniform-color source-over in 16px/8px/4px/2px
/// chunks: every byte in `dst` multiplies by the same `inv1 = 256 - ca`,
/// narrows via `shrn`/`shrn2`, and saturating-adds the broadcast packed pixel
/// via `uqadd`.
#[target_feature(enable = "neon")]
pub(super) fn fill_span_uniform_neon(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32) {
  let ca = ca.min(255);
  if ca == 0 {
    return;
  }
  let packed = crate::pixel::pack_premultiplied_rgba(s_r, s_g, s_b, ca);
  let src16 = vreinterpretq_u8_u32(vdupq_n_u32(packed));
  let inv8 = vdupq_n_u8((256 - ca) as u8);
  let inv8_lo = vget_low_u8(inv8);
  let mut p = dst.as_mut_ptr().cast::<u8>();
  let mut rem = dst.len();
  // SAFETY: Each step advances `p` by `4 * k` bytes strictly within `dst`.
  #[allow(unsafe_code)]
  unsafe {
    if rem >= 16 {
      let mut n16 = rem >> 4;
      rem &= 15;
      while n16 != 0 {
        let d0 = vld1q_u8(p);
        let d1 = vld1q_u8(p.add(16));
        let d2 = vld1q_u8(p.add(32));
        let d3 = vld1q_u8(p.add(48));
        let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
        let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
        let a2 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d2), inv8_lo)), vmull_high_u8(d2, inv8));
        let a3 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d3), inv8_lo)), vmull_high_u8(d3, inv8));
        vst1q_u8(p, vqaddq_u8(src16, a0));
        vst1q_u8(p.add(16), vqaddq_u8(src16, a1));
        vst1q_u8(p.add(32), vqaddq_u8(src16, a2));
        vst1q_u8(p.add(48), vqaddq_u8(src16, a3));
        p = p.add(64);
        n16 -= 1;
      }
    }
    if rem >= 8 {
      let d0 = vld1q_u8(p);
      let d1 = vld1q_u8(p.add(16));
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
      let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
      vst1q_u8(p, vqaddq_u8(src16, a0));
      vst1q_u8(p.add(16), vqaddq_u8(src16, a1));
      p = p.add(32);
      rem -= 8;
    }
    if rem >= 4 {
      let d0 = vld1q_u8(p);
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
      vst1q_u8(p, vqaddq_u8(src16, a0));
      p = p.add(16);
      rem -= 4;
    }
    if rem >= 2 {
      blend_uniform_2_packed_neon(p, vget_low_u8(src16), inv8_lo);
    }
  }
}

/// Packed 4-pixel `sat_add(s, (d * (256 - s_a)) >> 8)` using the exact
/// identity `(d * (256 - s_a)) >> 8 == d - ((d * s_a + 255) >> 8)` for all
/// `d, s_a in 0..=255` (`d * s_a + 255 <= 65280 < 65536`, zero u16 overflow).
/// Emits 7 NEON instructions per 4 RGBA pixels (`tbl, umull, umull2, addhn,
/// addhn2, sub, uqadd`) — bit-exact with `over_u8_from_u8` without `ushll`/`uzp2`.
#[inline]
#[target_feature(enable = "neon")]
fn over_packed_4_neon(d: uint8x16_t, s: uint8x16_t, aidx: uint8x16_t) -> uint8x16_t {
  let sa = vqtbl1q_u8(s, aidx);
  let c255 = vdupq_n_u16(255);
  let p_lo = vmull_u8(vget_low_u8(d), vget_low_u8(sa));
  let p_hi = vmull_high_u8(d, sa);
  let sub = vaddhn_high_u16(vaddhn_u16(p_lo, c255), p_hi, c255);
  vqaddq_u8(s, vsubq_u8(d, sub))
}

/// 4-pixel packed NEON source-over for `k == 255` using `over_packed_4_neon`.
#[target_feature(enable = "neon")]
pub(super) fn composite_over_k255_neon_4(dst: &mut [u32], src: &[u32]) {
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  #[allow(unsafe_code)]
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  for (d4, s4) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
    if let [s0, s1, s2, s3] = *s4 {
      if (s0 | s1 | s2 | s3) == 0 {
        continue;
      }
      if (s0 & s1 & s2 & s3) >= 0xff00_0000 {
        // SAFETY: both chunks hold 4 u32s (16 bytes).
        #[allow(unsafe_code)]
        unsafe {
          vst1q_u32(d4.as_mut_ptr(), vld1q_u32(s4.as_ptr()));
        }
        continue;
      }
    }
    // SAFETY: both chunks hold 4 u32s (16 bytes).
    #[allow(unsafe_code)]
    unsafe {
      let s = vld1q_u8(s4.as_ptr().cast::<u8>());
      let d = vld1q_u8(d4.as_ptr().cast::<u8>());
      vst1q_u8(d4.as_mut_ptr().cast::<u8>(), over_packed_4_neon(d, s, aidx));
    }
  }
}

/// Packed 2-pixel `sat_add(s, (d * (256 - s_a)) >> 8)` using 64-bit NEON (`tbl, umull, addhn, sub, uqadd`).
#[inline]
#[target_feature(enable = "neon")]
fn over_packed_2_neon(d: uint8x8_t, s: uint8x8_t, aidx_lo: uint8x8_t) -> uint8x8_t {
  let sa = vqtbl1_u8(vcombine_u8(s, s), aidx_lo);
  let sub = vaddhn_u16(vmull_u8(d, sa), vdupq_n_u16(255));
  vqadd_u8(s, vsub_u8(d, sub))
}

#[target_feature(enable = "neon")]
pub(super) fn composite_over_neon(dst: &mut [u32], src: &[u32], k: u32) {
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  #[allow(unsafe_code)]
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  if k == 255 {
    for (dpx, spx) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
      // SAFETY: chunks_exact guarantees exactly 8 u32 (32 bytes) at both pointers.
      #[allow(unsafe_code)]
      unsafe {
        let sp = spx.as_ptr();
        let dp = dpx.as_mut_ptr();
        let s0 = vld1q_u32(sp);
        let s1 = vld1q_u32(sp.add(4));
        if vmaxvq_u32(vorrq_u32(s0, s1)) == 0 {
          continue;
        }
        if vminvq_u32(vandq_u32(s0, s1)) >= 0xff00_0000 {
          vst1q_u32(dp, s0);
          vst1q_u32(dp.add(4), s1);
          continue;
        }
        let d0 = vld1q_u8(dp.cast::<u8>());
        let d1 = vld1q_u8(dp.add(4).cast::<u8>());
        vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, vreinterpretq_u8_u32(s0), aidx));
        vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, vreinterpretq_u8_u32(s1), aidx));
      }
    }
    return;
  }
  let k_q = vdupq_n_u8(k as u8);
  let k_d = vget_low_u8(k_q);
  for (dpx, spx) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
    // SAFETY: chunks_exact guarantees exactly 8 u32 (32 bytes) at both pointers.
    #[allow(unsafe_code)]
    unsafe {
      let sp = spx.as_ptr();
      let dp = dpx.as_mut_ptr().cast::<u8>();
      let s0 = vld1q_u32(sp);
      let s1 = vld1q_u32(sp.add(4));
      if vmaxvq_u32(vorrq_u32(s0, s1)) == 0 {
        continue;
      }
      let s0_8 = vreinterpretq_u8_u32(s0);
      let s1_8 = vreinterpretq_u8_u32(s1);
      let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
      let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
      let d0 = vld1q_u8(dp);
      let d1 = vld1q_u8(dp.add(16));
      vst1q_u8(dp, over_packed_4_neon(d0, sc0, aidx));
      vst1q_u8(dp.add(16), over_packed_4_neon(d1, sc1, aidx));
    }
  }
}

/// Hoisted per-layer offscreen composite (+ fused in-place L1-hot source row
/// clearing when `CLEAR == true`): eliminates per-row `composite_over_span`
/// calls, eliminates `src_row.fill(0)` `memset@plt` calls, skips writing zeros
/// over already-zero transparent margins, and uses packed NEON for both
/// `opacity == 255` and `opacity < 255` (zero `vld4`/`vst4`).
///
/// # Safety
/// `dst_base` must be valid for reads/writes of `dst_len` `u32`s and `src_base` for reads of `src_len` `u32`s.
/// If `CLEAR`, `src_clear_base` must be valid for writes of `src_len` `u32`s and derived from the same
/// pointer as `src_base` (otherwise it is never dereferenced). The destination range must not overlap
/// the source range, and no live reference may alias either range. All row/column bounds are checked
/// internally (`width == 0` returns, `y < src_len / width`, `hi <= src_len`, `hi <= dst_len`).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_rows_impl<const CLEAR: bool>(
  dst_base: *mut u32,
  dst_len: usize,
  src_base: *const u32,
  src_clear_base: *mut u32,
  src_len: usize,
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  let clear_zero = core::hint::black_box(vdupq_n_u32(0));
  let k = u32::from(opacity);
  let k_q = vdupq_n_u8(opacity);
  let k_d = vget_low_u8(k_q);
  let inv_k8 = vdupq_n_u8((256 - k.max(1)) as u8);
  let inv_k8_lo = vget_low_u8(inv_k8);
  if width == 0 {
    return;
  }
  let src_height = src_len / width;

  for (y, &rb) in rows.iter().take(src_height).enumerate() {
    if rb.is_empty() {
      continue;
    }
    let x0 = rb.x0.min(width);
    let x1 = rb.x1.saturating_add(1).min(width);
    if x0 >= x1 {
      continue;
    }
    let lo = y * width + x0;
    let hi = y * width + x1;
    if hi > src_len {
      continue;
    }
    let len = x1 - x0;
    let do_comp = opacity != 0 && y >= comp_y0 && y < comp_y1 && hi <= dst_len;
    // SAFETY: `hi <= src_len`, `src_clear_base` is exclusively owned when `CLEAR == true`,
    // and `hi <= dst_len` whenever `do_comp == true`.
    unsafe {
      let mut sp = src_base.add(lo);
      let mut cp = if CLEAR { src_clear_base.add(lo) } else { core::ptr::null_mut() };
      if !do_comp {
        if CLEAR {
          let mut rem = len;
          while rem >= 8 {
            vst1q_u32(cp, clear_zero);
            vst1q_u32(cp.add(4), clear_zero);
            cp = cp.add(8);
            rem -= 8;
          }
          if rem >= 4 {
            vst1q_u32(cp, clear_zero);
            cp = cp.add(4);
            rem -= 4;
          }
          while rem > 0 {
            *cp = 0;
            cp = cp.add(1);
            rem -= 1;
          }
        }
        continue;
      }
      let mut dp = dst_base.add(lo);
      let mut rem = len;
      if opacity == 255 {
        while rem >= 16 {
          let sp64 = sp.cast::<u64>();
          let z0 = (sp64.read_unaligned() | sp64.add(1).read_unaligned()) | (sp64.add(2).read_unaligned() | sp64.add(3).read_unaligned());
          let z1 = (sp64.add(4).read_unaligned() | sp64.add(5).read_unaligned()) | (sp64.add(6).read_unaligned() | sp64.add(7).read_unaligned());
          if (z0 | z1) == 0 {
            sp = sp.add(16);
            if CLEAR {
              cp = cp.add(16);
            }
            dp = dp.add(16);
            rem -= 16;
            continue;
          }
          if z0 != 0 {
            let a0 = sp64.read_unaligned();
            let a1 = sp64.add(1).read_unaligned();
            let a2 = sp64.add(2).read_unaligned();
            let a3 = sp64.add(3).read_unaligned();
            if CLEAR {
              vst1q_u32(cp, clear_zero);
              vst1q_u32(cp.add(4), clear_zero);
            }
            if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let dp64 = dp.cast::<u64>();
              dp64.write_unaligned(a0);
              dp64.add(1).write_unaligned(a1);
              dp64.add(2).write_unaligned(a2);
              dp64.add(3).write_unaligned(a3);
            } else {
              let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
              let s1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
              let d0 = vld1q_u8(dp.cast::<u8>());
              let d1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, s1, aidx));
            }
          }
          if z1 != 0 {
            let a0 = sp64.add(4).read_unaligned();
            let a1 = sp64.add(5).read_unaligned();
            let a2 = sp64.add(6).read_unaligned();
            let a3 = sp64.add(7).read_unaligned();
            if CLEAR {
              vst1q_u32(cp.add(8), clear_zero);
              vst1q_u32(cp.add(12), clear_zero);
            }
            if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let dp64 = dp.add(8).cast::<u64>();
              dp64.write_unaligned(a0);
              dp64.add(1).write_unaligned(a1);
              dp64.add(2).write_unaligned(a2);
              dp64.add(3).write_unaligned(a3);
            } else {
              let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
              let s1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
              let d0 = vld1q_u8(dp.add(8).cast::<u8>());
              let d1 = vld1q_u8(dp.add(12).cast::<u8>());
              vst1q_u8(dp.add(8).cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
              vst1q_u8(dp.add(12).cast::<u8>(), over_packed_4_neon(d1, s1, aidx));
            }
          }
          sp = sp.add(16);
          if CLEAR {
            cp = cp.add(16);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        while rem >= 8 {
          let sp64 = sp.cast::<u64>();
          let a0 = sp64.read_unaligned();
          let a1 = sp64.add(1).read_unaligned();
          let a2 = sp64.add(2).read_unaligned();
          let a3 = sp64.add(3).read_unaligned();
          if (a0 | a1 | a2 | a3) != 0 {
            if CLEAR {
              vst1q_u32(cp, clear_zero);
              vst1q_u32(cp.add(4), clear_zero);
            }
            if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let dp64 = dp.cast::<u64>();
              dp64.write_unaligned(a0);
              dp64.add(1).write_unaligned(a1);
              dp64.add(2).write_unaligned(a2);
              dp64.add(3).write_unaligned(a3);
            } else {
              let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
              let s1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
              let d0 = vld1q_u8(dp.cast::<u8>());
              let d1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, s1, aidx));
            }
          }
          sp = sp.add(8);
          if CLEAR {
            cp = cp.add(8);
          }
          dp = dp.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let sp64 = sp.cast::<u64>();
          let a0 = sp64.read_unaligned();
          let a1 = sp64.add(1).read_unaligned();
          if (a0 | a1) != 0 {
            if CLEAR {
              vst1q_u32(cp, clear_zero);
            }
            if ((a0 & a1) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let dp64 = dp.cast::<u64>();
              dp64.write_unaligned(a0);
              dp64.add(1).write_unaligned(a1);
            } else {
              let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
              let d0 = vld1q_u8(dp.cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
            }
          }
          sp = sp.add(4);
          if CLEAR {
            cp = cp.add(4);
          }
          dp = dp.add(4);
          rem -= 4;
        }
        while rem > 0 {
          let s = *sp;
          if s != 0 {
            if CLEAR {
              *cp = 0;
            }
            super::over_px_k255(&mut *dp, s);
          }
          sp = sp.add(1);
          if CLEAR {
            cp = cp.add(1);
          }
          dp = dp.add(1);
          rem -= 1;
        }
      } else {
        while rem >= 16 {
          let sp64 = sp.cast::<u64>();
          let z0 = (sp64.read_unaligned() | sp64.add(1).read_unaligned()) | (sp64.add(2).read_unaligned() | sp64.add(3).read_unaligned());
          let z1 = (sp64.add(4).read_unaligned() | sp64.add(5).read_unaligned()) | (sp64.add(6).read_unaligned() | sp64.add(7).read_unaligned());
          if (z0 | z1) == 0 {
            sp = sp.add(16);
            if CLEAR {
              cp = cp.add(16);
            }
            dp = dp.add(16);
            rem -= 16;
            continue;
          }
          if z0 != 0 {
            let a0 = sp64.read_unaligned();
            let a1 = sp64.add(1).read_unaligned();
            let a2 = sp64.add(2).read_unaligned();
            let a3 = sp64.add(3).read_unaligned();
            if CLEAR {
              vst1q_u32(cp, clear_zero);
              vst1q_u32(cp.add(4), clear_zero);
            }
            let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            let s1_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
            let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
            let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
            let d0 = vld1q_u8(dp.cast::<u8>());
            let d1 = vld1q_u8(dp.add(4).cast::<u8>());
            if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let att0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv_k8_lo)), vmull_high_u8(d0, inv_k8));
              let att1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv_k8_lo)), vmull_high_u8(d1, inv_k8));
              vst1q_u8(dp.cast::<u8>(), vqaddq_u8(sc0, att0));
              vst1q_u8(dp.add(4).cast::<u8>(), vqaddq_u8(sc1, att1));
            } else {
              vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
            }
          }
          if z1 != 0 {
            let a0 = sp64.add(4).read_unaligned();
            let a1 = sp64.add(5).read_unaligned();
            let a2 = sp64.add(6).read_unaligned();
            let a3 = sp64.add(7).read_unaligned();
            if CLEAR {
              vst1q_u32(cp.add(8), clear_zero);
              vst1q_u32(cp.add(12), clear_zero);
            }
            let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            let s1_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
            let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
            let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
            let d0 = vld1q_u8(dp.add(8).cast::<u8>());
            let d1 = vld1q_u8(dp.add(12).cast::<u8>());
            if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
              let att0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv_k8_lo)), vmull_high_u8(d0, inv_k8));
              let att1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv_k8_lo)), vmull_high_u8(d1, inv_k8));
              vst1q_u8(dp.add(8).cast::<u8>(), vqaddq_u8(sc0, att0));
              vst1q_u8(dp.add(12).cast::<u8>(), vqaddq_u8(sc1, att1));
            } else {
              vst1q_u8(dp.add(8).cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
              vst1q_u8(dp.add(12).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
            }
          }
          sp = sp.add(16);
          if CLEAR {
            cp = cp.add(16);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        while rem >= 8 {
          let sp64 = sp.cast::<u64>();
          let a0 = sp64.read_unaligned();
          let a1 = sp64.add(1).read_unaligned();
          let a2 = sp64.add(2).read_unaligned();
          let a3 = sp64.add(3).read_unaligned();
          if (a0 | a1 | a2 | a3) != 0 {
            if CLEAR {
              vst1q_u32(cp, clear_zero);
              vst1q_u32(cp.add(4), clear_zero);
            }
            let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            let s1_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
            let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
            let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
            let d0 = vld1q_u8(dp.cast::<u8>());
            let d1 = vld1q_u8(dp.add(4).cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
            vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
          }
          sp = sp.add(8);
          if CLEAR {
            cp = cp.add(8);
          }
          dp = dp.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let sp64 = sp.cast::<u64>();
          let a0 = sp64.read_unaligned();
          let a1 = sp64.add(1).read_unaligned();
          if (a0 | a1) != 0 {
            if CLEAR {
              vst1q_u32(cp, clear_zero);
            }
            let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
            let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
            let d0 = vld1q_u8(dp.cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
          }
          sp = sp.add(4);
          if CLEAR {
            cp = cp.add(4);
          }
          dp = dp.add(4);
          rem -= 4;
        }
        while rem > 0 {
          let s = *sp;
          if s != 0 {
            if CLEAR {
              *cp = 0;
            }
            let s_rb = super::div255_round_pair(s & 0x00ff_00ff, k);
            let s_ga_hi = super::div255_round_pair_hi((s >> 8) & 0x00ff_00ff, k);
            let scaled = s_rb | s_ga_hi;
            if scaled != 0 {
              super::over_px_k255(&mut *dp, scaled);
            }
          }
          sp = sp.add(1);
          if CLEAR {
            cp = cp.add(1);
          }
          dp = dp.add(1);
          rem -= 1;
        }
      }
    }
  }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_neon<const CLEAR: bool>(
  destination: &mut [u32],
  source: &mut [u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  // Read both lengths first, then derive each buffer's pointer(s) from ONE
  // `as_mut_ptr()` so no later reborrow of `source`/`destination` can
  // invalidate them (Stacked/Tree Borrows).
  let dst_len = destination.len();
  let src_len = source.len();
  let dst_ptr = destination.as_mut_ptr();
  let src_ptr = source.as_mut_ptr();
  // SAFETY: `dst_ptr`/`src_ptr` come from two disjoint `&mut` slices of lengths `dst_len`/`src_len`;
  // both source pointers share one provenance; `composite_over_rows_impl` bounds-checks every row.
  #[allow(unsafe_code)]
  unsafe {
    composite_over_rows_impl::<CLEAR>(
      dst_ptr,
      dst_len,
      src_ptr.cast_const(),
      src_ptr,
      src_len,
      width,
      rows,
      comp_y0,
      comp_y1,
      opacity,
    );
  }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_ro_neon(
  destination: &mut [u32],
  source: &[u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  let dst_len = destination.len();
  let dst_ptr = destination.as_mut_ptr();
  // SAFETY: `dst_ptr`/`source` are a disjoint `&mut`/`&` pair of lengths `dst_len`/`source.len()`;
  // `CLEAR == false` never dereferences `src_clear_base`; the impl bounds-checks every row.
  #[allow(unsafe_code)]
  unsafe {
    composite_over_rows_impl::<false>(
      dst_ptr,
      dst_len,
      source.as_ptr(),
      core::ptr::null_mut(),
      source.len(),
      width,
      rows,
      comp_y0,
      comp_y1,
      opacity,
    );
  }
}

/// Hoisted per-shape cached `PlaneData::Src` gradient replay on ARM64 NEON:
/// hoists `aidx`/`k_q` once per shape, handles 8px/4px/scalar tails inline
/// (eliminating per-row `composite_over_span` + `composite_over_scalar` calls).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn composite_over_src_rows_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  src_data: &[u32],
  opacity: u8,
  dst_clear: bool,
  track_rows: bool,

  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  if opacity == 0 || w == 0 || h == 0 {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let full_op = opacity == 255;
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  #[allow(unsafe_code)]
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  let aidx_lo = vget_low_u8(aidx);
  let k = u32::from(opacity);
  let k_q = vdupq_n_u8(opacity);
  let k_d = vget_low_u8(k_q);
  let inv_k8 = vdupq_n_u8((256 - k) as u8);
  let inv_k8_lo = vget_low_u8(inv_k8);
  let h_eff = h.min(pixels.len() / w);
  let px_base = pixels.as_mut_ptr();
  let src_len = src_data.len();
  let src_base = src_data.as_ptr();
  let mut off = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    let x1 = x0 + len;
    let src_hi = off + len;
    if y >= h_eff || x1 > w || src_hi > src_len {
      break;
    }
    if len == 0 {
      continue;
    }
    min_x = min_x.min(x0);
    max_x = max_x.max(x1);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if track_rows {
      on_row(y, x0, x1);
    }
    // SAFETY: `y < h_eff <= pixels.len() / w`, `x0 + len <= w`, and `off + len <= src_len`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(y * w + x0);
      let mut sp = src_base.add(off);
      let mut rem = len;
      if full_op {
        if dst_clear {
          core::ptr::copy_nonoverlapping(sp, dp, len);
        } else {
          if rem >= 4 {
            while rem >= 8 {
              let sp64 = sp.cast::<u64>();
              let a0 = sp64.read_unaligned();
              let a1 = sp64.add(1).read_unaligned();
              let a2 = sp64.add(2).read_unaligned();
              let a3 = sp64.add(3).read_unaligned();
              if (a0 | a1 | a2 | a3) != 0 {
                if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
                  let dp64 = dp.cast::<u64>();
                  dp64.write_unaligned(a0);
                  dp64.add(1).write_unaligned(a1);
                  dp64.add(2).write_unaligned(a2);
                  dp64.add(3).write_unaligned(a3);
                } else {
                  let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
                  let s1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, s1, aidx));
                }
              }
              sp = sp.add(8);
              dp = dp.add(8);
              rem -= 8;
            }
            if rem >= 4 {
              let sp64 = sp.cast::<u64>();
              let a0 = sp64.read_unaligned();
              let a1 = sp64.add(1).read_unaligned();
              if (a0 | a1) != 0 {
                if ((a0 & a1) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
                  let dp64 = dp.cast::<u64>();
                  dp64.write_unaligned(a0);
                  dp64.add(1).write_unaligned(a1);
                } else {
                  let s0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, s0, aidx));
                }
              }
              sp = sp.add(4);
              dp = dp.add(4);
              rem -= 4;
            }
          }
          if rem >= 2 {
            let a0 = sp.cast::<u64>().read_unaligned();
            if a0 != 0 {
              if (a0 & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
                dp.cast::<u64>().write_unaligned(a0);
              } else {
                let s0 = vreinterpret_u8_u64(vcreate_u64(a0));
                let d0 = vld1_u8(dp.cast::<u8>());
                vst1_u8(dp.cast::<u8>(), over_packed_2_neon(d0, s0, aidx_lo));
              }
            }
            sp = sp.add(2);
            dp = dp.add(2);
            rem -= 2;
          }
          if rem != 0 {
            let s = *sp;
            if s != 0 {
              super::over_px_k255(&mut *dp, s);
            }
          }
        }
      } else {
        if rem >= 4 {
          if dst_clear {
            while rem >= 8 {
              let sp64 = sp.cast::<u64>();
              let a0 = sp64.read_unaligned();
              let a1 = sp64.add(1).read_unaligned();
              let a2 = sp64.add(2).read_unaligned();
              let a3 = sp64.add(3).read_unaligned();
              if (a0 | a1 | a2 | a3) != 0 {
                let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
                let s1_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
                let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
                let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
                vst1q_u8(dp.cast::<u8>(), sc0);
                vst1q_u8(dp.add(4).cast::<u8>(), sc1);
              }
              sp = sp.add(8);
              dp = dp.add(8);
              rem -= 8;
            }
          } else {
            while rem >= 8 {
              let sp64 = sp.cast::<u64>();
              let a0 = sp64.read_unaligned();
              let a1 = sp64.add(1).read_unaligned();
              let a2 = sp64.add(2).read_unaligned();
              let a3 = sp64.add(3).read_unaligned();
              if (a0 | a1 | a2 | a3) != 0 {
                let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
                let s1_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a2), vcreate_u64(a3)));
                let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
                let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s1_8), k_d)), vmull_high_u8(s1_8, k_q));
                let d0 = vld1q_u8(dp.cast::<u8>());
                let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                if ((a0 & a1 & a2 & a3) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
                  let att0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv_k8_lo)), vmull_high_u8(d0, inv_k8));
                  let att1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv_k8_lo)), vmull_high_u8(d1, inv_k8));
                  vst1q_u8(dp.cast::<u8>(), vqaddq_u8(sc0, att0));
                  vst1q_u8(dp.add(4).cast::<u8>(), vqaddq_u8(sc1, att1));
                } else {
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
                }
              }
              sp = sp.add(8);
              dp = dp.add(8);
              rem -= 8;
            }
          }
          if rem >= 4 {
            let sp64 = sp.cast::<u64>();
            let a0 = sp64.read_unaligned();
            let a1 = sp64.add(1).read_unaligned();
            if (a0 | a1) != 0 {
              let s0_8 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(a0), vcreate_u64(a1)));
              let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(s0_8), k_d)), vmull_high_u8(s0_8, k_q));
              if dst_clear {
                vst1q_u8(dp.cast::<u8>(), sc0);
              } else {
                let d0 = vld1q_u8(dp.cast::<u8>());
                vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
              }
            }
            sp = sp.add(4);
            dp = dp.add(4);
            rem -= 4;
          }
        }
        if rem >= 2 {
          let a0 = sp.cast::<u64>().read_unaligned();
          if a0 != 0 {
            let s0_8 = vreinterpret_u8_u64(vcreate_u64(a0));
            let sc0 = div255_round_u8(vmull_u8(s0_8, k_d));
            if dst_clear {
              vst1_u8(dp.cast::<u8>(), sc0);
            } else {
              let d0 = vld1_u8(dp.cast::<u8>());
              vst1_u8(dp.cast::<u8>(), over_packed_2_neon(d0, sc0, aidx_lo));
            }
          }
          sp = sp.add(2);
          dp = dp.add(2);
          rem -= 2;
        }
        if rem != 0 {
          let s = *sp;
          if s != 0 {
            let s_rb = super::div255_round_pair(s & 0x00ff_00ff, k);
            let s_ga_hi = super::div255_round_pair_hi((s >> 8) & 0x00ff_00ff, k);
            let scaled = s_rb | s_ga_hi;
            if scaled != 0 {
              if dst_clear {
                *dp = scaled;
              } else {
                super::over_px_k255(&mut *dp, scaled);
              }
            }
          }
        }
      }
    }
    off = src_hi;
  }
  (min_x, max_x, min_y, max_y)
}

#[target_feature(enable = "neon")]
pub(super) fn apply_matte_alpha_neon(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  let opacity = vdup_n_u8(source_opacity);
  let full = vdupq_n_u16(255);
  for (dpx, spx) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
    // SAFETY: chunks_exact guarantees exactly 8 u32 (32 bytes) at
    // both pointers.
    #[allow(unsafe_code)]
    let s4 = unsafe { vld4_u8(spx.as_ptr().cast::<u8>()) };
    let mut f = div255_round(vmull_u8(s4.3, opacity));
    if inverted {
      f = vsubq_u16(full, f);
    }
    if vminvq_u16(vceqq_u16(f, full)) == 0xFFFF {
      continue;
    }
    // SAFETY: chunks_exact guarantees exactly 8 u32 (32 bytes) at the pointer.
    #[allow(unsafe_code)]
    let d4 = unsafe { vld4_u8(dpx.as_ptr().cast::<u8>()) };
    let fu8 = vmovn_u16(f);
    let out = uint8x8x4_t(
      div255_round_u8(vmull_u8(d4.0, fu8)),
      div255_round_u8(vmull_u8(d4.1, fu8)),
      div255_round_u8(vmull_u8(d4.2, fu8)),
      div255_round_u8(vmull_u8(d4.3, fu8)),
    );
    // SAFETY: same 32-byte span as the load above.
    #[allow(unsafe_code)]
    unsafe {
      vst4_u8(dpx.as_mut_ptr().cast::<u8>(), out)
    };
  }
}

/// 4-lane LUT gather from a 1024-entry LUT. Packs stores as 2× 64-bit
/// writes instead of 4× 32-bit writes.
///
/// `#[inline(always)]` without `#[target_feature]`: NEON is part of the baseline
/// feature set of every aarch64 target (so the intrinsics are callable here), and
/// forced inlining keeps codegen identical to before the `& 1023` index masks were
/// added (the extra IR ops otherwise tipped one call site out of line).
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s and must not alias `out`. Indices are masked
/// with `& 1023` here, so any `idx` value is in bounds; `out.len() < 4` is a no-op.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn gather4_unchecked_1024(lut_ptr: *const u32, idx: uint32x4_t, out: &mut [u32]) {
  // SAFETY: NEON is in the baseline feature set of every aarch64 target (this module is
  // `cfg(target_arch = "aarch64")`), so these register-only intrinsics are always available.
  let k = unsafe { vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx))) };
  if out.len() >= 4 {
    // SAFETY: every index is masked with `& 1023` and `lut_ptr` has 1024 readable entries
    // (`# Safety`); `out.len() >= 4` was just checked, so the two 8-byte writes fit in `out`.
    unsafe {
      let p0 = *lut_ptr.add((k & 1023) as usize);
      let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
      let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
      let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
      let op = out.as_mut_ptr().cast::<u64>();
      op.write_unaligned(u64::from(p0) | (u64::from(p1) << 32));
      op.add(1).write_unaligned(u64::from(p2) | (u64::from(p3) << 32));
    }
  }
}

/// Zero-STLF 8-lane LUT gather + premultiplied source-over (`k = 255`):
/// packs 8× u32 indices (`< 1024`) into 2× u64 via `vmovn_u32` (2 NEON→GPR
/// moves instead of 8), batches all-zero skip and all-opaque store in GPRs,
/// then packs directly into NEON via `vcombine_u64` (zero stack bounce!).
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s; `dp` must be valid for reads and writes of
/// 32 bytes (8 pixels) and not overlap the LUT. Indices are masked with `& 1023` here.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn gather8_blend_k255_unchecked_1024(lut_ptr: *const u32, idx0: uint32x4_t, idx1: uint32x4_t, dp: *mut u8, aidx: uint8x16_t) {
  let k0 = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx0)));
  let k1 = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx1)));
  // SAFETY: every index is masked with `& 1023` and `lut_ptr` has 1024 readable entries;
  // `dp` has 32 readable/writable bytes (`# Safety`).
  unsafe {
    let p0 = *lut_ptr.add((k0 & 1023) as usize);
    let p1 = *lut_ptr.add(((k0 >> 16) & 1023) as usize);
    let p2 = *lut_ptr.add(((k0 >> 32) & 1023) as usize);
    let p3 = *lut_ptr.add(((k0 >> 48) & 1023) as usize);
    let p4 = *lut_ptr.add((k1 & 1023) as usize);
    let p5 = *lut_ptr.add(((k1 >> 16) & 1023) as usize);
    let p6 = *lut_ptr.add(((k1 >> 32) & 1023) as usize);
    let p7 = *lut_ptr.add(((k1 >> 48) & 1023) as usize);
    let lo0 = u64::from(p0) | (u64::from(p1) << 32);
    let hi0 = u64::from(p2) | (u64::from(p3) << 32);
    let lo1 = u64::from(p4) | (u64::from(p5) << 32);
    let hi1 = u64::from(p6) | (u64::from(p7) << 32);
    if (lo0 | hi0 | lo1 | hi1) == 0 {
      return;
    }
    if ((lo0 & hi0 & lo1 & hi1) & 0xff00_0000_ff00_0000) == 0xff00_0000_ff00_0000 {
      let wp = dp.cast::<u64>();
      wp.write_unaligned(lo0);
      wp.add(1).write_unaligned(hi0);
      wp.add(2).write_unaligned(lo1);
      wp.add(3).write_unaligned(hi1);
      return;
    }
    let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
    let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
    let dv0 = vld1q_u8(dp);
    let dv1 = vld1q_u8(dp.add(16));
    vst1q_u8(dp, over_packed_4_neon(dv0, sv0, aidx));
    vst1q_u8(dp.add(16), over_packed_4_neon(dv1, sv1, aidx));
  }
}

/// Zero-STLF 4-lane LUT gather + premultiplied source-over (`k = 255`):
/// packs gathered pixels directly from GPRs into a NEON register via
/// `vcombine_u64(vcreate_u64(..), vcreate_u64(..))`, avoiding the 4B-store →
/// 16B-load Store-to-Load Forwarding hazard of the old stack `[u32; 8]` bounce.
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s; `dp` must be valid for reads and writes of
/// 16 bytes (4 pixels) and not overlap the LUT. Indices are masked with `& 1023` here.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn gather4_blend_k255_unchecked_1024(lut_ptr: *const u32, idx: uint32x4_t, dp: *mut u8, aidx: uint8x16_t) {
  let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
  // SAFETY: every index is masked with `& 1023` and `lut_ptr` has 1024 readable entries;
  // `dp` has 16 readable/writable bytes (4 `u32` pixels) per `# Safety`.
  unsafe {
    let p0 = *lut_ptr.add((k & 1023) as usize);
    let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
    let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
    let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
    if (p0 | p1 | p2 | p3) == 0 {
      return;
    }
    let lo = u64::from(p0) | (u64::from(p1) << 32);
    let hi = u64::from(p2) | (u64::from(p3) << 32);
    if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
      let wp = dp.cast::<u64>();
      wp.write_unaligned(lo);
      wp.add(1).write_unaligned(hi);
      return;
    }
    let sv = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
    let dv = vld1q_u8(dp);
    vst1q_u8(dp, over_packed_4_neon(dv, sv, aidx));
  }
}

/// Zero-STLF 4-lane LUT gather + coverage-modulated premultiplied source-over:
/// scales all 4 gathered LUT pixels by their 4 coverage bytes `cov4` in NEON
/// and source-overs into `dp` — eliminates scalar edge `.sqrt()` completely.
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s; `dp` must be valid for reads and writes of
/// 16 bytes (4 pixels) and not overlap the LUT. Indices are masked with `& 1023` here.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code, dead_code)]
unsafe fn gather4_blend_cov_unchecked_1024(lut_ptr: *const u32, idx: uint32x4_t, cov4: u32, dp: *mut u8, aidx: uint8x16_t, idx_tbl: uint8x16_t) {
  let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
  // SAFETY: every index is masked with `& 1023` and `lut_ptr` has 1024 readable entries;
  // `dp` has 16 readable/writable bytes (4 `u32` pixels) per `# Safety`.
  unsafe {
    let p0 = *lut_ptr.add((k & 1023) as usize);
    let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
    let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
    let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
    if (p0 | p1 | p2 | p3) == 0 {
      return;
    }
    let lo = u64::from(p0) | (u64::from(p1) << 32);
    let hi = u64::from(p2) | (u64::from(p3) << 32);
    let sv_raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
    let cov16 = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(cov4)), idx_tbl);
    let s_lo = div255_round_u8(vmull_u8(vget_low_u8(sv_raw), vget_low_u8(cov16)));
    let sv = div255_round_high_u8(s_lo, vmull_high_u8(sv_raw, cov16));
    let dv = vld1q_u8(dp);
    vst1q_u8(dp, over_packed_4_neon(dv, sv, aidx));
  }
}


  /// NEON 4-pixel-at-a-time range LUT smoothness detector (~20-40 ns).
  ///
  /// # Safety
  /// No caller obligations: NEON is baseline on every aarch64 target, `lut.len() == 1024` and
  /// `start < 1016` are checked here, and all reads are bounded by `1024 - stride`.
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  unsafe fn lut_smooth_step_range_neon(lut: &[u32], start: usize, a_per_px: f32, max_lsb: u8, allow_32: bool) -> u8 {
    use core::arch::aarch64::{vabdq_u8, vmaxq_u8, vmaxvq_u8};
    if lut.len() != 1024 || start >= 1016 {
      return 1;
    }
    let base = lut.as_ptr().cast::<u8>();
    let max_diff_stride = |stride_px: usize| -> u8 {
      if stride_px == 0 || start + stride_px >= 1024 {
        return 0;
      }
      let n = 1024 - stride_px;
      let mut acc = vdupq_n_u8(0);
      let stride_b = stride_px * 4;
      let mut i = start;
      // SAFETY: `i + 4 <= n == 1024 - stride_px`, so `i*4 + 16 <= 4096` and `i*4 + stride_b + 16 <= 4096`.
      unsafe {
        while i + 4 <= n {
          let a = vld1q_u8(base.add(i * 4));
          let b = vld1q_u8(base.add(i * 4 + stride_b));
          acc = vmaxq_u8(acc, vabdq_u8(a, b));
          i += 4;
        }
        let mut mx = vmaxvq_u8(acc);
        while i < n {
          let p0 = *lut.get_unchecked(i);
          let p1 = *lut.get_unchecked(i + stride_px);
          let d = (p0 & 0xff)
            .abs_diff(p1 & 0xff)
            .max(((p0 >> 8) & 0xff).abs_diff((p1 >> 8) & 0xff))
            .max(((p0 >> 16) & 0xff).abs_diff((p1 >> 16) & 0xff))
            .max((p0 >> 24).abs_diff(p1 >> 24)) as u8;
          if d > mx {
            mx = d;
          }
          i += 1;
        }
        mx
      }
    };
    let max1 = max_diff_stride(1);
    if max1 > max_lsb {
      return 1;
    }
    let step2 = (0.5 * a_per_px).ceil() as usize;
    if step2 >= 96 || (step2 > 1 && max_diff_stride(step2) > max_lsb) {
      return 1;
    }
    let step4 = (1.5 * a_per_px).ceil() as usize;
    if step4 >= 96 || max_diff_stride(step4) > max_lsb {
      return 2;
    }
    let step8 = (3.5 * a_per_px).ceil() as usize;
    if step8 >= 96 || max_diff_stride(step8) > max_lsb {
      return 4;
    }
    let step16 = (7.5 * a_per_px).ceil() as usize;
    if step16 >= 96 {
      return 8;
    }
    let d16 = max_diff_stride(step16);
    if d16 > max_lsb {
      return 8;
    }
    if allow_32 && d16 <= 2 {
      let step32 = (15.5 * a_per_px).ceil() as usize;
      if step32 < 96 && max_diff_stride(step32) <= 2 {
        return 32;
      }
    }
    16
  }

  /// # Safety
  /// No caller obligations (see `lut_smooth_step_range_neon`); `unsafe` is kept for parity with
  /// the x86 dispatch signatures.
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  pub(super) unsafe fn radial_lut_smooth_step_neon(lut: &[u32], a_per_px: f32) -> u8 {
    // SAFETY: both fns are `#[target_feature(enable = "neon")]` (NEON is baseline on aarch64);
    // `lut_smooth_step_range_neon` has no caller obligations (it checks `lut.len() == 1024` itself).
    unsafe { lut_smooth_step_range_neon(lut, 0, a_per_px, 4, true) }
  }

  /// # Safety
  /// No caller obligations (see `lut_smooth_step_range_neon`); `unsafe` is kept for parity with
  /// the x86 dispatch signatures.
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  pub(super) unsafe fn radial_lut_smooth_step_range_neon(lut: &[u32], start: usize, a_per_px: f32) -> u8 {
    // SAFETY: both fns are `#[target_feature(enable = "neon")]` (NEON is baseline on aarch64);
    // `lut_smooth_step_range_neon` has no caller obligations (it checks `lut.len() == 1024` itself).
    unsafe { lut_smooth_step_range_neon(lut, start, a_per_px, 2, true) }
  }

  /// # Safety
  /// No caller obligations (see `lut_smooth_step_range_neon`); `unsafe` is kept for parity with
  /// the x86 dispatch signatures.
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  pub(super) unsafe fn linear_lut_smooth_step_neon(lut: &[u32], a_per_px: f32) -> u8 {
    // SAFETY: both fns are `#[target_feature(enable = "neon")]` (NEON is baseline on aarch64);
    // `lut_smooth_step_range_neon` has no caller obligations (it checks `lut.len() == 1024` itself).
    unsafe { lut_smooth_step_range_neon(lut, 0, a_per_px, 2, false) }
  }

  use super::RadialHoisted;

  /// Static 8-pixel (2-vector interleaved) uniform premultiplied source-over on ARM64 NEON.
  ///
  /// # Safety
  /// `p` must be valid for reads and writes of 32 bytes (8 pixels) and not aliased by a live reference.
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  unsafe fn blend_uniform_8_packed_neon(p: *mut u8, src16: uint8x16_t, inv8: uint8x16_t) {
    // SAFETY: Caller guarantees `p` points to at least 32 writable bytes (8 pixels).
    unsafe {
      let inv8_lo = vget_low_u8(inv8);
      let d0 = vld1q_u8(p);
      let d1 = vld1q_u8(p.add(16));
      let a0 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d0), inv8_lo)), vmull_high_u8(d0, inv8));
      let a1 = vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(vmull_u8(vget_low_u8(d1), inv8_lo)), vmull_high_u8(d1, inv8));
      vst1q_u8(p, vqaddq_u8(src16, a0));
      vst1q_u8(p.add(16), vqaddq_u8(src16, a1));
    }
  }

  /// Emits 4 radial LUT samples (`BLOCK8 * 8` pixels each) on ARM64 NEON with
  /// zero sample-equality branch mispredictions and fast all-zero / all-opaque paths.
  ///
  /// # Safety
  /// `dp` must be valid for reads and writes of `4 * BLOCK8 * 8` `u32`s and not aliased by a live reference.
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(unsafe_code)]
  unsafe fn emit_radial_4blocks_neon<const OPAQUE_LUT: bool, const BLOCK8: usize>(dp: *mut u32, ps: [u32; 4]) {
    // SAFETY: Caller guarantees `dp` points to `4 * BLOCK8 * 8` writable `u32` pixels.
    unsafe {
      let store_block = |dst: *mut u32, sv: uint32x4_t| {
        for k in 0..BLOCK8 {
          vst1q_u32(dst.add(k * 8), sv);
          vst1q_u32(dst.add(k * 8 + 4), sv);
        }
      };
      if OPAQUE_LUT {
        for (bi, &px) in ps.iter().enumerate() {
          store_block(dp.add(bi * BLOCK8 * 8), vdupq_n_u32(px));
        }
      } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
        if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
          for (bi, &px) in ps.iter().enumerate() {
            store_block(dp.add(bi * BLOCK8 * 8), vdupq_n_u32(px));
          }
        } else {
          for (bi, &px) in ps.iter().enumerate() {
            let sa = px >> 24;
            if sa == 0 {
              continue;
            }
            let dst = dp.add(bi * BLOCK8 * 8);
            let sv = vdupq_n_u32(px);
            if sa == 255 {
              store_block(dst, sv);
            } else {
              let src16 = vreinterpretq_u8_u32(sv);
              let inv8 = vdupq_n_u8((256 - sa) as u8);
              for k in 0..BLOCK8 {
                blend_uniform_8_packed_neon(dst.add(k * 8).cast::<u8>(), src16, inv8);
              }
            }
          }
        }
      }
    }
  }

  /// Out-of-line full-coverage (`cov == 255`) radial gradient span evaluator with
  /// compact AAPCS signature (zero stack SIMD arguments), zero `db_zero` inner-loop branches,
  /// and software-pipelined `vsqrtq_f32` hiding 12-cycle `fsqrt` latency behind NEON stores/blends.
  ///
  /// # Safety
  /// `lut_ptr` must be valid for reads of 1024 `u32`s for the duration of the call and must not
  /// point into `dst`. Every LUT index is masked with `& 1023`, so no index/`ctx` precondition exists.
  #[inline(never)]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  pub(crate) unsafe fn radial_span_full_precomputed<const OPAQUE_LUT: bool>(
    dst: &mut [u32],
    lut_ptr: *const u32,
    ctx: &RadialHoisted,
    smooth_step: u8,
    row_sx0: f32,
    row_sy0: f32,
    x0: usize,
  ) {
    let n = dst.len();
    if n == 0 {
      return;
    }
    let mut dp = dst.as_mut_ptr();
    let mut rem = n;
    let mut cur_x0 = x0;
    let sdav = vdupq_n_f32(ctx.sda);
    let sdbv = vdupq_n_f32(ctx.sdb);
    let max_sv = vdupq_n_f32(1023.0);
    // SAFETY: memory: `dp` starts at `dst.as_mut_ptr()` and every path stores exactly the
    // number of pixels it subtracts from `rem` (128/64/32/16/8/4/1), so all stores stay in
    // `dst[..n]`; `from_raw_parts_mut(dp, 4)` only runs with `rem >= 4`. LUT reads: every
    // index is masked with `& 1023` and `lut_ptr` has 1024 readable entries (`# Safety`).
    // `to_int_unchecked`: `sqrt(..).min(1023.0)` maps NaN/inf to 1023, so the arg is finite
    // in `[0.5, 1023.5]`.
    unsafe {
      // Smooth 32x horizontal radial path (128 pixels per single `vsqrtq_f32` + 4 LUT loads).
      if smooth_step == 32 && rem >= 128 {
        let start_col_f = (cur_x0 as i32) as f32;
        let mid32_arr = [15.5f32, 47.5, 79.5, 111.5];
        let mid32 = vld1q_f32(mid32_arr.as_ptr());
        let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), mid32, sdav);
        let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), mid32, sdbv);
        let step128_x = vdupq_n_f32(128.0 * ctx.sda);
        let step128_y = vdupq_n_f32(128.0 * ctx.sdb);
        let mut sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
        loop {
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let ps = [
            *lut_ptr.add((k & 1023) as usize),
            *lut_ptr.add(((k >> 16) & 1023) as usize),
            *lut_ptr.add(((k >> 32) & 1023) as usize),
            *lut_ptr.add(((k >> 48) & 1023) as usize),
          ];
          rem -= 128;
          if rem >= 128 {
            sx_k = vaddq_f32(sx_k, step128_x);
            sy_k = vaddq_f32(sy_k, step128_y);
            sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
            emit_radial_4blocks_neon::<OPAQUE_LUT, 4>(dp, ps);
            dp = dp.add(128);
          } else {
            emit_radial_4blocks_neon::<OPAQUE_LUT, 4>(dp, ps);
            dp = dp.add(128);
            break;
          }
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      // Smooth 16x horizontal radial path (64 pixels per single `vsqrtq_f32` + 4 LUT loads).
      if smooth_step >= 16 && rem >= 64 {
        let start_col_f = (cur_x0 as i32) as f32;
        let mid16_arr = [7.5f32, 23.5, 39.5, 55.5];
        let mid16 = vld1q_f32(mid16_arr.as_ptr());
        let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), mid16, sdav);
        let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), mid16, sdbv);
        let step64_x = vdupq_n_f32(64.0 * ctx.sda);
        let step64_y = vdupq_n_f32(64.0 * ctx.sdb);
        let mut sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
        loop {
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let ps = [
            *lut_ptr.add((k & 1023) as usize),
            *lut_ptr.add(((k >> 16) & 1023) as usize),
            *lut_ptr.add(((k >> 32) & 1023) as usize),
            *lut_ptr.add(((k >> 48) & 1023) as usize),
          ];
          rem -= 64;
          if rem >= 64 {
            sx_k = vaddq_f32(sx_k, step64_x);
            sy_k = vaddq_f32(sy_k, step64_y);
            sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
            emit_radial_4blocks_neon::<OPAQUE_LUT, 2>(dp, ps);
            dp = dp.add(64);
          } else {
            emit_radial_4blocks_neon::<OPAQUE_LUT, 2>(dp, ps);
            dp = dp.add(64);
            break;
          }
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      // Smooth 8x horizontal radial path (32 pixels per single `vsqrtq_f32` + 4 LUT loads).
      if smooth_step >= 8 && rem >= 32 {
        let start_col_f = (cur_x0 as i32) as f32;
        let mid8_arr = [3.5f32, 11.5, 19.5, 27.5];
        let mid8 = vld1q_f32(mid8_arr.as_ptr());
        let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), mid8, sdav);
        let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), mid8, sdbv);
        let step32_x = vdupq_n_f32(32.0 * ctx.sda);
        let step32_y = vdupq_n_f32(32.0 * ctx.sdb);
        let mut sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
        loop {
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let ps = [
            *lut_ptr.add((k & 1023) as usize),
            *lut_ptr.add(((k >> 16) & 1023) as usize),
            *lut_ptr.add(((k >> 32) & 1023) as usize),
            *lut_ptr.add(((k >> 48) & 1023) as usize),
          ];
          rem -= 32;
          if rem >= 32 {
            sx_k = vaddq_f32(sx_k, step32_x);
            sy_k = vaddq_f32(sy_k, step32_y);
            sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
            emit_radial_4blocks_neon::<OPAQUE_LUT, 1>(dp, ps);
            dp = dp.add(32);
          } else {
            emit_radial_4blocks_neon::<OPAQUE_LUT, 1>(dp, ps);
            dp = dp.add(32);
            break;
          }
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      // Smooth 4x horizontal radial path (16 pixels per single `vsqrtq_f32` + 4 LUT loads).
      if smooth_step >= 4 && rem >= 16 {
        let start_col_f = (cur_x0 as i32) as f32;
        let mid4_arr = [1.5f32, 5.5, 9.5, 13.5];
        let mid4 = vld1q_f32(mid4_arr.as_ptr());
        let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), mid4, sdav);
        let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), mid4, sdbv);
        let step16_x = vdupq_n_f32(16.0 * ctx.sda);
        let step16_y = vdupq_n_f32(16.0 * ctx.sdb);
        let emit4x = |dst: *mut u32, ps: [u32; 4]| {
          if OPAQUE_LUT {
            for (bi, &px) in ps.iter().enumerate() {
              vst1q_u32(dst.add(bi * 4), vdupq_n_u32(px));
            }
          } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
            if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
              for (bi, &px) in ps.iter().enumerate() {
                vst1q_u32(dst.add(bi * 4), vdupq_n_u32(px));
              }
            } else {
              for (bi, &px) in ps.iter().enumerate() {
                let sa = px >> 24;
                if sa == 0 {
                  continue;
                }
                let dst4 = dst.add(bi * 4);
                let sv = vdupq_n_u32(px);
                if sa == 255 {
                  vst1q_u32(dst4, sv);
                } else {
                  blend_uniform_4_packed_neon(dst4.cast::<u8>(), vreinterpretq_u8_u32(sv), vdupq_n_u8((256 - sa) as u8));
                }
              }
            }
          }
        };
        let mut sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
        loop {
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let ps = [
            *lut_ptr.add((k & 1023) as usize),
            *lut_ptr.add(((k >> 16) & 1023) as usize),
            *lut_ptr.add(((k >> 32) & 1023) as usize),
            *lut_ptr.add(((k >> 48) & 1023) as usize),
          ];
          rem -= 16;
          if rem >= 16 {
            sx_k = vaddq_f32(sx_k, step16_x);
            sy_k = vaddq_f32(sy_k, step16_y);
            sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
            emit4x(dp, ps);
            dp = dp.add(16);
          } else {
            emit4x(dp, ps);
            dp = dp.add(16);
            break;
          }
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
      let aidx = vld1q_u8(alpha_idx.as_ptr());
      if smooth_step >= 2 && rem >= 8 {
        let start_col_f = (cur_x0 as i32) as f32;
        let mid2_arr = [0.5f32, 2.5, 4.5, 6.5];
        let mid2 = vld1q_f32(mid2_arr.as_ptr());
        let mut sx_k = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), mid2, sdav);
        let mut sy_k = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), mid2, sdbv);
        let step8_x = vdupq_n_f32(8.0 * ctx.sda);
        let step8_y = vdupq_n_f32(8.0 * ctx.sdb);
        while rem >= 8 {
          let sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy_k, sy_k), sx_k, sx_k));
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let p0 = *lut_ptr.add((k & 1023) as usize);
          let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
          let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
          let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
          sx_k = vaddq_f32(sx_k, step8_x);
          sy_k = vaddq_f32(sy_k, step8_y);
          if OPAQUE_LUT {
            let wp = dp.cast::<u64>();
            wp.write_unaligned(u64::from(p0) | (u64::from(p0) << 32));
            wp.add(1).write_unaligned(u64::from(p1) | (u64::from(p1) << 32));
            wp.add(2).write_unaligned(u64::from(p2) | (u64::from(p2) << 32));
            wp.add(3).write_unaligned(u64::from(p3) | (u64::from(p3) << 32));
          } else if (p0 | p1 | p2 | p3) != 0 {
            let lo0 = u64::from(p0) | (u64::from(p0) << 32);
            let hi0 = u64::from(p1) | (u64::from(p1) << 32);
            let lo1 = u64::from(p2) | (u64::from(p2) << 32);
            let hi1 = u64::from(p3) | (u64::from(p3) << 32);
            if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
              let wp = dp.cast::<u64>();
              wp.write_unaligned(lo0);
              wp.add(1).write_unaligned(hi0);
              wp.add(2).write_unaligned(lo1);
              wp.add(3).write_unaligned(hi1);
            } else {
              let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
              let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
              let dv0 = vld1q_u8(dp.cast::<u8>());
              let dv1 = vld1q_u8(dp.add(4).cast::<u8>());
              vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(dv0, sv0, aidx));
              vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(dv1, sv1, aidx));
            }
          }
          dp = dp.add(8);
          rem -= 8;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      if rem >= 4 {
        let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
        let lanes = vld1q_f32(lanes_arr.as_ptr());
        let step4_x = vdupq_n_f32(4.0 * ctx.sda);
        let step8_x = vdupq_n_f32(8.0 * ctx.sda);
        let step4_y = vdupq_n_f32(4.0 * ctx.sdb);
        let step8_y = vdupq_n_f32(8.0 * ctx.sdb);
        let start_col_f = (cur_x0 as i32) as f32;
        let mut sx0 = vfmaq_f32(vdupq_n_f32(row_sx0 + start_col_f * ctx.sda), lanes, sdav);
        let mut sx1 = vaddq_f32(sx0, step4_x);
        let mut sy0 = vfmaq_f32(vdupq_n_f32(row_sy0 + start_col_f * ctx.sdb), lanes, sdbv);
        let mut sy1 = vaddq_f32(sy0, step4_y);
        while rem >= 8 {
          let sq0 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
          let sq1 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1));
          let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
          let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
          sx0 = vaddq_f32(sx0, step8_x);
          sx1 = vaddq_f32(sx1, step8_x);
          sy0 = vaddq_f32(sy0, step8_y);
          sy1 = vaddq_f32(sy1, step8_y);
          if OPAQUE_LUT {
            gather4_unchecked_1024(lut_ptr, idx0, core::slice::from_raw_parts_mut(dp, 4));
            gather4_unchecked_1024(lut_ptr, idx1, core::slice::from_raw_parts_mut(dp.add(4), 4));
          } else {
            gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dp.cast::<u8>(), aidx);
          }
          dp = dp.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          if OPAQUE_LUT {
            gather4_unchecked_1024(lut_ptr, idx, core::slice::from_raw_parts_mut(dp, 4));
          } else {
            gather4_blend_k255_unchecked_1024(lut_ptr, idx, dp.cast::<u8>(), aidx);
          }
          dp = dp.add(4);
          rem -= 4;
        }
      }
      if rem > 0 {
        let mut col = x0 + (n - rem);
        while rem > 0 {
          let xf = (col as i32) as f32;
          let sxx = row_sx0 + xf * ctx.sda;
          let syy = row_sy0 + xf * ctx.sdb;
          let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
          let idx = (sq + 0.5).to_int_unchecked::<i32>() as usize;
          let src = *lut_ptr.add(idx & 1023);
          if OPAQUE_LUT {
            *dp = src;
          } else {
            super::over_px_k255(&mut *dp, src);
          }
          dp = dp.add(1);
          col += 1;
          rem -= 1;
        }
      }
    }
  }

  /// Two-zone + inner-flat radial chord evaluator for NEON.
  ///
  /// # Safety
  /// `lut_ptr` must be valid for reads of 1024 `u32`s and must not point into `mid`.
  #[inline]
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments, unsafe_code)]
  unsafe fn radial_mid_with_core_and_flat_neon<const OPAQUE_LUT: bool>(
    mid: &mut [u32],
    lut_ptr: *const u32,
    ctx: &RadialHoisted,
    row_sx0: f32,
    row_sy0: f32,
    mid_x0: usize,
    flat_lo: usize,
    flat_hi: usize,
    core_lo: usize,
    core_hi: usize,
  ) {
    let mid_x1 = mid_x0 + mid.len();
    // SAFETY: the closure only forwards to `radial_span_full_precomputed` with safe sub-slices of `mid` and the caller's `lut_ptr` (1024 readable entries, per this fn's `# Safety`).
    let eval_with_flat = |seg: &mut [u32], seg_x0: usize, step: u8| unsafe {
      let seg_x1 = seg_x0 + seg.len();
      let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
      let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
      if fh > fl {
        let (m_left, m_rest) = seg.split_at_mut(fl);
        let (m_flat, m_right) = m_rest.split_at_mut(fh - fl);
        if !m_left.is_empty() {
          radial_span_full_precomputed::<OPAQUE_LUT>(m_left, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
        }
        if OPAQUE_LUT {
          super::fill_u32_fast(m_flat, ctx.inner_px);
        } else if (ctx.inner_px >> 24) != 0 {
          super::over_uniform_premultiplied(m_flat, ctx.inner_px);
        }
        if !m_right.is_empty() {
          radial_span_full_precomputed::<OPAQUE_LUT>(m_right, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
        }
      } else if !seg.is_empty() {
        radial_span_full_precomputed::<OPAQUE_LUT>(seg, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
      }
    };
    if ctx.tail_smooth_step <= ctx.smooth_step {
      eval_with_flat(mid, mid_x0, ctx.smooth_step);
      return;
    }
    let cl = core_lo.max(mid_x0).min(mid_x1) - mid_x0;
    let ch = core_hi.max(mid_x0).min(mid_x1) - mid_x0;
    if ch <= cl {
      eval_with_flat(mid, mid_x0, ctx.tail_smooth_step);
      return;
    }
    let (t_left, rest) = mid.split_at_mut(cl);
    let (core, t_right) = rest.split_at_mut(ch - cl);
    // SAFETY: `t_left`/`t_right` are safe sub-slices of `mid`; `lut_ptr` satisfies the 1024-entry contract per this fn's `# Safety`.
    unsafe {
      if !t_left.is_empty() {
        radial_span_full_precomputed::<OPAQUE_LUT>(t_left, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
      }
      eval_with_flat(core, mid_x0 + cl, ctx.smooth_step);
      if !t_right.is_empty() {
        radial_span_full_precomputed::<OPAQUE_LUT>(t_right, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
      }
    }
  }

  /// Evaluates a single scanline's Mode-S radial spans using precomputed `ctx`,
  /// hoisting outer/inner flat-zone clipping once per row instead of once per span.
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
  pub(super) fn radial_row_spans_neon<const OPAQUE_LUT: bool>(
    row_px: &mut [u32],
    row_spans: &[crate::cells::RowSpan],
    y: usize,
    lut: &[u32; 1024],
    ctx: &RadialHoisted,
  ) {
    let w = row_px.len();
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
    let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
    let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
      return;
    };
    let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step {
      ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
    } else {
      (0, 0)
    };
    let lut_ptr = lut.as_ptr();

    for &span in row_spans {
      let cov = span.cov();
      let len = span.len();
      if cov == 0 || len == 0 {
        continue;
      }
      let x0 = span.x0();
      let x1 = x0.saturating_add(len);
      let Some(dst_span) = row_px.get_mut(x0..x1) else {
        continue;
      };
      if cov == 255 {
        let in_lo = row_lo.max(x0).min(x1) - x0;
        let in_hi = row_hi.max(x0).min(x1) - x0;
        if in_lo >= in_hi {
          if OPAQUE_LUT {
            super::fill_u32_fast(dst_span, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(dst_span, ctx.outer_px);
          }
          continue;
        }
        let (left, rest) = dst_span.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          if OPAQUE_LUT {
            super::fill_u32_fast(left, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(left, ctx.outer_px);
          }
        }
        if !right.is_empty() {
          if OPAQUE_LUT {
            super::fill_u32_fast(right, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(right, ctx.outer_px);
          }
        }
        let mid_x0 = x0 + in_lo;
        // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]`, so it is valid for 1024 reads and cannot alias `row_px` (`&mut`); `mid` is a safe sub-slice.
        #[allow(unsafe_code)]
        unsafe {
          radial_mid_with_core_and_flat_neon::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_sx0, row_sy0, mid_x0, flat_lo, flat_hi, core_lo, core_hi);
        }
      } else {
        let covu = u32::from(cov);
        if x1 <= row_lo || x0 >= row_hi {
          let src = ctx.outer_px;
          if (src >> 24) != 0 {
            let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
            let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
            let inv = 256 - (s_ga_hi >> 24);
            for d in dst_span {
              if OPAQUE_LUT && *d == 0 {
                *d = s_rb | s_ga_hi;
              } else {
                *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, inv);
              }
            }
          }
          continue;
        }
        for (k, d) in dst_span.iter_mut().enumerate() {
          let col = x0 + k;
          let src = if col < row_lo || col >= row_hi {
            ctx.outer_px
          } else {
            let xf = (col as i32) as f32;
            let sxx = row_sx0 + xf * ctx.sda;
            let syy = row_sy0 + xf * ctx.sdb;
            let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
            // SAFETY: `sq` is finite in `[0.0, 1023.0]`.
            #[allow(unsafe_code)]
            let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
            lut[idx & 1023]
          };
          if (src >> 24) != 0 {
            let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
            let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
            if OPAQUE_LUT && *d == 0 {
              *d = s_rb | s_ga_hi;
            } else {
              *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
            }
          }
        }
      }
    }
  }

  /// Hoisted per-shape `PlaneData::Spans` radial replay on ARM64 NEON: keeps all
  /// NEON constants live across the entire shape and clips outer/inner flat zones
  /// once per scanline instead of once per span.
  #[target_feature(enable = "neon")]
  #[allow(clippy::too_many_arguments)]
#[inline(never)]
  pub(super) fn fill_spans_radial_neon(
    pixels: &mut [u32],
    w: usize,
    h: usize,
    spans: &[u64],
    lut: &[u32; 1024],
    ctx: &RadialHoisted,
    opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
  ) -> (usize, usize, usize, usize) {
    let lut_ptr = lut.as_ptr();

    let mut cur_y = usize::MAX;
    let mut row_sx0 = 0.0f32;
    let mut row_sy0 = 0.0f32;
    let mut row_lo = 0usize;
    let mut row_hi = w;
    let mut flat_lo = 0usize;
    let mut flat_hi = 0usize;
    let mut row_skip = false;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    let mut cur_x0 = usize::MAX;
    let mut cur_x1 = 0usize;

    for &s in spans {
      let y = (s >> 44) as usize;
      let x0 = ((s >> 24) & 0xf_ffff) as usize;
      let len = ((s >> 8) & 0xffff) as usize;
      let cov = (s & 0xff) as u8;
      if y != cur_y {
        if track_rows && cur_y != usize::MAX {
          on_row(cur_y, cur_x0, cur_x1);
        }
        if y >= h {
          cur_y = usize::MAX;
          break;
        }
        cur_y = y;
        cur_x0 = x0;
        cur_x1 = x0 + len;
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_x = min_x.min(x0);
        let yf = (y as i32) as f32 + 0.5;
        row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
        row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
        row_skip = false;
        if ctx.is_constant {
          row_lo = w;
          row_hi = w;
          flat_lo = 0;
          flat_hi = 0;
        } else if ctx.inv_a_sq > 0.0 {
          let cross = row_sx0 * ctx.sdb - row_sy0 * ctx.sda;
          let g_min = (cross * cross) * ctx.inv_a_sq;
          if g_min >= ctx.r_safe_sq {
            row_lo = w;
            row_hi = w;
            flat_lo = 0;
            flat_hi = 0;
            row_skip = ctx.outer_zero;
          } else {
            let b_lin = row_sx0 * ctx.sda + row_sy0 * ctx.sdb;
            let x_star = -b_lin * ctx.inv_a_sq;
            let half_w = ((ctx.r_safe_sq - g_min) * ctx.inv_a_sq).sqrt();
            let w_f = (w as i32) as f32;
            let r_lo = x_star - half_w;
            let r_hi = x_star + half_w;
            if r_hi < -1.0 || r_lo > w_f {
              row_lo = w;
              row_hi = w;
              flat_lo = 0;
              flat_hi = 0;
              row_skip = ctx.outer_zero;
            } else {
              row_lo = if r_lo > 1.0 { (r_lo.floor() - 1.0).min(w_f) as usize } else { 0 };
              row_hi = if r_hi < w_f - 1.0 { (r_hi.ceil() + 1.0).max(0.0).min(w_f) as usize } else { w };
              if ctx.has_inner && g_min < ctx.r_inner_sq {
                let half_in = ((ctx.r_inner_sq - g_min) * ctx.inv_a_sq).sqrt();
                let f_lo = x_star - half_in;
                let f_hi = x_star + half_in;
                if f_hi > f_lo + 8.0 {
                  let fl = (f_lo.ceil() + 1.0).max(row_lo as f32).min(row_hi as f32) as usize;
                  let fh = (f_hi.floor() - 1.0).max(row_lo as f32).min(row_hi as f32) as usize;
                  if fh >= fl + 8 {
                    flat_lo = fl;
                    flat_hi = fh;
                  } else {
                    flat_lo = 0;
                    flat_hi = 0;
                  }
                } else {
                  flat_lo = 0;
                  flat_hi = 0;
                }
              } else {
                flat_lo = 0;
                flat_hi = 0;
              }
            }
          }
        } else {
          row_lo = 0;
          row_hi = w;
          flat_lo = 0;
          flat_hi = 0;
        }
      } else {
        cur_x1 = x0 + len;
      }
      if len == 0 {
        continue;
      }
      let x1 = x0.saturating_add(len);
      if x1 > w {
        break;
      }
      max_x = max_x.max(x1);
      if cov == 0 || row_skip {
        continue;
      }
      let lo = y * w + x0;
      let Some(dst_span) = pixels.get_mut(lo..lo + len) else {
        break;
      };
      if cov == 255 {
        let in_lo = row_lo.max(x0).min(x1) - x0;
        let in_hi = row_hi.max(x0).min(x1) - x0;
        if in_lo >= in_hi {
          if opaque_lut {
            super::fill_u32_fast(dst_span, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(dst_span, ctx.outer_px);
          }
          continue;
        }
        let (left, rest) = dst_span.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(left, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(left, ctx.outer_px);
          }
        }
        if !right.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(right, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(right, ctx.outer_px);
          }
        }
        let mid_x0 = x0 + in_lo;
        let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step {
          ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
        } else {
          (0, 0)
        };
        // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `pixels`); `mid` is a safe sub-slice of `pixels`.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { radial_mid_with_core_and_flat_neon::<true>(mid, lut_ptr, ctx, row_sx0, row_sy0, mid_x0, flat_lo, flat_hi, core_lo, core_hi); } else { radial_mid_with_core_and_flat_neon::<false>(mid, lut_ptr, ctx, row_sx0, row_sy0, mid_x0, flat_lo, flat_hi, core_lo, core_hi); }
        }
      } else {
        let covu = u32::from(cov);
        for (k, d) in dst_span.iter_mut().enumerate() {
          let col = x0 + k;
          let src = if col < row_lo || col >= row_hi {
            ctx.outer_px
          } else {
            let xf = (col as i32) as f32;
            let sxx = row_sx0 + xf * ctx.sda;
            let syy = row_sy0 + xf * ctx.sdb;
            let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
            // SAFETY: `sqrt` of a sum of squares is `>= 0`, `+inf` or NaN; `f32::min(_, 1023.0)` maps NaN and inf to `1023.0`, so `sq + 0.5` is finite in `[0.5, 1023.5]` and fits in `i32`.
            #[allow(unsafe_code)]
            let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
            lut[idx & 1023]
          };
          if (src >> 24) != 0 {
            let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
            let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
            if opaque_lut && *d == 0 {
              *d = s_rb | s_ga_hi;
            } else {
              *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
            }
          }
        }
      }
    }
    if track_rows && cur_y != usize::MAX {
      on_row(cur_y, cur_x0, cur_x1);
    }
    (min_x, max_x, min_y, max_y)
  }

#[inline(always)]
fn linear_idx_clamped_neon(s: f32) -> usize {
  let c = s.max(0.0).min(1023.0);
  // SAFETY: `c` is finite in `[0.0, 1023.0]`, so `c + 0.5 ∈ [0.5, 1023.5]`.
  #[allow(unsafe_code)]
  let idx = unsafe { (c + 0.5).to_int_unchecked::<i32>() as usize };
  idx & 1023
}

/// Emits 16 pixels of uniform LUT color `px` on NEON (opaque store or packed translucent blend).
///
/// # Safety
/// `dp` must be valid for reads and writes of 16 `u32`s and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn emit_uniform_16_neon<const OPAQUE_LUT: bool>(dp: *mut u32, px: u32) {
  // SAFETY: Caller guarantees `dp` has 16 writable `u32` pixels (64 bytes).
  unsafe {
    if OPAQUE_LUT {
      let v = vdupq_n_u32(px);
      vst1q_u32(dp, v);
      vst1q_u32(dp.add(4), v);
      vst1q_u32(dp.add(8), v);
      vst1q_u32(dp.add(12), v);
    } else {
      let sa = px >> 24;
      if sa == 255 {
        let v = vdupq_n_u32(px);
        vst1q_u32(dp, v);
        vst1q_u32(dp.add(4), v);
        vst1q_u32(dp.add(8), v);
        vst1q_u32(dp.add(12), v);
      } else if sa != 0 {
        let src16 = vreinterpretq_u8_u32(vdupq_n_u32(px));
        let inv8 = vdupq_n_u8((256 - sa) as u8);
        blend_uniform_4_packed_neon(dp.cast::<u8>(), src16, inv8);
        blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src16, inv8);
        blend_uniform_4_packed_neon(dp.add(8).cast::<u8>(), src16, inv8);
        blend_uniform_4_packed_neon(dp.add(12).cast::<u8>(), src16, inv8);
      }
    }
  }
}

/// Emits 8 pixels of uniform LUT color `px` on NEON (opaque store or packed translucent blend).
///
/// # Safety
/// `dp` must be valid for reads and writes of 8 `u32`s and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn emit_uniform_8_neon<const OPAQUE_LUT: bool>(dp: *mut u32, px: u32) {
  // SAFETY: Caller guarantees `dp` has 8 writable `u32` pixels (32 bytes).
  unsafe {
    if OPAQUE_LUT {
      let v = vdupq_n_u32(px);
      vst1q_u32(dp, v);
      vst1q_u32(dp.add(4), v);
    } else {
      let sa = px >> 24;
      if sa == 255 {
        let v = vdupq_n_u32(px);
        vst1q_u32(dp, v);
        vst1q_u32(dp.add(4), v);
      } else if sa != 0 {
        let src16 = vreinterpretq_u8_u32(vdupq_n_u32(px));
        let inv8 = vdupq_n_u8((256 - sa) as u8);
        blend_uniform_4_packed_neon(dp.cast::<u8>(), src16, inv8);
        blend_uniform_4_packed_neon(dp.add(4).cast::<u8>(), src16, inv8);
      }
    }
  }
}

/// Emits 4 pixels of uniform LUT color `px` on NEON (opaque store or packed translucent blend).
///
/// # Safety
/// `dp` must be valid for reads and writes of 4 `u32`s and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn emit_uniform_4_neon<const OPAQUE_LUT: bool>(dp: *mut u32, px: u32) {
  // SAFETY: Caller guarantees `dp` has 4 writable `u32` pixels (16 bytes).
  unsafe {
    if OPAQUE_LUT {
      vst1q_u32(dp, vdupq_n_u32(px));
    } else {
      let sa = px >> 24;
      if sa == 255 {
        vst1q_u32(dp, vdupq_n_u32(px));
      } else if sa != 0 {
        let src16 = vreinterpretq_u8_u32(vdupq_n_u32(px));
        let inv8 = vdupq_n_u8((256 - sa) as u8);
        blend_uniform_4_packed_neon(dp.cast::<u8>(), src16, inv8);
      }
    }
  }
}

/// Bit-exact 8-pixel monotonic LUT lookup via a single 64-byte (`16 × u32`) load
/// + 2× hardware `vqtbl4q_u8` permutes (zero scalar LUT loads, zero NEON↔GPR bounces).
///
/// # Safety
/// - Memory: `lut_ptr` points to 1024 valid `u32` entries (4096 bytes). This is the only
///   memory-safety requirement: the 64-byte window base is clamped to `<= 1008` here and
///   `vqtbl4q_u8` returns 0 for out-of-range byte indices.
/// - Correctness only (not needed for soundness): every lane of `idx0`/`idx1` is in `0..=1023`,
///   monotonic (`INCREASING` => lane 0 of `idx0` is min; `!INCREASING` => lane 3 of `idx1` is min)
///   with `max_idx - min_idx <= 15`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn lut_vqtbl4_8_neon<const INCREASING: bool>(
  lut_ptr: *const u32,
  idx0: uint32x4_t,
  idx1: uint32x4_t,
  rep4_idx: uint8x16_t,
  byte_off: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
  let min_i = if INCREASING {
    vgetq_lane_u32::<0>(idx0)
  } else {
    vgetq_lane_u32::<3>(idx1)
  };
  let base = min_i.min(1008);
  let base_v = vdupq_n_u32(base);
  // `rel` lanes are in `0..=15`; shifting left by 2 yields byte offsets in `{0, 4, ..., 60}`.
  let b0 = vreinterpretq_u8_u32(vshlq_n_u32::<2>(vsubq_u32(idx0, base_v)));
  let b1 = vreinterpretq_u8_u32(vshlq_n_u32::<2>(vsubq_u32(idx1, base_v)));
  let byte_idx0 = vaddq_u8(vqtbl1q_u8(b0, rep4_idx), byte_off);
  let byte_idx1 = vaddq_u8(vqtbl1q_u8(b1, rep4_idx), byte_off);
  // SAFETY: `base <= 1008` proves `base + 16 <= 1024`, so loading 64 bytes (`16 × u32`)
  // from `lut_ptr.add(base as usize)` is strictly within `[u32; 1024]`.
  let tbl = unsafe { vld1q_u8_x4(lut_ptr.add(base as usize).cast::<u8>()) };
  (vqtbl4q_u8(tbl, byte_idx0), vqtbl4q_u8(tbl, byte_idx1))
}

/// Bit-exact 4-pixel monotonic LUT lookup via a single 64-byte (`16 × u32`) load
/// + 1× hardware `vqtbl4q_u8` permute.
///
/// # Safety
/// - Memory: `lut_ptr` points to 1024 valid `u32` entries (4096 bytes); the window base is
///   clamped to `<= 1008` here, so this is the only memory-safety requirement.
/// - Correctness only: every lane of `idx` is in `0..=1023`, monotonic (`INCREASING` => lane 0
///   is min; `!INCREASING` => lane 3 is min), with `max_idx - min_idx <= 15`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn lut_vqtbl4_4_neon<const INCREASING: bool>(
  lut_ptr: *const u32,
  idx: uint32x4_t,
  rep4_idx: uint8x16_t,
  byte_off: uint8x16_t,
) -> uint8x16_t {
  let min_i = if INCREASING {
    vgetq_lane_u32::<0>(idx)
  } else {
    vgetq_lane_u32::<3>(idx)
  };
  let base = min_i.min(1008);
  let b = vreinterpretq_u8_u32(vshlq_n_u32::<2>(vsubq_u32(idx, vdupq_n_u32(base))));
  let byte_idx = vaddq_u8(vqtbl1q_u8(b, rep4_idx), byte_off);
  // SAFETY: `base <= 1008` proves `base + 16 <= 1024`, so loading 64 bytes (`16 × u32`)
  // from `lut_ptr.add(base as usize)` is strictly within `[u32; 1024]`.
  let tbl = unsafe { vld1q_u8_x4(lut_ptr.add(base as usize).cast::<u8>()) };
  vqtbl4q_u8(tbl, byte_idx)
}

/// Stores or source-over blends 8 NEON-gathered pixels (`sv0`, `sv1`) into `dp` (32 bytes).
///
/// # Safety
/// `dp` must be valid for reads and writes of 32 bytes (8 pixels) and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn store_or_blend_8_neon<const OPAQUE_LUT: bool>(dp: *mut u8, sv0: uint8x16_t, sv1: uint8x16_t, aidx: uint8x16_t) {
  // SAFETY: Caller guarantees `dp` points to 32 writable bytes (8 `u32` pixels).
  unsafe {
    if OPAQUE_LUT {
      vst1q_u8(dp, sv0);
      vst1q_u8(dp.add(16), sv1);
      return;
    }
    let u0 = vreinterpretq_u32_u8(sv0);
    let u1 = vreinterpretq_u32_u8(sv1);
    if vmaxvq_u32(vorrq_u32(u0, u1)) == 0 {
      return;
    }
    if vminvq_u32(vandq_u32(u0, u1)) >= 0xff00_0000 {
      vst1q_u8(dp, sv0);
      vst1q_u8(dp.add(16), sv1);
      return;
    }
    let dv0 = vld1q_u8(dp);
    let dv1 = vld1q_u8(dp.add(16));
    vst1q_u8(dp, over_packed_4_neon(dv0, sv0, aidx));
    vst1q_u8(dp.add(16), over_packed_4_neon(dv1, sv1, aidx));
  }
}

/// Stores or source-over blends 4 NEON-gathered pixels (`sv`) into `dp` (16 bytes).
///
/// # Safety
/// `dp` must be valid for reads and writes of 16 bytes (4 pixels) and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn store_or_blend_4_neon<const OPAQUE_LUT: bool>(dp: *mut u8, sv: uint8x16_t, aidx: uint8x16_t) {
  // SAFETY: Caller guarantees `dp` points to 16 writable bytes (4 `u32` pixels).
  unsafe {
    if OPAQUE_LUT {
      vst1q_u8(dp, sv);
      return;
    }
    let u = vreinterpretq_u32_u8(sv);
    if vmaxvq_u32(u) == 0 {
      return;
    }
    if vminvq_u32(u) >= 0xff00_0000 {
      vst1q_u8(dp, sv);
      return;
    }
    let dv = vld1q_u8(dp);
    vst1q_u8(dp, over_packed_4_neon(dv, sv, aidx));
  }
}

/// Evaluates a full-coverage (`cov == 255`) linear gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using precomputed `ctx`, with NEON-vectorized smooth-step (`16/8/4/2`)
/// and hardware `vqtbl4q_u8` 64-byte LUT permute on exact-1x.
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s and must not point into `dst`. Indices are
/// masked/clamped internally, so `ctx` and `row_s0` carry no memory precondition.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn linear_span_full_precomputed_neon<const OPAQUE_LUT: bool>(
  dst: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  lanes: float32x4_t,
  aidx: uint8x16_t,
) {
  use core::arch::aarch64::{vcombine_u32, vdup_n_u32};
  let n = dst.len();
  if n == 0 {
    return;
  }
  if n >= 4 && ((n as i32) as f32) * ctx.s_dx.abs() < 1.5 {
    let idx0 = linear_idx_clamped_neon(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
    let idx1 = linear_idx_clamped_neon(row_s0 + ((x0 + n - 1) as i32) as f32 * ctx.s_dx);
    if idx0 == idx1 {
      // SAFETY: `idx0 <= 1023` (`linear_idx_clamped_neon` masks with `& 1023`) and `lut_ptr` has 1024 readable entries per this fn's `# Safety`.
      let px = unsafe { *lut_ptr.add(idx0) };
      if OPAQUE_LUT {
        super::fill_u32_fast(dst, px);
      } else {
        super::over_uniform_premultiplied(dst, px);
      }
      return;
    }
  }
  let mut dp = dst.as_mut_ptr();
  let mut rem = n;
  let mut cur_x0 = x0;
  // SAFETY: memory: `dp` starts at `dst.as_mut_ptr()` and every path stores exactly the
  // number of pixels it subtracts from `rem` (64/16/32/8/16/4/8/4/1), so all stores stay in
  // `dst[..n]`; `from_raw_parts_mut(dp, 4)` only runs with `rem >= 4`. LUT reads: indices are
  // either masked with `& 1023` or come from `linear_idx_clamped_neon` (`<= 1023`), and
  // `lut_vqtbl4_*` clamp their 64-byte window base to `<= 1008`; `lut_ptr` has 1024 readable
  // entries per this fn's `# Safety`.
  unsafe {
    if ctx.smooth_step == 16 && rem >= 16 {
      if rem >= 64 {
        let zero_v = vdupq_n_f32(0.0);
        let max_sv = vdupq_n_f32(1023.0);
        let mid16_arr = [7.5f32, 23.5, 39.5, 55.5];
        let mid16 = vld1q_f32(mid16_arr.as_ptr());
        let s_start = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
        let mut st = vfmaq_f32(vdupq_n_f32(s_start), mid16, vdupq_n_f32(ctx.s_dx));
        let step64 = vdupq_n_f32(64.0 * ctx.s_dx);
        let mut n64 = rem >> 6;
        rem &= 63;
        while n64 != 0 {
          let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st, zero_v), max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let p0 = *lut_ptr.add((k & 1023) as usize);
          let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
          let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
          let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
          emit_uniform_16_neon::<OPAQUE_LUT>(dp, p0);
          emit_uniform_16_neon::<OPAQUE_LUT>(dp.add(16), p1);
          emit_uniform_16_neon::<OPAQUE_LUT>(dp.add(32), p2);
          emit_uniform_16_neon::<OPAQUE_LUT>(dp.add(48), p3);
          dp = dp.add(64);
          st = vaddq_f32(st, step64);
          n64 -= 1;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 7.5) * ctx.s_dx;
      let s_step16 = 16.0 * ctx.s_dx;
      while rem >= 16 {
        let px = *lut_ptr.add(linear_idx_clamped_neon(s));
        emit_uniform_16_neon::<OPAQUE_LUT>(dp, px);
        dp = dp.add(16);
        s += s_step16;
        rem -= 16;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 8 && rem >= 8 {
      if rem >= 32 {
        let zero_v = vdupq_n_f32(0.0);
        let max_sv = vdupq_n_f32(1023.0);
        let mid8_arr = [3.5f32, 11.5, 19.5, 27.5];
        let mid8 = vld1q_f32(mid8_arr.as_ptr());
        let s_start = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
        let mut st = vfmaq_f32(vdupq_n_f32(s_start), mid8, vdupq_n_f32(ctx.s_dx));
        let step32 = vdupq_n_f32(32.0 * ctx.s_dx);
        let mut n32 = rem >> 5;
        rem &= 31;
        while n32 != 0 {
          let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st, zero_v), max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let p0 = *lut_ptr.add((k & 1023) as usize);
          let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
          let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
          let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
          emit_uniform_8_neon::<OPAQUE_LUT>(dp, p0);
          emit_uniform_8_neon::<OPAQUE_LUT>(dp.add(8), p1);
          emit_uniform_8_neon::<OPAQUE_LUT>(dp.add(16), p2);
          emit_uniform_8_neon::<OPAQUE_LUT>(dp.add(24), p3);
          dp = dp.add(32);
          st = vaddq_f32(st, step32);
          n32 -= 1;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 3.5) * ctx.s_dx;
      let s_step8 = 8.0 * ctx.s_dx;
      while rem >= 8 {
        let px = *lut_ptr.add(linear_idx_clamped_neon(s));
        emit_uniform_8_neon::<OPAQUE_LUT>(dp, px);
        dp = dp.add(8);
        s += s_step8;
        rem -= 8;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 4 && rem >= 4 {
      if rem >= 16 {
        let zero_v = vdupq_n_f32(0.0);
        let max_sv = vdupq_n_f32(1023.0);
        let mid4_arr = [1.5f32, 5.5, 9.5, 13.5];
        let mid4 = vld1q_f32(mid4_arr.as_ptr());
        let s_start = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
        let mut st = vfmaq_f32(vdupq_n_f32(s_start), mid4, vdupq_n_f32(ctx.s_dx));
        let step16 = vdupq_n_f32(16.0 * ctx.s_dx);
        let mut n16 = rem >> 4;
        rem &= 15;
        while n16 != 0 {
          let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st, zero_v), max_sv));
          let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
          let p0 = *lut_ptr.add((k & 1023) as usize);
          let p1 = *lut_ptr.add(((k >> 16) & 1023) as usize);
          let p2 = *lut_ptr.add(((k >> 32) & 1023) as usize);
          let p3 = *lut_ptr.add(((k >> 48) & 1023) as usize);
          emit_uniform_4_neon::<OPAQUE_LUT>(dp, p0);
          emit_uniform_4_neon::<OPAQUE_LUT>(dp.add(4), p1);
          emit_uniform_4_neon::<OPAQUE_LUT>(dp.add(8), p2);
          emit_uniform_4_neon::<OPAQUE_LUT>(dp.add(12), p3);
          dp = dp.add(16);
          st = vaddq_f32(st, step16);
          n16 -= 1;
        }
        if rem == 0 {
          return;
        }
        cur_x0 = x0 + (n - rem);
      }
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 1.5) * ctx.s_dx;
      let s_step4 = 4.0 * ctx.s_dx;
      while rem >= 4 {
        let px = *lut_ptr.add(linear_idx_clamped_neon(s));
        emit_uniform_4_neon::<OPAQUE_LUT>(dp, px);
        dp = dp.add(4);
        s += s_step4;
        rem -= 4;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 2 && rem >= 4 {
      let mut s = row_s0 + ((cur_x0 as i32) as f32 + 0.5) * ctx.s_dx;
      let s_step2 = 2.0 * ctx.s_dx;
      let s_step4 = 4.0 * ctx.s_dx;
      while rem >= 4 {
        let p0 = *lut_ptr.add(linear_idx_clamped_neon(s));
        let p1 = *lut_ptr.add(linear_idx_clamped_neon(s + s_step2));
        let sv = vcombine_u32(vdup_n_u32(p0), vdup_n_u32(p1));
        if OPAQUE_LUT {
          vst1q_u32(dp, sv);
        } else if (p0 | p1) != 0 {
          if (p0 & p1) >= 0xff00_0000 {
            vst1q_u32(dp, sv);
          } else {
            let dv = vld1q_u8(dp.cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(dv, vreinterpretq_u8_u32(sv), aidx));
          }
        }
        dp = dp.add(4);
        s += s_step4;
        rem -= 4;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if rem >= 4 {
      let zero_v = vdupq_n_f32(0.0);
      let max_sv = vdupq_n_f32(1023.0);
      let step4 = vdupq_n_f32(4.0 * ctx.s_dx);
      let step8 = vdupq_n_f32(8.0 * ctx.s_dx);
      let s_start = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
      let mut st0 = vfmaq_f32(vdupq_n_f32(s_start), lanes, vdupq_n_f32(ctx.s_dx));
      let mut st1 = vaddq_f32(st0, step4);
      if ctx.can_vqtbl4_8 && rem >= 8 {
        let rep4_arr: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        let off_arr: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let rep4_idx = vld1q_u8(rep4_arr.as_ptr());
        let byte_off = vld1q_u8(off_arr.as_ptr());
        let mut n8 = rem >> 3;
        rem &= 7;
        if ctx.s_dx >= 0.0 {
          while n8 != 0 {
            let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_v), max_sv));
            let (sv0, sv1) = lut_vqtbl4_8_neon::<true>(lut_ptr, idx0, idx1, rep4_idx, byte_off);
            store_or_blend_8_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv0, sv1, aidx);
            dp = dp.add(8);
            st0 = vaddq_f32(st0, step8);
            st1 = vaddq_f32(st1, step8);
            n8 -= 1;
          }
          if rem >= 4 {
            let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let sv = lut_vqtbl4_4_neon::<true>(lut_ptr, idx, rep4_idx, byte_off);
            store_or_blend_4_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv, aidx);
            dp = dp.add(4);
            rem -= 4;
          }
        } else {
          while n8 != 0 {
            let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_v), max_sv));
            let (sv0, sv1) = lut_vqtbl4_8_neon::<false>(lut_ptr, idx0, idx1, rep4_idx, byte_off);
            store_or_blend_8_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv0, sv1, aidx);
            dp = dp.add(8);
            st0 = vaddq_f32(st0, step8);
            st1 = vaddq_f32(st1, step8);
            n8 -= 1;
          }
          if rem >= 4 {
            let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let sv = lut_vqtbl4_4_neon::<false>(lut_ptr, idx, rep4_idx, byte_off);
            store_or_blend_4_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv, aidx);
            dp = dp.add(4);
            rem -= 4;
          }
        }
      } else if ctx.can_vqtbl4_4 && rem >= 4 {
        let rep4_arr: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        let off_arr: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let rep4_idx = vld1q_u8(rep4_arr.as_ptr());
        let byte_off = vld1q_u8(off_arr.as_ptr());
        let mut n4 = rem >> 2;
        rem &= 3;
        if ctx.s_dx >= 0.0 {
          while n4 != 0 {
            let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let sv = lut_vqtbl4_4_neon::<true>(lut_ptr, idx, rep4_idx, byte_off);
            store_or_blend_4_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv, aidx);
            dp = dp.add(4);
            st0 = vaddq_f32(st0, step4);
            n4 -= 1;
          }
        } else {
          while n4 != 0 {
            let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
            let sv = lut_vqtbl4_4_neon::<false>(lut_ptr, idx, rep4_idx, byte_off);
            store_or_blend_4_neon::<OPAQUE_LUT>(dp.cast::<u8>(), sv, aidx);
            dp = dp.add(4);
            st0 = vaddq_f32(st0, step4);
            n4 -= 1;
          }
        }
      } else {
        while rem >= 8 {
          let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
          let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_v), max_sv));
          if OPAQUE_LUT {
            gather4_unchecked_1024(lut_ptr, idx0, core::slice::from_raw_parts_mut(dp, 4));
            gather4_unchecked_1024(lut_ptr, idx1, core::slice::from_raw_parts_mut(dp.add(4), 4));
          } else {
            gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dp.cast::<u8>(), aidx);
          }
          dp = dp.add(8);
          st0 = vaddq_f32(st0, step8);
          st1 = vaddq_f32(st1, step8);
          rem -= 8;
        }
        if rem >= 4 {
          let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
          if OPAQUE_LUT {
            gather4_unchecked_1024(lut_ptr, idx, core::slice::from_raw_parts_mut(dp, 4));
          } else {
            gather4_blend_k255_unchecked_1024(lut_ptr, idx, dp.cast::<u8>(), aidx);
          }
          dp = dp.add(4);
          rem -= 4;
        }
      }
      cur_x0 = x0 + (n - rem);
    }
    let mut s = row_s0 + (cur_x0 as i32) as f32 * ctx.s_dx;
    let s_dx = ctx.s_dx;
    while rem > 0 {
      let src = *lut_ptr.add(linear_idx_clamped_neon(s));
      if OPAQUE_LUT {
        *dp = src;
      } else {
        super::over_px_k255(&mut *dp, src);
      }
      dp = dp.add(1);
      s += s_dx;
      rem -= 1;
    }
  }
}

/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s for the duration of the call and must not
/// point into `dst_span`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn linear_span_full_vary_neon<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  vary_lo: usize,
  vary_hi: usize,
) {
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: stack arrays are 16-byte valid; caller upholds `lut_ptr` invariant.
  unsafe {
    let lanes = vld1q_f32(lanes_arr.as_ptr());
    let aidx = vld1q_u8(alpha_idx.as_ptr());
    linear_span_full_with_plan_neon::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, super::LinearRowPlan::Vary { vary_lo, vary_hi }, lanes, aidx);
  }
}

/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s and must not point into `dst_span`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn linear_span_full_with_plan_neon<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  plan: super::LinearRowPlan,
  lanes: float32x4_t,
  aidx: uint8x16_t,
) {
  match plan {
    super::LinearRowPlan::Skip => {}
    super::LinearRowPlan::Uniform(px) => {
      if OPAQUE_LUT {
        super::fill_u32_fast(dst_span, px);
      } else {
        super::over_uniform_premultiplied(dst_span, px);
      }
    }
    super::LinearRowPlan::Vary { vary_lo, vary_hi } => {
      let len = dst_span.len();
      let x1 = x0 + len;
      let in_lo = vary_lo.max(x0).min(x1) - x0;
      let in_hi = vary_hi.max(x0).min(x1) - x0;
      if in_lo == len {
        if OPAQUE_LUT {
          super::fill_u32_fast(dst_span, ctx.pre_px);
        } else {
          super::over_uniform_premultiplied(dst_span, ctx.pre_px);
        }
        return;
      }
      if in_hi == 0 {
        if OPAQUE_LUT {
          super::fill_u32_fast(dst_span, ctx.post_px);
        } else {
          super::over_uniform_premultiplied(dst_span, ctx.post_px);
        }
        return;
      }
      let (left, rest) = dst_span.split_at_mut(in_lo);
      let (mid, right) = rest.split_at_mut(in_hi - in_lo);
      if !left.is_empty() {
        if OPAQUE_LUT {
          super::fill_u32_fast(left, ctx.pre_px);
        } else {
          super::over_uniform_premultiplied(left, ctx.pre_px);
        }
      }
      if !right.is_empty() {
        if OPAQUE_LUT {
          super::fill_u32_fast(right, ctx.post_px);
        } else {
          super::over_uniform_premultiplied(right, ctx.post_px);
        }
      }
      if !mid.is_empty() {
        // SAFETY: `mid` is a safe sub-slice of `dst_span`; `lut_ptr` has 1024 readable entries per this fn's `# Safety`.
        unsafe {
          linear_span_full_precomputed_neon::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_s0, x0 + in_lo, lanes, aidx);
        }
      }
    }
  }
}

#[inline(always)]
fn blend_linear_partial_px_s_neon(d: &mut u32, covu: u32, s: f32, lut: &[u32; 1024]) {
  let src = lut[linear_idx_clamped_neon(s)];
  if (src >> 24) != 0 {
    let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
    let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
    *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
  }
}

#[inline(always)]
fn blend_linear_partial_px_neon<const OPAQUE_LUT: bool>(d: &mut u32, covu: u32, col: usize, row_s0: f32, ctx: &super::LinearHoisted, lut: &[u32; 1024]) {
  blend_linear_partial_px_s_neon(d, covu, row_s0 + (col as i32) as f32 * ctx.s_dx, lut);
}

/// # Safety
/// No caller obligations: every argument is a safe reference (`lut: &[u32; 1024]`); `unsafe` only
/// mirrors the sibling kernels.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn blend_linear_partial_wide_neon(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  plan: super::LinearRowPlan,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
  lanes: float32x4_t,
  aidx: uint8x16_t,
) {
  let mut tmp = [0u32; 256];
  let lut_ptr = lut.as_ptr();
  let len = dst_span.len();
  let mut off = 0usize;
  while off < len {
    let chunk = (len - off).min(tmp.len());
    // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]`; `tmp[..chunk]` is a safe slice (`chunk <= 256`).
    unsafe {
      linear_span_full_with_plan_neon::<true>(&mut tmp[..chunk], lut_ptr, ctx, row_s0, x0 + off, plan, lanes, aidx);
    }
    super::composite_over_span(&mut dst_span[off..off + chunk], &tmp[..chunk], u32::from(cov));
    off += chunk;
  }
}

/// # Safety
/// No caller obligations: every argument is a safe reference (`lut: &[u32; 1024]`); `unsafe` only
/// mirrors the sibling kernels.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn blend_linear_partial_span_neon<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  plan: super::LinearRowPlan,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
  lanes: float32x4_t,
  aidx: uint8x16_t,
) {
  let len = dst_span.len();
  if len == 0 {
    return;
  }
  match plan {
    super::LinearRowPlan::Skip => {}
    super::LinearRowPlan::Uniform(px) => {
      let scaled = super::src_px_premult(cov, px);
      if scaled != 0 {
        if len == 1 {
          super::over_px_k255(&mut dst_span[0], scaled);
        } else {
          super::over_uniform_premultiplied(dst_span, scaled);
        }
      }
    }
    super::LinearRowPlan::Vary { .. } => {
      if len == 1 {
        blend_linear_partial_px_neon::<OPAQUE_LUT>(&mut dst_span[0], u32::from(cov), x0, row_s0, ctx, lut);
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = linear_idx_clamped_neon(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = linear_idx_clamped_neon(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = super::src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            super::over_uniform_premultiplied(dst_span, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        // SAFETY: `blend_linear_partial_wide_neon` has no caller obligations: every argument is a safe reference.
        unsafe {
          blend_linear_partial_wide_neon(dst_span, cov, x0, row_s0, plan, ctx, lut, lanes, aidx);
        }
      } else {
        let covu = u32::from(cov);
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        for d in dst_span.iter_mut() {
          blend_linear_partial_px_s_neon(d, covu, s, lut);
          s += s_dx;
        }
      }
    }
  }
}

/// Evaluates one scanline's Mode-S linear gradient spans on ARM64 NEON using precomputed `ctx`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_row_spans_neon<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &super::LinearHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let row_s0 = ctx.s_base0 + ctx.s_dy * yf;
  let plan = ctx.row_plan(w, row_s0, lut);
  match plan {
    super::LinearRowPlan::Skip => {}
    super::LinearRowPlan::Uniform(px) => {
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        let Some(dst_span) = row_px.get_mut(x0..x0.saturating_add(len)) else {
          continue;
        };
        if cov == 255 {
          if OPAQUE_LUT {
            super::fill_u32_fast(dst_span, px);
          } else {
            super::over_uniform_premultiplied(dst_span, px);
          }
        } else {
          let scaled = super::src_px_premult(cov, px);
          if scaled != 0 {
            if len == 1 {
              super::over_px_k255(&mut dst_span[0], scaled);
            } else {
              super::over_uniform_premultiplied(dst_span, scaled);
            }
          }
        }
      }
    }
    super::LinearRowPlan::Vary { vary_lo, vary_hi } => {
      let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
      let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
      // SAFETY: stack arrays are 16 bytes each.
      #[allow(unsafe_code)]
      let (lanes, aidx) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr())) };
      let lut_ptr = lut.as_ptr();
      let s_dx = ctx.s_dx;
      for &span in row_spans {
        let cov = span.cov();
        let len = span.len();
        if cov == 0 || len == 0 {
          continue;
        }
        let x0 = span.x0();
        if len == 1 {
          let Some(d) = row_px.get_mut(x0) else {
            continue;
          };
          let src = if x0 < vary_lo {
            ctx.pre_px
          } else if x0 >= vary_hi {
            ctx.post_px
          } else {
            lut[linear_idx_clamped_neon(row_s0 + (x0 as i32) as f32 * s_dx)]
          };
          if cov == 255 {
            if OPAQUE_LUT {
              *d = src;
            } else {
              super::over_px_k255(d, src);
            }
          } else if (src >> 24) != 0 {
            let covu = u32::from(cov);
            let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
            let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
            *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
          }
          continue;
        }
        let x1 = x0.saturating_add(len);
        let Some(dst_span) = row_px.get_mut(x0..x1) else {
          continue;
        };
        if cov == 255 {
          if len <= 3 {
            let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
            for d in dst_span.iter_mut() {
              let src = lut[linear_idx_clamped_neon(s)];
              if OPAQUE_LUT {
                *d = src;
              } else {
                super::over_px_k255(d, src);
              }
              s += s_dx;
            }
          } else {
            // SAFETY: `lut_ptr` points to 1024 valid `u32` entries; NEON is mandatory on aarch64.
            #[allow(unsafe_code)]
            unsafe {
              linear_span_full_with_plan_neon::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, plan, lanes, aidx);
            }
          }
        } else {
          // SAFETY: `blend_linear_partial_span_neon` has no caller obligations: every argument is a safe reference.
          #[allow(unsafe_code)]
          unsafe {
            blend_linear_partial_span_neon::<OPAQUE_LUT>(dst_span, cov, x0, row_s0, plan, ctx, lut, lanes, aidx);
          }
        }
      }
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` linear gradient replay on ARM64 NEON.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_linear_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &super::LinearHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = h.min(if w == 0 { 0 } else { pixels.len() / w });
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: stack arrays are 16 bytes each.
  #[allow(unsafe_code)]
  let (lanes, aidx) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr())) };
  let lut_ptr = lut.as_ptr();
  let mut min_x = usize::MAX;
  let mut max_x_out = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y_out = 0usize;
  let mut cur_y = usize::MAX;
  let mut row_s0 = 0.0f32;
  let mut plan = super::LinearRowPlan::Skip;

  for &s in spans {
    let y = (s >> 44) as usize;
    let x0 = ((s >> 24) & 0xf_ffff) as usize;
    let len = ((s >> 8) & 0xffff) as usize;
    let cov = (s & 0xff) as u8;
    if cov == 0 || len == 0 || y >= h_lim || x0 >= w {
      continue;
    }
    let len = len.min(w - x0);
    let x1 = x0 + len;
    if y != cur_y {
      cur_y = y;
      let yf = (y as i32) as f32 + 0.5;
      row_s0 = ctx.s_base0 + ctx.s_dy * yf;
      plan = ctx.row_plan(w, row_s0, lut);
    }
    if matches!(plan, super::LinearRowPlan::Skip) {
      continue;
    }
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x_out {
      max_x_out = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y_out {
      max_y_out = y;
    }
    if track_rows {
      on_row(y, x0, x1);
    }
    let lo = y * w + x0;
    let dst_span = &mut pixels[lo..lo + len];
    if cov == 255 {
      // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `pixels`); `dst_span` is a checked sub-slice.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { linear_span_full_with_plan_neon::<true>(dst_span, lut_ptr, ctx, row_s0, x0, plan, lanes, aidx); } else { linear_span_full_with_plan_neon::<false>(dst_span, lut_ptr, ctx, row_s0, x0, plan, lanes, aidx); }
      }
    } else {
      // SAFETY: `blend_linear_partial_span_neon` has no caller obligations: every argument is a safe reference.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { blend_linear_partial_span_neon::<true>(dst_span, cov, x0, row_s0, plan, ctx, lut, lanes, aidx); } else { blend_linear_partial_span_neon::<false>(dst_span, cov, x0, row_s0, plan, ctx, lut, lanes, aidx); }
      }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a linear gradient on ARM64 NEON.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_linear_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &super::LinearHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = h.min(if w == 0 { 0 } else { pixels.len() / w });
  let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: stack arrays are 16 bytes each.
  #[allow(unsafe_code)]
  let (lanes, aidx) = unsafe { (vld1q_f32(lanes_arr.as_ptr()), vld1q_u8(alpha_idx.as_ptr())) };
  let lut_ptr = lut.as_ptr();
  let mut min_x = usize::MAX;
  let mut max_x_out = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y_out = 0usize;
  let mut off = 0usize;

  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    let next_off = off.saturating_add(len);
    let Some(cov_row) = data.get(off..next_off) else {
      break;
    };
    off = next_off;
    if len == 0 || y >= h_lim || x0 >= w {
      continue;
    }
    let len = len.min(w - x0);
    let x1 = x0 + len;
    let yf = (y as i32) as f32 + 0.5;
    let row_s0 = ctx.s_base0 + ctx.s_dy * yf;
    let plan = ctx.row_plan(w, row_s0, lut);
    if matches!(plan, super::LinearRowPlan::Skip) {
      continue;
    }
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x_out {
      max_x_out = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y_out {
      max_y_out = y;
    }
    if track_rows {
      on_row(y, x0, x1);
    }
    let lo = y * w + x0;
    let dst_row = &mut pixels[lo..lo + len];
    let cov_row = &cov_row[..len];
    let mut i = 0usize;
    while i < len {
      let c = cov_row[i];
      if c == 0 {
        i += 1;
        while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([1; 8])) == 0 {
          i += 8;
        }
        continue;
      }
      if c == 255 {
        let start = i;
        i += 1;
        while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([0; 8])) == u64::MAX {
          i += 8;
        }
        while i < len && cov_row[i] == 255 {
          i += 1;
        }
        // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `pixels`); `dst_row[start..i]` is a checked sub-slice.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { linear_span_full_with_plan_neon::<true>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, plan, lanes, aidx); } else { linear_span_full_with_plan_neon::<false>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, plan, lanes, aidx); }
        }
        continue;
      }
      match plan {
        super::LinearRowPlan::Uniform(px) => {
          let scaled = super::src_px_premult(c, px);
          if scaled != 0 {
            if opaque_lut && dst_row[i] == 0 {
              dst_row[i] = scaled;
            } else {
              super::over_px_k255(&mut dst_row[i], scaled);
            }
          }
        }
        _ => if opaque_lut { blend_linear_partial_px_neon::<true>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) } else { blend_linear_partial_px_neon::<false>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) },
      }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Gathers 4 LUT words for lanes `idx` into `out` (len 4). Sentinel
/// (u32::MAX from a non-finite lane) misses → transparent 0, exactly as
/// the `*_lut_fill_neon` kernels do.
#[inline]
#[target_feature(enable = "neon")]
fn gather4(lut: &[u32], idx: uint32x4_t, out: &mut [u32]) {
  let i0 = vgetq_lane_u32::<0>(idx) as usize;
  let i1 = vgetq_lane_u32::<1>(idx) as usize;
  let i2 = vgetq_lane_u32::<2>(idx) as usize;
  let i3 = vgetq_lane_u32::<3>(idx) as usize;
  if let [o0, o1, o2, o3] = out {
    if lut.len() == 1024 && (i0 | i1 | i2 | i3) < 1024 {
      let p = lut.as_ptr();
      // SAFETY: `lut.len() == 1024` and `(i0 | i1 | i2 | i3) < 1024` implies
      // every individual index is strictly `< 1024`.
      #[allow(unsafe_code)]
      unsafe {
        *o0 = *p.add(i0);
        *o1 = *p.add(i1);
        *o2 = *p.add(i2);
        *o3 = *p.add(i3);
      }
    } else {
      *o0 = lut.get(i0).copied().unwrap_or(0);
      *o1 = lut.get(i1).copied().unwrap_or(0);
      *o2 = lut.get(i2).copied().unwrap_or(0);
      *o3 = lut.get(i3).copied().unwrap_or(0);
    }
  }
}

/// Source-over of 4 premultiplied `src` words over `dst` (16 bytes each),
/// k=255, using packed `shll #8 + umlsl` (no `ld4`/`st4`).
#[inline]
#[target_feature(enable = "neon")]
fn blend4_over_k255_packed(dpx: &mut [u32], src: &[u32; 4], aidx: uint8x16_t) {
  // Length guard (L5): the only caller passes a 4-element remainder, so this folds away.
  let Some(dpx) = dpx.first_chunk_mut::<4>() else {
    return;
  };
  let [s0, s1, s2, s3] = *src;
  if (s0 | s1 | s2 | s3) == 0 {
    return;
  }
  if (s0 & s1 & s2 & s3) >= 0xff00_0000 {
    // SAFETY: `dpx` has 4 writable u32s and `src` has 4 readable u32s.
    #[allow(unsafe_code)]
    unsafe {
      vst1q_u32(dpx.as_mut_ptr(), vld1q_u32(src.as_ptr()));
    }
    return;
  }
  // SAFETY: `dpx` has 4 writable u32s (16 bytes) and `src` has 4 readable u32s.
  #[allow(unsafe_code)]
  unsafe {
    let dp = dpx.as_mut_ptr().cast::<u8>();
    let s = vld1q_u8(src.as_ptr().cast::<u8>());
    let d = vld1q_u8(dp);
    vst1q_u8(dp, over_packed_4_neon(d, s, aidx));
  }
}

/// Source-over of 8 premultiplied `src` words over `dst` (32 bytes each),
/// k=255, using packed `shll #8 + umlsl` (no `ld4`/`st4`).
#[inline]
#[target_feature(enable = "neon")]
fn blend8_over_k255(dpx: &mut [u32], src: &[u32; 8]) {
  // Length guard (L5): callers pass 8-element exact chunks, so this folds away.
  let Some(dpx) = dpx.first_chunk_mut::<8>() else {
    return;
  };
  let [s0, s1, s2, s3, s4, s5, s6, s7] = *src;
  if (s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7) == 0 {
    return;
  }
  if (s0 & s1 & s2 & s3 & s4 & s5 & s6 & s7) >= 0xff00_0000 {
    // SAFETY: `dpx` has 8 writable u32s and `src` has 8 readable u32s.
    #[allow(unsafe_code)]
    unsafe {
      let sp = src.as_ptr();
      let dp = dpx.as_mut_ptr();
      vst1q_u32(dp, vld1q_u32(sp));
      vst1q_u32(dp.add(4), vld1q_u32(sp.add(4)));
    }
    return;
  }
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `dpx` is 8 writable u32s (32 bytes); `src` is 8 readable u32s.
  #[allow(unsafe_code)]
  unsafe {
    let aidx = vld1q_u8(alpha_idx.as_ptr());
    let sp = src.as_ptr().cast::<u8>();
    let dp = dpx.as_mut_ptr().cast::<u8>();
    let sv0 = vld1q_u8(sp);
    let sv1 = vld1q_u8(sp.add(16));
    let dv0 = vld1q_u8(dp);
    let dv1 = vld1q_u8(dp.add(16));
    vst1q_u8(dp, over_packed_4_neon(dv0, sv0, aidx));
    vst1q_u8(dp.add(16), over_packed_4_neon(dv1, sv1, aidx));
  }
}

/// FUSED linear generate+blend, 8 dst pixels per iteration: two 4-lane
/// LUT index computations (identical to [`linear_lut_fill_neon`]) fill a
/// 32-byte stack buffer, then [`blend8_over_k255`] source-overs it. The
/// buffer never reaches DRAM — that eliminated round-trip is the win.
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn linear_gather4(
  lut: &[u32],
  kf: float32x4_t,
  t0v: float32x4_t,
  dtv: float32x4_t,
  scalev: float32x4_t,
  half: float32x4_t,
  zero: float32x4_t,
  one: float32x4_t,
  inf: float32x4_t,
  sentinel: uint32x4_t,
  out: &mut [u32],
) {
  let t = vfmaq_f32(t0v, kf, dtv);
  let tc = vminq_f32(vmaxq_f32(t, zero), one);
  let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
  let finite = vcltq_f32(vabsq_f32(t), inf);
  gather4(lut, vbslq_u32(finite, idx, sentinel), out);
}

#[target_feature(enable = "neon")]
pub(super) fn linear_lut_over_neon(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let mut kf = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let four = vdupq_n_f32(4.0);
  let half = vdupq_n_f32(0.5);
  let s_base = row_base * scale;
  let s_dt = dt * scale;
  let s_start = s_base + x_start * s_dt;
  let s_end = s_base + (x_start + dst.len() as f32) * s_dt;
  if lut.len() == 1024 && scale >= 0.0 && scale <= 1023.0 && s_base.is_finite() && s_dt.is_finite() && s_start.is_finite() && s_end.is_finite() {
    let lut_ptr = lut.as_ptr();
    let zero_v = vdupq_n_f32(0.0);
    let max_sv = vdupq_n_f32(scale);
    let step4 = vdupq_n_f32(4.0 * s_dt);
    let step8 = vdupq_n_f32(8.0 * s_dt);
    let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
    // SAFETY: `alpha_idx` and `lanes` are 16-byte stack arrays.
    #[allow(unsafe_code)]
    let (aidx, lanes_v) = unsafe { (vld1q_u8(alpha_idx.as_ptr()), vld1q_f32(lanes.as_ptr())) };
    let mut st0 = vfmaq_f32(vdupq_n_f32(s_start), lanes_v, vdupq_n_f32(s_dt));
    let mut st1 = vaddq_f32(st0, step4);
    let mut blocks = dst.chunks_exact_mut(8);
    for dpx in &mut blocks {
      // SAFETY: `dpx` is an 8-element exact chunk (32 bytes); `lut.len() == 1024` was checked above and
      // the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
        let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st1, zero_v), max_sv));
        gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dpx.as_mut_ptr().cast::<u8>(), aidx);
        st0 = vaddq_f32(st0, step8);
        st1 = vaddq_f32(st1, step8);
      }
    }
    let tail = blocks.into_remainder();
    if tail.len() >= 4 {
      // SAFETY: `tail.len() >= 4`, so `tail.as_mut_ptr()` has 16 writable bytes; `lut.len() == 1024` was checked above and the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(st0, zero_v), max_sv));
        gather4_blend_k255_unchecked_1024(lut_ptr, idx, tail.as_mut_ptr().cast::<u8>(), aidx);
      }
    }
    return;
  }
  let t0v = vdupq_n_f32(row_base);
  let dtv = vdupq_n_f32(dt);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scalev = vdupq_n_f32(scale);
  let inf = vdupq_n_f32(f32::INFINITY);
  let sentinel = vdupq_n_u32(u32::MAX);
  let mut blocks = dst.chunks_exact_mut(16);
  for dpx in &mut blocks {
    let mut src0 = [0u32; 8];
    let mut src1 = [0u32; 8];
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src0[..4]);
    kf = vaddq_f32(kf, four);
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src0[4..]);
    kf = vaddq_f32(kf, four);
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src1[..4]);
    kf = vaddq_f32(kf, four);
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src1[4..]);
    kf = vaddq_f32(kf, four);
    let (dst0, dst1) = dpx.split_at_mut(8);
    blend8_over_k255(dst0, &src0);
    blend8_over_k255(dst1, &src1);
  }
  let tail = blocks.into_remainder();
  if tail.len() == 8 {
    let mut src = [0u32; 8];
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src[..4]);
    kf = vaddq_f32(kf, four);
    linear_gather4(lut, kf, t0v, dtv, scalev, half, zero, one, inf, sentinel, &mut src[4..]);
    blend8_over_k255(tail, &src);
  }
}

/// FUSED radial generate+blend using NEON FMA + pre-scaled `inv_r * scale`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) fn radial_lut_over_neon(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let mut kf = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let dav = vdupq_n_f32(da);
  let dbv = vdupq_n_f32(db);
  let ddx0v = vdupq_n_f32(dd0x);
  let ddy0v = vdupq_n_f32(dd0y);
  let four = vdupq_n_f32(4.0);
  let half = vdupq_n_f32(0.5);
  let max_x = x_start.abs() + (dst.len() as f32);
  let all_finite = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && inv_r.is_finite()
    && inv_r.abs() < 1e15
    && (dd0x.abs() + max_x * da.abs()) < 1e15
    && (dd0y.abs() + max_x * db.abs()) < 1e15;
  let k_scale = inv_r * scale;
  let scaled_finite = all_finite && k_scale > 0.0 && k_scale < 1e12 && (dd0x.abs() + max_x * da.abs()) * k_scale < 1e15 && (dd0y.abs() + max_x * db.abs()) * k_scale < 1e15;
  if scaled_finite {
    let lut_ptr = lut.as_ptr();
    let max_sv = vdupq_n_f32(scale);
    let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
    // SAFETY: `alpha_idx` and `lanes` are 16-byte stack arrays.
    #[allow(unsafe_code)]
    let (aidx, lanes_v) = unsafe { (vld1q_u8(alpha_idx.as_ptr()), vld1q_f32(lanes.as_ptr())) };
    let sda = da * k_scale;
    let sdb = db * k_scale;
    let sx0_val = (dd0x + x_start * da) * k_scale;
    let sy0_val = (dd0y + x_start * db) * k_scale;
    let mut sx0 = vfmaq_f32(vdupq_n_f32(sx0_val), lanes_v, vdupq_n_f32(sda));
    let step4_x = vdupq_n_f32(4.0 * sda);
    let step8_x = vdupq_n_f32(8.0 * sda);
    if db == 0.0 {
      let sy_sq = vdupq_n_f32(sy0_val * sy0_val);
      let mut sx1 = vaddq_f32(sx0, step4_x);
      let mut chunks8 = dst.chunks_exact_mut(8);
      for dpx in &mut chunks8 {
        // SAFETY: `c0`/`c1` are the 4-element halves of an 8-element exact chunk (resp. `dpx` is an
        // 8-element exact chunk); `lut.len() == 1024` (checked in `all_finite`) and the gather masks
        // every lane with `& 1023` (FCVTNU additionally maps NaN to 0 and `vmin` caps at `scale <= 1023`).
        #[allow(unsafe_code)]
        unsafe {
          let sq0 = vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0));
          let sq1 = vsqrtq_f32(vfmaq_f32(sy_sq, sx1, sx1));
          let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
          let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
          gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dpx.as_mut_ptr().cast::<u8>(), aidx);
          sx0 = vaddq_f32(sx0, step8_x);
          sx1 = vaddq_f32(sx1, step8_x);
        }
      }
      let rem = chunks8.into_remainder();
      if rem.len() == 4 {
        // SAFETY: `rem.len() == 4` gives 16 writable bytes; `lut.len() == 1024` (checked in `all_finite`) and the gather masks every lane with `& 1023`.
        #[allow(unsafe_code)]
        unsafe {
          let sq = vsqrtq_f32(vfmaq_f32(sy_sq, sx0, sx0));
          let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
          gather4_blend_k255_unchecked_1024(lut_ptr, idx, rem.as_mut_ptr().cast::<u8>(), aidx);
        }
      }
      return;
    }
    let mut sy0 = vfmaq_f32(vdupq_n_f32(sy0_val), lanes_v, vdupq_n_f32(sdb));
    let step4_y = vdupq_n_f32(4.0 * sdb);
    let step8_y = vdupq_n_f32(8.0 * sdb);
    let mut sx1 = vaddq_f32(sx0, step4_x);
    let mut sy1 = vaddq_f32(sy0, step4_y);
    let mut chunks8 = dst.chunks_exact_mut(8);
    for dpx in &mut chunks8 {
      // SAFETY: `dpx` comes from `chunks_exact_mut(8)` (32 writable bytes); `lut.len() == 1024` (checked in `all_finite`) and the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        let sq0 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
        let sq1 = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy1, sy1), sx1, sx1));
        let idx0 = vcvtnq_u32_f32(vminq_f32(sq0, max_sv));
        let idx1 = vcvtnq_u32_f32(vminq_f32(sq1, max_sv));
        gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dpx.as_mut_ptr().cast::<u8>(), aidx);
        sx0 = vaddq_f32(sx0, step8_x);
        sx1 = vaddq_f32(sx1, step8_x);
        sy0 = vaddq_f32(sy0, step8_y);
        sy1 = vaddq_f32(sy1, step8_y);
      }
    }
    let rem = chunks8.into_remainder();
    if rem.len() == 4 {
      // SAFETY: `rem.len() == 4` gives 16 writable bytes; `lut.len() == 1024` (checked in `all_finite`) and the gather masks every lane with `& 1023`.
      #[allow(unsafe_code)]
      unsafe {
        let sq = vsqrtq_f32(vfmaq_f32(vmulq_f32(sy0, sy0), sx0, sx0));
        let idx = vcvtnq_u32_f32(vminq_f32(sq, max_sv));
        gather4_blend_k255_unchecked_1024(lut_ptr, idx, rem.as_mut_ptr().cast::<u8>(), aidx);
      }
    }
    return;
  }
  let inv_rv = vdupq_n_f32(inv_r);
  let scalev = vdupq_n_f32(scale);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let inf = vdupq_n_f32(f32::INFINITY);
  let sentinel = vdupq_n_u32(u32::MAX);
  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  #[allow(unsafe_code)]
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  let mut src = [0u32; 8];
  let mut chunks8 = dst.chunks_exact_mut(8);
  for dpx in &mut chunks8 {
    for h in 0..2 {
      let ddx = vfmaq_f32(ddx0v, kf, dav);
      let ddy = vfmaq_f32(ddy0v, kf, dbv);
      let gg = vfmaq_f32(vmulq_f32(ddy, ddy), ddx, ddx);
      let t = vmulq_f32(vsqrtq_f32(gg), inv_rv);
      let tc = vminq_f32(vmaxq_f32(t, zero), one);
      let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
      let finite = vcltq_f32(vabsq_f32(t), inf);
      let idx = vbslq_u32(finite, idx, sentinel);
      if let Some(out) = src.get_mut(h * 4..h * 4 + 4) {
        gather4(lut, idx, out);
      }
      kf = vaddq_f32(kf, four);
    }
    blend8_over_k255(dpx, &src);
  }
  let rem = chunks8.into_remainder();
  if rem.len() == 4 {
    let mut s4 = [0u32; 4];
    let ddx = vfmaq_f32(ddx0v, kf, dav);
    let ddy = vfmaq_f32(ddy0v, kf, dbv);
    let gg = vfmaq_f32(vmulq_f32(ddy, ddy), ddx, ddx);
    let t = vmulq_f32(vsqrtq_f32(gg), inv_rv);
    let tc = vminq_f32(vmaxq_f32(t, zero), one);
    let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
    let finite = vcltq_f32(vabsq_f32(t), inf);
    let idx = vbslq_u32(finite, idx, sentinel);
    gather4(lut, idx, &mut s4);
    blend4_over_k255_packed(rem, &s4, aidx);
  }
}

/// FUSED focal (highlight) generate+blend with Horner NEON FMA.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) fn focal_lut_over_neon(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let lanes = [0.0f32, 1.0, 2.0, 3.0];
  // SAFETY: `lanes` is a 16-byte readable array.
  #[allow(unsafe_code)]
  let mut kf = unsafe { vaddq_f32(vdupq_n_f32(x_start), vld1q_f32(lanes.as_ptr())) };
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (vdupq_n_f32(b0), vdupq_n_f32(db));
  let (d0v, d1v, d2v) = (vdupq_n_f32(d0), vdupq_n_f32(d1), vdupq_n_f32(d2));
  let inv2av = vdupq_n_f32(inv2a);
  let four = vdupq_n_f32(4.0);
  let half = vdupq_n_f32(0.5);
  let zero = vdupq_n_f32(0.0);
  let one = vdupq_n_f32(1.0);
  let scalev = vdupq_n_f32(scale);
  let mut src = [0u32; 8];
  let max_x = x_start.abs() + (dst.len() as f32);
  let max_b = b0.abs() + max_x * db.abs();
  let max_det = d0.abs() + max_x * (d1.abs() + max_x * d2.abs());
  let det_min_pos = if d2 > 0.0 {
    let d_min = (d0 as f64) - ((d1 as f64) * (d1 as f64)) / (4.0 * (d2 as f64));
    d_min > 1e-3 * (max_det as f64) + 1e-6
  } else {
    d2 == 0.0 && d1 == 0.0 && d0 > 0.0
  };
  let all_valid_pos = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && a > 1e-9
    && r >= 0.0
    && r.is_finite()
    && inv2a > 0.0
    && inv2a < 1e18
    && max_b < 1e18
    && max_det < 1e35
    && det_min_pos;
  if all_valid_pos {
    let lut_ptr = lut.as_ptr();
    for dpx in dst.chunks_exact_mut(8) {
      for h in 0..2 {
        let b = vfmaq_f32(b0v, kf, dbv);
        let det = vfmaq_f32(d0v, kf, vfmaq_f32(d1v, kf, d2v));
        let root = vmulq_f32(vaddq_f32(vnegq_f32(b), vsqrtq_f32(det)), inv2av);
        let tc = vminq_f32(vmaxq_f32(root, zero), one);
        let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let base = h * 4;
        // SAFETY: `lut.len() == 1024`; `& 1023` keeps all 4 offsets in bounds.
        #[allow(unsafe_code)]
        unsafe {
          src[base] = *lut_ptr.add((k as usize) & 1023);
          src[base + 1] = *lut_ptr.add(((k >> 16) as usize) & 1023);
          src[base + 2] = *lut_ptr.add(((k >> 32) as usize) & 1023);
          src[base + 3] = *lut_ptr.add(((k >> 48) as usize) & 1023);
        }
        kf = vaddq_f32(kf, four);
      }
      blend8_over_k255(dpx, &src);
    }
    return;
  }
  let rv = vdupq_n_f32(r);
  let inf = vdupq_n_f32(f32::INFINITY);
  let sentinel = vdupq_n_u32(u32::MAX);
  let inv2a_pos = inv2a >= 0.0;
  for dpx in dst.chunks_exact_mut(8) {
    for h in 0..2 {
      let b = vfmaq_f32(b0v, kf, dbv);
      let det = vfmaq_f32(d0v, kf, vfmaq_f32(d1v, kf, d2v));
      let sq = vsqrtq_f32(det);
      let nb = vnegq_f32(b);
      let num = if inv2a_pos { vaddq_f32(nb, sq) } else { vsubq_f32(nb, sq) };
      let root = vmulq_f32(num, inv2av);
      let valid = vandq_u32(vandq_u32(vcgeq_f32(det, zero), vcgeq_f32(vmulq_f32(rv, root), zero)), vcltq_f32(vabsq_f32(root), inf));
      let tc = vminq_f32(vmaxq_f32(root, zero), one);
      let idx = vcvtq_u32_f32(vfmaq_f32(half, tc, scalev));
      let idx = vbslq_u32(valid, idx, sentinel);
      if let Some(out) = src.get_mut(h * 4..h * 4 + 4) {
        gather4(lut, idx, out);
      }
      kf = vaddq_f32(kf, four);
    }
    blend8_over_k255(dpx, &src);
  }
}

/// # Safety
/// `ptr` must be valid for writes of `len` `u32`s and not aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(unsafe_code)]
unsafe fn clear_span_neon(mut ptr: *mut u32, mut len: usize, clear_zero: uint32x4_t) {
  // SAFETY: Caller guarantees `ptr..ptr.add(len)` is valid and exclusively writable.
  unsafe {
    while len >= 8 {
      vst1q_u32(ptr, clear_zero);
      vst1q_u32(ptr.add(4), clear_zero);
      ptr = ptr.add(8);
      len -= 8;
    }
    if len >= 4 {
      vst1q_u32(ptr, clear_zero);
      ptr = ptr.add(4);
      len -= 4;
    }
    while len > 0 {
      *ptr = 0;
      ptr = ptr.add(1);
      len -= 1;
    }
  }
}

/// # Safety
/// `dp` and `tp` must each be valid for reads and writes of `rem` `u32`s, must not overlap each other,
/// and must not be aliased by a live reference.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_span_inline_neon<const CLEAR: bool>(
  mut dp: *mut u32,
  mut tp: *mut u32,
  mut rem: usize,
  opacity: u8,
  op_q: uint8x16_t,
  op_d: uint8x8_t,
  aidx: uint8x16_t,
  clear_zero: uint32x4_t,
) {
  let k = u32::from(opacity);
  // SAFETY: Caller guarantees `dp` and `tp` are disjoint and valid for `rem` u32 elements.
  unsafe {
    if opacity == 255 {
      while rem >= 8 {
        let t0 = vld1q_u32(tp);
        let t1 = vld1q_u32(tp.add(4));
        if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
          if CLEAR {
            vst1q_u32(tp, clear_zero);
            vst1q_u32(tp.add(4), clear_zero);
          }
          if vminvq_u32(vandq_u32(t0, t1)) >= 0xff00_0000 {
            vst1q_u32(dp, t0);
            vst1q_u32(dp.add(4), t1);
          } else {
            let d0 = vld1q_u8(dp.cast::<u8>());
            let d1 = vld1q_u8(dp.add(4).cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
            vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, vreinterpretq_u8_u32(t1), aidx));
          }
        }
        tp = tp.add(8);
        dp = dp.add(8);
        rem -= 8;
      }
      if rem >= 4 {
        let t0 = vld1q_u32(tp);
        if vmaxvq_u32(t0) != 0 {
          if CLEAR {
            vst1q_u32(tp, clear_zero);
          }
          if vminvq_u32(t0) >= 0xff00_0000 {
            vst1q_u32(dp, t0);
          } else {
            let d0 = vld1q_u8(dp.cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
          }
        }
        tp = tp.add(4);
        dp = dp.add(4);
        rem -= 4;
      }
      while rem > 0 {
        let t = *tp;
        if t != 0 {
          if CLEAR {
            *tp = 0;
          }
          super::over_px_k255(&mut *dp, t);
        }
        tp = tp.add(1);
        dp = dp.add(1);
        rem -= 1;
      }
    } else {
      while rem >= 8 {
        let t0 = vld1q_u32(tp);
        let t1 = vld1q_u32(tp.add(4));
        if vmaxvq_u32(vorrq_u32(t0, t1)) != 0 {
          if CLEAR {
            vst1q_u32(tp, clear_zero);
            vst1q_u32(tp.add(4), clear_zero);
          }
          let t0_8 = vreinterpretq_u8_u32(t0);
          let t1_8 = vreinterpretq_u8_u32(t1);
          let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
          let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
          let d0 = vld1q_u8(dp.cast::<u8>());
          let d1 = vld1q_u8(dp.add(4).cast::<u8>());
          vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
          vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
        }
        tp = tp.add(8);
        dp = dp.add(8);
        rem -= 8;
      }
      if rem >= 4 {
        let t0 = vld1q_u32(tp);
        if vmaxvq_u32(t0) != 0 {
          if CLEAR {
            vst1q_u32(tp, clear_zero);
          }
          let t0_8 = vreinterpretq_u8_u32(t0);
          let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
          let d0 = vld1q_u8(dp.cast::<u8>());
          vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
        }
        tp = tp.add(4);
        dp = dp.add(4);
        rem -= 4;
      }
      while rem > 0 {
        let t = *tp;
        if t != 0 {
          if CLEAR {
            *tp = 0;
          }
          let s_rb = super::div255_round_pair(t & 0x00ff_00ff, k);
          let s_ga_hi = super::div255_round_pair_hi((t >> 8) & 0x00ff_00ff, k);
          let scaled = s_rb | s_ga_hi;
          if scaled != 0 {
            super::over_px_k255(&mut *dp, scaled);
          }
        }
        tp = tp.add(1);
        dp = dp.add(1);
        rem -= 1;
      }
    }
  }
}

/// # Safety
/// No caller obligations: the three buffers are disjoint `&mut` slices and every raw access is
/// bounded by `y < {dst,tgt,src}_h = len / width` and `x <= width` (see the SAFETY block below).
/// `unsafe` is kept for parity with the x86 dispatch signatures.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
pub(super) unsafe fn composite_matte_alpha_over_rows_neon(
  destination: &mut [u32],
  target: &mut [u32],
  source: &mut [u32],
  width: usize,
  target_rows: &[crate::renderer::cpu::executor::RowBounds],
  source_rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
  source_opacity: u8,
  inverted: bool,
  dst_clear: bool,
  clear: bool,
) {
  if width == 0 {
    return;
  }
  let dst_h = destination.len() / width;
  let tgt_h = target.len() / width;
  let src_h = source.len() / width;
  let comp_end = comp_y1.min(dst_h).min(tgt_h).min(src_h);
  let max_rows = tgt_h.min(target_rows.len()).max(src_h.min(source_rows.len()));
  let (y_start, y_end) = if clear {
    (0, max_rows)
  } else {
    if opacity == 0 || (!inverted && source_opacity == 0) {
      return;
    }
    (comp_y0.min(comp_end), comp_end)
  };
  if y_start >= y_end {
    return;
  }

  let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
  // SAFETY: `alpha_idx` is a 16-byte stack array.
  let aidx = unsafe { vld1q_u8(alpha_idx.as_ptr()) };
  let clear_zero = core::hint::black_box(vdupq_n_u32(0));
  let full_u8 = vdupq_n_u8(255);
  let op_q = vdupq_n_u8(opacity);
  let op_d = vget_low_u8(op_q);
  let src_op_q = vdupq_n_u8(source_opacity);
  let src_op_d = vget_low_u8(src_op_q);
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();

  // SAFETY: Every `row + x` accessed below satisfies:
  // - `y < tgt_h` and `tx0 <= tx1 <= width` => `y * width + tx1 <= target.len()`,
  // - `y < src_h` and `sx0 <= sx1 <= width` => `y * width + sx1 <= source.len()`,
  // - `y < comp_end <= dst_h` and `x1 <= width` => `y * width + x1 <= destination.len()`.
  // The three slices `destination`, `target`, `source` are disjoint mutable borrows.
  unsafe {
    for y in y_start..y_end {
      let (tx0, tx1) = if y < tgt_h {
        match target_rows.get(y) {
          Some(&rb) if !rb.is_empty() => (rb.x0.min(width), rb.x1.saturating_add(1).min(width)),
          _ => (0, 0),
        }
      } else {
        (0, 0)
      };
      let (sx0, sx1) = if y < src_h {
        match source_rows.get(y) {
          Some(&rb) if !rb.is_empty() => (rb.x0.min(width), rb.x1.saturating_add(1).min(width)),
          _ => (0, 0),
        }
      } else {
        (0, 0)
      };
      if tx0 >= tx1 && sx0 >= sx1 {
        continue;
      }
      let row = y * width;
      let do_comp = opacity != 0 && y >= comp_y0 && y < comp_end && tx0 < tx1 && (inverted || source_opacity != 0);
      if !do_comp {
        if clear {
          if tx0 < tx1 {
            clear_span_neon(tgt_base.add(row + tx0), tx1 - tx0, clear_zero);
          }
          if sx0 < sx1 {
            clear_span_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            clear_span_neon(tgt_base.add(row + tx0), tx1 - tx0, clear_zero);
            if sx0 < sx1 {
              clear_span_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            clear_span_neon(tgt_base.add(row + tx0), ix0 - tx0, clear_zero);
          }
          if sx0 < ix0 {
            clear_span_neon(src_base.add(row + sx0), ix0 - sx0, clear_zero);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if clear { composite_over_span_inline_neon::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, op_q, op_d, aidx, clear_zero); } else { composite_over_span_inline_neon::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, op_q, op_d, aidx, clear_zero); }
        if clear && sx0 < sx1 {
          clear_span_neon(src_base.add(row + sx0), sx1 - sx0, clear_zero);
        }
        continue;
      } else {
        if tx0 < ix0 {
          if clear { composite_over_span_inline_neon::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, op_q, op_d, aidx, clear_zero); } else { composite_over_span_inline_neon::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, op_q, op_d, aidx, clear_zero); }
        }
        if clear && sx0 < ix0 {
          clear_span_neon(src_base.add(row + sx0), ix0 - sx0, clear_zero);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let t0 = vld1q_u32(tp);
        let t1 = vld1q_u32(tp.add(4));
        let s0 = vld1q_u32(sp);
        let s1 = vld1q_u32(sp.add(4));
        let t_any = vmaxvq_u32(vorrq_u32(t0, t1));
        let s_any = vmaxvq_u32(vorrq_u32(s0, s1));
        if clear {
          if t_any != 0 {
            vst1q_u32(tp, clear_zero);
            vst1q_u32(tp.add(4), clear_zero);
          }
          if s_any != 0 {
            vst1q_u32(sp, clear_zero);
            vst1q_u32(sp.add(4), clear_zero);
          }
        }
        if t_any != 0 {
          let s_alpha_zero = s_any < 0x0100_0000;
          let s_alpha_full = source_opacity == 255 && vminvq_u32(vandq_u32(s0, s1)) >= 0xff00_0000;
          let skip_chunk = if !inverted { s_alpha_zero } else { s_alpha_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_alpha_full } else { s_alpha_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || vminvq_u32(vandq_u32(t0, t1)) >= 0xff00_0000 {
                  vst1q_u32(dp, t0);
                  vst1q_u32(dp.add(4), t1);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, vreinterpretq_u8_u32(t1), aidx));
                }
              } else {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let t1_8 = vreinterpretq_u8_u32(t1);
                let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                let sc1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t1_8), op_d)), vmull_high_u8(t1_8, op_q));
                if dst_clear {
                  vst1q_u8(dp.cast::<u8>(), sc0);
                  vst1q_u8(dp.add(4).cast::<u8>(), sc1);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
                  vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sc1, aidx));
                }
              }
            } else {
              let t0_8 = vreinterpretq_u8_u32(t0);
              let t1_8 = vreinterpretq_u8_u32(t1);
              let mut f0 = vqtbl1q_u8(vreinterpretq_u8_u32(s0), aidx);
              let mut f1 = vqtbl1q_u8(vreinterpretq_u8_u32(s1), aidx);
              if source_opacity != 255 {
                f0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(f0), src_op_d)), vmull_high_u8(f0, src_op_q));
                f1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(f1), src_op_d)), vmull_high_u8(f1, src_op_q));
              }
              if inverted {
                f0 = vsubq_u8(full_u8, f0);
                f1 = vsubq_u8(full_u8, f1);
              }
              let mut m0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              let mut m1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t1_8), vget_low_u8(f1))), vmull_high_u8(t1_8, f1));
              if opacity != 255 {
                m0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
                m1 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(m1), op_d)), vmull_high_u8(m1, op_q));
              }
              if dst_clear {
                vst1q_u8(dp.cast::<u8>(), m0);
                vst1q_u8(dp.add(4).cast::<u8>(), m1);
              } else {
                let d0 = vld1q_u8(dp.cast::<u8>());
                let d1 = vld1q_u8(dp.add(4).cast::<u8>());
                vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, m0, aidx));
                vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, m1, aidx));
              }
            }
          }
        }
        dp = dp.add(8);
        tp = tp.add(8);
        sp = sp.add(8);
        rem -= 8;
      }

      if rem >= 4 {
        let t0 = vld1q_u32(tp);
        let s0 = vld1q_u32(sp);
        let t_any = vmaxvq_u32(t0);
        let s_any = vmaxvq_u32(s0);
        if clear {
          if t_any != 0 {
            vst1q_u32(tp, clear_zero);
          }
          if s_any != 0 {
            vst1q_u32(sp, clear_zero);
          }
        }
        if t_any != 0 {
          let s_alpha_zero = s_any < 0x0100_0000;
          let s_alpha_full = source_opacity == 255 && vminvq_u32(s0) >= 0xff00_0000;
          let skip_chunk = if !inverted { s_alpha_zero } else { s_alpha_full };
          if !skip_chunk {
            let factor_full = if !inverted { s_alpha_full } else { s_alpha_zero };
            if factor_full {
              if opacity == 255 {
                if dst_clear || vminvq_u32(t0) >= 0xff00_0000 {
                  vst1q_u32(dp, t0);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, vreinterpretq_u8_u32(t0), aidx));
                }
              } else {
                let t0_8 = vreinterpretq_u8_u32(t0);
                let sc0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), op_d)), vmull_high_u8(t0_8, op_q));
                if dst_clear {
                  vst1q_u8(dp.cast::<u8>(), sc0);
                } else {
                  let d0 = vld1q_u8(dp.cast::<u8>());
                  vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sc0, aidx));
                }
              }
            } else {
              let t0_8 = vreinterpretq_u8_u32(t0);
              let mut f0 = vqtbl1q_u8(vreinterpretq_u8_u32(s0), aidx);
              if source_opacity != 255 {
                f0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(f0), src_op_d)), vmull_high_u8(f0, src_op_q));
              }
              if inverted {
                f0 = vsubq_u8(full_u8, f0);
              }
              let mut m0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(t0_8), vget_low_u8(f0))), vmull_high_u8(t0_8, f0));
              if opacity != 255 {
                m0 = div255_round_high_u8(div255_round_u8(vmull_u8(vget_low_u8(m0), op_d)), vmull_high_u8(m0, op_q));
              }
              if dst_clear {
                vst1q_u8(dp.cast::<u8>(), m0);
              } else {
                let d0 = vld1q_u8(dp.cast::<u8>());
                vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, m0, aidx));
              }
            }
          }
        }
        dp = dp.add(4);
        tp = tp.add(4);
        sp = sp.add(4);
        rem -= 4;
      }

      while rem > 0 {
        let t = *tp;
        let s = *sp;
        if clear {
          if t != 0 {
            *tp = 0;
          }
          if s != 0 {
            *sp = 0;
          }
        }
        super::matte_alpha_over_px(&mut *dp, t, s, op_u32, src_op_u32, inverted);
        dp = dp.add(1);
        tp = tp.add(1);
        sp = sp.add(1);
        rem -= 1;
      }

      if !inverted {
        if clear {
          if ix1 < tx1 {
            clear_span_neon(tgt_base.add(row + ix1), tx1 - ix1, clear_zero);
          }
          if ix1 < sx1 {
            clear_span_neon(src_base.add(row + ix1), sx1 - ix1, clear_zero);
          }
        }
      } else {
        if ix1 < tx1 {
          if clear { composite_over_span_inline_neon::<true>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, op_q, op_d, aidx, clear_zero); } else { composite_over_span_inline_neon::<false>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, op_q, op_d, aidx, clear_zero); }
        }
        if clear && ix1 < sx1 {
          clear_span_neon(src_base.add(row + ix1), sx1 - ix1, clear_zero);
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Hoisted NEON Radial (`PlaneData::Cov`) & Focal gradient kernels.
// ---------------------------------------------------------------------------

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_radial_hoisted_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &RadialHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = h.min(if w == 0 { 0 } else { pixels.len() / w });
  let lut_ptr = lut.as_ptr();
  let mut min_x = usize::MAX;
  let mut max_x_out = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y_out = 0usize;
  let mut off = 0usize;

  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    let next_off = off.saturating_add(len);
    let Some(cov_row) = data.get(off..next_off) else {
      break;
    };
    off = next_off;
    if len == 0 || y >= h_lim || x0 >= w {
      continue;
    }
    let len = len.min(w - x0);
    let x1 = x0 + len;
    let yf = (y as i32) as f32 + 0.5;
    let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
    let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
    let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
      continue;
    };
    let (core_lo, core_hi) = if ctx.tail_smooth_step > ctx.smooth_step {
      ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi)
    } else {
      (0, 0)
    };
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x_out {
      max_x_out = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y_out {
      max_y_out = y;
    }
    if track_rows {
      on_row(y, x0, x1);
    }
    let lo = y * w + x0;
    let dst_row = &mut pixels[lo..lo + len];
    let cov_row = &cov_row[..len];
    let mut i = 0usize;
    while i < len {
      let c = cov_row[i];
      if c == 0 {
        i += 1;
        while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([1; 8])) == 0 {
          i += 8;
        }
        continue;
      }
      if c == 255 {
        let start = i;
        i += 1;
        while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([0; 8])) == u64::MAX {
          i += 8;
        }
        while i < len && cov_row[i] == 255 {
          i += 1;
        }
        let run_x0 = x0 + start;
        let run_x1 = x0 + i;
        let dst_span = &mut dst_row[start..i];
        let in_lo = row_lo.max(run_x0).min(run_x1) - run_x0;
        let in_hi = row_hi.max(run_x0).min(run_x1) - run_x0;
        if in_lo >= in_hi {
          if opaque_lut {
            super::fill_u32_fast(dst_span, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(dst_span, ctx.outer_px);
          }
          continue;
        }
        let (left, rest) = dst_span.split_at_mut(in_lo);
        let (mid, right) = rest.split_at_mut(in_hi - in_lo);
        if !left.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(left, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(left, ctx.outer_px);
          }
        }
        if !right.is_empty() {
          if opaque_lut {
            super::fill_u32_fast(right, ctx.outer_px);
          } else if !ctx.outer_zero {
            super::over_uniform_premultiplied(right, ctx.outer_px);
          }
        }
        // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `pixels`); `mid` is a checked sub-slice of `dst_row`.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { radial_mid_with_core_and_flat_neon::<true>(mid, lut_ptr, ctx, row_sx0, row_sy0, run_x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); } else { radial_mid_with_core_and_flat_neon::<false>(mid, lut_ptr, ctx, row_sx0, row_sy0, run_x0 + in_lo, flat_lo, flat_hi, core_lo, core_hi); }
        }
        continue;
      }
      let col = x0 + i;
      let src = if col < row_lo || col >= row_hi {
        ctx.outer_px
      } else {
        let xf = (col as i32) as f32;
        let sxx = row_sx0 + xf * ctx.sda;
        let syy = row_sy0 + xf * ctx.sdb;
        let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
        // SAFETY: `sqrt` of a sum of squares is `>= 0`, `+inf` or NaN; `f32::min(_, 1023.0)` maps NaN and inf to `1023.0`, so `sq + 0.5` is finite in `[0.5, 1023.5]` and fits in `i32`.
        #[allow(unsafe_code)]
        let idx = unsafe { (sq + 0.5).to_int_unchecked::<i32>() as usize };
        lut[idx & 1023]
      };
      if (src >> 24) != 0 {
        let covu = u32::from(c);
        let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
        let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
        if opaque_lut && dst_row[i] == 0 {
          dst_row[i] = s_rb | s_ga_hi;
        } else {
          dst_row[i] = super::blend_over_premult_swar(dst_row[i], s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
        }
      }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s for the duration of the call and must not point
/// into `dst`. Every LUT index is masked with `& 1023`, so no index/`ctx` precondition exists.
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn focal_span_full_precomputed_neon(
  dst: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::FocalHoisted,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  x0: usize,
  opaque_lut: bool,
) {
  let n = dst.len();
  if n == 0 {
    return;
  }
  let mut dp = dst.as_mut_ptr();
  let mut rem = n;
  let mut cur_x0 = x0;
  let bdav = vdupq_n_f32(ctx.b_da);
  let sav = vdupq_n_f32(ctx.bar_sa);
  let sbv = vdupq_n_f32(ctx.bar_sb);
  let zero = vdupq_n_f32(0.0);
  let max_sv = vdupq_n_f32(1023.0);
  // SAFETY: memory: `dp` starts at `dst.as_mut_ptr()` and every path stores exactly the
  // number of pixels it subtracts from `rem` (128/64/32/16/8/4/1), so all stores stay in
  // `dst[..n]`; `from_raw_parts_mut(dp, 4)` only runs with `rem >= 4`. LUT reads: every index
  // is masked with `& 1023` and `lut_ptr` has 1024 readable entries (`# Safety`).
  // `to_int_unchecked`: `(..).max(0.0).min(1023.0)` maps NaN to 0 and inf to 1023, so the
  // arg is finite in `[0.5, 1023.5]`.
  unsafe {
    // Smooth 32x: 128px per single `vsqrtq_f32`, software-pipelined to hide 12-cycle `fsqrt` latency.
    if ctx.smooth_step == 32 && rem >= 128 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid32_arr = [15.5f32, 47.5, 79.5, 111.5];
      let mid32 = vld1q_f32(mid32_arr.as_ptr());
      let mut b_k = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), mid32, bdav);
      let mut gx_k = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), mid32, sav);
      let mut gy_k = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), mid32, sbv);
      let step_b = vdupq_n_f32(128.0 * ctx.b_da);
      let step_x = vdupq_n_f32(128.0 * ctx.bar_sa);
      let step_y = vdupq_n_f32(128.0 * ctx.bar_sb);
      let mut s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
      loop {
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let ps = [
          *lut_ptr.add((k as usize) & 1023),
          *lut_ptr.add(((k >> 16) as usize) & 1023),
          *lut_ptr.add(((k >> 32) as usize) & 1023),
          *lut_ptr.add(((k >> 48) as usize) & 1023),
        ];
        rem -= 128;
        if rem >= 128 {
          b_k = vaddq_f32(b_k, step_b);
          gx_k = vaddq_f32(gx_k, step_x);
          gy_k = vaddq_f32(gy_k, step_y);
          s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
          if opaque_lut { emit_radial_4blocks_neon::<true, 4>(dp, ps); } else { emit_radial_4blocks_neon::<false, 4>(dp, ps); }
          dp = dp.add(128);
        } else {
          if opaque_lut { emit_radial_4blocks_neon::<true, 4>(dp, ps); } else { emit_radial_4blocks_neon::<false, 4>(dp, ps); }
          dp = dp.add(128);
          break;
        }
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 16 && rem >= 64 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid16_arr = [7.5f32, 23.5, 39.5, 55.5];
      let mid16 = vld1q_f32(mid16_arr.as_ptr());
      let mut b_k = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), mid16, bdav);
      let mut gx_k = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), mid16, sav);
      let mut gy_k = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), mid16, sbv);
      let step_b = vdupq_n_f32(64.0 * ctx.b_da);
      let step_x = vdupq_n_f32(64.0 * ctx.bar_sa);
      let step_y = vdupq_n_f32(64.0 * ctx.bar_sb);
      let mut s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
      loop {
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let ps = [
          *lut_ptr.add((k as usize) & 1023),
          *lut_ptr.add(((k >> 16) as usize) & 1023),
          *lut_ptr.add(((k >> 32) as usize) & 1023),
          *lut_ptr.add(((k >> 48) as usize) & 1023),
        ];
        rem -= 64;
        if rem >= 64 {
          b_k = vaddq_f32(b_k, step_b);
          gx_k = vaddq_f32(gx_k, step_x);
          gy_k = vaddq_f32(gy_k, step_y);
          s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
          if opaque_lut { emit_radial_4blocks_neon::<true, 2>(dp, ps); } else { emit_radial_4blocks_neon::<false, 2>(dp, ps); }
          dp = dp.add(64);
        } else {
          if opaque_lut { emit_radial_4blocks_neon::<true, 2>(dp, ps); } else { emit_radial_4blocks_neon::<false, 2>(dp, ps); }
          dp = dp.add(64);
          break;
        }
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 8 && rem >= 32 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid8_arr = [3.5f32, 11.5, 19.5, 27.5];
      let mid8 = vld1q_f32(mid8_arr.as_ptr());
      let mut b_k = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), mid8, bdav);
      let mut gx_k = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), mid8, sav);
      let mut gy_k = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), mid8, sbv);
      let step_b = vdupq_n_f32(32.0 * ctx.b_da);
      let step_x = vdupq_n_f32(32.0 * ctx.bar_sa);
      let step_y = vdupq_n_f32(32.0 * ctx.bar_sb);
      let mut s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
      loop {
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let ps = [
          *lut_ptr.add((k as usize) & 1023),
          *lut_ptr.add(((k >> 16) as usize) & 1023),
          *lut_ptr.add(((k >> 32) as usize) & 1023),
          *lut_ptr.add(((k >> 48) as usize) & 1023),
        ];
        rem -= 32;
        if rem >= 32 {
          b_k = vaddq_f32(b_k, step_b);
          gx_k = vaddq_f32(gx_k, step_x);
          gy_k = vaddq_f32(gy_k, step_y);
          s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
          if opaque_lut { emit_radial_4blocks_neon::<true, 1>(dp, ps); } else { emit_radial_4blocks_neon::<false, 1>(dp, ps); }
          dp = dp.add(32);
        } else {
          if opaque_lut { emit_radial_4blocks_neon::<true, 1>(dp, ps); } else { emit_radial_4blocks_neon::<false, 1>(dp, ps); }
          dp = dp.add(32);
          break;
        }
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 4 && rem >= 16 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid4_arr = [1.5f32, 5.5, 9.5, 13.5];
      let mid4 = vld1q_f32(mid4_arr.as_ptr());
      let mut b_k = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), mid4, bdav);
      let mut gx_k = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), mid4, sav);
      let mut gy_k = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), mid4, sbv);
      let step_b = vdupq_n_f32(16.0 * ctx.b_da);
      let step_x = vdupq_n_f32(16.0 * ctx.bar_sa);
      let step_y = vdupq_n_f32(16.0 * ctx.bar_sb);
      let emit4x = |dst: *mut u32, ps: [u32; 4]| {
        if opaque_lut {
          for (bi, &px) in ps.iter().enumerate() {
            vst1q_u32(dst.add(bi * 4), vdupq_n_u32(px));
          }
        } else if (ps[0] | ps[1] | ps[2] | ps[3]) != 0 {
          if (ps[0] & ps[1] & ps[2] & ps[3]) >= 0xff00_0000 {
            for (bi, &px) in ps.iter().enumerate() {
              vst1q_u32(dst.add(bi * 4), vdupq_n_u32(px));
            }
          } else {
            for (bi, &px) in ps.iter().enumerate() {
              let sa = px >> 24;
              if sa == 0 {
                continue;
              }
              let dst4 = dst.add(bi * 4);
              let sv = vdupq_n_u32(px);
              if sa == 255 {
                vst1q_u32(dst4, sv);
              } else {
                blend_uniform_4_packed_neon(dst4.cast::<u8>(), vreinterpretq_u8_u32(sv), vdupq_n_u8((256 - sa) as u8));
              }
            }
          }
        }
      };
      let mut s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
      loop {
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let ps = [
          *lut_ptr.add((k as usize) & 1023),
          *lut_ptr.add(((k >> 16) as usize) & 1023),
          *lut_ptr.add(((k >> 32) as usize) & 1023),
          *lut_ptr.add(((k >> 48) as usize) & 1023),
        ];
        rem -= 16;
        if rem >= 16 {
          b_k = vaddq_f32(b_k, step_b);
          gx_k = vaddq_f32(gx_k, step_x);
          gy_k = vaddq_f32(gy_k, step_y);
          s = vsubq_f32(vsqrtq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k), b_k, b_k)), b_k);
          emit4x(dp, ps);
          dp = dp.add(16);
        } else {
          emit4x(dp, ps);
          dp = dp.add(16);
          break;
        }
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    let alpha_idx: [u8; 16] = [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15];
    let aidx = vld1q_u8(alpha_idx.as_ptr());

    if ctx.smooth_step >= 2 && rem >= 8 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid2_arr = [0.5f32, 2.5, 4.5, 6.5];
      let mid2 = vld1q_f32(mid2_arr.as_ptr());
      let mut b_k = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), mid2, bdav);
      let mut gx_k = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), mid2, sav);
      let mut gy_k = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), mid2, sbv);
      let step_b = vdupq_n_f32(8.0 * ctx.b_da);
      let step_x = vdupq_n_f32(8.0 * ctx.bar_sa);
      let step_y = vdupq_n_f32(8.0 * ctx.bar_sb);
      while rem >= 8 {
        let gg = vfmaq_f32(vmulq_f32(gy_k, gy_k), gx_k, gx_k);
        let s = vsubq_f32(vsqrtq_f32(vfmaq_f32(gg, b_k, b_k)), b_k);
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        let k = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(idx)));
        let p0 = *lut_ptr.add((k as usize) & 1023);
        let p1 = *lut_ptr.add(((k >> 16) as usize) & 1023);
        let p2 = *lut_ptr.add(((k >> 32) as usize) & 1023);
        let p3 = *lut_ptr.add(((k >> 48) as usize) & 1023);
        b_k = vaddq_f32(b_k, step_b);
        gx_k = vaddq_f32(gx_k, step_x);
        gy_k = vaddq_f32(gy_k, step_y);
        if opaque_lut {
          let wp = dp.cast::<u64>();
          wp.write_unaligned(u64::from(p0) | (u64::from(p0) << 32));
          wp.add(1).write_unaligned(u64::from(p1) | (u64::from(p1) << 32));
          wp.add(2).write_unaligned(u64::from(p2) | (u64::from(p2) << 32));
          wp.add(3).write_unaligned(u64::from(p3) | (u64::from(p3) << 32));
        } else if (p0 | p1 | p2 | p3) != 0 {
          let lo0 = u64::from(p0) | (u64::from(p0) << 32);
          let hi0 = u64::from(p1) | (u64::from(p1) << 32);
          let lo1 = u64::from(p2) | (u64::from(p2) << 32);
          let hi1 = u64::from(p3) | (u64::from(p3) << 32);
          if (p0 & p1 & p2 & p3) >= 0xff00_0000 {
            let wp = dp.cast::<u64>();
            wp.write_unaligned(lo0);
            wp.add(1).write_unaligned(hi0);
            wp.add(2).write_unaligned(lo1);
            wp.add(3).write_unaligned(hi1);
          } else {
            let sv0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo0), vcreate_u64(hi0)));
            let sv1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo1), vcreate_u64(hi1)));
            let d0 = vld1q_u8(dp.cast::<u8>());
            let d1 = vld1q_u8(dp.add(4).cast::<u8>());
            vst1q_u8(dp.cast::<u8>(), over_packed_4_neon(d0, sv0, aidx));
            vst1q_u8(dp.add(4).cast::<u8>(), over_packed_4_neon(d1, sv1, aidx));
          }
        }
        dp = dp.add(8);
        rem -= 8;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if rem >= 4 {
      let lanes_arr = [0.0f32, 1.0, 2.0, 3.0];
      let lanes = vld1q_f32(lanes_arr.as_ptr());
      let start_col_f = (cur_x0 as i32) as f32;
      let step4_b = vdupq_n_f32(4.0 * ctx.b_da);
      let step4_x = vdupq_n_f32(4.0 * ctx.bar_sa);
      let step4_y = vdupq_n_f32(4.0 * ctx.bar_sb);
      let step8_b = vdupq_n_f32(8.0 * ctx.b_da);
      let step8_x = vdupq_n_f32(8.0 * ctx.bar_sa);
      let step8_y = vdupq_n_f32(8.0 * ctx.bar_sb);
      let mut b0 = vfmaq_f32(vdupq_n_f32(row_b0 + start_col_f * ctx.b_da), lanes, bdav);
      let mut b1 = vaddq_f32(b0, step4_b);
      let mut gx0 = vfmaq_f32(vdupq_n_f32(row_gx0 + start_col_f * ctx.bar_sa), lanes, sav);
      let mut gx1 = vaddq_f32(gx0, step4_x);
      let mut gy0 = vfmaq_f32(vdupq_n_f32(row_gy0 + start_col_f * ctx.bar_sb), lanes, sbv);
      let mut gy1 = vaddq_f32(gy0, step4_y);
      while rem >= 8 {
        let gg0 = vfmaq_f32(vmulq_f32(gy0, gy0), gx0, gx0);
        let gg1 = vfmaq_f32(vmulq_f32(gy1, gy1), gx1, gx1);
        let s0 = vsubq_f32(vsqrtq_f32(vfmaq_f32(gg0, b0, b0)), b0);
        let s1 = vsubq_f32(vsqrtq_f32(vfmaq_f32(gg1, b1, b1)), b1);
        let idx0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s0, zero), max_sv));
        let idx1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s1, zero), max_sv));
        b0 = vaddq_f32(b0, step8_b);
        b1 = vaddq_f32(b1, step8_b);
        gx0 = vaddq_f32(gx0, step8_x);
        gx1 = vaddq_f32(gx1, step8_x);
        gy0 = vaddq_f32(gy0, step8_y);
        gy1 = vaddq_f32(gy1, step8_y);
        if opaque_lut {
          gather4_unchecked_1024(lut_ptr, idx0, core::slice::from_raw_parts_mut(dp, 4));
          gather4_unchecked_1024(lut_ptr, idx1, core::slice::from_raw_parts_mut(dp.add(4), 4));
        } else {
          gather8_blend_k255_unchecked_1024(lut_ptr, idx0, idx1, dp.cast::<u8>(), aidx);
        }
        dp = dp.add(8);
        rem -= 8;
      }
      if rem >= 4 {
        let gg = vfmaq_f32(vmulq_f32(gy0, gy0), gx0, gx0);
        let s = vsubq_f32(vsqrtq_f32(vfmaq_f32(gg, b0, b0)), b0);
        let idx = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(s, zero), max_sv));
        if opaque_lut {
          gather4_unchecked_1024(lut_ptr, idx, core::slice::from_raw_parts_mut(dp, 4));
        } else {
          gather4_blend_k255_unchecked_1024(lut_ptr, idx, dp.cast::<u8>(), aidx);
        }
        dp = dp.add(4);
        rem -= 4;
      }
      cur_x0 = x0 + (n - rem);
    }

    let mut col = cur_x0;
    while rem > 0 {
      let xf = (col as i32) as f32;
      let b = row_b0 + xf * ctx.b_da;
      let gx = row_gx0 + xf * ctx.bar_sa;
      let gy = row_gy0 + xf * ctx.bar_sb;
      // `max`/`min` (not `clamp`) map NaN to a finite value, keeping `to_int_unchecked` defined.
      let s = ((b * b + (gx * gx + gy * gy)).sqrt() - b).max(0.0).min(1023.0);
      let idx = (s + 0.5).to_int_unchecked::<i32>() as usize;
      let src = *lut_ptr.add(idx & 1023);
      if opaque_lut {
        *dp = src;
      } else {
        super::over_px_k255(&mut *dp, src);
      }
      dp = dp.add(1);
      col += 1;
      rem -= 1;
    }
  }
}

/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`s for the duration of the call and must not point
/// into `dst_span`. The split bounds are clamped internally.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn focal_span_full_with_splits_neon<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::FocalHoisted,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  x0: usize,
  row_lo: usize,
  row_hi: usize,
  flat_lo: usize,
  flat_hi: usize,
) {
  let len = dst_span.len();
  if len == 0 {
    return;
  }
  let x1 = x0 + len;
  let in_lo = row_lo.max(x0).min(x1) - x0;
  let in_hi = row_hi.max(x0).min(x1) - x0;
  if in_lo >= in_hi {
    if OPAQUE_LUT {
      super::fill_u32_fast(dst_span, ctx.outer_px);
    } else if !ctx.outer_zero {
      super::over_uniform_premultiplied(dst_span, ctx.outer_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(left, ctx.outer_px);
    } else if !ctx.outer_zero {
      super::over_uniform_premultiplied(left, ctx.outer_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(right, ctx.outer_px);
    } else if !ctx.outer_zero {
      super::over_uniform_premultiplied(right, ctx.outer_px);
    }
  }
  let mid_x0 = x0 + in_lo;
  let mid_x1 = x0 + in_hi;
  let fl = flat_lo.max(mid_x0).min(mid_x1) - mid_x0;
  let fh = flat_hi.max(mid_x0).min(mid_x1) - mid_x0;
  if fh > fl {
    let (m_left, m_rest) = mid.split_at_mut(fl);
    let (m_flat, m_right) = m_rest.split_at_mut(fh - fl);
    // SAFETY: `m_left` is a safe sub-slice; `lut_ptr` has 1024 readable entries per this fn's `# Safety`.
    unsafe {
      if !m_left.is_empty() {
        focal_span_full_precomputed_neon(m_left, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
      }
    }
    if OPAQUE_LUT {
      super::fill_u32_fast(m_flat, ctx.inner_px);
    } else if (ctx.inner_px >> 24) != 0 {
      super::over_uniform_premultiplied(m_flat, ctx.inner_px);
    }
    // SAFETY: `m_right` is a safe sub-slice; `lut_ptr` has 1024 readable entries per this fn's `# Safety`.
    unsafe {
      if !m_right.is_empty() {
        focal_span_full_precomputed_neon(m_right, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0 + fh, OPAQUE_LUT);
      }
    }
  } else {
    // SAFETY: `mid` is a safe sub-slice; `lut_ptr` has 1024 readable entries per this fn's `# Safety`.
    unsafe {
      focal_span_full_precomputed_neon(mid, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
    }
  }
}

#[inline(always)]
fn blend_focal_partial_px_neon<const OPAQUE_LUT: bool>(
  d: &mut u32,
  covu: u32,
  col: usize,
  row_lo: usize,
  row_hi: usize,
  row_b0: f32,
  row_gx0: f32,
  row_gy0: f32,
  ctx: &super::FocalHoisted,
  lut: &[u32; 1024],
) {
  let src = if col < row_lo || col >= row_hi {
    ctx.outer_px
  } else {
    let xf = (col as i32) as f32;
    let b = row_b0 + xf * ctx.b_da;
    let gx = row_gx0 + xf * ctx.bar_sa;
    let gy = row_gy0 + xf * ctx.bar_sb;
    // `max`/`min` (not `clamp`) map NaN to a finite value.
    let s = ((b * b + (gx * gx + gy * gy)).sqrt() - b).max(0.0).min(1023.0);
    // SAFETY: `s` is finite in `[0.0, 1023.0]`.
    #[allow(unsafe_code)]
    let idx = unsafe { (s + 0.5).to_int_unchecked::<i32>() as usize };
    lut[idx & 1023]
  };
  if (src >> 24) != 0 {
    let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
    let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
    if OPAQUE_LUT && *d == 0 {
      *d = s_rb | s_ga_hi;
    } else {
      *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, 256 - (s_ga_hi >> 24));
    }
  }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_row_spans_neon<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &super::FocalHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, yf) else {
    return;
  };
  let row_b0 = ctx.base_b0 + ctx.b_dc * yf;
  let row_gx0 = ctx.base_gx0 + ctx.bar_sc * yf;
  let row_gy0 = ctx.base_gy0 + ctx.bar_sd * yf;
  let lut_ptr = lut.as_ptr();

  for &span in row_spans {
    let cov = span.cov();
    let len = span.len();
    if cov == 0 || len == 0 {
      continue;
    }
    let x0 = span.x0();
    let x1 = x0.saturating_add(len);
    let Some(dst_span) = row_px.get_mut(x0..x1) else {
      continue;
    };
    if cov == 255 {
      // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `row_px`); `dst_span` is a checked sub-slice.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_neon::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi);
      }
    } else {
      let covu = u32::from(cov);
      if x1 <= row_lo || x0 >= row_hi {
        let src = ctx.outer_px;
        if (src >> 24) != 0 {
          let s_rb = super::div255_round_pair(src & 0x00ff_00ff, covu);
          let s_ga_hi = super::div255_round_pair_hi((src >> 8) & 0x00ff_00ff, covu);
          let inv = 256 - (s_ga_hi >> 24);
          for d in dst_span {
            if OPAQUE_LUT && *d == 0 {
              *d = s_rb | s_ga_hi;
            } else {
              *d = super::blend_over_premult_swar(*d, s_rb, s_ga_hi, inv);
            }
          }
        }
        continue;
      }
      for (k, d) in dst_span.iter_mut().enumerate() {
        blend_focal_partial_px_neon::<OPAQUE_LUT>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
      }
    }
  }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_focal_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &super::FocalHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = h.min(if w == 0 { 0 } else { pixels.len() / w });
  let lut_ptr = lut.as_ptr();
  let mut min_x = usize::MAX;
  let mut max_x_out = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y_out = 0usize;
  let mut cur_y = usize::MAX;
  let mut row_b0 = 0.0f32;
  let mut row_gx0 = 0.0f32;
  let mut row_gy0 = 0.0f32;
  let mut row_lo = 0usize;
  let mut row_hi = w;
  let mut flat_lo = 0usize;
  let mut flat_hi = 0usize;
  let mut skip_row = false;

  for &s in spans {
    let y = (s >> 44) as usize;
    let x0 = ((s >> 24) & 0xf_ffff) as usize;
    let len = ((s >> 8) & 0xffff) as usize;
    let cov = (s & 0xff) as u8;
    if cov == 0 || len == 0 || y >= h_lim || x0 >= w {
      continue;
    }
    let len = len.min(w - x0);
    let x1 = x0 + len;
    if y != cur_y {
      cur_y = y;
      let yf = (y as i32) as f32 + 0.5;
      if let Some((ilo, ihi, flo, fhi)) = ctx.row_splits(w, yf) {
        row_lo = ilo;
        row_hi = ihi;
        flat_lo = flo;
        flat_hi = fhi;
        row_b0 = ctx.base_b0 + ctx.b_dc * yf;
        row_gx0 = ctx.base_gx0 + ctx.bar_sc * yf;
        row_gy0 = ctx.base_gy0 + ctx.bar_sd * yf;
        skip_row = false;
      } else {
        skip_row = true;
      }
    }
    if skip_row {
      continue;
    }
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x_out {
      max_x_out = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y_out {
      max_y_out = y;
    }
    if track_rows {
      on_row(y, x0, x1);
    }
    let lo = y * w + x0;
    let dst_span = &mut pixels[lo..lo + len];
    if cov == 255 {
      // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `pixels`); `dst_span` is a checked sub-slice.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { focal_span_full_with_splits_neon::<true>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); } else { focal_span_full_with_splits_neon::<false>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); }
      }
    } else {
      let covu = u32::from(cov);
      for (k, d) in dst_span.iter_mut().enumerate() {
        if opaque_lut { blend_focal_partial_px_neon::<true>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); } else { blend_focal_partial_px_neon::<false>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); }
      }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_cov_row_neon<const OPAQUE_LUT: bool>(
  dst_row: &mut [u32],
  cov_row: &[u8],
  w: usize,
  y: usize,
  x0: usize,
  lut: &[u32; 1024],
  ctx: &super::FocalHoisted,
) {
  let len = dst_row.len().min(cov_row.len());
  if len == 0 {
    return;
  }
  let yf = (y as i32) as f32 + 0.5;
  let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, yf) else {
    return;
  };
  let row_b0 = ctx.base_b0 + ctx.b_dc * yf;
  let row_gx0 = ctx.base_gx0 + ctx.bar_sc * yf;
  let row_gy0 = ctx.base_gy0 + ctx.bar_sd * yf;
  let lut_ptr = lut.as_ptr();
  let mut i = 0usize;
  while i < len {
    let c = cov_row[i];
    if c == 0 {
      i += 1;
      while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([1; 8])) == 0 {
        i += 8;
      }
      continue;
    }
    if c == 255 {
      let start = i;
      i += 1;
      while i + 8 <= len && u64::from_le_bytes(cov_row[i..i + 8].try_into().unwrap_or([0; 8])) == u64::MAX {
        i += 8;
      }
      while i < len && cov_row[i] == 255 {
        i += 1;
      }
      // SAFETY: `lut_ptr = lut.as_ptr()` from `&[u32; 1024]` (1024 readable entries, disjoint from `dst_row`); `dst_row[start..i]` is a checked sub-slice.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_neon::<OPAQUE_LUT>(&mut dst_row[start..i], lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0 + start, row_lo, row_hi, flat_lo, flat_hi);
      }
      continue;
    }
    blend_focal_partial_px_neon::<OPAQUE_LUT>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
    i += 1;
  }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_focal_neon(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &super::FocalHoisted,
  opaque_lut: bool,
  track_rows: bool,
  on_row: &mut dyn FnMut(usize, usize, usize),
) -> (usize, usize, usize, usize) {
  let h_lim = h.min(if w == 0 { 0 } else { pixels.len() / w });
  let mut min_x = usize::MAX;
  let mut max_x_out = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y_out = 0usize;
  let mut off = 0usize;

  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    let next_off = off.saturating_add(len);
    let Some(cov_row) = data.get(off..next_off) else {
      break;
    };
    off = next_off;
    if len == 0 || y >= h_lim || x0 >= w {
      continue;
    }
    let len = len.min(w - x0);
    let x1 = x0 + len;
    if x0 < min_x {
      min_x = x0;
    }
    if x1 > max_x_out {
      max_x_out = x1;
    }
    if y < min_y {
      min_y = y;
    }
    if y > max_y_out {
      max_y_out = y;
    }
    if track_rows {
      on_row(y, x0, x1);
    }
    let lo = y * w + x0;
    if opaque_lut { focal_cov_row_neon::<true>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); } else { focal_cov_row_neon::<false>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); }
  }
  (min_x, max_x_out, min_y, max_y_out)
}
