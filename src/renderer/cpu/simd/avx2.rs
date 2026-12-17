//! AVX2 kernels, 8 pixels (u32) / 32 pixels (Alpha8) per iteration.
//!
//! Runtime-dispatched on top of the SSE2 baseline: the module is compiled
//! unconditionally on x86_64, but every kernel carries
//! `#[target_feature(enable = "avx2")]` and is only reachable through the
//! `is_x86_feature_detected!("avx2")` gate in [`super`]. Bit-for-bit equals
//! the scalar oracle and the SSE2 kernels (same rounding protocol: rounded /255
//! source scaling, `dst * (256 - src) >> 8` attenuation).
//!
//! Layout mirrors the 128-bit kernels: one `__m256i` = 8 pixels of
//! interleaved [R,G,B,A], widened with `_mm256_cvtepu8_epi16` per
//! 128-bit half (4 pixels -> 16 u16 lanes each), narrowed back with
//! `packuswb`. Because `vpackuswb` packs within lanes, the two result halves
//! are re-ordered with one `vpermq` before the store.
//!
//! Unlike SSE2 (no gather), the gradient LUT kernels use `vpgatherdd` via
//! `_mm256_mask_i32gather_epi32`, fetching 8 LUT colors with one load.
//! Index lanes masked-off as invalid (the `u32::MAX` sentinel) read nothing
//! and land on the prefetched zero offset = transparent, exactly like the
//! scalar `lut.get(idx).unwrap_or(0)`.

#[cfg(not(feature = "std"))]
use crate::compat::FloatExt as _;
use core::arch::x86_64::{
  __m256, __m256i, _mm256_add_epi16, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_andnot_si256, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128,
  _mm256_cmp_ps, _mm256_cmpeq_epi16, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_cvtepu8_epi16, _mm256_cvtepu8_epi64, _mm256_cvttps_epi32, _mm256_extracti128_si256, _mm256_i32gather_epi32,
  _mm256_loadu_si256, _mm256_mask_i32gather_epi32, _mm256_max_epi16, _mm256_max_epu8, _mm256_max_ps, _mm256_min_epi16, _mm256_min_epi32, _mm256_min_ps, _mm256_movemask_epi8, _mm256_mul_ps,
  _mm256_mulhi_epu16, _mm256_mullo_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps,
  _mm256_setr_epi16, _mm256_setr_epi32, _mm256_setr_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shufflehi_epi16, _mm256_shufflelo_epi16, _mm256_sqrt_ps, _mm256_srli_epi16,
  _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_sub_ps, _mm256_subs_epu8, _mm256_testz_si256, _mm_add_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_cvtsi32_si128,
  _mm_extract_epi32, _mm_loadu_si128, _mm_max_epu8, _mm_max_ss, _mm_min_ss, _mm_mulhi_epu16, _mm_mullo_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_set_ss, _mm_setzero_ps,
  _mm_setzero_si128, _mm_shufflelo_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_storeu_si128, _mm_sub_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi8, _mm_add_ss, _mm_cvttss_si32, _CMP_GE_OQ, _CMP_LT_OQ,
};

/// Widens the low 16 bytes of `v` (first 4 pixels) to 16 u16 lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lo(v: __m256i) -> __m256i {
  _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v))
}

/// Widens the high 16 bytes of `v` (last 4 pixels) to 16 u16 lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn hi(v: __m256i) -> __m256i {
  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))
}

/// Exact `(n + 127) / 255` on u16 lanes (n <= 65025).
#[inline]
#[target_feature(enable = "avx2")]
fn div255_round(n: __m256i) -> __m256i {
  let t = _mm256_add_epi16(n, _mm256_set1_epi16(127));
  _mm256_srli_epi16::<7>(_mm256_mulhi_epu16(t, _mm256_set1_epi16(0x8081u16 as i16)))
}

/// Premultiplied source-over on u16 channel lanes.
/// Every caller passes the result directly to [`pack`], whose `vpackuswb`
/// instruction already saturates i16 lanes > 255 to 255 in hardware (and max
/// lane sum is 255 + 255 = 510 < 32768), so no explicit `min_epi16` is needed.
#[inline]
#[target_feature(enable = "avx2")]
fn over(d: __m256i, s: __m256i, inv: __m256i) -> __m256i {
  _mm256_add_epi16(s, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d, _mm256_add_epi16(inv, _mm256_set1_epi16(1)))))
}

/// Premultiplied source-over with pre-incremented `inv1 = 256 - sa`.
#[inline]
#[target_feature(enable = "avx2")]
fn over_inv1(d: __m256i, s: __m256i, inv1: __m256i) -> __m256i {
  _mm256_add_epi16(s, _mm256_srli_epi16::<8>(_mm256_mullo_epi16(d, inv1)))
}

/// Fills a slice of `u32` pixels (`len >= 8`) with a constant color using
/// 32-byte stores and one overlapping tail store (eliminating any scalar tail
/// loop at call sites).
#[target_feature(enable = "avx2")]
pub(super) fn fill_u32_avx2(dst: &mut [u32], color: u32) {
  let len = dst.len();
  if len < 8 {
    return;
  }
  let v = _mm256_set1_epi32(color as i32);
  let ptr = dst.as_mut_ptr();
  let mut i = 0usize;
  while i + 8 <= len {
    // SAFETY: `i + 8 <= len` guarantees 8 writable u32s (32 bytes) at `ptr + i`.
    #[allow(unsafe_code)]
    unsafe {
      store_ptr(ptr.add(i).cast(), v);
    }
    i += 8;
  }
  if i < len {
    // SAFETY: `len >= 8` guarantees 8 writable u32s (32 bytes) at `ptr + len - 8`.
    #[allow(unsafe_code)]
    unsafe {
      store_ptr(ptr.add(len - 8).cast(), v);
    }
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn alpha_over8(dst: __m256i, source: __m256i) -> __m256i {
  over(dst, source, _mm256_sub_epi16(_mm256_set1_epi16(255), source))
}

/// Replicates each 16-lane half's alpha (channels 3/7/11/15) across its
/// pixel's four channel lanes — the `pshufb` alpha broadcast after widening,
/// via per-lane word shuffles.
#[inline]
#[target_feature(enable = "avx2")]
fn splat_alpha(half: __m256i) -> __m256i {
  _mm256_shufflehi_epi16::<0xFF>(_mm256_shufflelo_epi16::<0xFF>(half))
}

/// Packs two 16-u16 halves into 32 bytes with the correct interleaved order
/// (packus is lane-local, so re-order the middle 64-bit lanes).
#[inline]
#[target_feature(enable = "avx2")]
fn pack(a: __m256i, b: __m256i) -> __m256i {
  _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xD8)
}

/// Unaligned 32-byte load from a raw pointer.
///
/// # Safety
/// `bytes` must be valid for reading 32 bytes (no alignment requirement).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn load_ptr(bytes: *const u8) -> __m256i {
  // SAFETY: forwarded from this function's contract (32 readable bytes).
  unsafe { _mm256_loadu_si256(bytes.cast()) }
}

/// Unaligned 32-byte store to a raw pointer.
///
/// # Safety
/// `bytes` must be valid for writing 32 bytes (no alignment requirement).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn store_ptr(bytes: *mut u8, value: __m256i) {
  // SAFETY: forwarded from this function's contract (32 writable bytes).
  unsafe { _mm256_storeu_si256(bytes.cast(), value) }
}

/// Unaligned 32-byte load of a `&[u8; 32]` window: the bound is a type
/// invariant, so this is sound for every argument.
#[inline]
#[target_feature(enable = "avx2")]
fn load(bytes: &[u8; 32]) -> __m256i {
  // SAFETY: a live `&[u8; 32]` is exactly 32 readable bytes.
  #[allow(unsafe_code)]
  unsafe {
    load_ptr(bytes.as_ptr())
  }
}

/// Unaligned 32-byte store into a `&mut [u8; 32]` window (see [`load`]).
#[inline]
#[target_feature(enable = "avx2")]
fn store(bytes: &mut [u8; 32], value: __m256i) {
  // SAFETY: a live `&mut [u8; 32]` is exactly 32 writable bytes.
  #[allow(unsafe_code)]
  unsafe {
    store_ptr(bytes.as_mut_ptr(), value)
  }
}

/// [`load`] for 8 RGBA pixels (`[u32; 8]` = 32 bytes).
#[inline]
#[target_feature(enable = "avx2")]
fn load_px(px: &[u32; 8]) -> __m256i {
  // SAFETY: a live `&[u32; 8]` is exactly 32 readable bytes.
  #[allow(unsafe_code)]
  unsafe {
    load_ptr(px.as_ptr().cast())
  }
}

/// [`store`] for 8 RGBA pixels (`[u32; 8]` = 32 bytes).
#[inline]
#[target_feature(enable = "avx2")]
fn store_px(px: &mut [u32; 8], value: __m256i) {
  // SAFETY: a live `&mut [u32; 8]` is exactly 32 writable bytes.
  #[allow(unsafe_code)]
  unsafe {
    store_ptr(px.as_mut_ptr().cast(), value)
  }
}

// ---------------------------------------------------------------------------
// Alpha8 kernels — 32 pixels per iteration.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
pub(super) fn alpha_blend_solid_avx2(dst: &mut [u8], coverage: &[u8], alpha: u8) {
  let alpha = _mm256_set1_epi16(i16::from(alpha));
  for (dst, coverage) in dst.as_chunks_mut::<32>().0.iter_mut().zip(coverage.as_chunks::<32>().0) {
    let d = load(dst);
    let c = load(coverage);
    let sl = div255_round(_mm256_mullo_epi16(lo(c), alpha));
    let sh = div255_round(_mm256_mullo_epi16(hi(c), alpha));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_blend_product_avx2(dst: &mut [u8], lhs: &[u8], rhs: &[u8]) {
  for ((dst, lhs), rhs) in dst.as_chunks_mut::<32>().0.iter_mut().zip(lhs.as_chunks::<32>().0).zip(rhs.as_chunks::<32>().0) {
    let d = load(dst);
    let l = load(lhs);
    let r = load(rhs);
    let sl = div255_round(_mm256_mullo_epi16(lo(l), lo(r)));
    let sh = div255_round(_mm256_mullo_epi16(hi(l), hi(r)));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_blend_uniform_avx2(dst: &mut [u8], source: u8) {
  let source = _mm256_set1_epi16(i16::from(source));
  for dst in dst.as_chunks_mut::<32>().0 {
    let d = load(dst);
    store(dst, pack(alpha_over8(lo(d), source), alpha_over8(hi(d), source)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_composite_over_avx2(dst: &mut [u8], src: &[u8], opacity: u8) {
  let opacity = _mm256_set1_epi16(i16::from(opacity));
  for (dst, src) in dst.as_chunks_mut::<32>().0.iter_mut().zip(src.as_chunks::<32>().0) {
    let d = load(dst);
    let s = load(src);
    let sl = div255_round(_mm256_mullo_epi16(lo(s), opacity));
    let sh = div255_round(_mm256_mullo_epi16(hi(s), opacity));
    store(dst, pack(alpha_over8(lo(d), sl), alpha_over8(hi(d), sh)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_multiply_avx2(dst: &mut [u8], factors: &[u8]) {
  for (dst, factors) in dst.as_chunks_mut::<32>().0.iter_mut().zip(factors.as_chunks::<32>().0) {
    let d = load(dst);
    let f = load(factors);
    let l = div255_round(_mm256_mullo_epi16(lo(d), lo(f)));
    let h = div255_round(_mm256_mullo_epi16(hi(d), hi(f)));
    store(dst, pack(l, h));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_matte_avx2(dst: &mut [u8], src: &[u8], opacity: u8, inverted: bool) {
  let opacity = _mm256_set1_epi16(i16::from(opacity));
  let full = _mm256_set1_epi16(255);
  for (dst, src) in dst.as_chunks_mut::<32>().0.iter_mut().zip(src.as_chunks::<32>().0) {
    let d = load(dst);
    let s = load(src);
    let mut fl = div255_round(_mm256_mullo_epi16(lo(s), opacity));
    let mut fh = div255_round(_mm256_mullo_epi16(hi(s), opacity));
    if inverted {
      fl = _mm256_sub_epi16(full, fl);
      fh = _mm256_sub_epi16(full, fh);
    }
    let l = div255_round(_mm256_mullo_epi16(lo(d), fl));
    let h = div255_round(_mm256_mullo_epi16(hi(d), fh));
    store(dst, pack(l, h));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn alpha_mask_combine_avx2(dst: &mut [u8], src: &[u8], mode: u8, inverted: bool, opacity: u8) {
  let opacity = _mm256_set1_epi16(i16::from(opacity));
  let full = _mm256_set1_epi16(255);
  for (dst, src) in dst.as_chunks_mut::<32>().0.iter_mut().zip(src.as_chunks::<32>().0) {
    let d = load(dst);
    let s = load(src);
    let (dl, dh) = (lo(d), hi(d));
    let (mut sl, mut sh) = (lo(s), hi(s));
    if inverted {
      sl = _mm256_sub_epi16(full, sl);
      sh = _mm256_sub_epi16(full, sh);
    }
    let (cl, ch) = (div255_round(_mm256_mullo_epi16(sl, opacity)), div255_round(_mm256_mullo_epi16(sh, opacity)));
    let combine = |old: __m256i, contribution: __m256i| -> __m256i {
      match mode {
        b's' => div255_round(_mm256_mullo_epi16(old, _mm256_sub_epi16(full, contribution))),
        b'i' => div255_round(_mm256_mullo_epi16(old, contribution)),
        b'f' => _mm256_sub_epi16(_mm256_max_epi16(old, contribution), _mm256_min_epi16(old, contribution)),
        _ => _mm256_add_epi16(contribution, div255_round(_mm256_mullo_epi16(_mm256_sub_epi16(full, contribution), old))),
      }
    };
    store(dst, pack(combine(dl, cl), combine(dh, ch)));
  }
}

// ---------------------------------------------------------------------------
// RGBA kernels — 8 pixels per iteration.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
pub(super) fn apply_matte_alpha_avx2(dst: &mut [u32], src: &[u32], source_opacity: u8, inverted: bool) {
  let opacity = _mm256_set1_epi16(i16::from(source_opacity));
  let full = _mm256_set1_epi16(255);
  for (dpx, spx) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
    let s = load_px(spx);
    let mut fl = div255_round(_mm256_mullo_epi16(splat_alpha(lo(s)), opacity));
    let mut fh = div255_round(_mm256_mullo_epi16(splat_alpha(hi(s)), opacity));
    if inverted {
      fl = _mm256_sub_epi16(full, fl);
      fh = _mm256_sub_epi16(full, fh);
    }
    if _mm256_movemask_epi8(_mm256_cmpeq_epi16(fl, full)) == -1 && _mm256_movemask_epi8(_mm256_cmpeq_epi16(fh, full)) == -1 {
      continue;
    }
    let d = load_px(dpx);
    let l = div255_round(_mm256_mullo_epi16(lo(d), fl));
    let h = div255_round(_mm256_mullo_epi16(hi(d), fh));
    store_px(dpx, pack(l, h));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn fill_span_solid_avx2(dst: &mut [u32], cov: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
  // Source pattern per pixel is [R,G,B,255]: the 255 alpha lane makes
  // `div255(255*ca+127) == ca` hold exactly, so one multiply yields
  // s_r/s_g/s_b AND s_a = ca in their lanes.
  let src = _mm256_setr_epi16(
    sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255,
  );
  let sa_w = _mm256_set1_epi16(sa as i16);
  let full = _mm256_set1_epi16(255);
  let s_r_full = ((sr * sa + 127) / 255) as i16;
  let s_g_full = ((sg * sa + 127) / 255) as i16;
  let s_b_full = ((sb * sa + 127) / 255) as i16;
  let s_full = _mm256_setr_epi16(
    s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16,
  );
  let inv1_full = _mm256_set1_epi16(256 - sa as i16);
  for (dpx, cpx) in dst.as_chunks_mut::<8>().0.iter_mut().zip(cov.as_chunks::<8>().0) {
    let bits = u64::from_le_bytes(*cpx);
    if bits == 0 {
      continue;
    }
    if bits == u64::MAX {
      let d = load_px(dpx);
      store_px(dpx, pack(over_inv1(lo(d), s_full, inv1_full), over_inv1(hi(d), s_full, inv1_full)));
      continue;
    }
    // Widen 4 coverage bytes to 4 × u64 lanes ([c_k, 0, 0, 0] as u16×4) then
    // broadcast lane 0 across all 4 u16 channels per pixel in 3 instructions.
    let c_lo_raw = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(bits as u32 as i32));
    let c_lo = _mm256_shufflehi_epi16::<0x00>(_mm256_shufflelo_epi16::<0x00>(c_lo_raw));
    let c_hi_raw = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((bits >> 32) as u32 as i32));
    let c_hi = _mm256_shufflehi_epi16::<0x00>(_mm256_shufflelo_epi16::<0x00>(c_hi_raw));
    let ca_lo = div255_round(_mm256_mullo_epi16(c_lo, sa_w));
    let ca_hi = div255_round(_mm256_mullo_epi16(c_hi, sa_w));
    let s_lo = div255_round(_mm256_mullo_epi16(src, ca_lo));
    let s_hi = div255_round(_mm256_mullo_epi16(src, ca_hi));
    let inv_lo = _mm256_sub_epi16(full, ca_lo);
    let inv_hi = _mm256_sub_epi16(full, ca_hi);
    let d = load_px(dpx);
    store_px(dpx, pack(over(lo(d), s_lo, inv_lo), over(hi(d), s_hi, inv_hi)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn fill_span_uniform_avx2(dst: &mut [u32], ca: u32, s_r: u32, s_g: u32, s_b: u32) {
  let s = _mm256_setr_epi16(
    s_r as i16, s_g as i16, s_b as i16, ca as i16, s_r as i16, s_g as i16, s_b as i16, ca as i16, s_r as i16, s_g as i16, s_b as i16, ca as i16, s_r as i16, s_g as i16, s_b as i16, ca as i16,
  );
  let inv1 = _mm256_set1_epi16(256 - ca as i16);
  for dpx in dst.as_chunks_mut::<8>().0 {
    let d = load_px(dpx);
    store_px(dpx, pack(over_inv1(lo(d), s, inv1), over_inv1(hi(d), s, inv1)));
  }
}

#[target_feature(enable = "avx2")]
pub(super) fn composite_over_avx2(dst: &mut [u32], src: &[u32], k: u32) {
  let full = _mm256_set1_epi16(255);
  if k == 255 {
    for (dpx, spx) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
      let s = load_px(spx);
      if _mm256_testz_si256(s, s) != 0 {
        continue;
      }
      let d = load_px(dpx);
      let (s_lo, s_hi) = (lo(s), hi(s));
      let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
      let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
      store_px(dpx, pack(over(lo(d), s_lo, inv_lo), over(hi(d), s_hi, inv_hi)));
    }
    return;
  }
  let kq = _mm256_set1_epi16(k as i16);
  for (dpx, spx) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
    let s = load_px(spx);
    // All eight source pixels fully transparent: `over` is the identity on
    // dst, so skip the round trip (matches the scalar `if s == 0`).
    if _mm256_testz_si256(s, s) != 0 {
      continue;
    }
    let d = load_px(dpx);
    let (s_lo_raw, s_hi_raw) = (lo(s), hi(s));
    let s_lo = div255_round(_mm256_mullo_epi16(s_lo_raw, kq));
    let s_hi = div255_round(_mm256_mullo_epi16(s_hi_raw, kq));
    let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
    let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
    store_px(dpx, pack(over(lo(d), s_lo, inv_lo), over(hi(d), s_hi, inv_hi)));
  }
}

/// Clamp + LUT index conversion shared by the gradient kernels:
/// `idx = trunc(clamp(t,0,1)*scale + 0.5)`, with lanes failing `valid`
/// forced to the u32::MAX sentinel (LUT miss -> transparent 0). Matches
/// the scalar `is_finite` gate + `as usize` truncation.
#[inline]
#[target_feature(enable = "avx2")]
fn lut_indices(t: __m256, valid: __m256, scale: __m256) -> __m256i {
  let tc = _mm256_min_ps(_mm256_max_ps(t, _mm256_setzero_ps()), _mm256_set1_ps(1.0));
  let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scale), _mm256_set1_ps(0.5)));
  let vi = _mm256_castps_si256(valid);
  _mm256_or_si256(_mm256_and_si256(vi, idx), _mm256_andnot_si256(vi, _mm256_set1_epi32(-1)))
}

/// 8-lane LUT gather: `vpgatherdd`. Index lanes with the `u32::MAX`
/// sentinel have their gather mask cleared, so they read nothing and land on
/// the zero offset = transparent, matching scalar `unwrap_or(0)`. The mask
/// lanes are inverted relative to the compare (sentinel is negative as a signed
/// i32, so `zero > idx` identifies it).
#[inline]
#[target_feature(enable = "avx2")]
fn lut_gather(lut: &[u32], idx: __m256i) -> __m256i {
  if lut.is_empty() {
    return _mm256_setzero_si256();
  }
  let max_idx = _mm256_set1_epi32((lut.len() - 1).min(i32::MAX as usize) as i32);
  let clamped = _mm256_min_epi32(idx, max_idx);
  let sentinel = _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_setzero_si256(), clamped), _mm256_set1_epi32(-1));
  // SAFETY: `lut` is non-empty, the gather mask clears every negative/sentinel
  // lane, and `clamped <= lut.len() - 1`, so all unmasked lanes are in bounds.
  #[allow(unsafe_code)]
  unsafe {
    _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), lut.as_ptr().cast(), clamped, sentinel, 4)
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn lut_store(chunk: &mut [u32; 8], lut: &[u32], idx: __m256i) {
  store_px(chunk, lut_gather(lut, idx));
}

/// Unchecked 8-lane LUT gather when caller proves `lut.len() == 1024` and every
/// lane of `idx` is in `0..1024`. Skips clamp/sentinel mask setup per chunk.
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `i32`, and every lane of `idx`
/// must be in `0..1024` (the gather has no mask, so each lane is dereferenced).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn lut_gather_1024(lut_ptr: *const i32, idx: __m256i) -> __m256i {
  // SAFETY: by this fn's contract every lane `i` reads `lut_ptr + 4*i` bytes
  // with `0 <= i < 1024`, inside the 1024-entry LUT; AVX2 is enabled here.
  unsafe { _mm256_i32gather_epi32::<4>(lut_ptr, idx) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn blend_src_over_k255(dpx: &mut [u32; 8], s: __m256i) {
  if _mm256_testz_si256(s, s) != 0 {
    return;
  }
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s, alpha_mask), alpha_mask)) == -1 {
    store_px(dpx, s);
    return;
  }
  let full = _mm256_set1_epi16(255);
  let d = load_px(dpx);
  let (s_lo, s_hi) = (lo(s), hi(s));
  let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
  let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
  store_px(dpx, pack(over(lo(d), s_lo, inv_lo), over(hi(d), s_hi, inv_hi)));
}

#[inline]
#[target_feature(enable = "avx2")]
fn lut_blend_over_k255(dpx: &mut [u32; 8], lut: &[u32], idx: __m256i) {
  // Source and destination are premultiplied RGBA bytes. k=255 means
  // source channels pass through unchanged.
  blend_src_over_k255(dpx, lut_gather(lut, idx));
}

/// `|v|` — mask off the sign bit, matching `f32::abs`.
#[inline]
#[target_feature(enable = "avx2")]
fn abs_ps(v: __m256) -> __m256 {
  _mm256_and_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)))
}

/// Absolute device columns for one 8-lane chunk.
#[inline]
#[target_feature(enable = "avx2")]
fn lane_columns(x_start: f32) -> __m256 {
  _mm256_add_ps(_mm256_set1_ps(x_start), _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
}

/// Bit-exact 8-lane monotonic LUT lookup via single-YMM `vpermd` (`_mm256_permutevar8x32_epi32`).
/// For a CORRECT result the caller guarantees every lane of `idx` is in `0..1024`,
/// `idx` is monotonic, and `max_idx - min_idx <= 7`.
///
/// # Safety
/// `lut_ptr` must be valid for reads of 1024 `u32`. That is the ONLY memory-safety
/// requirement: the window base is clamped to `0..=1016` here, and `vpermd` only
/// uses the low 3 bits of each `rel` lane, so any `idx` value stays in bounds.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn lut_vpermd_8<const INCREASING: bool>(lut_ptr: *const i32, idx: __m256i) -> __m256i {
  let min_i = if INCREASING {
    _mm_cvtsi128_si32(_mm256_castsi256_si128(idx))
  } else {
    _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(idx))
  };
  let base = (min_i as u32).min(1016) as i32;
  let rel = _mm256_sub_epi32(idx, _mm256_set1_epi32(base));
  // SAFETY: `base = (min_i as u32).min(1016)` so `0 <= base <= 1016`, and the
  // contract gives 1024 readable entries, so `base..base+8 <= 1024` is in bounds.
  let table = unsafe { _mm256_loadu_si256(lut_ptr.add(base as usize).cast()) };
  _mm256_permutevar8x32_epi32(table, rel)
}

#[inline]
#[target_feature(enable = "avx2")]
fn linear_lut_core_avx2<const OVER: bool>(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let t0v = _mm256_set1_ps(row_base);
  let dtv = _mm256_set1_ps(dt);
  let eight = _mm256_set1_ps(8.0);
  let scalev = _mm256_set1_ps(scale);
  let max_x = x_start.abs() + (dst.len() as f32);
  let t_first = row_base + x_start * dt;
  let t_last = row_base + (x_start + (dst.len().saturating_sub(1) as f32)) * dt;
  let all_finite = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && row_base.is_finite()
    && dt.is_finite()
    && x_start.is_finite()
    && max_x < 16_777_216.0
    && t_first.is_finite()
    && t_last.is_finite();
  if all_finite {
    let lut_ptr = lut.as_ptr().cast::<i32>();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let span8 = 7.0 * dt.abs() * scale;
    let safe_span = (row_base.abs() + max_x * dt.abs()) < 1e4;
    if safe_span && span8 <= 5.5 {
      if dt >= 0.0 {
        for chunk in dst.as_chunks_mut::<8>().0 {
          let t = _mm256_add_ps(t0v, _mm256_mul_ps(kf, dtv));
          let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`, so `lut_ptr` has 1024 readable
          // entries (the only memory precondition of `lut_vpermd_8`). `safe_span` and
          // `span8 <= 5.5` additionally give `max_idx - min_idx <= 7` (correctness only).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermd_8::<true>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(chunk, s);
          } else {
            store_px(chunk, s);
          }
          kf = _mm256_add_ps(kf, eight);
        }
      } else {
        for chunk in dst.as_chunks_mut::<8>().0 {
          let t = _mm256_add_ps(t0v, _mm256_mul_ps(kf, dtv));
          let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
          let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
          // SAFETY: `all_finite` checked `lut.len() == 1024`, so `lut_ptr` has 1024 readable
          // entries (the only memory precondition of `lut_vpermd_8`).
          #[allow(unsafe_code)]
          let s = unsafe { lut_vpermd_8::<false>(lut_ptr, idx) };
          if OVER {
            blend_src_over_k255(chunk, s);
          } else {
            store_px(chunk, s);
          }
          kf = _mm256_add_ps(kf, eight);
        }
      }
      return;
    }
    for chunk in dst.as_chunks_mut::<8>().0 {
      let t = _mm256_add_ps(t0v, _mm256_mul_ps(kf, dtv));
      let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
      let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
      // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
      // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
      // `cvtt` gives every lane in `0..=1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_gather_1024(lut_ptr, idx) };
      if OVER {
        blend_src_over_k255(chunk, s);
      } else {
        store_px(chunk, s);
      }
      kf = _mm256_add_ps(kf, eight);
    }
    return;
  }
  let inf = _mm256_set1_ps(f32::INFINITY);
  for chunk in dst.as_chunks_mut::<8>().0 {
    let t = _mm256_add_ps(t0v, _mm256_mul_ps(kf, dtv));
    let finite = _mm256_cmp_ps(abs_ps(t), inf, _CMP_LT_OQ);
    let idx = lut_indices(t, finite, scalev);
    if OVER {
      lut_blend_over_k255(chunk, lut, idx);
    } else {
      lut_store(chunk, lut, idx);
    }
    kf = _mm256_add_ps(kf, eight);
  }
}

/// 8-lane linear gradient LUT fill.
#[target_feature(enable = "avx2")]
pub(super) fn linear_lut_fill_avx2(out: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  linear_lut_core_avx2::<false>(out, lut, row_base, dt, x_start, scale);
}

#[target_feature(enable = "avx2")]
pub(super) fn linear_lut_over_avx2(dst: &mut [u32], lut: &[u32], row_base: f32, dt: f32, x_start: f32, scale: f32) {
  linear_lut_core_avx2::<true>(dst, lut, row_base, dt, x_start, scale);
}

/// 8-lane radial gradient LUT fill; mul + add (NOT fma) mirrors the scalar
/// `ddx*ddx + ddy*ddy`, and `sqrtps` matches scalar `sqrt()`, so lanes
/// agree with the `dd0 + X·d` scalar form bit-for-bit.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) fn radial_lut_fill_avx2(out: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (dav, dbv) = (_mm256_set1_ps(da), _mm256_set1_ps(db));
  let (ddx0v, ddy0v) = (_mm256_set1_ps(dd0x), _mm256_set1_ps(dd0y));
  let inv_rv = _mm256_set1_ps(inv_r);
  let eight = _mm256_set1_ps(8.0);
  let scalev = _mm256_set1_ps(scale);
  let max_x = x_start.abs() + (out.len() as f32);
  let all_finite = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && inv_r.is_finite()
    && inv_r.abs() < 1e18
    && (dd0x.abs() + max_x * da.abs()) < 1e18
    && (dd0y.abs() + max_x * db.abs()) < 1e18;
  if all_finite {
    let lut_ptr = lut.as_ptr().cast::<i32>();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    if db == 0.0 {
      let ddy_sq = _mm256_mul_ps(ddy0v, ddy0v);
      for chunk in out.as_chunks_mut::<8>().0 {
        let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
        let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), ddy_sq);
        let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
        let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
        // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
        // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
        // `cvtt` gives every lane in `0..=1023`.
        #[allow(unsafe_code)]
        let s = unsafe { lut_gather_1024(lut_ptr, idx) };
        store_px(chunk, s);
        kf = _mm256_add_ps(kf, eight);
      }
      return;
    }
    for chunk in out.as_chunks_mut::<8>().0 {
      let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
      let ddy = _mm256_add_ps(ddy0v, _mm256_mul_ps(kf, dbv));
      let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), _mm256_mul_ps(ddy, ddy));
      let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
      let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
      let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
      // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
      // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
      // `cvtt` gives every lane in `0..=1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_gather_1024(lut_ptr, idx) };
      store_px(chunk, s);
      kf = _mm256_add_ps(kf, eight);
    }
    return;
  }
  let inf = _mm256_set1_ps(f32::INFINITY);
  for chunk in out.as_chunks_mut::<8>().0 {
    let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
    let ddy = _mm256_add_ps(ddy0v, _mm256_mul_ps(kf, dbv));
    let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), _mm256_mul_ps(ddy, ddy));
    let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
    let finite = _mm256_cmp_ps(abs_ps(t), inf, _CMP_LT_OQ);
    lut_store(chunk, lut, lut_indices(t, finite, scalev));
    kf = _mm256_add_ps(kf, eight);
  }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) fn radial_lut_over_avx2(dst: &mut [u32], lut: &[u32], dd0x: f32, dd0y: f32, da: f32, db: f32, inv_r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (dav, dbv) = (_mm256_set1_ps(da), _mm256_set1_ps(db));
  let (ddx0v, ddy0v) = (_mm256_set1_ps(dd0x), _mm256_set1_ps(dd0y));
  let inv_rv = _mm256_set1_ps(inv_r);
  let eight = _mm256_set1_ps(8.0);
  let scalev = _mm256_set1_ps(scale);
  let max_x = x_start.abs() + (dst.len() as f32);
  let all_finite = lut.len() == 1024
    && scale >= 0.0
    && scale <= 1023.0
    && inv_r.is_finite()
    && inv_r.abs() < 1e18
    && (dd0x.abs() + max_x * da.abs()) < 1e18
    && (dd0y.abs() + max_x * db.abs()) < 1e18;
  if all_finite {
    let lut_ptr = lut.as_ptr().cast::<i32>();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    if db == 0.0 {
      let ddy_sq = _mm256_mul_ps(ddy0v, ddy0v);
      for chunk in dst.as_chunks_mut::<8>().0 {
        let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
        let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), ddy_sq);
        let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
        let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
        // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
        // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
        // `cvtt` gives every lane in `0..=1023`.
        #[allow(unsafe_code)]
        let s = unsafe { lut_gather_1024(lut_ptr, idx) };
        blend_src_over_k255(chunk, s);
        kf = _mm256_add_ps(kf, eight);
      }
      return;
    }
    for chunk in dst.as_chunks_mut::<8>().0 {
      let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
      let ddy = _mm256_add_ps(ddy0v, _mm256_mul_ps(kf, dbv));
      let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), _mm256_mul_ps(ddy, ddy));
      let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
      let tc = _mm256_min_ps(_mm256_max_ps(t, zero), one);
      let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
      // SAFETY: `all_finite` checked `lut.len() == 1024` and `0 <= scale <= 1023`; `tc` is
      // clamped to `[0, 1]` (`max_ps(NaN, 0) = 0`), so `tc*scale + 0.5 ∈ [0.5, 1023.5]` and
      // `cvtt` gives every lane in `0..=1023`.
      #[allow(unsafe_code)]
      let s = unsafe { lut_gather_1024(lut_ptr, idx) };
      blend_src_over_k255(chunk, s);
      kf = _mm256_add_ps(kf, eight);
    }
    return;
  }
  let inf = _mm256_set1_ps(f32::INFINITY);
  for chunk in dst.as_chunks_mut::<8>().0 {
    let ddx = _mm256_add_ps(ddx0v, _mm256_mul_ps(kf, dav));
    let ddy = _mm256_add_ps(ddy0v, _mm256_mul_ps(kf, dbv));
    let gg = _mm256_add_ps(_mm256_mul_ps(ddx, ddx), _mm256_mul_ps(ddy, ddy));
    let t = _mm256_mul_ps(_mm256_sqrt_ps(gg), inv_rv);
    let finite = _mm256_cmp_ps(abs_ps(t), inf, _CMP_LT_OQ);
    lut_blend_over_k255(chunk, lut, lut_indices(t, finite, scalev));
    kf = _mm256_add_ps(kf, eight);
  }
}

/// 8-lane focal (highlight) radial LUT fill/over core (bit-exact with scalar Horner).
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn focal_lut_core_avx2<const OVER: bool>(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  let mut kf = lane_columns(x_start);
  let (b0, db, d0, d1, d2) = super::focal_row_coefficients(g0x, g0y, sa, sb, dx, dy, a);
  let (b0v, dbv) = (_mm256_set1_ps(b0), _mm256_set1_ps(db));
  let (d0v, d1v, d2v) = (_mm256_set1_ps(d0), _mm256_set1_ps(d1), _mm256_set1_ps(d2));
  let inv2av = _mm256_set1_ps(inv2a);
  let eight = _mm256_set1_ps(8.0);
  let zero = _mm256_setzero_ps();
  let scalev = _mm256_set1_ps(scale);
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
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let mut idx_arr = [0i32; 8];
    for chunk in dst.as_chunks_mut::<8>().0 {
      let b = _mm256_add_ps(b0v, _mm256_mul_ps(kf, dbv));
      let det = _mm256_add_ps(d0v, _mm256_mul_ps(kf, _mm256_add_ps(d1v, _mm256_mul_ps(kf, d2v))));
      let sq = _mm256_sqrt_ps(det);
      let nb = _mm256_sub_ps(zero, b);
      let root = _mm256_mul_ps(_mm256_add_ps(nb, sq), inv2av);
      let tc = _mm256_min_ps(_mm256_max_ps(root, zero), one);
      let idx = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(tc, scalev), half));
      // SAFETY: `all_valid_pos` checked `lut.len() == 1024`; `idx_arr` is a local
      // `[i32; 8]` (32 writable bytes) and every LUT offset is masked `& 1023`.
      #[allow(unsafe_code)]
      let s = unsafe {
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        let ps = [
          *lut_ptr.add((idx_arr[0] as usize) & 1023),
          *lut_ptr.add((idx_arr[1] as usize) & 1023),
          *lut_ptr.add((idx_arr[2] as usize) & 1023),
          *lut_ptr.add((idx_arr[3] as usize) & 1023),
          *lut_ptr.add((idx_arr[4] as usize) & 1023),
          *lut_ptr.add((idx_arr[5] as usize) & 1023),
          *lut_ptr.add((idx_arr[6] as usize) & 1023),
          *lut_ptr.add((idx_arr[7] as usize) & 1023),
        ];
        _mm256_loadu_si256(ps.as_ptr().cast())
      };
      if OVER {
        blend_src_over_k255(chunk, s);
      } else {
        store_px(chunk, s);
      }
      kf = _mm256_add_ps(kf, eight);
    }
    return;
  }
  let rv = _mm256_set1_ps(r);
  let inf = _mm256_set1_ps(f32::INFINITY);
  let inv2a_pos = inv2a >= 0.0;
  for chunk in dst.as_chunks_mut::<8>().0 {
    let b = _mm256_add_ps(b0v, _mm256_mul_ps(kf, dbv));
    let det = _mm256_add_ps(d0v, _mm256_mul_ps(kf, _mm256_add_ps(d1v, _mm256_mul_ps(kf, d2v))));
    let sq = _mm256_sqrt_ps(det);
    let nb = _mm256_sub_ps(zero, b);
    let num = if inv2a_pos { _mm256_add_ps(nb, sq) } else { _mm256_sub_ps(nb, sq) };
    let root = _mm256_mul_ps(num, inv2av);
    let valid = _mm256_and_ps(
      _mm256_and_ps(_mm256_cmp_ps(det, zero, _CMP_GE_OQ), _mm256_cmp_ps(_mm256_mul_ps(rv, root), zero, _CMP_GE_OQ)),
      _mm256_cmp_ps(abs_ps(root), inf, _CMP_LT_OQ),
    );
    let idx = lut_indices(root, valid, scalev);
    if OVER {
      lut_blend_over_k255(chunk, lut, idx);
    } else {
      lut_store(chunk, lut, idx);
    }
    kf = _mm256_add_ps(kf, eight);
  }
}

/// 8-lane focal (highlight) radial LUT fill.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) fn focal_lut_fill_avx2(out: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  focal_lut_core_avx2::<false>(out, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) fn focal_lut_over_avx2(dst: &mut [u32], lut: &[u32], g0x: f32, g0y: f32, sa: f32, sb: f32, dx: f32, dy: f32, a: f32, inv2a: f32, r: f32, x_start: f32, scale: f32) {
  focal_lut_core_avx2::<true>(dst, lut, g0x, g0y, sa, sb, dx, dy, a, inv2a, r, x_start, scale);
}

/// Opaque (sa=255) 8-pixel solid fill: if every coverage byte in the chunk is
/// 255 the output is exactly `color` (a plain vector store, matching the scalar
/// `run.fill(color)`), otherwise each pixel falls back to the exact scalar formula.
/// Splits the caller's span into SIMD_MIN_SPAN-aligned chunks; the caller handles
/// the scalar tail. Bit-exact: all-255 chunks store the source color verbatim,
/// and mixed chunks run the identical rounded scalar math.
#[target_feature(enable = "avx2")]
pub(super) fn fill_span_opaque_avx2(dst: &mut [u32], cov: &[u8], color: u32) {
  let colorv = _mm256_set1_epi32(color as i32);
  let rb_src = (color & 0xff) | ((color >> 16) & 0xff) << 16;
  let ga_src = ((color >> 8) & 0xff) | (255 << 16);
  for (dpx, cpx) in dst.as_chunks_mut::<16>().0.iter_mut().zip(cov.as_chunks::<16>().0) {
    let bits = u128::from_le_bytes(*cpx);
    if bits == u128::MAX {
      for q in dpx.as_chunks_mut::<8>().0 {
        store_px(q, colorv);
      }
    } else if bits != 0 {
      for (d8, c8) in dpx.as_chunks_mut::<8>().0.iter_mut().zip(cpx.as_chunks::<8>().0) {
        let sub = u64::from_le_bytes(*c8);
        if sub == u64::MAX {
          store_px(d8, colorv);
        } else if sub != 0 {
          super::fill_span_opaque_edge_swar(d8, c8, color, rb_src, ga_src);
        }
      }
    }
  }
}

/// Safe for every argument (only requires the AVX2 `target_feature`): all
/// memory accesses are validated against `lut.len() == 1024` / `start < 1016`.
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
fn lut_smooth_step_range_avx2(lut: &[u32], start: usize, a_per_px: f32, max_lsb: u8, allow_32: bool) -> u8 {
  if lut.len() != 1024 || start >= 1016 {
    return 1;
  }
  let base = lut.as_ptr().cast::<u8>();
  let max_diff_stride = |stride_px: usize| -> u8 {
    if stride_px == 0 || start + stride_px >= 1024 {
      return 0;
    }
    let n = 1024 - stride_px;
    let mut acc = _mm256_setzero_si256();
    let stride_b = stride_px * 4;
    let mut i = start;
    // SAFETY: on entry `lut.len() == 1024` and `1 <= stride_px`, `start + stride_px < 1024`
    // (checked above), so `n = 1024 - stride_px`. Vector loop: `i + 8 <= n` so the loads
    // cover `[i, i+8)` and `[i+stride_px, i+stride_px+8)`, both `<= 1024` u32 = 4096 bytes.
    // Scalar tail: `i < n` so `i < 1024` and `i + stride_px < 1024` (`get_unchecked` in bounds).
    unsafe {
      while i + 8 <= n {
        let a = _mm256_loadu_si256(base.add(i * 4).cast());
        let b = _mm256_loadu_si256(base.add(i * 4 + stride_b).cast());
        let diff = _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a));
        acc = _mm256_max_epu8(acc, diff);
        i += 8;
      }
      let lo128 = _mm256_castsi256_si128(acc);
      let hi128 = _mm256_extracti128_si256::<1>(acc);
      let mut m = _mm_max_epu8(lo128, hi128);
      m = _mm_max_epu8(m, _mm_srli_si128::<8>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<4>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<2>(m));
      m = _mm_max_epu8(m, _mm_srli_si128::<1>(m));
      let mut mx = (_mm_cvtsi128_si32(m) & 0xff) as u8;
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

/// AVX2 8-pixel-at-a-time radial LUT smoothness detector (~15 ns for 1024 entries).
#[target_feature(enable = "avx2")]
pub(super) fn radial_lut_smooth_step_avx2(lut: &[u32], a_per_px: f32) -> u8 {
  lut_smooth_step_range_avx2(lut, 0, a_per_px, 4, true)
}

/// AVX2 range radial LUT smoothness detector for two-zone outer halos (strict `<= 2` LSB).
#[target_feature(enable = "avx2")]
pub(super) fn radial_lut_smooth_step_range_avx2(lut: &[u32], start: usize, a_per_px: f32) -> u8 {
  lut_smooth_step_range_avx2(lut, start, a_per_px, 2, true)
}

/// AVX2 8-pixel-at-a-time linear LUT smoothness detector with strict `<= 2` LSB bound.
#[target_feature(enable = "avx2")]
pub(super) fn linear_lut_smooth_step_avx2(lut: &[u32], a_per_px: f32) -> u8 {
  lut_smooth_step_range_avx2(lut, 0, a_per_px, 2, false)
}

/// Uniform premultiplied source-over of one pixel `px` across 16 destination pixels.
/// Caller guarantees `dp` points to 16 writable `u32` pixels.
///
/// # Safety
/// The CPU must support AVX2, and `dp` must be valid for reads and writes of
/// 16 consecutive `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn blend_uniform_16_ptr_avx2(dp: *mut u32, px: u32) {
  let sa = px >> 24;
  if sa == 0 {
    return;
  }
  let sv = _mm256_set1_epi32(px as i32);
  // SAFETY: the contract gives 16 readable/writable `u32` at `dp`, so `[dp, dp+8)` and
  // `[dp+8, dp+16)` are in bounds.
  unsafe {
    if sa == 255 {
      _mm256_storeu_si256(dp.cast(), sv);
      _mm256_storeu_si256(dp.add(8).cast(), sv);
      return;
    }
    let s16 = lo(sv);
    let inv1 = _mm256_set1_epi16((256 - sa) as i16);
    let d0 = load_ptr(dp.cast());
    let d1 = load_ptr(dp.add(8).cast());
    store_ptr(dp.cast(), pack(over_inv1(lo(d0), s16, inv1), over_inv1(hi(d0), s16, inv1)));
    store_ptr(dp.add(8).cast(), pack(over_inv1(lo(d1), s16, inv1), over_inv1(hi(d1), s16, inv1)));
  }
}

/// Uniform premultiplied source-over of one pixel `px` across 8 destination pixels.
/// Caller guarantees `dp` points to 8 writable `u32` pixels.
///
/// # Safety
/// The CPU must support AVX2, and `dp` must be valid for reads and writes of
/// 8 consecutive `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
pub(super) unsafe fn blend_uniform_8_ptr_avx2(dp: *mut u32, px: u32) {
  let sa = px >> 24;
  if sa == 0 {
    return;
  }
  let sv = _mm256_set1_epi32(px as i32);
  // SAFETY: the contract gives 8 readable/writable `u32` (32 bytes) at `dp`.
  unsafe {
    if sa == 255 {
      _mm256_storeu_si256(dp.cast(), sv);
      return;
    }
    let s16 = lo(sv);
    let inv1 = _mm256_set1_epi16((256 - sa) as i16);
    let d = load_ptr(dp.cast());
    store_ptr(dp.cast(), pack(over_inv1(lo(d), s16, inv1), over_inv1(hi(d), s16, inv1)));
  }
}

/// Uniform premultiplied source-over of one pixel `px` across 4 destination pixels.
/// Caller guarantees `dp` points to 4 writable `u32` pixels.
///
/// # Safety
/// The CPU must support AVX2, and `dp` must be valid for reads and writes of
/// 4 consecutive `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
pub(super) unsafe fn blend_uniform_4_ptr_sse2(dp: *mut u32, px: u32) {
  let sa = px >> 24;
  if sa == 0 {
    return;
  }
  let sv = _mm_set1_epi32(px as i32);
  // SAFETY: the contract gives 4 readable/writable `u32` (16 bytes) at `dp`.
  unsafe {
    if sa == 255 {
      _mm_storeu_si128(dp.cast(), sv);
      return;
    }
    let zero = _mm_setzero_si128();
    let s16 = _mm_unpacklo_epi8(sv, zero);
    let inv1 = _mm_set1_epi16((256 - sa) as i16);
    let d = _mm_loadu_si128(dp.cast());
    let d_lo = _mm_unpacklo_epi8(d, zero);
    let d_hi = _mm_unpackhi_epi8(d, zero);
    let r_lo = _mm_add_epi16(s16, _mm_srli_epi16::<8>(_mm_mullo_epi16(d_lo, inv1)));
    let r_hi = _mm_add_epi16(s16, _mm_srli_epi16::<8>(_mm_mullo_epi16(d_hi, inv1)));
    _mm_storeu_si128(dp.cast(), _mm_packus_epi16(r_lo, r_hi));
  }
}

/// Evaluates a full-coverage (`cov == 255`) radial gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using precomputed `ctx`, with 8-wide AVX2 `sqrt`, smooth-step
/// block fills (`16/8/4/2`), and scalar LUT loads (avoiding slow `vpgatherdd`).
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn radial_span_full_precomputed_avx2<const OPAQUE_LUT: bool>(
  dst: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::RadialHoisted,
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
  let sdav = _mm256_set1_ps(ctx.sda);
  let sdbv = _mm256_set1_ps(ctx.sdb);
  let max_sv = _mm256_set1_ps(1023.0);
  let half = _mm256_set1_ps(0.5);
  let sy_sq = _mm256_set1_ps(row_sy0 * row_sy0);
  let mut idx_arr = [0i32; 8];
  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: every block writes `[dp, dp + B)` only
  //   when `rem >= B` (B = 256/128/64/32/16/8/1; inner `bi*W + W <= B`), then advances
  //   `dp` by B and subtracts B from `rem`, so every store/load is inside `dst`.
  //   `radial_span_1x_avx512` gets `count16 = rem >> 4` blocks: `16*count16 <= rem`.
  // - LUT reads `*lut_ptr.add(k & 1023)`: in bounds of the 1024-entry LUT (contract).
  // - `idx_arr` / `ps` are local arrays of exactly 8 lanes (32 bytes) for `storeu`/`loadu`.
  // - `to_int_unchecked`: `sq = sqrt(sxx²+syy²).min(1023.0)`; the sum is `>= +0` or NaN/+inf,
  //   so `sqrt` is `>= +0`, NaN or +inf, and `f32::min` maps NaN/+inf to 1023; hence
  //   `sq + 0.5 ∈ [0.5, 1023.5]`, finite and representable in `i32`.
  // - `avx512::*` helpers run only when `use_avx512()` is true (`use_512` / the `if`),
  //   which verifies every feature they enable; AVX2 is this fn's own precondition.
  // - `&mut *dp.cast::<[u32; 8]>()`: `rem >= 8/16` there, and no other reference to
  //   `dst` is live (only `dp`), so the temporary `&mut` is unique.
  unsafe {
    // Smooth 32x: 256 pixels per single 8-wide `_mm256_sqrt_ps` + 8 LUT loads.
    if smooth_step == 32 && rem >= 256 {
      let use_512 = super::use_avx512();
      let start_col_f = (cur_x0 as i32) as f32;
      let mid32 = _mm256_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid32, sdav));
      let step_x = _mm256_set1_ps(256.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid32, sdbv));
      let step_y = _mm256_set1_ps(256.0 * ctx.sdb);
      while rem >= 256 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst32 = dp.add(bi * 32);
          if OPAQUE_LUT {
            let v = _mm256_set1_epi32(px as i32);
            _mm256_storeu_si256(dst32.cast(), v);
            _mm256_storeu_si256(dst32.add(8).cast(), v);
            _mm256_storeu_si256(dst32.add(16).cast(), v);
            _mm256_storeu_si256(dst32.add(24).cast(), v);
          } else if use_512 {
            super::avx512::blend_uniform_16_ptr_avx512(dst32, px);
            super::avx512::blend_uniform_16_ptr_avx512(dst32.add(16), px);
          } else {
            let sa = px >> 24;
            if sa != 0 {
              let sv = _mm256_set1_epi32(px as i32);
              if sa == 255 {
                _mm256_storeu_si256(dst32.cast(), sv);
                _mm256_storeu_si256(dst32.add(8).cast(), sv);
                _mm256_storeu_si256(dst32.add(16).cast(), sv);
                _mm256_storeu_si256(dst32.add(24).cast(), sv);
              } else {
                let s16 = lo(sv);
                let inv1 = _mm256_set1_epi16((256 - sa) as i16);
                for k in 0..4 {
                  let p = dst32.add(k * 8);
                  let d = load_ptr(p.cast());
                  store_ptr(p.cast(), pack(over_inv1(lo(d), s16, inv1), over_inv1(hi(d), s16, inv1)));
                }
              }
            }
          }
        }
        dp = dp.add(256);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 256;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Smooth 16x: 128 pixels per single 8-wide `_mm256_sqrt_ps` + 8 LUT loads.
    if smooth_step >= 16 && rem >= 128 {
      let use_512 = super::use_avx512();
      let start_col_f = (cur_x0 as i32) as f32;
      let mid16 = _mm256_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid16, sdav));
      let step_x = _mm256_set1_ps(128.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid16, sdbv));
      let step_y = _mm256_set1_ps(128.0 * ctx.sdb);
      while rem >= 128 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst16 = dp.add(bi * 16);
          if OPAQUE_LUT {
            let v = _mm256_set1_epi32(px as i32);
            _mm256_storeu_si256(dst16.cast(), v);
            _mm256_storeu_si256(dst16.add(8).cast(), v);
          } else if use_512 {
            super::avx512::blend_uniform_16_ptr_avx512(dst16, px);
          } else {
            blend_uniform_16_ptr_avx2(dst16, px);
          }
        }
        dp = dp.add(128);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 128;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Smooth 8x: 64 pixels per single `_mm256_sqrt_ps`.
    if smooth_step >= 8 && rem >= 64 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid8 = _mm256_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid8, sdav));
      let step_x = _mm256_set1_ps(64.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid8, sdbv));
      let step_y = _mm256_set1_ps(64.0 * ctx.sdb);
      while rem >= 64 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst8 = dp.add(bi * 8);
          if OPAQUE_LUT {
            _mm256_storeu_si256(dst8.cast(), _mm256_set1_epi32(px as i32));
          } else {
            blend_uniform_8_ptr_avx2(dst8, px);
          }
        }
        dp = dp.add(64);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 64;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Smooth 4x: 32 pixels per single `_mm256_sqrt_ps`.
    if smooth_step >= 4 && rem >= 32 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid4 = _mm256_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid4, sdav));
      let step_x = _mm256_set1_ps(32.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid4, sdbv));
      let step_y = _mm256_set1_ps(32.0 * ctx.sdb);
      while rem >= 32 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst4 = dp.add(bi * 4);
          if OPAQUE_LUT {
            _mm_storeu_si128(dst4.cast(), _mm_set1_epi32(px as i32));
          } else {
            blend_uniform_4_ptr_sse2(dst4, px);
          }
        }
        dp = dp.add(32);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 32;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Smooth 2x: 16 pixels per single `_mm256_sqrt_ps`.
    if smooth_step >= 2 && rem >= 16 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid2 = _mm256_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(mid2, sdav));
      let step_x = _mm256_set1_ps(16.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(mid2, sdbv));
      let step_y = _mm256_set1_ps(16.0 * ctx.sdb);
      while rem >= 16 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        let p0 = *lut_ptr.add((idx_arr[0] as usize) & 1023);
        let p1 = *lut_ptr.add((idx_arr[1] as usize) & 1023);
        let p2 = *lut_ptr.add((idx_arr[2] as usize) & 1023);
        let p3 = *lut_ptr.add((idx_arr[3] as usize) & 1023);
        let p4 = *lut_ptr.add((idx_arr[4] as usize) & 1023);
        let p5 = *lut_ptr.add((idx_arr[5] as usize) & 1023);
        let p6 = *lut_ptr.add((idx_arr[6] as usize) & 1023);
        let p7 = *lut_ptr.add((idx_arr[7] as usize) & 1023);
        let s0 = _mm256_setr_epi32(p0 as i32, p0 as i32, p1 as i32, p1 as i32, p2 as i32, p2 as i32, p3 as i32, p3 as i32);
        let s1 = _mm256_setr_epi32(p4 as i32, p4 as i32, p5 as i32, p5 as i32, p6 as i32, p6 as i32, p7 as i32, p7 as i32);
        if OPAQUE_LUT {
          _mm256_storeu_si256(dp.cast(), s0);
          _mm256_storeu_si256(dp.add(8).cast(), s1);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), s0);
          blend_src_over_k255(&mut *dp.add(8).cast::<[u32; 8]>(), s1);
        }
        dp = dp.add(16);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 16;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Exact 1x: use 16-wide AVX-512 when available, then 8-wide AVX2, then scalar.
    if rem >= 16 && super::use_avx512() {
      let count16 = rem >> 4;
      let done = count16 << 4;
      super::avx512::radial_span_1x_avx512::<OPAQUE_LUT>(dp, count16, lut_ptr, ctx, row_sx0, row_sy0, cur_x0);
      dp = dp.add(done);
      rem -= done;
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    // Exact 1x 8-wide loop with scalar LUT loads.
    if rem >= 8 {
      let start_col_f = (cur_x0 as i32) as f32;
      let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      let mut sx_k = _mm256_add_ps(_mm256_set1_ps(row_sx0 + start_col_f * ctx.sda), _mm256_mul_ps(lanes, sdav));
      let step_x = _mm256_set1_ps(8.0 * ctx.sda);
      let mut sy_k = _mm256_add_ps(_mm256_set1_ps(row_sy0 + start_col_f * ctx.sdb), _mm256_mul_ps(lanes, sdbv));
      let step_y = _mm256_set1_ps(8.0 * ctx.sdb);
      while rem >= 8 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), sy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(sx_k, sx_k), _mm256_mul_ps(sy_k, sy_k))
        };
        let sq = _mm256_min_ps(_mm256_sqrt_ps(gg), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sq, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        let ps = [
          *lut_ptr.add((idx_arr[0] as usize) & 1023),
          *lut_ptr.add((idx_arr[1] as usize) & 1023),
          *lut_ptr.add((idx_arr[2] as usize) & 1023),
          *lut_ptr.add((idx_arr[3] as usize) & 1023),
          *lut_ptr.add((idx_arr[4] as usize) & 1023),
          *lut_ptr.add((idx_arr[5] as usize) & 1023),
          *lut_ptr.add((idx_arr[6] as usize) & 1023),
          *lut_ptr.add((idx_arr[7] as usize) & 1023),
        ];
        let sv = _mm256_loadu_si256(ps.as_ptr().cast());
        if OPAQUE_LUT {
          _mm256_storeu_si256(dp.cast(), sv);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
        }
        dp = dp.add(8);
        sx_k = _mm256_add_ps(sx_k, step_x);
        if !ctx.db_zero {
          sy_k = _mm256_add_ps(sy_k, step_y);
        }
        rem -= 8;
      }
      cur_x0 = x0 + (n - rem);
    }
    let mut col = cur_x0;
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

/// Applies per-row outer/inner flat-band clipping to a full-coverage radial span
/// `[x0, x0 + dst_span.len())` and evaluates the varying segments via
/// [`radial_span_full_precomputed_avx2`].
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst_span.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
/// The split points `row_lo/row_hi/flat_lo/flat_hi` may be arbitrary: they are
/// re-clamped to `[x0, x0 + len]` and applied with checked `split_at_mut`.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(super) unsafe fn radial_span_full_with_splits_avx2<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::RadialHoisted,
  row_sx0: f32,
  row_sy0: f32,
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
    } else {
      super::over_uniform_premultiplied(dst_span, ctx.outer_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(left, ctx.outer_px);
    } else {
      super::over_uniform_premultiplied(left, ctx.outer_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(right, ctx.outer_px);
    } else {
      super::over_uniform_premultiplied(right, ctx.outer_px);
    }
  }
  let mid_x0 = x0 + in_lo;
  let mid_x1 = x0 + in_hi;
  // SAFETY: `seg`, `m_left`, `m_right` are sub-slices of `dst_span` (checked `split_at_mut`)
  // so they don't overlap the LUT (contract); `lut_ptr` is this fn's 1024-entry LUT;
  // AVX2 is this fn's precondition and the closure only runs inside this call.
  let eval_with_flat = |seg: &mut [u32], seg_x0: usize, step: u8| unsafe {
    let seg_x1 = seg_x0 + seg.len();
    let fl = flat_lo.max(seg_x0).min(seg_x1) - seg_x0;
    let fh = flat_hi.max(seg_x0).min(seg_x1) - seg_x0;
    if fh > fl {
      let (m_left, m_rest) = seg.split_at_mut(fl);
      let (m_flat, m_right) = m_rest.split_at_mut(fh - fl);
      if !m_left.is_empty() {
        radial_span_full_precomputed_avx2::<OPAQUE_LUT>(m_left, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
      }
      if OPAQUE_LUT {
        super::fill_u32_fast(m_flat, ctx.inner_px);
      } else {
        super::over_uniform_premultiplied(m_flat, ctx.inner_px);
      }
      if !m_right.is_empty() {
        radial_span_full_precomputed_avx2::<OPAQUE_LUT>(m_right, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0 + fh);
      }
    } else if !seg.is_empty() {
      radial_span_full_precomputed_avx2::<OPAQUE_LUT>(seg, lut_ptr, ctx, step, row_sx0, row_sy0, seg_x0);
    }
  };
  if ctx.tail_smooth_step > ctx.smooth_step {
    let (core_lo, core_hi) = ctx.core_bounds(row_sx0, row_sy0, row_lo, row_hi);
    let cl = core_lo.max(mid_x0).min(mid_x1) - mid_x0;
    let ch = core_hi.max(mid_x0).min(mid_x1) - mid_x0;
    if ch <= cl {
      eval_with_flat(mid, mid_x0, ctx.tail_smooth_step);
    } else {
      let (t_left, rest) = mid.split_at_mut(cl);
      let (core, t_right) = rest.split_at_mut(ch - cl);
      // SAFETY: `t_left`/`t_right` are checked sub-slices of `dst_span`; `lut_ptr` and AVX2
      // are this fn's contract.
      unsafe {
        if !t_left.is_empty() {
          radial_span_full_precomputed_avx2::<OPAQUE_LUT>(t_left, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0);
        }
        eval_with_flat(core, mid_x0 + cl, ctx.smooth_step);
        if !t_right.is_empty() {
          radial_span_full_precomputed_avx2::<OPAQUE_LUT>(t_right, lut_ptr, ctx, ctx.tail_smooth_step, row_sx0, row_sy0, mid_x0 + ch);
        }
      }
    }
  } else {
    eval_with_flat(mid, mid_x0, ctx.smooth_step);
  }
}

#[inline(always)]
fn blend_radial_partial_px<const OPAQUE_LUT: bool>(
  d: &mut u32,
  covu: u32,
  col: usize,
  row_lo: usize,
  row_hi: usize,
  row_sx0: f32,
  row_sy0: f32,
  ctx: &super::RadialHoisted,
  lut: &[u32; 1024],
) {
  let src = if col < row_lo || col >= row_hi {
    ctx.outer_px
  } else {
    let xf = (col as i32) as f32;
    let sxx = row_sx0 + xf * ctx.sda;
    let syy = row_sy0 + xf * ctx.sdb;
    let sq = (sxx * sxx + syy * syy).sqrt().min(1023.0);
    // SAFETY: the sum of squares is `>= +0`, NaN or +inf, so `sqrt` is too; `f32::min`
    // maps NaN and +inf to 1023, so `sq + 0.5 ∈ [0.5, 1023.5]`, finite and in `i32` range.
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

/// Evaluates one scanline's Mode-S radial spans on x86_64 AVX2 using precomputed `ctx`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn radial_row_spans_avx2<const OPAQUE_LUT: bool>(
  row_px: &mut [u32],
  row_spans: &[crate::cells::RowSpan],
  y: usize,
  lut: &[u32; 1024],
  ctx: &super::RadialHoisted,
) {
  let w = row_px.len();
  let yf = (y as i32) as f32 + 0.5;
  let row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
  let row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
  let Some((row_lo, row_hi, flat_lo, flat_hi)) = ctx.row_splits(w, row_sx0, row_sy0) else {
    return;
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`;
      // `dst_span` is a checked sub-slice of `row_px` (distinct `&mut`), disjoint from `lut`.
      #[allow(unsafe_code)]
      unsafe {
        radial_span_full_with_splits_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_sx0, row_sy0, x0, row_lo, row_hi, flat_lo, flat_hi);
      }
    } else {
      let covu = u32::from(cov);
      for (k, d) in dst_span.iter_mut().enumerate() {
        blend_radial_partial_px::<OPAQUE_LUT>(d, covu, x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut);
      }
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` radial replay on x86_64 AVX2.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_radial_avx2(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  spans: &[u64],
  lut: &[u32; 1024],
  ctx: &super::RadialHoisted,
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
  let mut row_sx0 = 0.0f32;
  let mut row_sy0 = 0.0f32;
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
      row_sx0 = ctx.base_sx0 + ctx.sdc * yf;
      row_sy0 = ctx.base_sy0 + ctx.sdd * yf;
      if let Some((ilo, ihi, flo, fhi)) = ctx.row_splits(w, row_sx0, row_sy0) {
        row_lo = ilo;
        row_hi = ihi;
        flat_lo = flo;
        flat_hi = fhi;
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
      // (1024 readable entries) and the destination is a checked sub-slice of `pixels`, a
      // distinct `&mut` borrow, so it cannot overlap `lut`.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { radial_span_full_with_splits_avx2::<true>(dst_span, lut_ptr, ctx, row_sx0, row_sy0, x0, row_lo, row_hi, flat_lo, flat_hi); } else { radial_span_full_with_splits_avx2::<false>(dst_span, lut_ptr, ctx, row_sx0, row_sy0, x0, row_lo, row_hi, flat_lo, flat_hi); }
      }
    } else {
      let covu = u32::from(cov);
      for (k, d) in dst_span.iter_mut().enumerate() {
        if opaque_lut { blend_radial_partial_px::<true>(d, covu, x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); } else { blend_radial_partial_px::<false>(d, covu, x0 + k, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); }
      }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a hoisted radial gradient on x86_64 AVX2,
/// coalescing interior `cov == 255` runs into [`radial_span_full_with_splits_avx2`].
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_radial_hoisted_avx2(
  pixels: &mut [u32],
  w: usize,
  h: usize,
  rows: &[(u32, u32, u32)],
  data: &[u8],
  lut: &[u32; 1024],
  ctx: &super::RadialHoisted,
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
        // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
        // (1024 readable entries) and the destination is a checked sub-slice of `pixels`, a
        // distinct `&mut` borrow, so it cannot overlap `lut`.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { radial_span_full_with_splits_avx2::<true>(&mut dst_row[start..i], lut_ptr, ctx, row_sx0, row_sy0, x0 + start, row_lo, row_hi, flat_lo, flat_hi); } else { radial_span_full_with_splits_avx2::<false>(&mut dst_row[start..i], lut_ptr, ctx, row_sx0, row_sy0, x0 + start, row_lo, row_hi, flat_lo, flat_hi); }
        }
        continue;
      }
      if opaque_lut { blend_radial_partial_px::<true>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); } else { blend_radial_partial_px::<false>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_sx0, row_sy0, ctx, lut); }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

#[inline]
#[target_feature(enable = "avx2")]
fn linear_idx_clamped(s: f32) -> usize {
  let sv = _mm_min_ss(_mm_max_ss(_mm_set_ss(s), _mm_setzero_ps()), _mm_set_ss(1023.0));
  (_mm_cvttss_si32(_mm_add_ss(sv, _mm_set_ss(0.5))) as usize) & 1023
}

/// Evaluates a full-coverage (`cov == 255`) linear gradient span `[x0, x0 + dst.len())`
/// on scanline `y` using precomputed `ctx`, with smooth-step (`16/8/4/2`) and `vpermd` 1x.
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn linear_span_full_precomputed_avx2<const OPAQUE_LUT: bool>(
  dst: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
) {
  let n = dst.len();
  if n == 0 {
    return;
  }
  // Exact per-span constant check: only needed when total span delta < 1.5 LUT slots.
  if n >= 4 && ((n as i32) as f32) * ctx.s_dx.abs() < 1.5 {
    let idx0 = linear_idx_clamped(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
    let idx1 = linear_idx_clamped(row_s0 + ((x0 + n - 1) as i32) as f32 * ctx.s_dx);
    if idx0 == idx1 {
      // SAFETY: `linear_idx_clamped` returns a value `& 1023`, inside the 1024-entry LUT.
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
  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: each block writes `[dp, dp + B)` only when
  //   `rem >= B` (B = 16/8/4/8/8/1), then advances `dp` by B and `rem -= B`.
  // - LUT reads: `linear_idx_clamped` returns `& 1023`; `lut_vpermd_8` only needs the
  //   1024-entry LUT (any `idx`); `lut_gather_1024` gets `idx & 1023`.
  // - `&mut *dp.cast::<[u32; 8]>()`: `rem >= 8` there and `dp` is the only live pointer.
  unsafe {
    if ctx.smooth_step == 16 && rem >= 16 {
      let mut xf_mid = (cur_x0 as i32) as f32 + 7.5;
      while rem >= 16 {
        let px = *lut_ptr.add(linear_idx_clamped(row_s0 + xf_mid * ctx.s_dx));
        if OPAQUE_LUT {
          let v = _mm256_set1_epi32(px as i32);
          _mm256_storeu_si256(dp.cast(), v);
          _mm256_storeu_si256(dp.add(8).cast(), v);
        } else {
          blend_uniform_16_ptr_avx2(dp, px);
        }
        dp = dp.add(16);
        xf_mid += 16.0;
        rem -= 16;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 8 && rem >= 8 {
      let mut xf_mid = (cur_x0 as i32) as f32 + 3.5;
      while rem >= 8 {
        let px = *lut_ptr.add(linear_idx_clamped(row_s0 + xf_mid * ctx.s_dx));
        if OPAQUE_LUT {
          _mm256_storeu_si256(dp.cast(), _mm256_set1_epi32(px as i32));
        } else {
          blend_uniform_8_ptr_avx2(dp, px);
        }
        dp = dp.add(8);
        xf_mid += 8.0;
        rem -= 8;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 4 && rem >= 4 {
      let mut xf_mid = (cur_x0 as i32) as f32 + 1.5;
      while rem >= 4 {
        let px = *lut_ptr.add(linear_idx_clamped(row_s0 + xf_mid * ctx.s_dx));
        if OPAQUE_LUT {
          _mm_storeu_si128(dp.cast(), _mm_set1_epi32(px as i32));
        } else {
          blend_uniform_4_ptr_sse2(dp, px);
        }
        dp = dp.add(4);
        xf_mid += 4.0;
        rem -= 4;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if ctx.smooth_step >= 2 && rem >= 8 {
      let mut xf_mid = (cur_x0 as i32) as f32 + 0.5;
      while rem >= 8 {
        let p0 = *lut_ptr.add(linear_idx_clamped(row_s0 + xf_mid * ctx.s_dx));
        let p1 = *lut_ptr.add(linear_idx_clamped(row_s0 + (xf_mid + 2.0) * ctx.s_dx));
        let p2 = *lut_ptr.add(linear_idx_clamped(row_s0 + (xf_mid + 4.0) * ctx.s_dx));
        let p3 = *lut_ptr.add(linear_idx_clamped(row_s0 + (xf_mid + 6.0) * ctx.s_dx));
        let sv = _mm256_setr_epi32(p0 as i32, p0 as i32, p1 as i32, p1 as i32, p2 as i32, p2 as i32, p3 as i32, p3 as i32);
        if OPAQUE_LUT {
          _mm256_storeu_si256(dp.cast(), sv);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
        }
        dp = dp.add(8);
        xf_mid += 8.0;
        rem -= 8;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }
    if rem >= 8 {
      let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      let sdxv = _mm256_set1_ps(ctx.s_dx);
      let row_s0v = _mm256_set1_ps(row_s0);
      let mut kf = _mm256_add_ps(_mm256_set1_ps((cur_x0 as i32) as f32), lanes);
      let eight = _mm256_set1_ps(8.0);
      let zero = _mm256_setzero_ps();
      let max_sv = _mm256_set1_ps(1023.0);
      let half = _mm256_set1_ps(0.5);
      let lut_i32 = lut_ptr.cast::<i32>();
      if ctx.can_vpermd_8 {
        if ctx.s_dx >= 0.0 {
          while rem >= 8 {
            let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(kf, sdxv));
            let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
            let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
            let sv = lut_vpermd_8::<true>(lut_i32, idx);
            if OPAQUE_LUT {
              _mm256_storeu_si256(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
            }
            dp = dp.add(8);
            kf = _mm256_add_ps(kf, eight);
            rem -= 8;
          }
        } else {
          while rem >= 8 {
            let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(kf, sdxv));
            let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
            let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
            let sv = lut_vpermd_8::<false>(lut_i32, idx);
            if OPAQUE_LUT {
              _mm256_storeu_si256(dp.cast(), sv);
            } else {
              blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
            }
            dp = dp.add(8);
            kf = _mm256_add_ps(kf, eight);
            rem -= 8;
          }
        }
      } else {
        let mask1023 = _mm256_set1_epi32(1023);
        while rem >= 8 {
          let s = _mm256_add_ps(row_s0v, _mm256_mul_ps(kf, sdxv));
          let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
          let idx = _mm256_and_si256(_mm256_cvttps_epi32(_mm256_add_ps(sc, half)), mask1023);
          let sv = lut_gather_1024(lut_i32, idx);
          if OPAQUE_LUT {
            _mm256_storeu_si256(dp.cast(), sv);
          } else {
            blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
          }
          dp = dp.add(8);
          kf = _mm256_add_ps(kf, eight);
          rem -= 8;
        }
      }
      cur_x0 = x0 + (n - rem);
    }
    let mut col = cur_x0;
    while rem > 0 {
      let src = *lut_ptr.add(linear_idx_clamped(row_s0 + (col as i32) as f32 * ctx.s_dx));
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

/// Full-coverage linear span with an explicit `[vary_lo, vary_hi)` window.
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst_span.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
pub(crate) unsafe fn linear_span_full_vary_avx2<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  vary_lo: usize,
  vary_hi: usize,
) {
  // SAFETY: forwards this fn's own contract (AVX2; 1024-entry `lut_ptr` disjoint from `dst_span`).
  unsafe {
    linear_span_full_with_plan_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, super::LinearRowPlan::Vary { vary_lo, vary_hi });
  }
}

/// Applies a [`super::LinearRowPlan`] to one full-coverage span.
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst_span.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn linear_span_full_with_plan_avx2<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  lut_ptr: *const u32,
  ctx: &super::LinearHoisted,
  row_s0: f32,
  x0: usize,
  plan: super::LinearRowPlan,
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
        // SAFETY: `mid` is a checked sub-slice of `dst_span`; `lut_ptr` and AVX2 are this fn's contract.
        unsafe {
          linear_span_full_precomputed_avx2::<OPAQUE_LUT>(mid, lut_ptr, ctx, row_s0, x0 + in_lo);
        }
      }
    }
  }
}

#[inline]
#[target_feature(enable = "avx2")]
fn blend_partial_px_xmm_avx2(d: &mut u32, src: u32, cov: u8) {
  if (src >> 24) == 0 {
    return;
  }
  let s = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(src as i32));
  let c = _mm_set1_epi16(i16::from(cov));
  let t = _mm_add_epi16(_mm_mullo_epi16(s, c), _mm_set1_epi16(127));
  let sc = _mm_srli_epi16::<7>(_mm_mulhi_epu16(t, _mm_set1_epi16(0x8081u16 as i16)));
  let dv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(*d as i32));
  let inv = _mm_sub_epi16(_mm_set1_epi16(256), _mm_shufflelo_epi16::<0xff>(sc));
  let out = _mm_add_epi16(sc, _mm_srli_epi16::<8>(_mm_mullo_epi16(dv, inv)));
  *d = _mm_cvtsi128_si32(_mm_packus_epi16(out, out)) as u32;
}

#[inline]
#[target_feature(enable = "avx2")]
fn blend_linear_partial_px_s(d: &mut u32, cov: u8, s: f32, lut: &[u32; 1024]) {
  let src = lut[linear_idx_clamped(s)];
  blend_partial_px_xmm_avx2(d, src, cov);
}

#[inline]
#[target_feature(enable = "avx2")]
fn blend_linear_partial_px<const OPAQUE_LUT: bool>(d: &mut u32, covu: u32, col: usize, row_s0: f32, ctx: &super::LinearHoisted, lut: &[u32; 1024]) {
  blend_linear_partial_px_s(d, covu as u8, row_s0 + (col as i32) as f32 * ctx.s_dx, lut);
}

/// Safe for every argument (AVX2 `target_feature` only): the LUT is a `&[u32; 1024]`.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
fn blend_linear_partial_wide_avx2(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  plan: super::LinearRowPlan,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
) {
  let mut tmp = [0u32; 256];
  let lut_ptr = lut.as_ptr();
  let len = dst_span.len();
  let mut off = 0usize;
  while off < len {
    let chunk = (len - off).min(tmp.len());
    // SAFETY: AVX2 is enabled on this fn; `lut_ptr` is `lut.as_ptr()` of a `&[u32; 1024]`;
    // the destination is the local `tmp`, disjoint from `lut`.
    unsafe {
      linear_span_full_with_plan_avx2::<true>(&mut tmp[..chunk], lut_ptr, ctx, row_s0, x0 + off, plan);
    }
    super::composite_over_span(&mut dst_span[off..off + chunk], &tmp[..chunk], u32::from(cov));
    off += chunk;
  }
}

/// Safe for every argument (AVX2 `target_feature` only).
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn blend_linear_partial_span_avx2<const OPAQUE_LUT: bool>(
  dst_span: &mut [u32],
  cov: u8,
  x0: usize,
  row_s0: f32,
  plan: super::LinearRowPlan,
  ctx: &super::LinearHoisted,
  lut: &[u32; 1024],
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
        blend_linear_partial_px::<OPAQUE_LUT>(&mut dst_span[0], u32::from(cov), x0, row_s0, ctx, lut);
        return;
      }
      if len >= 4 && ((len as i32) as f32) * ctx.s_dx.abs() < 1.5 {
        let idx0 = linear_idx_clamped(row_s0 + (x0 as i32) as f32 * ctx.s_dx);
        let idx1 = linear_idx_clamped(row_s0 + ((x0 + len - 1) as i32) as f32 * ctx.s_dx);
        if idx0 == idx1 {
          let scaled = super::src_px_premult(cov, lut[idx0]);
          if scaled != 0 {
            super::over_uniform_premultiplied(dst_span, scaled);
          }
          return;
        }
      }
      if len >= 16 {
        blend_linear_partial_wide_avx2(dst_span, cov, x0, row_s0, plan, ctx, lut);
      } else {
        let mut s = row_s0 + (x0 as i32) as f32 * ctx.s_dx;
        let s_dx = ctx.s_dx;
        for d in dst_span.iter_mut() {
          blend_linear_partial_px_s(d, cov, s, lut);
          s += s_dx;
        }
      }
    }
  }
}

/// Evaluates one scanline's Mode-S linear gradient spans on x86_64 AVX2 using precomputed `ctx`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_row_spans_avx2<const OPAQUE_LUT: bool>(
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
            lut[linear_idx_clamped(row_s0 + (x0 as i32) as f32 * s_dx)]
          };
          if cov == 255 {
            if OPAQUE_LUT {
              *d = src;
            } else {
              super::over_px_k255(d, src);
            }
          } else {
            blend_partial_px_xmm_avx2(d, src, cov);
          }
          continue;
        }
        let x1 = x0.saturating_add(len);
        let Some(dst_span) = row_px.get_mut(x0..x1) else {
          continue;
        };
        if cov == 255 {
          if len <= 4 {
            let mut s = row_s0 + (x0 as i32) as f32 * s_dx;
            for d in dst_span.iter_mut() {
              let src = lut[linear_idx_clamped(s)];
              if OPAQUE_LUT {
                *d = src;
              } else {
                super::over_px_k255(d, src);
              }
              s += s_dx;
            }
          } else {
            // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`;
            // `dst_span` is a checked sub-slice of `row_px` (distinct `&mut`), disjoint from `lut`.
            #[allow(unsafe_code)]
            unsafe {
              linear_span_full_with_plan_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_s0, x0, plan);
            }
          }
        } else {
          blend_linear_partial_span_avx2::<OPAQUE_LUT>(dst_span, cov, x0, row_s0, plan, ctx, lut);
        }
      }
    }
  }
}

/// Hoisted per-shape `PlaneData::Spans` linear gradient replay on x86_64 AVX2.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_linear_avx2(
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
      // (1024 readable entries) and the destination is a checked sub-slice of `pixels`, a
      // distinct `&mut` borrow, so it cannot overlap `lut`.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { linear_span_full_with_plan_avx2::<true>(dst_span, lut_ptr, ctx, row_s0, x0, plan); } else { linear_span_full_with_plan_avx2::<false>(dst_span, lut_ptr, ctx, row_s0, x0, plan); }
      }
    } else {
      if opaque_lut { blend_linear_partial_span_avx2::<true>(dst_span, cov, x0, row_s0, plan, ctx, lut); } else { blend_linear_partial_span_avx2::<false>(dst_span, cov, x0, row_s0, plan, ctx, lut); }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Replays all cached coverage rows (`PlaneData::Cov`) for a linear gradient on x86_64 AVX2.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_linear_avx2(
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
        // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
        // (1024 readable entries) and the destination is a checked sub-slice of `pixels`, a
        // distinct `&mut` borrow, so it cannot overlap `lut`.
        #[allow(unsafe_code)]
        unsafe {
          if opaque_lut { linear_span_full_with_plan_avx2::<true>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, plan); } else { linear_span_full_with_plan_avx2::<false>(&mut dst_row[start..i], lut_ptr, ctx, row_s0, x0 + start, plan); }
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
        _ => if opaque_lut { blend_linear_partial_px::<true>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) } else { blend_linear_partial_px::<false>(&mut dst_row[i], u32::from(c), x0 + i, row_s0, ctx, lut) },
      }
      i += 1;
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

/// Raw-pointer core of [`composite_over_rows_avx2`] / [`composite_over_rows_ro_avx2`].
///
/// # Safety
/// - The CPU must support AVX2.
/// - `dst_base` must be valid for reads and writes of `dst_len` `u32`.
/// - `src_base` must be valid for reads of `src_len` `u32`.
/// - If `CLEAR`, `src_clear_base` must be valid for writes of `src_len` `u32` and
///   `src_base` must be derived from it (same allocation and provenance, equal address)
///   so the clears do not invalidate the read pointer. If `!CLEAR` it is never used.
/// - The `dst` range must not overlap the `src` range, and no other reference to
///   either may be live during the call.
///
/// All row/column arithmetic is bounds-checked inside: `y < src_len / width` (so
/// `y * width + width <= src_len`, no overflow), `x1 <= width`, `row_hi <= src_len`
/// is re-checked, and `row_hi <= dst_len` gates every `dst` access.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_rows_impl_avx2<const CLEAR: bool>(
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
  if width == 0 {
    return;
  }
  let max_rows = (src_len / width).min(rows.len());
  let y_iter_start = if CLEAR { 0 } else { comp_y0.min(max_rows) };
  let y_iter_end = if CLEAR { max_rows } else { comp_y1.min(max_rows) };
  if y_iter_start >= y_iter_end {
    return;
  }
  let k = u32::from(opacity);
  let full = _mm256_set1_epi16(255);
  let kq = _mm256_set1_epi16(k as i16);
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let zero = _mm256_setzero_si256();
  let zero128 = _mm_setzero_si128();

  // SAFETY: for each row, `y < max_rows <= src_len / width` so `row_off + width <= src_len`
  // (no overflow), `x0 < x1 <= width`, and `row_hi <= src_len` is re-checked; so
  // `[row_lo, row_hi)` is inside `src` (reads via `sp`, clears via `cp`/`src_clear_base`).
  // `dp` is only formed when `do_comp`, which requires `row_hi <= dst_len`. Each loop writes
  // `[p, p + B)` only while `rem >= B` and advances all pointers by B, so every access stays
  // in `[row_lo, row_hi)`. Disjointness/provenance of `dst`/`src` is this fn's contract.
  unsafe {
    for (offset, &row_bounds) in rows[y_iter_start..y_iter_end].iter().enumerate() {
      if row_bounds.is_empty() {
        continue;
      }
      let y = y_iter_start + offset;
      let x0 = row_bounds.x0.min(width);
      let x1 = row_bounds.x1.saturating_add(1).min(width);
      if x0 >= x1 {
        continue;
      }
      let row_off = y * width;
      let row_lo = row_off + x0;
      let row_hi = row_off + x1;
      if row_hi > src_len {
        continue;
      }
      let do_comp = opacity != 0 && y >= comp_y0 && y < comp_y1 && row_hi <= dst_len;
      let mut rem = x1 - x0;
      if !do_comp {
        if CLEAR {
          super::fill_u32_fast(core::slice::from_raw_parts_mut(src_clear_base.add(row_lo), rem), 0);
        }
        continue;
      }
      let mut sp = src_base.add(row_lo);
      let mut cp = if CLEAR { src_clear_base.add(row_lo) } else { core::ptr::null_mut() };
      let mut dp = dst_base.add(row_lo);

      if k == 255 {
        while rem >= 16 {
          let s0 = load_ptr(sp.cast());
          let s1 = load_ptr(sp.add(8).cast());
          if _mm256_testz_si256(s0, s0) == 0 {
            if CLEAR {
              _mm256_storeu_si256(cp.cast(), zero);
            }
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s0, alpha_mask), alpha_mask)) == -1 {
              store_ptr(dp.cast(), s0);
            } else {
              let d0 = load_ptr(dp.cast());
              let (s_lo, s_hi) = (lo(s0), hi(s0));
              let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
              let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
              store_ptr(dp.cast(), pack(over(lo(d0), s_lo, inv_lo), over(hi(d0), s_hi, inv_hi)));
            }
          }
          if _mm256_testz_si256(s1, s1) == 0 {
            if CLEAR {
              _mm256_storeu_si256(cp.add(8).cast(), zero);
            }
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s1, alpha_mask), alpha_mask)) == -1 {
              store_ptr(dp.add(8).cast(), s1);
            } else {
              let d1 = load_ptr(dp.add(8).cast());
              let (s_lo, s_hi) = (lo(s1), hi(s1));
              let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
              let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
              store_ptr(dp.add(8).cast(), pack(over(lo(d1), s_lo, inv_lo), over(hi(d1), s_hi, inv_hi)));
            }
          }
          sp = sp.add(16);
          if CLEAR {
            cp = cp.add(16);
          }
          dp = dp.add(16);
          rem -= 16;
        }
        if rem >= 8 {
          let s0 = load_ptr(sp.cast());
          if _mm256_testz_si256(s0, s0) == 0 {
            if CLEAR {
              _mm256_storeu_si256(cp.cast(), zero);
            }
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s0, alpha_mask), alpha_mask)) == -1 {
              store_ptr(dp.cast(), s0);
            } else {
              let d0 = load_ptr(dp.cast());
              let (s_lo, s_hi) = (lo(s0), hi(s0));
              let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
              let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
              store_ptr(dp.cast(), pack(over(lo(d0), s_lo, inv_lo), over(hi(d0), s_hi, inv_hi)));
            }
          }
          sp = sp.add(8);
          if CLEAR {
            cp = cp.add(8);
          }
          dp = dp.add(8);
          rem -= 8;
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
        while rem >= 8 {
          let s0 = load_ptr(sp.cast());
          if _mm256_testz_si256(s0, s0) == 0 {
            if CLEAR {
              _mm256_storeu_si256(cp.cast(), zero);
            }
            let d0 = load_ptr(dp.cast());
            let s_lo = div255_round(_mm256_mullo_epi16(lo(s0), kq));
            let s_hi = div255_round(_mm256_mullo_epi16(hi(s0), kq));
            let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
            let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
            store_ptr(dp.cast(), pack(over(lo(d0), s_lo, inv_lo), over(hi(d0), s_hi, inv_hi)));
          }
          sp = sp.add(8);
          if CLEAR {
            cp = cp.add(8);
          }
          dp = dp.add(8);
          rem -= 8;
        }
        if rem >= 4 {
          let s4 = _mm_loadu_si128(sp.cast());
          let mut any = 0u32;
          for j in 0..4 {
            any |= *sp.add(j);
          }
          if any != 0 {
            if CLEAR {
              _mm_storeu_si128(cp.cast(), zero128);
            }
            let _ = s4;
            for j in 0..4 {
              let s = *sp.add(j);
              if s != 0 {
                let s_rb = super::div255_round_pair(s & 0x00ff_00ff, k);
                let s_ga_hi = super::div255_round_pair_hi((s >> 8) & 0x00ff_00ff, k);
                let scaled = s_rb | s_ga_hi;
                if scaled != 0 {
                  super::over_px_k255(&mut *dp.add(j), scaled);
                }
              }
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

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_avx2<const CLEAR: bool>(
  destination: &mut [u32],
  source: &mut [u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  let src_ptr = source.as_mut_ptr();
  // SAFETY: AVX2 is enabled on this fn. `destination`/`source` are two live `&mut`
  // slices, hence disjoint, valid for their `len()`s, and unaliased for the call. Both
  // source pointers derive from ONE `as_mut_ptr()` so reads and clears share a tag.
  #[allow(unsafe_code)]
  unsafe {
    composite_over_rows_impl_avx2::<CLEAR>(
      destination.as_mut_ptr(),
      destination.len(),
      src_ptr.cast_const(),
      src_ptr,
      source.len(),
      width,
      rows,
      comp_y0,
      comp_y1,
      opacity,
    );
  }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_over_rows_ro_avx2(
  destination: &mut [u32],
  source: &[u32],
  width: usize,
  rows: &[crate::renderer::cpu::executor::RowBounds],
  comp_y0: usize,
  comp_y1: usize,
  opacity: u8,
) {
  // SAFETY: AVX2 is enabled on this fn. `destination` (`&mut`) and `source` (`&`) are
  // live borrows, hence disjoint and valid for their `len()`s; `CLEAR == false` never
  // touches `src_clear_base`, so passing null is fine.
  #[allow(unsafe_code)]
  unsafe {
    composite_over_rows_impl_avx2::<false>(
      destination.as_mut_ptr(),
      destination.len(),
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

/// Replays all cached coverage rows for a solid paint with hoisted AVX2 setup.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_solid_avx2<const OPAQUE: bool>(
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
  if !OPAQUE && sa == 0 {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let sa = if OPAQUE { 255 } else { sa.min(255) };
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid256 = _mm256_set1_epi32(solid as i32);
  let src_pat256 = _mm256_setr_epi16(
    sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255, sr as i16, sg as i16, sb as i16, 255,
  );
  let sa_w256 = _mm256_set1_epi16(sa as i16);
  let full256 = _mm256_set1_epi16(255);
  let s_r_full = ((sr * sa + 127) / 255) as i16;
  let s_g_full = ((sg * sa + 127) / 255) as i16;
  let s_b_full = ((sb * sa + 127) / 255) as i16;
  let s_full256 = _mm256_setr_epi16(
    s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16, s_r_full, s_g_full, s_b_full, sa as i16,
  );
  let inv1_full256 = _mm256_set1_epi16(256 - sa as i16);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);

  let px_len = pixels.len();
  let px_base = pixels.as_mut_ptr();
  let cov_len = data.len();
  let cov_base = data.as_ptr();
  let mut off = 0usize;
  let mut min_x = usize::MAX;
  let mut max_x = 0usize;
  let mut min_y = usize::MAX;
  let mut max_y = 0usize;

  for &(y, x0, len) in rows {
    let (y, x0, len) = (y as usize, x0 as usize, len as usize);
    if y >= h || x0.saturating_add(len) > w {
      break;
    }
    // Saturating: a `y * w` that would wrap must fail the `row_hi > px_len`
    // bound below instead of producing a small in-range offset (L7).
    let row_lo = y.saturating_mul(w).saturating_add(x0);
    let row_hi = row_lo.saturating_add(len);
    let cov_hi = off.saturating_add(len);
    if row_hi > px_len || cov_hi > cov_len {
      break;
    }
    if len == 0 {
      continue;
    }
    min_x = min_x.min(x0);
    max_x = max_x.max(x0 + len);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if track_rows {
      on_row(y, x0, x0 + len);
    }
    // SAFETY: `row_lo + len <= px_len` and `off + len <= cov_len`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(row_lo);
      let mut cp = cov_base.add(off);
      let mut rem = len;
      while rem >= 8 {
        let bits = cp.cast::<u64>().read_unaligned();
        if bits != 0 {
          if bits == u64::MAX {
            if OPAQUE {
              store_ptr(dp.cast(), solid256);
            } else {
              let d = load_ptr(dp.cast());
              store_ptr(dp.cast(), pack(over_inv1(lo(d), s_full256, inv1_full256), over_inv1(hi(d), s_full256, inv1_full256)));
            }
          } else {
            let c_l_raw = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(bits as u32 as i32));
            let c_l = _mm256_shufflehi_epi16::<0x00>(_mm256_shufflelo_epi16::<0x00>(c_l_raw));
            let c_h_raw = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((bits >> 32) as u32 as i32));
            let c_h = _mm256_shufflehi_epi16::<0x00>(_mm256_shufflelo_epi16::<0x00>(c_h_raw));
            let (cl_l, cl_h) = if OPAQUE {
              (c_l, c_h)
            } else {
              (div255_round(_mm256_mullo_epi16(c_l, sa_w256)), div255_round(_mm256_mullo_epi16(c_h, sa_w256)))
            };
            let s_l = div255_round(_mm256_mullo_epi16(src_pat256, cl_l));
            let s_h = div255_round(_mm256_mullo_epi16(src_pat256, cl_h));
            let inv_l = _mm256_sub_epi16(full256, cl_l);
            let inv_h = _mm256_sub_epi16(full256, cl_h);
            let d = load_ptr(dp.cast());
            store_ptr(dp.cast(), pack(over(lo(d), s_l, inv_l), over(hi(d), s_h, inv_h)));
          }
        }
        dp = dp.add(8);
        cp = cp.add(8);
        rem -= 8;
      }
      while rem > 0 {
        let cov = *cp;
        if cov != 0 {
          if OPAQUE {
            if cov == 255 {
              *dp = solid;
            } else {
              let ca = u32::from(cov);
              let s_rb = super::div255_round_pair(rb_src, ca);
              let s_g = super::div255_round_u8(sg, ca);
              let s_ga_hi = (s_g << 8) | (ca << 24);
              *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          } else {
            let ca = super::div255_round_u8(u32::from(cov), sa);
            if ca != 0 {
              let s_rb = super::div255_round_pair(rb_src, ca);
              let s_ga_hi = super::div255_round_pair_hi(ga_src, ca);
              *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, 256 - ca);
            }
          }
        }
        dp = dp.add(1);
        cp = cp.add(1);
        rem -= 1;
      }
    }
    off += len;
  }
  (min_x, max_x, min_y, max_y)
}

/// Replays all cached uniform spans (`PlaneData::Spans`) for a solid paint with
/// hoisted AVX2 setup.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_solid_avx2<const OPAQUE: bool>(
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
  if !OPAQUE && sa == 0 {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let sa = if OPAQUE { 255 } else { sa.min(255) };
  let solid = crate::pixel::pack_premultiplied_rgba(sr, sg, sb, 255);
  let solid256 = _mm256_set1_epi32(solid as i32);
  let rb_src = sr | (sb << 16);
  let ga_src = sg | (255 << 16);
  let s_r_full = (sr * sa + 127) / 255;
  let s_g_full = (sg * sa + 127) / 255;
  let s_b_full = (sb * sa + 127) / 255;
  let s_full256 = _mm256_setr_epi16(
    s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16, s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16,
    s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16, s_r_full as i16, s_g_full as i16, s_b_full as i16, sa as i16,
  );
  let inv1_full256 = _mm256_set1_epi16(256 - sa as i16);
  let s_rb_full = s_r_full | (s_b_full << 16);
  let s_ga_hi_full = (s_g_full << 8) | (sa << 24);
  let inv1_full_u = 256 - sa;

  let px_len = pixels.len();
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
    let (y, x0, len, cov) = crate::renderer::cpu::executor::unpack_span(s);
    if y != cur_y {
      if track_rows && cur_y != usize::MAX {
        on_row(cur_y, cur_x0, cur_x1);
      }
      if y >= h {
        cur_y = usize::MAX;
        break;
      }
      cur_y = y;
      // Saturating: see the `row_base + x0 + len > px_len` bound below (L7).
      row_base = y.saturating_mul(w);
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
    if x0.saturating_add(len) > w || row_base.saturating_add(x0 + len) > px_len {
      break;
    }
    max_x = max_x.max(x0 + len);
    if cov == 0 {
      continue;
    }
    // SAFETY: `row_base + x0 + len <= px_len`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_ptr.add(row_base + x0);
      let mut rem = len;
      if cov == 255 {
        if OPAQUE {
          while rem >= 8 {
            store_ptr(dp.cast(), solid256);
            dp = dp.add(8);
            rem -= 8;
          }
          while rem > 0 {
            *dp = solid;
            dp = dp.add(1);
            rem -= 1;
          }
        } else {
          while rem >= 8 {
            let d = load_ptr(dp.cast());
            store_ptr(dp.cast(), pack(over_inv1(lo(d), s_full256, inv1_full256), over_inv1(hi(d), s_full256, inv1_full256)));
            dp = dp.add(8);
            rem -= 8;
          }
          while rem > 0 {
            *dp = super::blend_over_premult_swar(*dp, s_rb_full, s_ga_hi_full, inv1_full_u);
            dp = dp.add(1);
            rem -= 1;
          }
        }
      } else {
        let ca = if OPAQUE { u32::from(cov) } else { super::div255_round_u8(u32::from(cov), sa) };
        if ca == 0 {
          continue;
        }
        let s_rb = super::div255_round_pair(rb_src, ca);
        let s_ga_hi = if OPAQUE {
          (super::div255_round_u8(sg, ca) << 8) | (ca << 24)
        } else {
          super::div255_round_pair_hi(ga_src, ca)
        };
        let inv1_u = 256 - ca;
        if rem >= 8 {
          let s_r = (s_rb & 0xff) as i16;
          let s_b = ((s_rb >> 16) & 0xff) as i16;
          let s_g = ((s_ga_hi >> 8) & 0xff) as i16;
          let sv256 = _mm256_setr_epi16(s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16, s_r, s_g, s_b, ca as i16);
          let inv256 = _mm256_set1_epi16(inv1_u as i16);
          while rem >= 8 {
            let d = load_ptr(dp.cast());
            store_ptr(dp.cast(), pack(over_inv1(lo(d), sv256, inv256), over_inv1(hi(d), sv256, inv256)));
            dp = dp.add(8);
            rem -= 8;
          }
        }
        while rem > 0 {
          *dp = super::blend_over_premult_swar(*dp, s_rb, s_ga_hi, inv1_u);
          dp = dp.add(1);
          rem -= 1;
        }
      }
    }
  }
  if track_rows && cur_y != usize::MAX {
    on_row(cur_y, cur_x0, cur_x1);
  }
  (min_x, max_x, min_y, max_y)
}

/// Replays cached `PlaneData::Src` rows with hoisted AVX2 setup.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn composite_over_src_rows_avx2(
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
  if opacity == 0 || w == 0 {
    return (usize::MAX, 0, usize::MAX, 0);
  }
  let k = u32::from(opacity);
  let full = _mm256_set1_epi16(255);
  let kq = _mm256_set1_epi16(k as i16);
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);

  let px_len = pixels.len();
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
    if y >= h || x0.saturating_add(len) > w {
      break;
    }
    // Saturating: a `y * w` that would wrap must fail the `row_hi > px_len`
    // bound below instead of producing a small in-range offset (L7).
    let row_lo = y.saturating_mul(w).saturating_add(x0);
    let row_hi = row_lo.saturating_add(len);
    let src_hi = off.saturating_add(len);
    if row_hi > px_len || src_hi > src_len {
      break;
    }
    if len == 0 {
      continue;
    }
    min_x = min_x.min(x0);
    max_x = max_x.max(x0 + len);
    min_y = min_y.min(y);
    max_y = max_y.max(y);
    if track_rows {
      on_row(y, x0, x0 + len);
    }
    // SAFETY: `row_lo + len <= px_len` and `off + len <= src_len`.
    #[allow(unsafe_code)]
    unsafe {
      let mut dp = px_base.add(row_lo);
      let mut sp = src_base.add(off);
      let mut rem = len;
      if opacity == 255 {
        if dst_clear {
          core::ptr::copy_nonoverlapping(sp, dp, len);
        } else {
          while rem >= 8 {
            let s0 = load_ptr(sp.cast());
            if _mm256_testz_si256(s0, s0) == 0 {
              if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(s0, alpha_mask), alpha_mask)) == -1 {
                store_ptr(dp.cast(), s0);
              } else {
                let d0 = load_ptr(dp.cast());
                let (s_lo, s_hi) = (lo(s0), hi(s0));
                let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
                let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
                store_ptr(dp.cast(), pack(over(lo(d0), s_lo, inv_lo), over(hi(d0), s_hi, inv_hi)));
              }
            }
            sp = sp.add(8);
            dp = dp.add(8);
            rem -= 8;
          }
          while rem > 0 {
            let s = *sp;
            if s != 0 {
              super::over_px_k255(&mut *dp, s);
            }
            sp = sp.add(1);
            dp = dp.add(1);
            rem -= 1;
          }
        }
      } else {
        while rem >= 8 {
          let s0 = load_ptr(sp.cast());
          if _mm256_testz_si256(s0, s0) == 0 {
            let s_lo = div255_round(_mm256_mullo_epi16(lo(s0), kq));
            let s_hi = div255_round(_mm256_mullo_epi16(hi(s0), kq));
            if dst_clear {
              store_ptr(dp.cast(), pack(s_lo, s_hi));
            } else {
              let d0 = load_ptr(dp.cast());
              let inv_lo = _mm256_sub_epi16(full, splat_alpha(s_lo));
              let inv_hi = _mm256_sub_epi16(full, splat_alpha(s_hi));
              store_ptr(dp.cast(), pack(over(lo(d0), s_lo, inv_lo), over(hi(d0), s_hi, inv_hi)));
            }
          }
          sp = sp.add(8);
          dp = dp.add(8);
          rem -= 8;
        }
        while rem > 0 {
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
          sp = sp.add(1);
          dp = dp.add(1);
          rem -= 1;
        }
      }
    }
    off += len;
  }
  (min_x, max_x, min_y, max_y)
}

/// Zeroes `len` pixels at `ptr`.
///
/// # Safety
/// The CPU must support AVX2, and `ptr` must be valid for writes of `len`
/// consecutive `u32` with no other live reference to them.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn clear_span_avx2(mut ptr: *mut u32, mut len: usize, zero: __m256i) {
  // SAFETY: contract: `[ptr, ptr + len)` writable. Invariant: each store covers
  // `[ptr, ptr + B)` only while `len >= B`, then `ptr += B`, `len -= B`.
  unsafe {
    while len >= 8 {
      store_ptr(ptr.cast(), zero);
      ptr = ptr.add(8);
      len -= 8;
    }
    while len > 0 {
      *ptr = 0;
      ptr = ptr.add(1);
      len -= 1;
    }
  }
}

/// Composites `rem` target pixels at `tp` over `rem` destination pixels at `dp`
/// (clearing the target if `CLEAR`).
///
/// # Safety
/// The CPU must support AVX2; `dp` must be valid for reads and writes of `rem`
/// `u32`; `tp` must be valid for reads (and, if `CLEAR`, writes) of `rem` `u32`;
/// the two ranges must not overlap and no other reference to them may be live.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn composite_over_span_inline_avx2<const CLEAR: bool>(
  mut dp: *mut u32,
  mut tp: *mut u32,
  mut rem: usize,
  opacity: u8,
  full: __m256i,
  op_q: __m256i,
  alpha_mask: __m256i,
  zero: __m256i,
) {
  let k = u32::from(opacity);
  // SAFETY: contract: `[dp, dp+rem)` and `[tp, tp+rem)` valid and disjoint. Invariant:
  // each access covers `[p, p + B)` only while `rem >= B`, then both pointers += B.
  unsafe {
    if opacity == 255 {
      while rem >= 8 {
        let t0 = load_ptr(tp.cast());
        if _mm256_testz_si256(t0, t0) == 0 {
          if CLEAR {
            store_ptr(tp.cast(), zero);
          }
          if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask), alpha_mask)) == -1 {
            store_ptr(dp.cast(), t0);
          } else {
            let d0 = load_ptr(dp.cast());
            let (t_lo, t_hi) = (lo(t0), hi(t0));
            let inv_lo = _mm256_sub_epi16(full, splat_alpha(t_lo));
            let inv_hi = _mm256_sub_epi16(full, splat_alpha(t_hi));
            store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
          }
        }
        tp = tp.add(8);
        dp = dp.add(8);
        rem -= 8;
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
        let t0 = load_ptr(tp.cast());
        if _mm256_testz_si256(t0, t0) == 0 {
          if CLEAR {
            store_ptr(tp.cast(), zero);
          }
          let d0 = load_ptr(dp.cast());
          let t_lo = div255_round(_mm256_mullo_epi16(lo(t0), op_q));
          let t_hi = div255_round(_mm256_mullo_epi16(hi(t0), op_q));
          let inv_lo = _mm256_sub_epi16(full, splat_alpha(t_lo));
          let inv_hi = _mm256_sub_epi16(full, splat_alpha(t_hi));
          store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
        }
        tp = tp.add(8);
        dp = dp.add(8);
        rem -= 8;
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

/// Alpha/inverted-alpha matte composite over rows. Safe for every argument
/// (AVX2 `target_feature` only): it takes slices and bounds every row itself.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
#[inline(never)]
pub(super) fn composite_matte_alpha_over_rows_avx2(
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

  let dst_base = destination.as_mut_ptr();
  let tgt_base = target.as_mut_ptr();
  let src_base = source.as_mut_ptr();
  let full = _mm256_set1_epi16(255);
  let op_q = _mm256_set1_epi16(i16::from(opacity));
  let src_op_q = _mm256_set1_epi16(i16::from(source_opacity));
  let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);
  let zero = _mm256_setzero_si256();
  let op_u32 = u32::from(opacity);
  let src_op_u32 = u32::from(source_opacity);

  // SAFETY: Every `row + x` accessed below satisfies:
  // - `tx0 < tx1` only if `y < tgt_h` (else `(0, 0)`), and `tx1 <= width`
  //   => `y * width + tx1 <= target.len()` (no overflow: `y * width <= target.len()`);
  // - `sx0 < sx1` only if `y < src_h`, and `sx1 <= width` => `row + sx1 <= source.len()`;
  // - `dst`/intersection accesses need `do_comp`, i.e. `y < comp_end <= min(dst_h, tgt_h,
  //   src_h)`, and `ix0 >= max(tx0, sx0)`, `ix1 <= min(tx1, sx1) <= width`.
  // Each helper gets `(p, n)` with `[p, p+n)` inside those bounds; the loops below write
  // `[p, p + 8)` only while `rem >= 8`. The three slices are disjoint live `&mut` borrows
  // and every pointer derives from its own single `as_mut_ptr()`. AVX2 is enabled here.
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
            clear_span_avx2(tgt_base.add(row + tx0), tx1 - tx0, zero);
          }
          if sx0 < sx1 {
            clear_span_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
          }
        }
        continue;
      }

      let ix0 = tx0.max(sx0);
      let ix1 = tx1.min(sx1);
      if !inverted {
        if ix0 >= ix1 {
          if clear {
            clear_span_avx2(tgt_base.add(row + tx0), tx1 - tx0, zero);
            if sx0 < sx1 {
              clear_span_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
            }
          }
          continue;
        }
        if clear {
          if tx0 < ix0 {
            clear_span_avx2(tgt_base.add(row + tx0), ix0 - tx0, zero);
          }
          if sx0 < ix0 {
            clear_span_avx2(src_base.add(row + sx0), ix0 - sx0, zero);
          }
        }
      } else if source_opacity == 0 || ix0 >= ix1 {
        if clear { composite_over_span_inline_avx2::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, full, op_q, alpha_mask, zero); } else { composite_over_span_inline_avx2::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), tx1 - tx0, opacity, full, op_q, alpha_mask, zero); }
        if clear && sx0 < sx1 {
          clear_span_avx2(src_base.add(row + sx0), sx1 - sx0, zero);
        }
        continue;
      } else {
        if tx0 < ix0 {
          if clear { composite_over_span_inline_avx2::<true>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, full, op_q, alpha_mask, zero); } else { composite_over_span_inline_avx2::<false>(dst_base.add(row + tx0), tgt_base.add(row + tx0), ix0 - tx0, opacity, full, op_q, alpha_mask, zero); }
        }
        if clear && sx0 < ix0 {
          clear_span_avx2(src_base.add(row + sx0), ix0 - sx0, zero);
        }
      }

      let mut dp = dst_base.add(row + ix0);
      let mut tp = tgt_base.add(row + ix0);
      let mut sp = src_base.add(row + ix0);
      let mut rem = ix1 - ix0;

      while rem >= 8 {
        let t0 = load_ptr(tp.cast());
        let s0 = load_ptr(sp.cast());
        let t_nz = _mm256_testz_si256(t0, t0) == 0;
        if clear {
          if t_nz {
            store_ptr(tp.cast(), zero);
          }
          if _mm256_testz_si256(s0, s0) == 0 {
            store_ptr(sp.cast(), zero);
          }
        }
        if t_nz {
          let s_alpha = _mm256_and_si256(s0, alpha_mask);
          let skip_chunk = if !inverted {
            _mm256_testz_si256(s_alpha, s_alpha) != 0
          } else {
            source_opacity == 255 && _mm256_movemask_epi8(_mm256_cmpeq_epi32(s_alpha, alpha_mask)) == -1
          };
          if !skip_chunk {
            let factor_full = if !inverted {
              source_opacity == 255 && _mm256_movemask_epi8(_mm256_cmpeq_epi32(s_alpha, alpha_mask)) == -1
            } else {
              _mm256_testz_si256(s_alpha, s_alpha) != 0
            };
            if factor_full {
              if opacity == 255 {
                if dst_clear || _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(t0, alpha_mask), alpha_mask)) == -1 {
                  store_ptr(dp.cast(), t0);
                } else {
                  let d0 = load_ptr(dp.cast());
                  let (t_lo, t_hi) = (lo(t0), hi(t0));
                  let inv_lo = _mm256_sub_epi16(full, splat_alpha(t_lo));
                  let inv_hi = _mm256_sub_epi16(full, splat_alpha(t_hi));
                  store_ptr(dp.cast(), pack(over(lo(d0), t_lo, inv_lo), over(hi(d0), t_hi, inv_hi)));
                }
              } else {
                let sc_lo = div255_round(_mm256_mullo_epi16(lo(t0), op_q));
                let sc_hi = div255_round(_mm256_mullo_epi16(hi(t0), op_q));
                if dst_clear {
                  store_ptr(dp.cast(), pack(sc_lo, sc_hi));
                } else {
                  let d0 = load_ptr(dp.cast());
                  let inv_lo = _mm256_sub_epi16(full, splat_alpha(sc_lo));
                  let inv_hi = _mm256_sub_epi16(full, splat_alpha(sc_hi));
                  store_ptr(dp.cast(), pack(over(lo(d0), sc_lo, inv_lo), over(hi(d0), sc_hi, inv_hi)));
                }
              }
            } else {
              let mut fl = splat_alpha(lo(s0));
              let mut fh = splat_alpha(hi(s0));
              if source_opacity != 255 {
                fl = div255_round(_mm256_mullo_epi16(fl, src_op_q));
                fh = div255_round(_mm256_mullo_epi16(fh, src_op_q));
              }
              if inverted {
                fl = _mm256_sub_epi16(full, fl);
                fh = _mm256_sub_epi16(full, fh);
              }
              let mut m_lo = div255_round(_mm256_mullo_epi16(lo(t0), fl));
              let mut m_hi = div255_round(_mm256_mullo_epi16(hi(t0), fh));
              if opacity != 255 {
                m_lo = div255_round(_mm256_mullo_epi16(m_lo, op_q));
                m_hi = div255_round(_mm256_mullo_epi16(m_hi, op_q));
              }
              if dst_clear {
                store_ptr(dp.cast(), pack(m_lo, m_hi));
              } else {
                let d0 = load_ptr(dp.cast());
                let inv_lo = _mm256_sub_epi16(full, splat_alpha(m_lo));
                let inv_hi = _mm256_sub_epi16(full, splat_alpha(m_hi));
                store_ptr(dp.cast(), pack(over(lo(d0), m_lo, inv_lo), over(hi(d0), m_hi, inv_hi)));
              }
            }
          }
        }
        dp = dp.add(8);
        tp = tp.add(8);
        sp = sp.add(8);
        rem -= 8;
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
            clear_span_avx2(tgt_base.add(row + ix1), tx1 - ix1, zero);
          }
          if ix1 < sx1 {
            clear_span_avx2(src_base.add(row + ix1), sx1 - ix1, zero);
          }
        }
      } else {
        if ix1 < tx1 {
          if clear { composite_over_span_inline_avx2::<true>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, full, op_q, alpha_mask, zero); } else { composite_over_span_inline_avx2::<false>(dst_base.add(row + ix1), tgt_base.add(row + ix1), tx1 - ix1, opacity, full, op_q, alpha_mask, zero); }
        }
        if clear && ix1 < sx1 {
          clear_span_avx2(src_base.add(row + ix1), sx1 - ix1, zero);
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Hoisted 8-wide AVX2 Focal gradient kernels.
// ---------------------------------------------------------------------------

/// Full-coverage focal span `[x0, x0 + dst.len())` with smooth-step block fills.
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
#[inline(never)]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn focal_span_full_precomputed_avx2(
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
  let zero = _mm256_setzero_ps();
  let max_sv = _mm256_set1_ps(1023.0);
  let half = _mm256_set1_ps(0.5);
  let bdav = _mm256_set1_ps(ctx.b_da);
  let sav = _mm256_set1_ps(ctx.bar_sa);
  let sbv = _mm256_set1_ps(ctx.bar_sb);
  let gy_sq = _mm256_set1_ps(row_gy0 * row_gy0);
  let mut idx_arr = [0i32; 8];

  // SAFETY: (whole block) with `dp = dst.as_mut_ptr()` the only pointer into `dst`:
  // - Invariant `dp + rem == dst.as_ptr() + n`: every block writes `[dp, dp + B)` only
  //   when `rem >= B` (inner `bi*W + W <= B`), then `dp += B`, `rem -= B`.
  // - LUT reads are `*lut_ptr.add(k & 1023)` (1024-entry LUT by contract).
  // - `idx_arr`/`ps` are local 8-lane arrays (32 bytes) for `storeu`/`loadu`.
  // - `to_int_unchecked`: `s = (..).max(0.0).min(1023.0)`; `f32::max` maps NaN to 0 and
  //   `min` caps +inf, so `s + 0.5 ∈ [0.5, 1023.5]`, finite and in `i32` range.
  // - `&mut *dp.cast::<[u32; 8]>()`: `rem >= 8/16` there and `dp` is the only live pointer.
  unsafe {
    if ctx.smooth_step == 32 && rem >= 256 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid32 = _mm256_setr_ps(15.5, 47.5, 79.5, 111.5, 143.5, 175.5, 207.5, 239.5);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid32, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid32, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid32, sbv));
      let step_b = _mm256_set1_ps(256.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(256.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(256.0 * ctx.bar_sb);
      while rem >= 256 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst32 = dp.add(bi * 32);
          if opaque_lut {
            let v = _mm256_set1_epi32(px as i32);
            _mm256_storeu_si256(dst32.cast(), v);
            _mm256_storeu_si256(dst32.add(8).cast(), v);
            _mm256_storeu_si256(dst32.add(16).cast(), v);
            _mm256_storeu_si256(dst32.add(24).cast(), v);
          } else {
            blend_uniform_16_ptr_avx2(dst32, px);
            blend_uniform_16_ptr_avx2(dst32.add(16), px);
          }
        }
        dp = dp.add(256);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 256;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 16 && rem >= 128 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid16 = _mm256_setr_ps(7.5, 23.5, 39.5, 55.5, 71.5, 87.5, 103.5, 119.5);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid16, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid16, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid16, sbv));
      let step_b = _mm256_set1_ps(128.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(128.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(128.0 * ctx.bar_sb);
      while rem >= 128 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst16 = dp.add(bi * 16);
          if opaque_lut {
            let v = _mm256_set1_epi32(px as i32);
            _mm256_storeu_si256(dst16.cast(), v);
            _mm256_storeu_si256(dst16.add(8).cast(), v);
          } else {
            blend_uniform_16_ptr_avx2(dst16, px);
          }
        }
        dp = dp.add(128);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 128;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 8 && rem >= 64 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid8 = _mm256_setr_ps(3.5, 11.5, 19.5, 27.5, 35.5, 43.5, 51.5, 59.5);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid8, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid8, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid8, sbv));
      let step_b = _mm256_set1_ps(64.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(64.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(64.0 * ctx.bar_sb);
      while rem >= 64 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst8 = dp.add(bi * 8);
          if opaque_lut {
            _mm256_storeu_si256(dst8.cast(), _mm256_set1_epi32(px as i32));
          } else {
            blend_uniform_8_ptr_avx2(dst8, px);
          }
        }
        dp = dp.add(64);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 64;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 4 && rem >= 32 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid4 = _mm256_setr_ps(1.5, 5.5, 9.5, 13.5, 17.5, 21.5, 25.5, 29.5);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid4, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid4, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid4, sbv));
      let step_b = _mm256_set1_ps(32.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(32.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(32.0 * ctx.bar_sb);
      while rem >= 32 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        for (bi, &ki) in idx_arr.iter().enumerate() {
          let px = *lut_ptr.add((ki as usize) & 1023);
          let dst4 = dp.add(bi * 4);
          if opaque_lut {
            _mm_storeu_si128(dst4.cast(), _mm_set1_epi32(px as i32));
          } else {
            blend_uniform_4_ptr_sse2(dst4, px);
          }
        }
        dp = dp.add(32);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 32;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if ctx.smooth_step >= 2 && rem >= 16 {
      let start_col_f = (cur_x0 as i32) as f32;
      let mid2 = _mm256_setr_ps(0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(mid2, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(mid2, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(mid2, sbv));
      let step_b = _mm256_set1_ps(16.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(16.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(16.0 * ctx.bar_sb);
      while rem >= 16 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        let p0 = *lut_ptr.add((idx_arr[0] as usize) & 1023);
        let p1 = *lut_ptr.add((idx_arr[1] as usize) & 1023);
        let p2 = *lut_ptr.add((idx_arr[2] as usize) & 1023);
        let p3 = *lut_ptr.add((idx_arr[3] as usize) & 1023);
        let p4 = *lut_ptr.add((idx_arr[4] as usize) & 1023);
        let p5 = *lut_ptr.add((idx_arr[5] as usize) & 1023);
        let p6 = *lut_ptr.add((idx_arr[6] as usize) & 1023);
        let p7 = *lut_ptr.add((idx_arr[7] as usize) & 1023);
        let s0 = _mm256_setr_epi32(p0 as i32, p0 as i32, p1 as i32, p1 as i32, p2 as i32, p2 as i32, p3 as i32, p3 as i32);
        let s1 = _mm256_setr_epi32(p4 as i32, p4 as i32, p5 as i32, p5 as i32, p6 as i32, p6 as i32, p7 as i32, p7 as i32);
        if opaque_lut {
          _mm256_storeu_si256(dp.cast(), s0);
          _mm256_storeu_si256(dp.add(8).cast(), s1);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), s0);
          blend_src_over_k255(&mut *dp.add(8).cast::<[u32; 8]>(), s1);
        }
        dp = dp.add(16);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 16;
      }
      if rem == 0 {
        return;
      }
      cur_x0 = x0 + (n - rem);
    }

    if rem >= 8 {
      let start_col_f = (cur_x0 as i32) as f32;
      let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
      let mut b_k = _mm256_add_ps(_mm256_set1_ps(row_b0 + start_col_f * ctx.b_da), _mm256_mul_ps(lanes, bdav));
      let mut gx_k = _mm256_add_ps(_mm256_set1_ps(row_gx0 + start_col_f * ctx.bar_sa), _mm256_mul_ps(lanes, sav));
      let mut gy_k = _mm256_add_ps(_mm256_set1_ps(row_gy0 + start_col_f * ctx.bar_sb), _mm256_mul_ps(lanes, sbv));
      let step_b = _mm256_set1_ps(8.0 * ctx.b_da);
      let step_x = _mm256_set1_ps(8.0 * ctx.bar_sa);
      let step_y = _mm256_set1_ps(8.0 * ctx.bar_sb);
      while rem >= 8 {
        let gg = if ctx.db_zero {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), gy_sq)
        } else {
          _mm256_add_ps(_mm256_mul_ps(gx_k, gx_k), _mm256_mul_ps(gy_k, gy_k))
        };
        let det = _mm256_add_ps(_mm256_mul_ps(b_k, b_k), gg);
        let s = _mm256_sub_ps(_mm256_sqrt_ps(det), b_k);
        let sc = _mm256_min_ps(_mm256_max_ps(s, zero), max_sv);
        let idx = _mm256_cvttps_epi32(_mm256_add_ps(sc, half));
        _mm256_storeu_si256(idx_arr.as_mut_ptr().cast(), idx);
        let ps = [
          *lut_ptr.add((idx_arr[0] as usize) & 1023),
          *lut_ptr.add((idx_arr[1] as usize) & 1023),
          *lut_ptr.add((idx_arr[2] as usize) & 1023),
          *lut_ptr.add((idx_arr[3] as usize) & 1023),
          *lut_ptr.add((idx_arr[4] as usize) & 1023),
          *lut_ptr.add((idx_arr[5] as usize) & 1023),
          *lut_ptr.add((idx_arr[6] as usize) & 1023),
          *lut_ptr.add((idx_arr[7] as usize) & 1023),
        ];
        let sv = _mm256_loadu_si256(ps.as_ptr().cast());
        if opaque_lut {
          _mm256_storeu_si256(dp.cast(), sv);
        } else {
          blend_src_over_k255(&mut *dp.cast::<[u32; 8]>(), sv);
        }
        dp = dp.add(8);
        b_k = _mm256_add_ps(b_k, step_b);
        gx_k = _mm256_add_ps(gx_k, step_x);
        if !ctx.db_zero {
          gy_k = _mm256_add_ps(gy_k, step_y);
        }
        rem -= 8;
      }
      cur_x0 = x0 + (n - rem);
    }

    let mut col = cur_x0;
    while rem > 0 {
      let xf = (col as i32) as f32;
      let b = row_b0 + xf * ctx.b_da;
      let gx = row_gx0 + xf * ctx.bar_sa;
      let gy = row_gy0 + xf * ctx.bar_sb;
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

/// Applies outer/flat splits to a full-coverage focal span.
///
/// # Safety
/// - The CPU must support AVX2 (and its implied features; see `use_avx2`).
/// - `lut_ptr` must be valid for reads of 1024 consecutive `u32` (the
///   `as_ptr()` of a live `&[u32; 1024]`), and those entries must not overlap
///   `dst_span` for the duration of the call.
///
/// Nothing else is required for memory safety: every LUT offset is masked
/// `& 1023` / clamped to `0..=1023`, and every store is bounded by `dst_span.len()`;
/// `ctx` and the float arguments may hold any value (NaN/inf included).
/// The split points may be arbitrary: they are re-clamped to the span.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, unsafe_code)]
unsafe fn focal_span_full_with_splits_avx2<const OPAQUE_LUT: bool>(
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
    } else {
      super::over_uniform_premultiplied(dst_span, ctx.outer_px);
    }
    return;
  }
  let (left, rest) = dst_span.split_at_mut(in_lo);
  let (mid, right) = rest.split_at_mut(in_hi - in_lo);
  if !left.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(left, ctx.outer_px);
    } else {
      super::over_uniform_premultiplied(left, ctx.outer_px);
    }
  }
  if !right.is_empty() {
    if OPAQUE_LUT {
      super::fill_u32_fast(right, ctx.outer_px);
    } else {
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
    // SAFETY: `m_left` is a checked sub-slice of `dst_span`; LUT + AVX2 from this fn's contract.
    unsafe {
      if !m_left.is_empty() {
        focal_span_full_precomputed_avx2(m_left, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
      }
    }
    if OPAQUE_LUT {
      super::fill_u32_fast(m_flat, ctx.inner_px);
    } else {
      super::over_uniform_premultiplied(m_flat, ctx.inner_px);
    }
    // SAFETY: `m_right` is a checked sub-slice of `dst_span`; LUT + AVX2 from this fn's contract.
    unsafe {
      if !m_right.is_empty() {
        focal_span_full_precomputed_avx2(m_right, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0 + fh, OPAQUE_LUT);
      }
    }
  } else {
    // SAFETY: `mid` is a checked sub-slice of `dst_span`; LUT + AVX2 from this fn's contract.
    unsafe {
      focal_span_full_precomputed_avx2(mid, lut_ptr, ctx, row_b0, row_gx0, row_gy0, mid_x0, OPAQUE_LUT);
    }
  }
}

#[inline(always)]
fn blend_focal_partial_px<const OPAQUE_LUT: bool>(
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
    let s = ((b * b + (gx * gx + gy * gy)).sqrt() - b).max(0.0).min(1023.0);
    // SAFETY: `f32::max(NaN, 0.0) = 0.0` and `.min(1023.0)` caps +inf, so `s ∈ [0, 1023]`
    // and `s + 0.5 ∈ [0.5, 1023.5]` is finite and representable in `i32`.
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

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_row_spans_avx2<const OPAQUE_LUT: bool>(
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`;
      // `dst_span` is a checked sub-slice of `row_px` (distinct `&mut`), disjoint from `lut`.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_avx2::<OPAQUE_LUT>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi);
      }
    } else {
      let covu = u32::from(cov);
      for (k, d) in dst_span.iter_mut().enumerate() {
        blend_focal_partial_px::<OPAQUE_LUT>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
      }
    }
  }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_spans_focal_avx2(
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`
      // (1024 readable entries) and the destination is a checked sub-slice of `pixels`, a
      // distinct `&mut` borrow, so it cannot overlap `lut`.
      #[allow(unsafe_code)]
      unsafe {
        if opaque_lut { focal_span_full_with_splits_avx2::<true>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); } else { focal_span_full_with_splits_avx2::<false>(dst_span, lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0, row_lo, row_hi, flat_lo, flat_hi); }
      }
    } else {
      let covu = u32::from(cov);
      for (k, d) in dst_span.iter_mut().enumerate() {
        if opaque_lut { blend_focal_partial_px::<true>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); } else { blend_focal_partial_px::<false>(d, covu, x0 + k, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut); }
      }
    }
  }
  (min_x, max_x_out, min_y, max_y_out)
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) fn focal_cov_row_avx2<const OPAQUE_LUT: bool>(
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
      // SAFETY: AVX2 is enabled on this fn; `lut_ptr = lut.as_ptr()` of a `&[u32; 1024]`;
      // the destination is a checked sub-slice of `dst_row` (distinct `&mut`), disjoint from `lut`.
      #[allow(unsafe_code)]
      unsafe {
        focal_span_full_with_splits_avx2::<OPAQUE_LUT>(&mut dst_row[start..i], lut_ptr, ctx, row_b0, row_gx0, row_gy0, x0 + start, row_lo, row_hi, flat_lo, flat_hi);
      }
      continue;
    }
    blend_focal_partial_px::<OPAQUE_LUT>(&mut dst_row[i], u32::from(c), x0 + i, row_lo, row_hi, row_b0, row_gx0, row_gy0, ctx, lut);
    i += 1;
  }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn fill_cov_rows_focal_avx2(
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
    if opaque_lut { focal_cov_row_avx2::<true>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); } else { focal_cov_row_avx2::<false>(&mut pixels[lo..lo + len], &cov_row[..len], w, y, x0, lut, ctx); }
  }
  (min_x, max_x_out, min_y, max_y_out)
}
